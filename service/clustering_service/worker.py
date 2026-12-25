"""Takes runs from the queue and runs them, one at a time.

A worker holds a run with a lease. When the worker dies, the lease ends, and another worker does the whole run again:
the saved replies and embeddings make that quick and free.
"""

from __future__ import annotations

import asyncio
import hashlib
from functools import cache
from uuid import UUID, uuid4

import asyncpg
import numpy as np
from feedback_clustering.cluster_core import OTHER
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem
from feedback_clustering.cluster_strategies import EmbedFn
from feedback_clustering.enrich import PointSplitter
from feedback_clustering.llm import LlmError
from feedback_clustering.store import record_run

from clustering_service.core.events import add_event
from clustering_service.http import log_error
from clustering_service.llm import RunLlm, Stopped, is_fake, runs_off

LEASE = 60  # seconds
RENEW = 15
GRACE = 8  # how long the calls that work now can still take after `stop`
TRIES = 5
RETRY_AFTER = 30  # seconds after the first try, 60 after the second one, and so on


async def work(db: asyncpg.Pool, stop: asyncio.Event, *, poll: float = 1.0, once: bool = False) -> None:
    """Take one run at a time until `stop` is set. With `once`, return when the queue is empty."""
    me = uuid4()
    while not stop.is_set():
        try:
            if run := await take(db, me):
                await _do(db, run, stop)
                continue
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as e:  # the database can come back
            if once:
                raise
            log_error(e)
        if once:
            return
        try:
            await asyncio.wait_for(stop.wait(), poll)
        except TimeoutError:
            pass


async def take(db: asyncpg.Pool, me: UUID) -> asyncpg.Record | None:
    """The oldest run that waits, or that a dead worker left."""
    return await db.fetchrow(
        "UPDATE runs SET status = 'running', worker = $1, lease_until = now() + $2 * interval '1 second',"
        " attempts = attempts + 1, updated_at = now() WHERE id = ("
        "  SELECT id FROM runs WHERE status = 'queued' OR (status = 'running' AND lease_until < now())"
        "  ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING *",
        me, LEASE,
    )  # fmt: skip


async def _do(db: asyncpg.Pool, run: asyncpg.Record, stop: asyncio.Event) -> None:
    if run["attempts"] > TRIES:  # its workers died
        return await _fail(db, run, f"The run stopped {TRIES} times before its end.")
    if why := runs_off():
        return await _fail(db, run, why)
    work = asyncio.create_task(_cluster(db, run, stop))
    stopping = asyncio.create_task(stop.wait())
    try:
        while not work.done():
            await asyncio.wait({work, stopping}, timeout=RENEW, return_when=asyncio.FIRST_COMPLETED)
            if stopping.done():
                await asyncio.wait({work}, timeout=GRACE)
                break
            if not work.done() and not await _renew(db, run):
                break
    finally:
        stopping.cancel()
        work.cancel()  # does nothing when it is done
        await asyncio.wait({work})
    error = Stopped() if work.cancelled() else work.exception()
    if error is None:
        return
    if isinstance(error, Stopped):
        # Give the run back when this worker stops. It is no try. A cancelled run stays as it is.
        await db.execute(
            "UPDATE runs SET status = 'queued', worker = NULL, lease_until = NULL, attempts = attempts - 1" + _MINE,
            run["id"], run["worker"],
        )  # fmt: skip
        return
    if isinstance(error, LlmError):
        message = str(error)  # LlmError never quotes a text
    else:
        message = f"The run stopped on an error ({type(error).__name__})."
        log_error(error)
    if run["attempts"] >= TRIES or (isinstance(error, LlmError) and not error.retryable):
        return await _fail(db, run, message)
    await db.execute(
        "UPDATE runs SET worker = NULL, lease_until = now() + $3 * interval '1 second', updated_at = now()" + _MINE,
        run["id"], run["worker"], RETRY_AFTER * run["attempts"],
    )  # fmt: skip


# Only the worker that holds a run writes it, and a cancelled run never changes again.
_MINE = " WHERE id = $1 AND worker = $2 AND status = 'running'"


async def _renew(db: asyncpg.Pool, run: asyncpg.Record) -> bool:
    try:
        return await db.execute(
            "UPDATE runs SET lease_until = now() + $3 * interval '1 second'" + _MINE, run["id"], run["worker"], LEASE
        ) == "UPDATE 1"  # fmt: skip
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as e:
        log_error(e)
        return True  # each write checks it again


async def _fail(db: asyncpg.Pool, run: asyncpg.Record, message: str) -> None:
    async with db.acquire() as conn, conn.transaction():
        got = await conn.execute(
            "UPDATE runs SET status = 'failed', error = $3, finished_at = now(), updated_at = now()" + _MINE,
            run["id"], run["worker"], message,
        )  # fmt: skip
        if got == "UPDATE 1":
            await add_event(conn, None, run["project_id"], "run_failed", run_id=run["id"])


async def _cluster(db: asyncpg.Pool, run: asyncpg.Record, stop: asyncio.Event) -> None:
    config, record = run["config"], {}

    async def fetch(_selector: dict) -> list[ClusterItem]:
        rows = await db.fetch(
            "SELECT i.id, i.text, i.metadata FROM unnest($1::bigint[]) WITH ORDINALITY AS u (id, n)"
            " JOIN items i ON i.id = u.id ORDER BY u.n",
            run["item_ids"],
        )
        return [ClusterItem(row["id"], row["text"], row["metadata"]) for row in rows]

    async def write(now: dict) -> None:
        nonlocal record
        record = now
        if record["status"] == "done":
            await _finish(db, run, record)
        else:
            got = await db.execute(
                "UPDATE runs SET steps = $3, examples = $4, updated_at = now()" + _MINE,
                run["id"], run["worker"], record["steps"], record["examples"],
            )  # fmt: skip
            if got != "UPDATE 1" and record["status"] == "running":
                raise Stopped()

    def refused(*_: object) -> None:
        step = record["steps"][-1]
        step["refused"] = step.get("refused", 0) + 1

    enrich = None
    if config["split"]:
        kinds = (config["kind"],) if config["kind"] else ()
        enrich = PointSplitter(domain=config["domain"], kinds=kinds, on_refused=refused)
    await record_run(
        ClusterConfig(**{k: config[k] for k in ("domain", "strategy", "k", "steer", "rollup_key", "seed")}),
        fetch=fetch,
        embed=_saved_embeddings(db, run),
        llm=RunLlm(db, run, stopping=stop.is_set, on_refused=refused),
        write=write,
        enrich=enrich,
        name=run["name"],
    )


async def _finish(db: asyncpg.Pool, run: asyncpg.Record, record: dict) -> None:
    """The themes, the points and the status `done`, all in one transaction."""
    points, results = record["items"], record["results"]
    async with db.acquire() as conn, conn.transaction():
        got = await conn.execute(
            "UPDATE runs SET status = 'done', steps = $3, examples = $4, seconds = $5, inputs_hash = $6,"
            " error = NULL, finished_at = now(), updated_at = now()" + _MINE,
            run["id"], run["worker"], record["steps"], record["examples"], record["seconds"], record["inputs_hash"],
        )  # fmt: skip
        if got != "UPDATE 1":
            raise Stopped()
        themes: dict[str, int | None] = {OTHER: None}
        for theme in results["themes"]:
            if theme["label"] != OTHER:
                themes[theme["label"]] = await conn.fetchval(
                    "INSERT INTO themes (run_id, label, model_label, description) VALUES ($1, $2, $2, $3) RETURNING id",
                    run["id"], theme["label"], theme["description"],
                )  # fmt: skip
        await conn.executemany(
            "INSERT INTO run_items (run_id, position, item_id, text, kind, quote, model_theme_id, theme_id, fit, dist)"
            " VALUES ($1, $2, $3, $4, $5, $6, $7, $7, $8, $9)",
            [
                (
                    run["id"], position, _item_id(point, "originals" in record), point["text"],
                    point["metadata"].get("kind") if "originals" in record else None,
                    point["metadata"].get("quote") if "originals" in record else None,
                    themes[a["theme"]], a["fit"], a["dist"],
                )
                for position, (point, a) in enumerate(zip(points, results["assignments"], strict=True))
            ],
        )  # fmt: skip
        await add_event(conn, None, run["project_id"], "run_done", run_id=run["id"], **record["summary"])


def _item_id(point: dict, split: bool) -> int:
    return int(point["metadata"]["original_id"]) if split else point["id"]


def _saved_embeddings(db: asyncpg.Pool, run: asyncpg.Record) -> EmbedFn:
    async def embed(text: str) -> list[float]:
        key = hashlib.sha256(f"{'fake' if is_fake() else 'minilm'}\n{text}".encode()).digest()
        vector = await db.fetchval(
            "SELECT vector FROM embeddings WHERE project_id = $1 AND text_hash = $2", run["project_id"], key
        )
        if vector is None:
            vector = np.asarray(await _embedder()(text), dtype=np.float32).tobytes()
            # Only while the run is there: a dataset that goes takes its embeddings with it.
            await db.execute(
                "INSERT INTO embeddings (project_id, text_hash, vector) SELECT project_id, $3, $4 FROM runs"
                + _MINE
                + " FOR KEY SHARE ON CONFLICT DO NOTHING",
                run["id"], run["worker"], key, vector,
            )  # fmt: skip
        return np.frombuffer(vector, dtype=np.float32).tolist()

    return embed


def _embedder() -> EmbedFn:
    return _fake_embedding if is_fake() else _minilm()


@cache
def _minilm() -> EmbedFn:
    from feedback_clustering.minilm import MiniLmEmbedder  # slow to load, and a fake run needs none

    return MiniLmEmbedder()


async def _fake_embedding(text: str) -> list[float]:
    """Texts that share words are near each other."""
    vector = np.zeros(64)
    for word in text.lower().split():
        vector[hashlib.sha256(word.encode()).digest()[0] % 64] += 1
    return vector.tolist()
