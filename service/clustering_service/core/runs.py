"""Runs: estimate, start, watch, cancel, export, and the format that the viewer reads."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from typing import Literal
from uuid import UUID

import asyncpg
from feedback_clustering.cluster_core import OTHER, Assignment, Theme, induction_sample_size
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, shape_result
from feedback_clustering.server import page
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from clustering_service import llm
from clustering_service.access import Caller, Refused, Role, allow, not_found
from clustering_service.core import items
from clustering_service.core.events import add_event
from clustering_service.db import Db

MAX_RUN_TEXTS = 20_000
MAX_NAME = 200


class RunConfig(BaseModel):
    """The options of a run, as `runs.config` holds them."""

    model_config = ConfigDict(extra="forbid")

    model: str  # a name from MODELS
    assign_model: str | None = None  # None: the same as `model`. Stored filled in.
    domain: str = Field("", max_length=500)
    k: int = Field(12, ge=2, le=40)
    steer: str | None = Field(None, max_length=2000)
    strategy: Literal["induce_assign", "kmeans_name"] = "induce_assign"
    split: bool = False
    kind: Literal["praise", "complaint", "request"] | None = None
    rollup_key: str | None = Field(None, max_length=200)
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _kind_needs_split(self) -> RunConfig:
        if self.kind and not self.split:
            raise ValueError("kind works only with split")
        return self


async def project_of(db: Db, who: Caller, run_id: UUID, need: Role) -> UUID:
    """The project of a run, when the caller has the role there."""
    project_id = await db.fetchval("SELECT project_id FROM runs WHERE id = $1", run_id)
    if project_id is None:
        raise not_found()
    await allow(db, who, project_id, need)
    return project_id


def _check(config: dict) -> RunConfig:
    try:
        got = RunConfig(**config)
    except ValidationError as e:
        # The rule only: the input can hold a text of a user.
        rules = (": ".join(filter(None, (".".join(map(str, x["loc"])), x["msg"]))) for x in e.errors())
        raise Refused("invalid", "; ".join(rules)) from None
    names = llm.models()
    got.assign_model = got.assign_model or got.model
    for name in (got.model, got.assign_model):
        if name not in names:
            raise Refused("invalid", f"There is no model with this name. The models are: {', '.join(names) or 'none'}.")
    return got


async def _pick(db: Db, project_id: UUID, datasets: list[UUID], filter: dict[str, str] | None) -> list[asyncpg.Record]:
    """The id and the length of each text that a run would take."""
    known = await db.fetchval(
        "SELECT count(*) FROM datasets WHERE project_id = $1 AND id = ANY($2)", project_id, datasets
    )
    if known != len(set(datasets)):
        raise not_found()
    rows = await db.fetch(
        "SELECT id, length(text) AS size FROM items WHERE project_id = $1 AND dataset_id = ANY($2)"
        " AND metadata @> $3 ORDER BY id LIMIT $4",
        project_id, datasets, filter or {}, MAX_RUN_TEXTS + 1,
    )  # fmt: skip
    if len(rows) > MAX_RUN_TEXTS:
        raise Refused("invalid", f"A run takes {MAX_RUN_TEXTS:,} texts at most. Choose fewer datasets or add a filter.")
    if not rows:
        raise Refused("invalid", "No text matches. Choose another dataset or filter.")
    return rows


def _estimate(config: RunConfig, sizes: list[int]) -> tuple[int, float]:
    """The calls and the dollars of a run, by the size of its prompts and usual replies. A token is about 4 letters."""
    big, small = llm.models()[config.model], llm.models()[config.assign_model or config.model]
    n, tokens = len(sizes), sum(sizes) / 4
    calls, dollars = 0, 0.0
    if config.split:
        batches = math.ceil(n / 8)
        calls, dollars = batches, small.cost(tokens + 500 * batches, 130 * n)
        n, tokens = 2 * n, 2 * n * 30  # about two points in a text, of about 30 tokens each
    each = tokens / n
    if config.strategy == "kmeans_name":
        k = min(config.k, n)
        return calls + k, dollars + big.cost(k * (14 * each + 150), 100 * k)
    sample = induction_sample_size(n, config.k)
    dollars += big.cost(sample * each + 300, 60 * config.k)
    return calls + 1 + n, dollars + small.cost(tokens + n * (150 + 10 * config.k), 80 * n)


async def estimate_run(
    db: Db, who: Caller, project_id: UUID, *, datasets: list[UUID], config: dict, filter: dict[str, str] | None = None
) -> dict:
    """{texts, llm_calls, cost_usd}: about what the run needs."""
    await allow(db, who, project_id, "viewer")
    checked = _check(config)
    rows = await _pick(db, project_id, datasets, filter)
    calls, dollars = _estimate(checked, [r["size"] for r in rows])
    return {"texts": len(rows), "llm_calls": calls, "cost_usd": round(dollars, 4)}


async def start_run(
    db: Db, who: Caller, project_id: UUID, *,
    datasets: list[UUID], config: dict, limit_usd: float, name: str = "", filter: dict[str, str] | None = None,
    idempotency_key: str | None = None,
) -> dict:  # fmt: skip
    """Put a run in the queue and answer at once with get_run()."""
    await allow(db, who, project_id, "editor")
    same = "SELECT id FROM runs WHERE project_id = $1 AND idempotency_key = $2"
    if idempotency_key and (run_id := await db.fetchval(same, project_id, idempotency_key)):
        return await get_run(db, who, run_id)
    if why := llm.runs_off():
        raise Refused("invalid", why)
    checked = _check(config)
    if not 0 <= limit_usd < 100_000_000:  # also stops NaN
        raise Refused("invalid", "limit_usd: give the most dollars that the run can spend.")
    rows = await _pick(db, project_id, datasets, filter)
    if not name.strip():
        name = await db.fetchval(
            "SELECT string_agg(name, ', ' ORDER BY name) FROM datasets WHERE id = ANY($1)", datasets
        )
    run_id = await db.fetchval(
        "INSERT INTO runs (project_id, name, config, item_ids, limit_usd, idempotency_key, created_by, created_by_key)"
        " VALUES ($1, $2, $3, $4, round($5::float8::numeric, 2), $6, $7, $8)"
        " ON CONFLICT (project_id, idempotency_key) DO NOTHING RETURNING id",
        project_id, _name(name), checked.model_dump(), [r["id"] for r in rows], limit_usd, idempotency_key or None,
        who.user_id, who.key_id,
    )  # fmt: skip
    if run_id is None:  # the same key at the same time
        run_id = await db.fetchval(same, project_id, idempotency_key)
    else:
        await add_event(db, who, project_id, "run.started", run_id=run_id, texts=len(rows))
    return await get_run(db, who, run_id)


def _name(name: str) -> str:
    if not (name := name.strip()):
        raise Refused("invalid", "Give the run a name.")
    return name[:MAX_NAME]


_COLUMNS = (
    "id, project_id, name, status, config, cardinality(item_ids) AS texts, steps, error, seconds, limit_usd, cost_usd,"
    " created_at, finished_at"
)


def _view(row: asyncpg.Record) -> dict:
    return dict(row) | {
        "id": str(row["id"]),
        "project_id": str(row["project_id"]),
        "seconds": _seconds(row),
        "limit_usd": float(row["limit_usd"]),
        "cost_usd": float(row["cost_usd"]),
        "created_at": row["created_at"].isoformat(),
        "finished_at": row["finished_at"].isoformat() if row["finished_at"] else None,
    }


def _seconds(row: asyncpg.Record) -> float | None:
    return None if row["seconds"] is None else round(row["seconds"], 1)  # `real` gives 1.100000023841858


async def list_runs(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """The newest first, each as in get_run()."""
    await allow(db, who, project_id, "viewer")
    rows = await db.fetch(f"SELECT {_COLUMNS} FROM runs WHERE project_id = $1 ORDER BY created_at DESC, id", project_id)
    return [_view(row) for row in rows]


async def get_run(db: Db, who: Caller, run_id: UUID) -> dict:
    """{id, project_id, name, status, config, texts, steps, error, seconds, limit_usd, cost_usd, created_at,
    finished_at}. No text of a user and no example."""
    await project_of(db, who, run_id, "viewer")
    return _view(await db.fetchrow(f"SELECT {_COLUMNS} FROM runs WHERE id = $1", run_id))


async def rename_run(db: Db, who: Caller, run_id: UUID, *, name: str) -> dict:
    await project_of(db, who, run_id, "editor")
    await db.execute("UPDATE runs SET name = $2 WHERE id = $1", run_id, _name(name))
    return await get_run(db, who, run_id)


async def delete_run(db: Db, who: Caller, run_id: UUID) -> dict:
    project_id = await project_of(db, who, run_id, "editor")
    await db.execute("DELETE FROM runs WHERE id = $1", run_id)
    await add_event(db, who, project_id, "run.deleted", run=str(run_id))
    return {"deleted": str(run_id)}


async def cancel_run(db: Db, who: Caller, run_id: UUID) -> dict:
    """Set the status to cancelled at once. The worker sees it before its next call. `conflict` when it has ended."""
    project_id = await project_of(db, who, run_id, "editor")
    stopped = await db.fetchval(
        "UPDATE runs SET status = 'cancelled', worker = NULL, lease_until = NULL, updated_at = now(), finished_at = now()"
        " WHERE id = $1 AND status IN ('queued', 'running') RETURNING id",
        run_id,
    )
    if stopped is None:
        raise Refused("conflict", "This run has ended.")
    await add_event(db, who, project_id, "run.cancelled", run_id=run_id)
    return await get_run(db, who, run_id)


async def export_run(
    db: Db, who: Caller, run_id: UUID, *, format: Literal["csv", "json", "html"]
) -> tuple[str, str, str]:
    """(file name, media type, body)"""
    project_id = await project_of(db, who, run_id, "viewer")
    run = await run_record(db, who, project_id, run_id)
    if run["status"] != "done":
        raise Refused("conflict", "Only a run that is done can be exported.")
    for key in ("edit", "theme_ids"):  # only for the page on the server
        del run[key]
    name = re.sub(r"[^A-Za-z0-9]+", "-", run["name"]).strip("-")[:80] or "run"
    if format == "json":
        return f"{name}.json", "application/json", json.dumps(run, ensure_ascii=False)
    if format == "html":
        return f"{name}.html", "text/html", page([run])
    return f"{name}.csv", "text/csv", _csv(run)


def _csv(run: dict) -> str:
    """One row for each point, as the button of the viewer gives it."""
    texts = {str(o["id"]): o["text"] for o in run.get("originals", [])}
    keys = list(dict.fromkeys(k for item in run["items"] for k in item["metadata"]))
    out = io.StringIO()
    out.write("\ufeff")  # so that a spreadsheet reads it as UTF-8
    write = csv.writer(out, quoting=csv.QUOTE_ALL).writerow
    write(["id", "text", "theme", "fit", "original_text", "note", *map(_cell, keys)])
    for item, given in zip(run["items"], run["results"]["assignments"], strict=True):
        entry = item["metadata"].get("original_id", str(item["id"])) if texts else str(item["id"])
        note = run["notes"].get(entry, {}).get("text", "")
        row = [item["id"], item["text"], given["theme"], given["fit"], texts.get(entry, ""), note]
        write([_cell(v) for v in (*row, *(item["metadata"].get(k, "") for k in keys))])
    return out.getvalue()


def _cell(value: object) -> str:
    # A spreadsheet runs a cell that starts with one of these signs as a formula.
    return re.sub(r"^(?=[=+\-@\t\r])", "'", str(value))


# The format of RunStore, for the viewer.


_RECORD = (
    "r.id, r.name, r.status, r.created_at, r.updated_at, r.config, r.steps, cardinality(r.item_ids) AS texts, r.cost_usd,"
    " r.inputs_hash, r.error, r.seconds"
)


def _record(row: asyncpg.Record) -> dict:
    record = {
        "id": str(row["id"]),
        "name": row["name"],
        "status": row["status"],
        "started": row["created_at"].isoformat(),
        "updated": row["updated_at"].isoformat(),
        "config": row["config"],
        "steps": row["steps"],
        "split": bool(row["config"].get("split")),
        "texts": row["texts"],
        "cost_usd": float(row["cost_usd"]),
        "inputs_hash": row["inputs_hash"],
        "error": row["error"],
        "seconds": _seconds(row),
    }
    return {k: v for k, v in record.items() if v is not None}


async def run_records(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """As RunStore.runs(): no texts and no results, with `split`."""
    await allow(db, who, project_id, "viewer")
    rows = await db.fetch(
        f"SELECT {_RECORD}, count(i.run_id) AS n_items, count(DISTINCT i.theme_id) AS n_themes"
        " FROM runs r LEFT JOIN run_items i ON i.run_id = r.id WHERE r.project_id = $1"
        " GROUP BY r.id ORDER BY r.created_at DESC, r.id",
        project_id,
    )
    return [_record(r) | {"summary": {"n_items": r["n_items"], "n_themes": r["n_themes"]}} for r in rows]


async def run_record(db: Db, who: Caller, project_id: UUID, run_id: UUID) -> dict:
    """As RunStore.get(), and also `notes` {entry id: {text, updated}}, `edit` (an editor can change things) and
    `theme_ids` {label: id}. The position of `items[i]` is `i`. An entry is one of `originals`, or of `items` when the
    run has no `originals`. A theme that was merged is not there. Until the run is done, `items` is empty."""
    role = await allow(db, who, project_id, "viewer")
    row = await db.fetchrow(f"SELECT {_RECORD}, r.examples, r.item_ids, r.entry_ids FROM runs r WHERE r.id = $1 AND r.project_id = $2",
        run_id, project_id,
    )  # fmt: skip
    if row is None:
        raise not_found()
    record = _record(row) | {"examples": row["examples"], "items": [], "edit": role != "viewer"}
    if row["status"] != "done":
        return record

    entry_ids = dict(zip(row["item_ids"], row["entry_ids"] or row["item_ids"], strict=True))
    entries, notes = {}, {}
    for e in await db.fetch(
        "SELECT i.id, i.text, i.metadata, n.text AS note, n.updated_at FROM items i LEFT JOIN notes n ON n.item_id = i.id"
        " WHERE i.id = ANY($1)",
        row["item_ids"],
    ):
        entries[e["id"]] = {"id": entry_ids[e["id"]], "text": e["text"], "metadata": e["metadata"]}
        if e["note"] is not None:
            notes[str(entry_ids[e["id"]])] = {"text": e["note"], "updated": e["updated_at"].isoformat()}

    themes = await db.fetch(
        "SELECT id, label, description FROM themes WHERE run_id = $1 AND merged_into IS NULL ORDER BY id", run_id
    )
    labels = {t["id"]: t["label"] for t in themes}
    made, given = [], []
    for p in await db.fetch("SELECT * FROM run_items WHERE run_id = $1 ORDER BY position", run_id):
        entry = entries[p["item_id"]]
        if record["split"]:
            extra = {"original_id": str(entry["id"]), "kind": p["kind"], "quote": p["quote"]}
            facts = entry["metadata"] | {k: v for k, v in extra.items() if v is not None}
            made.append({"id": p["position"], "text": p["text"], "metadata": facts})
        else:
            made.append(entry)
        given.append(Assignment(labels.get(p["theme_id"], OTHER), fit=p["fit"], dist=p["dist"]))
    result = shape_result(
        ClusterConfig(rollup_key=row["config"].get("rollup_key")),
        row["inputs_hash"] or "",
        [ClusterItem(**item) for item in made],
        [Theme(t["label"], t["description"]) for t in themes],
        given,
    )
    if record["split"]:
        record["originals"] = [entries[i] for i in row["item_ids"]]
    return record | {
        "items": made,
        "summary": result.summary,
        "results": result.to_results(),
        "notes": notes,
        "theme_ids": {t["label"]: t["id"] for t in themes},
    }


async def write_entry_note(
    db: Db, who: Caller, project_id: UUID, run_id: UUID, entry_id: str, *, text: str, seen: str | None = None
) -> dict | None:
    """write_note() for an entry of run_record()."""
    await allow(db, who, project_id, "editor")
    item_id = await db.fetchval(
        "SELECT e.item FROM runs r, unnest(r.item_ids, coalesce(r.entry_ids, r.item_ids)) AS e (item, entry)"
        " WHERE r.id = $1 AND r.project_id = $2 AND e.entry::text = $3",
        run_id, project_id, entry_id,
    )  # fmt: skip
    if item_id is None:
        raise not_found()
    return await items.write_note(db, who, item_id, text=text, seen=seen)
