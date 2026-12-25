import asyncio
import sys
from typing import ClassVar

import pytest
from feedback_clustering.anthropic_api import Reply
from feedback_clustering.cluster_core import AssignmentSchema, PointsSchema
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem
from feedback_clustering.enrich import PointSplitter
from feedback_clustering.llm import LlmError, LlmProvider
from feedback_clustering.store import record_run

from clustering_service import llm, worker
from clustering_service.core.runs import run_record
from clustering_service.worker import take, work

TEXTS = ["Export to pdf fails", "The export button is slow", "Slow start, but nice colours. Export please", "Thanks"]


@pytest.fixture
def api(monkeypatch):
    """The fake model, with a list of its calls and a hook that can change an answer: `before(prompt, schema)`."""

    class Api(llm.FakeApi):
        calls: ClassVar[list] = []
        before = staticmethod(lambda prompt, schema: None)
        cost = 0.01

        async def call(self, prompt, schema):
            await asyncio.sleep(0)
            Api.calls.append((self.model.id, schema, prompt))
            if (reply := Api.before(prompt, schema)) is not None:
                return reply
            return Reply((await super().call(prompt, schema)).text, 10, 5, Api.cost)

    Api.calls = []
    monkeypatch.setattr(llm, "api_for", Api)
    monkeypatch.setattr(
        LlmProvider.__init__, "__kwdefaults__", LlmProvider.__init__.__kwdefaults__ | {"retry_delay": 0}
    )
    init = llm.RunLlm.__init__
    monkeypatch.setattr(init, "__kwdefaults__", init.__kwdefaults__ | {"retry_delay": 0})
    return Api


async def drain(db):
    await asyncio.wait_for(work(db, asyncio.Event(), once=True), 20)


async def get(db, run):
    return await db.fetchrow("SELECT * FROM runs WHERE id = $1", run)


async def test_a_run_goes_from_the_queue_to_its_themes_and_points(db, world, api):
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids, k=2)
    await drain(db)
    row = await get(db, run)
    assert (row["status"], row["attempts"], len(row["inputs_hash"]), row["error"]) == ("done", 1, 64, None)
    assert [(s["stage"], s["llm_calls"]) for s in row["steps"]][-2:] == [("inducing", 1), ("assigning", 4)]
    assert float(row["cost_usd"]) == pytest.approx(0.05)
    points = await db.fetch(
        "SELECT p.position, p.item_id, p.text, p.kind, t.label, p.theme_id = p.model_theme_id AS same FROM run_items p"
        " LEFT JOIN themes t ON t.id = p.theme_id WHERE p.run_id = $1 ORDER BY p.position",
        run,
    )
    assert [(p["position"], p["item_id"], p["text"], p["kind"]) for p in points] == [
        (i, item, text, None) for i, (item, text) in enumerate(zip(ids, TEXTS, strict=True))
    ]
    assert [p["label"] for p in points] == ["About export"] * 3 + [None]
    events = await db.fetch("SELECT kind, run_id, data FROM events")
    assert [tuple(e) for e in events] == [("run_done", run, {"n_items": 4, "n_themes": 1})]


async def test_a_split_run_has_the_points_of_each_text_with_kind_and_quote(db, world, api):
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids, split=True)
    await drain(db)
    points = await db.fetch("SELECT * FROM run_items WHERE run_id = $1 ORDER BY position", run)
    mine = [p for p in points if p["item_id"] == ids[2]]
    assert [p["quote"] for p in mine] == ["Slow start", "nice colours", "Export please"]
    assert all(p["kind"] in ("praise", "complaint", "request") for p in mine)
    assert {p["item_id"] for p in points} == set(ids)


async def test_themes_come_from_model_and_the_many_calls_go_to_assign_model(db, world, api, monkeypatch):
    monkeypatch.setenv(
        "MODELS", '{"big": {"id": "big-id", "input": 4, "output": 20}, "small": {"id": "s", "input": 1, "output": 5}}'
    )
    _, ids = await world.texts(TEXTS)
    await world.run(ids, split=True, model="big", assign_model="small")
    await drain(db)
    many = {model for model, schema, _ in api.calls if schema in (AssignmentSchema, PointsSchema)}
    few = {model for model, schema, _ in api.calls if schema not in (AssignmentSchema, PointsSchema)}
    assert (many, few) == ({"s"}, {"big-id"})


async def test_a_reply_is_saved_with_its_cost_and_never_paid_again(db, world, api):
    _, ids = await world.texts([*TEXTS, TEXTS[0]])  # the same text two times asks the same thing
    first = await world.run(ids)
    await drain(db)
    paid = len(api.calls)
    assert paid == 5 == await db.fetchval("SELECT count(*) FROM llm_replies")
    second = await world.run(ids)
    await drain(db)
    assert len(api.calls) == paid
    assert (await get(db, second))["status"] == "done" and (await get(db, second))["cost_usd"] == 0
    spend = await db.fetchrow("SELECT count(*), sum(cost_usd), count(DISTINCT run_id) FROM spend")
    assert (spend[0], spend[1], spend[2]) == (paid, (await get(db, first))["cost_usd"], 1)
    # Another project does not see the saved replies.
    _, others = await world.texts(TEXTS, project=world.other_project)
    await world.run(others, project=world.other_project)
    await drain(db)
    assert len(api.calls) > paid


async def test_a_reply_that_does_not_fit_costs_but_is_asked_again(db, world, api):
    bad = [Reply("SECRET", 1, 1, 0.5)]
    api.before = lambda _prompt, _schema: bad.pop() if bad else None
    _, ids = await world.texts(TEXTS[:1])
    run = await world.run(ids)
    await drain(db)
    row = await get(db, run)
    assert (row["status"], float(row["cost_usd"])) == ("done", 0.52)
    assert await db.fetchval("SELECT count(*) FROM llm_replies WHERE reply = 'SECRET'") == 0


async def test_a_run_stops_at_its_limit_and_keeps_what_it_paid_for(db, world, api):
    _, ids = await world.texts([f"text number {i}" for i in range(80)])
    run = await world.run(ids, limit=0.05)
    await drain(db)
    row = await get(db, run)
    assert (row["status"], row["error"]) == ("failed", "The run reached its limit of $0.05.")
    # Only the calls that worked when the limit came can end after it.
    assert 0.05 <= row["cost_usd"] <= 0.05 + 24 * 0.01
    assert await db.fetchval("SELECT count(*) FROM llm_replies") == len(api.calls) == round(row["cost_usd"] * 100)
    assert await db.fetchval("SELECT kind FROM events") == "run_failed"
    # With a higher limit it goes on from there, and it can end with no money when all is saved.
    before = len(api.calls)
    await world.run(ids, limit=5)
    await drain(db)
    await world.run(ids, limit=0)
    await drain(db)
    assert len(api.calls) == 81 > before
    assert await db.fetchval("SELECT count(*) FROM runs WHERE status = 'done'") == 2


async def test_the_limit_of_the_month_counts_only_this_month_and_this_project(db, world, api):
    _, ids = await world.texts(TEXTS)
    await db.execute("UPDATE projects SET monthly_limit_usd = 3 WHERE id = $1", world.project)
    add = (
        "INSERT INTO spend (project_id, model, input_tokens, output_tokens, cost_usd, created_at)"
        " VALUES ($1, 'm', 1, 1, 3, date_trunc('month', now(), 'UTC') - $2 * interval '1 second')"
    )
    await db.execute(add, world.project, 1)  # last month
    await db.execute(add, world.other_project, 0)
    run = await world.run(ids)
    await drain(db)
    assert (await get(db, run))["status"] == "done"
    await db.execute(add, world.project, 0)
    run = await world.run(ids, k=2)
    await drain(db)
    row = await get(db, run)
    assert (row["status"], row["error"]) == ("failed", "The project reached its limit of $3.00 for this month.")


async def test_cancel_stops_a_run_at_the_next_call(db, world, api):
    _, ids = await world.texts([f"text number {i}" for i in range(80)])
    run = await world.run(ids)

    async def cancel():
        while len(api.calls) < 5:
            await asyncio.sleep(0.001)
        await db.execute("UPDATE runs SET status = 'cancelled' WHERE id = $1", run)

    await asyncio.gather(drain(db), cancel())
    row = await get(db, run)
    assert row["status"] == "cancelled" and len(api.calls) < 81
    assert await db.fetchval("SELECT count(*) FROM themes") == 0
    # What it paid for is saved and counted.
    assert await db.fetchval("SELECT count(*) FROM llm_replies") == len(api.calls) == round(row["cost_usd"] * 100)


async def test_a_worker_that_lost_the_lease_writes_nothing(db, world, api):
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids)

    def steal(_prompt, _schema):
        stolen.append(asyncio.create_task(db.execute("UPDATE runs SET worker = gen_random_uuid() WHERE id = $1", run)))

    stolen, api.before = [], steal
    await drain(db)
    await asyncio.gather(*stolen)
    row = await get(db, run)
    assert (row["status"], row["attempts"]) == ("running", 1) and row["lease_until"] is not None
    assert await db.fetchval("SELECT count(*) FROM themes") == 0


async def test_the_queue_gives_the_oldest_run_once_and_a_run_whose_lease_ended(db, world):
    _, ids = await world.texts(TEXTS)
    runs = [await world.run(ids) for _ in range(3)]
    got = await asyncio.gather(*(take(db, world.project) for _ in range(4)))
    assert [r["id"] if r else None for r in got if r] and {r["id"] for r in got if r} == set(runs)
    assert got.count(None) == 1
    await db.execute("UPDATE runs SET lease_until = now() - interval '1 second' WHERE id = $1", runs[1])
    again = await take(db, world.other_project)
    assert (again["id"], again["attempts"]) == (runs[1], 2)
    assert await take(db, world.project) is None


async def test_the_lease_is_renewed_while_the_run_works(db, world, api, monkeypatch):
    monkeypatch.setattr(worker, "RENEW", 0.02)
    monkeypatch.setenv("FAKE_LLM_SECONDS", "0.1")
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids)
    task = asyncio.create_task(drain(db))
    while not api.calls:
        await asyncio.sleep(0.005)
    await db.execute("UPDATE runs SET lease_until = now() WHERE id = $1", run)
    await asyncio.sleep(0.06)
    assert await db.fetchval("SELECT lease_until > now() + interval '50 seconds' FROM runs")
    await task
    assert (await get(db, run))["status"] == "done"


async def test_a_run_is_failed_after_five_tries_and_its_error_holds_no_text(db, world, api, caplog):
    def boom(prompt, _schema):
        raise RuntimeError(prompt)

    api.before = boom
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids)
    for attempt in range(1, 6):
        assert (await get(db, run))["status"] != "failed"
        await drain(db)
        assert (await get(db, run))["attempts"] == attempt
        await db.execute("UPDATE runs SET lease_until = now() - interval '1 second'")  # do not wait for the next try
    row = await get(db, run)
    assert (row["status"], row["error"]) == ("failed", "The run stopped on an error (RuntimeError).")
    assert TEXTS[0] not in caplog.text and "RuntimeError" in caplog.text


async def test_a_run_whose_workers_died_five_times_is_failed(db, world, api):
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids)
    await db.execute(
        "UPDATE runs SET status = 'running', worker = gen_random_uuid(), attempts = 5,"
        " lease_until = now() - interval '1 second'"
    )
    await drain(db)
    assert ((await get(db, run))["status"], api.calls) == ("failed", [])


async def test_an_error_that_cannot_pass_fails_the_run_at_once(db, world, api):
    def no(_prompt, _schema):
        raise LlmError("bad key", retryable=False)

    api.before = no
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids)
    await drain(db)
    row = await get(db, run)
    assert (row["status"], row["error"], row["attempts"]) == ("failed", "bad key", 1)


async def test_a_refused_text_becomes_other_and_the_step_counts_it(db, world, api):
    api.before = lambda prompt, schema: (
        Reply("", 1, 0, 0.01, refused=True) if "BAD" in prompt and schema in (AssignmentSchema, PointsSchema) else None
    )
    _, ids = await world.texts([*TEXTS, "BAD export"])
    for split in (False, True):
        run = await world.run(ids, split=split)
        await drain(db)
        row = await get(db, run)
        refused = {s["stage"]: s["refused"] for s in row["steps"] if "refused" in s}
        assert (row["status"], refused) == ("done", {"assigning": 1} | ({"enriching": 1} if split else {}))
        last = await db.fetchrow("SELECT * FROM run_items WHERE run_id = $1 AND item_id = $2", run, ids[-1])
        assert (last["text"], last["theme_id"]) == ("BAD export", None)
    # A refusal costs money too, so it is saved like a reply.
    paid = len(api.calls)
    await world.run(ids, split=True)
    await drain(db)
    assert len(api.calls) == paid


async def test_stop_gives_the_run_back_and_the_next_worker_goes_on(db, world, api, monkeypatch):
    monkeypatch.setenv("FAKE_LLM_SECONDS", "0.05")
    _, ids = await world.texts([f"text number {i}" for i in range(80)])
    run = await world.run(ids)
    stop = asyncio.Event()
    task = asyncio.create_task(work(db, stop))
    while len(api.calls) < 5:
        await asyncio.sleep(0.005)
    stop.set()
    await asyncio.wait_for(task, 2)
    row = await get(db, run)
    assert (row["status"], row["worker"], row["attempts"]) == ("queued", None, 0)
    assert await db.fetchval("SELECT count(*) FROM llm_replies") == len(api.calls) < 81
    await drain(db)
    assert (await get(db, run))["status"] == "done"
    assert len(api.calls) == 81


async def test_a_reply_with_characters_that_postgres_cannot_hold(db, world, api):
    odd = r'{"themes": [{"label": "Exp\u0000ort \ud800", "description": "caf\u00e9 \u0000"}]}'
    api.before = lambda _prompt, schema: None if schema is AssignmentSchema else Reply(odd, 1, 1, 0.01)
    _, ids = await world.texts(TEXTS)
    await world.run(ids)
    await drain(db)
    assert [tuple(r) for r in await db.fetch("SELECT status, error FROM runs")] == [("done", None)]


async def test_a_run_says_which_variable_is_missing(db, world, monkeypatch):
    monkeypatch.delenv("LLM")
    _, ids = await world.texts(TEXTS)
    run = await world.run(ids)
    await drain(db)
    assert (await get(db, run))["error"] == "Runs are off: set MODELS and ANTHROPIC_API_KEY."


async def test_the_other_strategy_and_an_empty_run(db, world, api):
    _, ids = await world.texts(TEXTS)
    runs = [await world.run(ids, strategy="kmeans_name", k=2), await world.run([])]
    await drain(db)
    assert [(await get(db, run))["status"] for run in runs] == ["done", "done"]
    assert await db.fetchval("SELECT count(*) FROM run_items WHERE run_id = $1 AND theme_id IS NOT NULL", runs[0]) == 4


WORKER = """
import asyncio, os
from clustering_service.db import connect
from clustering_service.worker import work

async def main():
    await work(await connect(os.environ["DATABASE_URL"]), asyncio.Event(), poll=0.05)

asyncio.run(main())
"""


async def test_a_killed_worker_loses_nothing_and_no_prompt_is_paid_twice(db, world, monkeypatch):
    """The whole way with real processes: SIGKILL in the middle, then another worker."""
    monkeypatch.setenv("FAKE_LLM_SECONDS", "0.05")
    _, ids = await world.texts([f"text number {i} about export" for i in range(150)])
    run = await world.run(ids, split=True)

    async def wait_for(done):
        async with asyncio.timeout(30):
            while not await done():
                await asyncio.sleep(0.01)

    async def in_the_middle():
        return await db.fetchval("SELECT count(*) FROM llm_replies") >= 40

    async def ended():
        return (await get(db, run))["status"] == "done"

    first = await asyncio.create_subprocess_exec(sys.executable, "-c", WORKER)
    try:
        await wait_for(in_the_middle)
    finally:
        first.kill()  # SIGKILL
        await first.wait()
    row = await get(db, run)
    paid = await db.fetchval("SELECT count(*) FROM spend")
    assert row["status"] == "running" and paid < 170  # 19 calls split, 1 finds the themes, 150 assign
    await db.execute("UPDATE runs SET lease_until = now()")  # do not wait a minute

    second = await asyncio.create_subprocess_exec(sys.executable, "-c", WORKER)
    try:
        await wait_for(ended)
    finally:
        second.kill()
        await second.wait()
    row = await get(db, run)
    assert (row["status"], row["attempts"]) == ("done", 2)
    assert await db.fetchval("SELECT count(*) FROM run_items") == 150
    calls = await db.fetchrow("SELECT count(*), sum(cost_usd) FROM spend")
    assert calls[0] == await db.fetchval("SELECT count(*) FROM llm_replies") == 170
    assert calls[1] == row["cost_usd"]


@pytest.mark.parametrize("split", [False, True])
async def test_the_viewer_gets_the_same_run_as_from_the_library(db, world, api, tmp_path, split):
    apps = [{"app": "web"}, {"app": "ios"}, {}, {"app": "ios"}]
    _, ids = await world.texts(TEXTS, metadata=apps)
    run = await world.run(ids, split=split, rollup_key="app")
    await drain(db)
    got = await run_record(db, world.callers["viewer"], world.project, run)

    async def fetch(_selector):
        return [ClusterItem(i, text, m) for i, text, m in zip(ids, TEXTS, apps, strict=True)]

    async def ask(prompt, schema):
        return (await llm.FakeApi(llm.models()["fake"]).call(prompt, schema)).text

    async def write(record):
        want.update(record)

    want = {}
    await record_run(
        ClusterConfig(k=3, model="fake", rollup_key="app"), fetch=fetch, embed=worker._fake_embedding, llm=ask,
        write=write, enrich=PointSplitter() if split else None,
    )  # fmt: skip
    for part in ("items", "originals", "inputs_hash", "summary", "results"):
        assert got.get(part) == want.get(part), part
