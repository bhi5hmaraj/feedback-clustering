import asyncio
import csv
import io
import json

import pytest
from feedback_clustering.server import page

from clustering_service.access import Refused
from clustering_service.core import runs

CONFIG = {"model": "fake", "k": 3}


def ask(world, who="editor", **more):
    given = {"config": CONFIG, "limit_usd": 1} | more
    return runs.start_run(world.db, world.callers[who], world.project, **given)


async def refused(code, action, words=None):
    with pytest.raises(Refused, match=words) as e:
        await action
    assert e.value.code == code


async def test_a_run_waits_in_the_queue_with_its_texts_fixed(world):
    cities = [{"city": "Pune"}, {"city": "Goa"}, {"city": "Pune"}]
    one, ids = await world.texts(["a", "b", "c"], metadata=cities)
    two, more = await world.texts(["d"], name="calls", metadata=cities)
    got = await ask(world, datasets=[one, two], filter={"city": "Pune"})
    assert (got["status"], got["texts"], got["name"], got["limit_usd"]) == ("queued", 3, "calls, reviews", 1.0)
    assert got["config"]["assign_model"] == "fake" and got["config"]["split"] is False
    row = await world.db.fetchrow("SELECT item_ids, created_by FROM runs")
    assert row["item_ids"] == [ids[0], ids[2], more[0]]
    assert row["created_by"] == world.callers["editor"].user_id
    assert await world.db.fetchval("SELECT kind FROM events") == "run_started"


async def test_the_same_key_gives_the_same_run(world):
    dataset, _ = await world.texts(["a"])
    first = await ask(world, datasets=[dataset], idempotency_key="k")
    assert await ask(world, "editor_key", datasets=[dataset], idempotency_key="k", name="other") == first
    both = await asyncio.gather(*(ask(world, datasets=[dataset], idempotency_key="now") for _ in range(4)))
    assert len({r["id"] for r in both}) == 1
    assert (await ask(world, datasets=[dataset], idempotency_key="k2"))["id"] != first["id"]
    assert (await ask(world, datasets=[dataset]))["id"] != (await ask(world, datasets=[dataset]))["id"]
    assert await world.db.fetchval("SELECT count(*) FROM events") == 5


@pytest.mark.parametrize(
    "config, words",
    [
        ({"model": "nope"}, "The models are: fake"),
        ({"k": 41}, "k: .*less than or equal to 40"),
        ({"k": 1}, "k: "),
        ({"kind": "praise"}, "only with split"),
        ({"words": "x"}, "words: "),
        ({"strategy": "x"}, "strategy: "),
    ],
)
async def test_a_wrong_option_is_refused(world, config, words):
    dataset, _ = await world.texts(["a"])
    await refused("invalid", ask(world, datasets=[dataset], config=CONFIG | config), words)


async def test_a_run_needs_texts_of_the_project_and_a_limit(world, monkeypatch):
    dataset, _ = await world.texts(["a", "b"])
    foreign, _ = await world.texts(["x"], project=world.other_project)
    await refused("not_found", ask(world, datasets=[dataset, foreign]))
    await refused("invalid", ask(world, datasets=[]), "No text")
    await refused("invalid", ask(world, datasets=[dataset], filter={"city": "x"}), "No text")
    for limit in (-1, float("nan"), float("inf")):
        await refused("invalid", ask(world, datasets=[dataset], limit_usd=limit), "The limit")
    monkeypatch.setattr(runs, "MAX_RUN_TEXTS", 1)
    await refused("invalid", ask(world, datasets=[dataset]), "1 texts at most")


async def test_without_a_model_only_the_start_is_refused(world, monkeypatch):
    dataset, ids = await world.texts(["a"])
    run, _ = await world.done_run(ids, ["A"])
    monkeypatch.delenv("LLM")
    await refused("invalid", ask(world, datasets=[dataset]), "MODELS and ANTHROPIC_API_KEY")
    assert (await runs.get_run(world.db, world.callers["viewer"], run))["status"] == "done"


async def test_an_estimate_grows_with_the_work(world):
    dataset, _ = await world.texts(["a text of some length"] * 40)

    async def estimate(**config):
        return await runs.estimate_run(
            world.db, world.callers["viewer"], world.project, datasets=[dataset], config=CONFIG | config
        )

    plain, split, groups = await estimate(), await estimate(split=True), await estimate(strategy="kmeans_name")
    assert (plain["texts"], plain["llm_calls"]) == (40, 41)
    assert (split["llm_calls"], groups["llm_calls"]) == (5 + 1 + 80, 3)
    assert 0 < groups["cost_usd"] < plain["cost_usd"] < split["cost_usd"]
    assert await world.db.fetchval("SELECT count(*) FROM runs") == 0


async def test_cancel_stops_only_a_run_that_has_not_ended(world):
    _, ids = await world.texts(["a"])
    editor = world.callers["editor"]
    for status in ("queued", "running"):
        run = await world.run(ids, status=status)
        got = await runs.cancel_run(world.db, editor, run)
        assert got["status"] == "cancelled" and got["finished_at"]
    for status in ("done", "failed", "cancelled"):
        run = await world.run(ids, status=status)
        await refused("conflict", runs.cancel_run(world.db, editor, run))
        assert (await runs.get_run(world.db, editor, run))["status"] == status


async def test_a_run_has_a_new_name_and_goes_away(world):
    _, ids = await world.texts(["a"])
    run, _ = await world.done_run(ids, ["A"])
    editor = world.callers["editor"]
    assert (await runs.rename_run(world.db, editor, run, name=" New "))["name"] == "New"
    await refused("invalid", runs.rename_run(world.db, editor, run, name=" "))
    assert [r["name"] for r in await runs.list_runs(world.db, editor, world.project)] == ["New"]
    await runs.delete_run(world.db, editor, run)
    await refused("not_found", runs.get_run(world.db, editor, run))


async def note(world, item, text):
    await world.db.execute("INSERT INTO notes (item_id, text) VALUES ($1, $2)", item, text)


async def test_the_record_has_the_format_of_the_store(world):
    _, ids = await world.texts(["a", "b", "c", "d"], metadata=[{"city": c} for c in ("Pune", "Goa", "Pune", "Goa")])
    run, themes = await world.done_run(ids, ["A", "B", "B", None], rollup_key="city")
    await note(world, ids[1], "mine")
    got = await runs.run_record(world.db, world.callers["viewer"], world.project, run)
    assert got["items"][0] == {"id": ids[0], "text": "a", "metadata": {"city": "Pune"}}
    assert got["results"]["themes"][0] == {
        "label": "B", "description": "About B", "count": 2, "pct": 50, "fit": 0.9, "metadata_mix": {"Goa": 1, "Pune": 1},
    }  # fmt: skip
    assert got["results"]["assignments"][3] == {
        "item_id": ids[3], "theme": "OTHER", "fit": 0.9, "dist": {"OTHER": 0.9}, "metadata": {"city": "Goa"},
    }  # fmt: skip
    assert got["summary"] == {"n_items": 4, "n_themes": 2} and "originals" not in got
    assert got["theme_ids"] == themes and got["edit"] is False
    assert list(got["notes"]) == [str(ids[1])] and got["notes"][str(ids[1])]["text"] == "mine"
    assert (await runs.run_record(world.db, world.callers["editor"], world.project, run))["edit"] is True
    (row,) = await runs.run_records(world.db, world.callers["viewer"], world.project)
    assert (row["id"], row["summary"], row["split"], "items" in row) == (str(run), got["summary"], False, False)
    await refused("not_found", runs.run_record(world.db, world.callers["outsider"], world.other_project, run))


@pytest.fixture
async def split_run(world):
    """Two texts, the first with two points, with the ids 7 and 9 of an old file."""
    _, ids = await world.texts(["good coffee, slow", "ok"], metadata=[{"city": "Pune"}, {}])
    run, themes = await world.done_run([ids[0], ids[0], ids[1]], ["A", "B", None], split=True)
    await world.db.execute("UPDATE runs SET item_ids = $2, entry_ids = '{7,9}' WHERE id = $1", run, ids)
    await world.db.execute(
        "UPDATE run_items SET text = 'point ' || position, kind = 'praise', quote = 'good' WHERE run_id = $1"
        " AND position < 2",
        run,
    )
    return run, themes, ids


async def test_the_record_of_a_run_with_points(world, split_run):
    run, _, _ = split_run
    got = await runs.run_record(world.db, world.callers["viewer"], world.project, run)
    assert got["originals"][0] == {"id": 7, "text": "good coffee, slow", "metadata": {"city": "Pune"}}
    point = {"city": "Pune", "original_id": "7", "kind": "praise", "quote": "good"}
    assert got["items"][1] == {"id": 1, "text": "point 1", "metadata": point}
    assert got["items"][2] == {"id": 2, "text": "ok", "metadata": {"original_id": "9"}}


async def test_a_note_goes_on_the_text_of_an_entry(world, split_run):
    run, _, ids = split_run
    here = (world.db, world.callers["editor"], world.project, run)
    saved = await runs.write_entry_note(*here, "9", text="call them")
    assert await world.db.fetchval("SELECT item_id FROM notes") == ids[1]
    got = await runs.run_record(*here)
    assert got["notes"]["9"] == {"text": "call them", "updated": saved["updated"]}
    for entry in ("8", str(ids[0]), "x"):
        await refused("not_found", runs.write_entry_note(*here, entry, text="x"))


async def test_a_run_that_is_not_done_has_no_texts_yet(world):
    _, ids = await world.texts(["a", "b"])
    run = await world.run(ids, status="failed")
    await world.db.execute("UPDATE runs SET error = 'The limit is spent.' WHERE id = $1", run)
    got = await runs.run_record(world.db, world.callers["viewer"], world.project, run)
    assert (got["status"], got["error"], got["items"], got["texts"]) == ("failed", "The limit is spent.", [], 2)
    await refused("conflict", runs.export_run(world.db, world.callers["viewer"], run, format="csv"))


async def test_the_exports(world, split_run):
    run, _, ids = split_run
    await note(world, ids[0], "=1+1")
    await world.db.execute("UPDATE run_items SET text = '</script>' WHERE position = 0")
    here = (world.db, world.callers["viewer"], run)
    name, kind, text = await runs.export_run(*here, format="csv")
    assert (name, kind) == ("a-run.csv", "text/csv")
    rows = list(csv.DictReader(io.StringIO(text.removeprefix("\ufeff"))))
    assert rows[0] | {"id": "0", "theme": "A", "original_text": "good coffee, slow", "note": "'=1+1"} == rows[0]
    assert (rows[2]["note"], rows[2]["quote"], rows[2]["original_text"]) == ("", "", "ok")
    record = json.loads((await runs.export_run(*here, format="json"))[2])
    assert "edit" not in record and record["notes"]["7"]["text"] == "=1+1"
    assert (await runs.export_run(*here, format="html"))[2] == page([record])
