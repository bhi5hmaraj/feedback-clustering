import asyncio
import json
from uuid import UUID

import pytest
from test_access import refused

from clustering_service.core import datasets, events, items

CSV = "﻿review,stars,id\r\nGood coffee,5,a\r\n  ,1,b\r\nSlow <b>service</b>,2,c\r\n".encode()


async def upload(w, data, filename="reviews.csv", who="editor", **more):
    more = {"name": "Reviews", "text_column": "review"} | more
    return await datasets.create_dataset(w.db, w.callers[who], w.project, filename=filename, data=data, **more)


async def search(w, who="viewer", **more):
    got = await items.search_items(w.db, w.callers[who], w.project, **more)
    return [i["text"] for i in got["items"]]


async def test_a_preview_shows_the_columns_and_5_rows_and_saves_nothing(world):
    data = "\n".join(["review,stars", *(f"text {i},{i}" for i in range(8))]).encode()
    got = await datasets.preview_file(world.db, world.callers["editor"], world.project, filename="a.CSV", data=data)
    assert (got["columns"], got["count"], len(got["rows"])) == (["review", "stars"], 8, 5)
    assert got["rows"][0] == {"review": "text 0", "stars": "0"}
    assert await datasets.list_datasets(world.db, world.callers["viewer"], world.project) == []


async def test_a_csv_becomes_texts_with_the_other_columns_as_metadata(world):
    got = await upload(world, CSV, id_column="id")
    assert (got["name"], got["items"], got["runs"], got["skipped"]) == ("Reviews", 2, 0, 1)
    assert got["metadata_keys"] == ["stars"]
    found = (await items.search_items(world.db, world.callers["viewer"], world.project))["items"]
    assert [(i["external_id"], i["text"], i["metadata"]) for i in found] == [
        ("a", "Good coffee", {"stars": "5"}),
        ("c", "Slow <b>service</b>", {"stars": "2"}),
    ]


@pytest.mark.parametrize("kind", ["json", "jsonl"])
async def test_json_values_become_strings(world, kind):
    rows = [{"review": "one\0", "n": 5, "tags": ["a"], "none": None}, {"review": 7, "b": True}]
    data = json.dumps(rows) if kind == "json" else "\n\n".join(map(json.dumps, rows))
    await upload(world, data.encode(), f"a.{kind}")
    found = (await items.search_items(world.db, world.callers["viewer"], world.project))["items"]
    assert [(i["text"], i["metadata"]) for i in found] == [("one", {"n": "5", "tags": '["a"]'}), ("7", {"b": "true"})]


@pytest.mark.parametrize(
    "filename, data",
    [
        ("a.xlsx", b"review\nx"),
        ("a.csv", b""),
        ("a.csv", "review\nséc".encode("latin-1")),
        ("a.csv", b"review\n \n"),
        ("a.csv", b"review\n" + b"secret" * 40_000),
        ("a.json", b'{"review": "secret"}'),
        ("a.json", b'["secret"]'),
        ("a.json", b"[" * 100_000),
        ("a.jsonl", b'{"review": "secret"'),
        ("a.csv", b"other\nsecret"),
    ],
)
async def test_a_bad_file_is_invalid_and_its_text_is_not_in_the_error(world, filename, data):
    assert "secret" not in (await refused("invalid", upload(world, data, filename))).message
    assert await datasets.list_datasets(world.db, world.callers["viewer"], world.project) == []


async def test_the_id_column(world):
    got = await upload(world, b"review,id\none,1\ntwo,1\nthree,3", id_column="id")
    assert (got["items"], got["skipped"]) == (2, 1)
    assert "2" in (await refused("invalid", upload(world, b"review,id\none,1\ntwo,", id_column="id"))).message
    await refused("invalid", upload(world, b"review,id\none," + b"1" * 201, id_column="id"))
    await refused("invalid", upload(world, b"review\none", id_column="id"))


async def test_the_sizes(world, monkeypatch):
    await upload(world, b"review\n" + b"x" * datasets.MAX_CHARS)
    long = await refused("invalid", upload(world, b"review\nok\n" + b"x" * (datasets.MAX_CHARS + 1)))
    assert "20,000" in long.message
    monkeypatch.setattr(datasets, "MAX_FILE", 10)
    assert "MB" in (await refused("invalid", upload(world, b"review\nlong enough"))).message
    monkeypatch.undo()
    monkeypatch.setattr(datasets, "MAX_TEXTS", 2)
    assert " 2 " in (await refused("invalid", upload(world, b"review\na\nb\nc"))).message
    made = UUID((await upload(world, b"review\na"))["id"])
    adds = [
        datasets.add_texts(world.db, world.callers["editor"], made, [{"text": t}]) for t in ("b", "c")
    ]  # fmt: skip
    done = await asyncio.gather(*adds, return_exceptions=True)
    assert sorted(type(d).__name__ for d in done) == ["Refused", "dict"]


async def test_add_texts_skips_an_id_that_is_there(world):
    dataset, _ = await world.texts(["zero"])
    add = [{"text": "again", "id": "0"}, {"text": "one", "id": "1", "metadata": {"stars": 5}}, {"text": "free"}]
    got = await datasets.add_texts(world.db, world.callers["editor_key"], dataset, add)
    assert got == {"added": 2, "skipped": 1}
    assert await search(world) == ["zero", "one", "free"]
    assert await search(world, meta={"stars": "5"}) == ["one"]


@pytest.mark.parametrize(
    "texts",
    [[], [{"text": "x"}] * 501, [{"text": " "}], [{"text": "x" * 20_001}], [{"text": 5}], [{}]]
    + [[{"text": "x", "metadata": "secret"}], [{"text": "x", "id": "1" * 201}]],
)
async def test_add_texts_checks_the_texts(world, texts):
    dataset, _ = await world.texts(["zero"])
    error = await refused("invalid", datasets.add_texts(world.db, world.callers["editor"], dataset, texts))
    assert "secret" not in error.message
    assert await search(world) == ["zero"]


async def test_deleting_a_dataset_takes_its_runs_notes_replies_and_embeddings(world):
    first, [a, b] = await world.texts(["one", "two"])
    second, [c] = await world.texts(["three"], name="other")
    await world.texts(["far"], project=world.other_project)
    await world.done_run([a, c], ["A", None])
    await world.run([b])
    stays, _ = await world.done_run([c], ["A"])
    for item in (a, c):
        await world.db.execute("INSERT INTO notes (item_id, text) VALUES ($1, 'x')", item)
    for project in (world.project, world.other_project):
        await world.db.execute("INSERT INTO llm_replies (project_id, key, reply) VALUES ($1, '1', 'x')", project)
        await world.db.execute("INSERT INTO embeddings VALUES ($1, '1', '1')", project)
    await world.db.execute(
        "INSERT INTO spend (project_id, run_id, model, input_tokens, output_tokens, cost_usd)"
        " SELECT project_id, id, 'fake', 1, 1, 1 FROM runs"
    )
    listed = await datasets.list_datasets(world.db, world.callers["viewer"], world.project)
    assert {d["id"]: (d["items"], d["runs"]) for d in listed} == {str(first): (2, 2), str(second): (1, 2)}
    await refused("forbidden", datasets.delete_dataset(world.db, world.callers["viewer"], first))
    got = await datasets.delete_dataset(world.db, world.callers["editor"], first)
    assert got == {"deleted": str(first), "runs": 2}
    assert await world.db.fetchval("SELECT array_agg(id) FROM runs") == [stays]
    assert await world.db.fetchval("SELECT array_agg(item_id) FROM notes") == [c]
    for table in ("llm_replies", "embeddings"):
        assert await world.db.fetchval(f"SELECT array_agg(project_id) FROM {table}") == [world.other_project]
    assert await world.db.fetchval("SELECT count(*) FROM spend") == 3
    await refused("not_found", datasets.get_dataset(world.db, world.callers["editor"], first))


async def test_an_outsider_finds_no_dataset(world):
    dataset, [item] = await world.texts(["one"])
    for who in ("outsider", "other_key", "admin"):
        caller = world.callers[who]
        await refused("not_found", datasets.get_dataset(world.db, caller, dataset))
        await refused("not_found", datasets.delete_dataset(world.db, caller, dataset))
        await refused("not_found", datasets.add_texts(world.db, caller, dataset, [{"text": "x"}]))
        await refused("not_found", items.write_note(world.db, caller, item, text="x"))
        await refused("not_found", items.search_items(world.db, caller, world.project))


# Search and notes.


async def test_the_search_filters_and_pages(world):
    meta = [{"stars": "5"}, {"stars": "1"}, {"stars": "5"}]
    first, ids = await world.texts(["Good coffee", "Good tea", "Bad Coffee"], metadata=meta)
    second, _ = await world.texts(["coffee again"], name="other")
    await world.texts(["coffee of others"], project=world.other_project)
    await items.write_note(world.db, world.callers["editor"], ids[1], text="look")
    assert await search(world, q="coffee") == ["Good coffee", "Bad Coffee", "coffee again"]
    assert await search(world, q="coffee -bad", dataset=first) == ["Good coffee"]
    assert await search(world, q="' & ( \" \0") == await search(world)
    assert await search(world, meta={"stars": "5"}, dataset=first) == ["Good coffee", "Bad Coffee"]
    assert await search(world, dataset=second) == ["coffee again"]
    assert await search(world, has_note=True) == ["Good tea"]
    assert len(await search(world, has_note=False)) == 3
    page = await items.search_items(world.db, world.callers["viewer"], world.project, limit=3)
    assert (len(page["items"]), page["items"][1]["note"]["text"], page["items"][0]["note"]) == (3, "look", None)
    rest = await items.search_items(
        world.db, world.callers["viewer"], world.project, limit=3, cursor=page["next"]
    )  # fmt: skip
    assert ([i["text"] for i in rest["items"]], rest["next"]) == (["coffee again"], None)


async def test_a_note_keeps_what_another_person_wrote(world):
    _, [item] = await world.texts(["one"])
    note = lambda who, text, seen=None: items.write_note(world.db, world.callers[who], item, text=text, seen=seen)
    first = await note("editor", "mine")
    assert (first["text"], first["by"]) == ("mine", "editor")
    error = await refused("conflict", note("editor_key", "theirs"))
    assert error.data == first
    second = await note("editor_key", "both", first["updated"])
    assert (second["by"], second["updated"] != first["updated"]) == ("editor_key", True)
    await refused("conflict", note("editor", "", first["updated"]))
    assert await note("editor", " ", second["updated"]) is None
    error = await refused("conflict", note("editor", "late", second["updated"]))
    assert error.data is None
    assert await note("editor", "") is None
    writes = await asyncio.gather(note("editor", "a"), note("owner", "b"), return_exceptions=True)
    assert sorted(type(w).__name__ for w in writes) == ["Refused", "dict"]


async def test_who_can_write_a_note_and_how_long(world):
    _, [item] = await world.texts(["one"])
    await refused("forbidden", items.write_note(world.db, world.callers["viewer"], item, text="x"))
    await refused("not_found", items.write_note(world.db, world.callers["editor"], item + 1, text="x"))
    assert await items.write_note(world.db, world.callers["editor"], item, text="x" * 10_000)
    assert (
        "10,000"
        in (
            await refused("invalid", items.write_note(world.db, world.callers["editor"], item, text="x" * 10_001))
        ).message
    )


async def test_the_events_hold_no_text(world):
    await upload(world, CSV)
    [first, *_] = (await items.search_items(world.db, world.callers["viewer"], world.project))["items"]
    await items.write_note(world.db, world.callers["editor"], first["id"], text="a private note")
    got = await events.list_events(world.db, world.callers["viewer"], world.project)
    assert [e["kind"] for e in got["events"]] == ["dataset_added", "note_written"]
    assert "coffee" not in str(got) and "private" not in str(got)
    later = await events.list_events(world.db, world.callers["viewer"], world.project, after=got["next"])
    assert later == {"events": [], "next": got["next"]}
