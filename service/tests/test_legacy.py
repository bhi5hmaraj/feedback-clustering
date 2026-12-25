import json
from uuid import UUID

import pytest
from feedback_clustering.cluster_core import AssignmentSchema, PointSchema, ThemesSchema
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem
from feedback_clustering.enrich import PointSplitter
from feedback_clustering.notes import NoteStore
from feedback_clustering.store import RunStore
from test_access import refused

from clustering_service.core import items, projects, runs
from clustering_service.legacy import import_runs

FIRST = [
    ClusterItem(0, "Warm bread but slow staff", {"stars": "3"}),
    ClusterItem(2, "Warm bread", {"stars": "5"}),
    ClusterItem(3, "good", {}),
]
OTHER_FILE = [ClusterItem(0, "Cold tea", {}), ClusterItem(2, "Warm bread", {"stars": "5"})]
POINTS = {
    "Warm bread but slow staff": [
        PointSchema(text=1, kind="praise", aspect="food", point="The bread is warm.", quote="Warm bread"),
        PointSchema(text=1, kind="complaint", aspect="staff", point="The staff is slow.", quote="slow staff"),
    ],
    "Warm bread": [PointSchema(text=2, kind="praise", aspect="food", point="The bread is warm.", quote="Warm bread")],
    "good": [],
}


async def embed(text):
    return [1.0, len(text) / 100]


async def llm(prompt, schema=None):
    if schema is ThemesSchema:
        return '{"themes": [{"label": "Bread", "description": "Its warmth"}, {"label": "Staff"}]}'
    assert schema is AssignmentSchema
    # The labels of the fake: bread is sure, slow is not, and the rest fits nothing.
    text = prompt.lower()
    odds = [("Bread", 1.0)] if "bread is" in text or "warm bread" in text else [("Staff", 0.55), ("Bread", 0.32)]
    if "good" in text or "tea" in text:
        odds = []
    return json.dumps({"labels": [{"label": label, "prob": prob} for label, prob in odds]})


async def run(store, texts, name, **more):
    async def fetch(_selector):
        return texts

    config = ClusterConfig(domain="reviews", model="a model", k=2, rollup_key="stars")
    await store.run(config, name=name, fetch=fetch, embed=embed, llm=llm, **more)


@pytest.fixture
async def old(tmp_path):
    """The folder of an old viewer: a split run, a run with no split, a run that failed, and notes."""
    store = RunStore(tmp_path / "runs")
    await run(store, FIRST, "split", enrich=PointSplitter(_done=dict(POINTS)))
    await run(store, OTHER_FILE, "whole")
    with pytest.raises(TypeError):
        await run(store, [ClusterItem(9, None)], "broken")
    file = tmp_path / "it's #1 notes.db"
    notes = NoteStore(file)
    notes.save({"id": 2, "text": "Warm bread"}, "the same in both runs", None)
    notes.save({"id": 0, "text": "Cold tea"}, "only here", None)
    notes.save({"id": 0, "text": "from a run that is gone"}, "lost", None)
    return store, file


def files(folder):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


async def test_an_imported_run_equals_its_old_file(world, old, tmp_path):
    store, file = old
    before = files(tmp_path)
    got = await import_runs(world.db, store.folder, notes=file, project="Old")
    assert got == {"runs": 3, "texts": 4, "notes": 2}
    assert files(tmp_path) == before

    admin = world.callers["admin"]
    [project] = await projects.list_projects(world.db, admin)
    assert (project["name"], project["role"]) == ("Old", "owner")
    project_id = UUID(project["id"])
    by_name = {r["name"]: r for r in await runs.run_records(world.db, admin, project_id)}
    for listed in store.runs():
        was, new = store.get(listed["id"]), by_name[listed["name"]]
        now = await runs.run_record(world.db, admin, project_id, UUID(new["id"]))
        assert (now["started"], now["status"]) == (was["started"], was["status"])
        if was["status"] == "failed":
            assert (now["items"], now["error"]) == ([], "The run failed: TypeError.")
            continue
        for key in ("items", "results", "summary", "steps", "examples", "inputs_hash", "seconds"):
            assert now[key] == was[key], key
        assert now.get("originals") == was.get("originals")
        assert {k: n["text"] for k, n in now["notes"].items()} == {
            k: n["text"] for k, n in NoteStore(file).of(was).items()
        }


async def test_the_same_text_in_two_runs_is_one_text_with_its_note(world, old):
    store, file = old
    await import_runs(world.db, store.folder, notes=file, project="Old")
    admin = world.callers["admin"]
    [project] = await projects.list_projects(world.db, admin)
    found = await items.search_items(world.db, admin, UUID(project["id"]), has_note=True)
    assert {i["text"]: i["note"]["text"] for i in found["items"]} == {
        "Warm bread": "the same in both runs",
        "Cold tea": "only here",
    }


async def test_a_second_import_changes_nothing(world, old):
    store, file = old
    await import_runs(world.db, store.folder, notes=file, project="Old")
    tables = ("projects", "datasets", "items", "runs", "run_items", "themes", "notes", "events")
    count = "SELECT " + ", ".join(f"(SELECT count(*) FROM {t})" for t in tables)
    before = await world.db.fetchrow(count)
    assert await import_runs(world.db, store.folder, notes=file, project="Old") == {"runs": 0, "texts": 0, "notes": 0}
    assert await world.db.fetchrow(count) == before


async def test_no_worker_takes_an_imported_run(world, old):
    store, _ = old
    [path] = [p for p in store.folder.glob("*.json") if json.loads(p.read_text())["name"] == "broken"]
    path.write_text(json.dumps(json.loads(path.read_text()) | {"status": "running", "error": None}))
    await import_runs(world.db, store.folder, project="Old")
    assert await world.db.fetchval("SELECT count(*) FROM runs WHERE status IN ('queued', 'running')") == 0


async def test_an_import_needs_runs_and_an_admin(world, old, tmp_path):
    store, _ = old
    await refused("invalid", import_runs(world.db, tmp_path / "nothing", project="Old"))
    await world.db.execute("DELETE FROM users WHERE is_admin")
    await refused("invalid", import_runs(world.db, store.folder, project="Old"))
    assert await world.db.fetchval("SELECT count(*) FROM projects WHERE name = 'Old'") == 0
