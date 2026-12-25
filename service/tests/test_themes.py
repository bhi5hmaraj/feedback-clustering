import asyncio

import pytest

from clustering_service.access import Refused
from clustering_service.core import runs, themes


@pytest.fixture
async def run(world):
    _, ids = await world.texts(["a", "b", "c", "d"])
    run_id, made = await world.done_run(ids, ["A", "B", "B", None])
    return run_id, made["A"], made["B"]


async def refused(code, action):
    with pytest.raises(Refused) as e:
        await action
    assert e.value.code == code


async def test_the_themes_and_the_points(world, run):
    run_id, a, b = run
    viewer = world.callers["viewer"]
    got = await themes.get_themes(world.db, viewer, run_id)
    assert [(t["id"], t["label"], t["count"]) for t in got] == [(b, "B", 2), (a, "A", 1), (None, "OTHER", 1)]
    first = await themes.get_points(world.db, viewer, run_id, limit=2)
    assert ([p["position"] for p in first["points"]], first["next"]) == ([0, 1], 1)
    rest = await themes.get_points(world.db, viewer, run_id, limit=2, cursor=first["next"])
    assert ([p["position"] for p in rest["points"]], rest["next"]) == ([2, 3], None)
    for theme, positions in ((str(b), [1, 2]), ("other", [3]), ("999999", [])):
        points = (await themes.get_points(world.db, viewer, run_id, theme=theme))["points"]
        assert [p["position"] for p in points] == positions
    await refused("invalid", themes.get_points(world.db, viewer, run_id, theme="x"))


async def test_an_edit_keeps_the_answer_of_the_model(world, run):
    run_id, a, b = run
    editor = world.callers["editor"]
    got = await themes.edit_theme(world.db, editor, a, label=" Drinks ", description="New")
    assert (got["label"], got["model_label"], got["description"]) == ("Drinks", "A", "New")
    assert (await themes.edit_theme(world.db, editor, a, description=""))["label"] == "Drinks"
    moved = await themes.move_point(world.db, editor, run_id, 3, theme_id=b)
    assert (moved["theme_id"], moved["model_theme_id"]) == (b, None)
    assert (await themes.move_point(world.db, editor, run_id, 0, theme_id=None))["theme_id"] is None
    assert (await themes.merge_themes(world.db, editor, b, into=a))["count"] == 3
    rows = await world.db.fetch("SELECT model_theme_id, theme_id FROM run_items ORDER BY position")
    assert [tuple(r) for r in rows] == [(a, None), (b, a), (b, a), (None, a)]
    record = await runs.run_record(world.db, editor, world.project, run_id)
    assert record["theme_ids"] == {"Drinks": a}
    assert [(t["label"], t["count"]) for t in record["results"]["themes"]] == [("Drinks", 3), ("OTHER", 1)]
    kinds = await world.db.fetch("SELECT kind, data FROM events ORDER BY id")
    assert [k["kind"] for k in kinds] == ["theme.edited"] * 2 + ["point.moved"] * 2 + ["theme.merged"]
    assert "Drinks" not in str([k["data"] for k in kinds])


async def test_wrong_edits_are_refused(world, run):
    run_id, a, b = run
    _, ids = await world.texts(["x"], project=world.other_project)
    _, other = await world.done_run(ids, ["X"], project=world.other_project)
    editor = world.callers["editor"]
    await refused("conflict", themes.edit_theme(world.db, editor, a, label="B"))
    for label in ("", " ", "other", "x" * 201):
        await refused("invalid", themes.edit_theme(world.db, editor, a, label=label))
    await refused("invalid", themes.merge_themes(world.db, editor, a, into=a))
    await refused("not_found", themes.merge_themes(world.db, editor, a, into=other["X"]))
    await refused("not_found", themes.move_point(world.db, editor, run_id, 0, theme_id=other["X"]))
    await refused("not_found", themes.move_point(world.db, editor, run_id, 9, theme_id=a))
    await themes.merge_themes(world.db, editor, a, into=b)
    await refused("not_found", themes.edit_theme(world.db, editor, a, label="New"))
    await refused("not_found", themes.move_point(world.db, editor, run_id, 0, theme_id=a))


async def test_two_merges_at_once_leave_one_theme(world, run):
    _, a, b = run
    editor = world.callers["editor"]
    got = await asyncio.gather(
        themes.merge_themes(world.db, editor, a, into=b),
        themes.merge_themes(world.db, editor, b, into=a),
        return_exceptions=True,
    )
    assert sum(isinstance(g, Refused) for g in got) == 1
    assert await world.db.fetchval("SELECT count(*) FROM themes WHERE merged_into IS NULL") == 1
    lost = "SELECT count(*) FROM run_items i JOIN themes t ON t.id = i.theme_id WHERE t.merged_into IS NOT NULL"
    assert await world.db.fetchval(lost) == 0
