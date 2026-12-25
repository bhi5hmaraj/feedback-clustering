import json
import logging

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError

from clustering_service import mcp

from conftest import ORIGIN  # noqa: I001

READS = {
    "get_project", "list_datasets", "search_texts", "estimate_run", "get_run", "list_runs", "get_themes",
    "get_theme_points", "list_events",
}  # fmt: skip
WRITES = {
    "add_texts", "write_note", "start_run", "cancel_run", "rename_theme", "merge_themes", "move_point",
}  # fmt: skip
SECRET = "a text of a user"


def data(got) -> dict:
    assert got.structured_content is None  # else each answer has every text twice
    return json.loads(got.content[0].text)


async def test_the_tools_say_which_ones_only_read(tools):
    async with tools("viewer_key") as c:
        hints = {t.name: t.annotations.readOnlyHint for t in await c.list_tools()}
    assert hints == dict.fromkeys(READS, True) | dict.fromkeys(WRITES, False)


async def test_a_call_with_no_good_key_gets_nothing(client, world):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    accept = {"Accept": "application/json, text/event-stream"}
    for headers in ({}, {"Authorization": "Bearer fck_wrong"}):
        assert (await client.post("/mcp", json=body, headers=accept | headers)).status_code == 401


async def test_a_key_opens_its_own_project(tools, world):
    async with tools("editor_key") as c:
        got = data(await c.call_tool("get_project"))
    assert (got["name"], got["role"], got["models"], got["runs_off"]) == ("Cafe", "editor", ["fake"], None)
    async with tools("other_key") as c:
        assert data(await c.call_tool("get_project"))["name"] == "Other"


async def test_an_agent_goes_the_whole_way(tools, world):
    dataset, _ = await world.texts([])
    config = {"model": "fake", "k": 3}
    async with tools("editor_key") as c:
        rows = [{"text": "Good coffee", "id": "1", "metadata": {"city": "Pune"}}, {"text": "Slow service"}]
        assert data(await c.call_tool("add_texts", {"dataset_id": str(dataset), "texts": rows}))["added"] == 2
        found = data(await c.call_tool("search_texts", {"query": "coffee"}))["texts"]
        assert [t["text"] for t in found] == ["Good coffee"]
        note = data(await c.call_tool("write_note", {"text_id": found[0]["id"], "note": "ask them"}))
        assert note["text"] == "ask them"
        with pytest.raises(ToolError, match="conflict"):
            await c.call_tool("write_note", {"text_id": found[0]["id"], "note": "mine"})
        ask = {"dataset_ids": [str(dataset)], "config": config}
        assert data(await c.call_tool("estimate_run", ask))["texts"] == 2
        started = [
            data(await c.call_tool("start_run", ask | {"limit_usd": 1, "idempotency_key": "one"})) for _ in range(2)
        ]
        assert started[0]["id"] == started[1]["id"] and started[0]["status"] == "queued"
        assert data(await c.call_tool("cancel_run", {"run_id": started[0]["id"]}))["status"] == "cancelled"
        assert data(await c.call_tool("get_run", {"run_id": started[0]["id"]}))["status"] == "cancelled"
        assert len(data(await c.call_tool("list_runs"))["runs"]) == 1


async def test_an_agent_reads_and_edits_the_themes(tools, world):
    _, ids = await world.texts(["a", "b", "c"])
    run, made = await world.done_run(ids, ["Coffee", "Service", None])
    here = {"run_id": str(run)}
    async with tools("editor_key") as c:
        themes = data(await c.call_tool("get_themes", here))["themes"]
        assert {t["label"] for t in themes} == {"Coffee", "Service", "OTHER"}
        await c.call_tool("rename_theme", {"theme_id": made["Coffee"], "label": "Drinks"})
        await c.call_tool("move_point", here | {"position": 2, "theme_id": made["Coffee"]})
        await c.call_tool("merge_themes", {"theme_id": made["Service"], "into": made["Coffee"]})
        points = data(await c.call_tool("get_theme_points", here | {"theme": made["Coffee"]}))["points"]
        assert [p["position"] for p in points] == [0, 1, 2]
        assert data(await c.call_tool("get_theme_points", here | {"theme": "other"}))["points"] == []


async def test_a_long_answer_comes_in_parts(tools, world):
    _, ids = await world.texts(["é" * 19_000 + str(i) for i in range(7)])
    run, _ = await world.done_run(ids, ["Long"] * 7)
    async with tools("viewer_key") as c:
        for tool, args, name, key in (
            ("search_texts", {}, "texts", "id"),
            ("get_theme_points", {"run_id": str(run)}, "points", "position"),
        ):
            seen, cursor = [], None
            while True:
                got = await c.call_tool(tool, args | ({"cursor": cursor} if cursor is not None else {}))
                assert len(got.content[0].text) < mcp.MAX_ANSWER
                seen += [row[key] for row in data(got)[name]]
                if (cursor := data(got)["next"]) is None:
                    break
            assert len(seen) == len(set(seen)) == 7


def test_one_row_that_is_too_long_is_cut():
    got = mcp.page("texts", [{"id": 1, "text": "\x01" * 20_000}, {"id": 2}], None, lambda _i, row: row["id"])
    assert len(got.content[0].text) < mcp.MAX_ANSWER
    assert [r["id"] for r in json.loads(got.content[0].text)["texts"]] == [1, 2]


@pytest.mark.parametrize(
    "tool, args",
    [
        ("add_texts", {"dataset_id": SECRET, "texts": [{"text": SECRET}]}),
        ("add_texts", {"dataset_id": "00000000-0000-0000-0000-000000000000", "texts": [{"words": SECRET}]}),
        ("add_texts", {"dataset_id": "00000000-0000-0000-0000-000000000000", "texts": [{"text": SECRET}]}),
        ("write_note", {"text_id": SECRET, "note": SECRET}),
        ("start_run", {"dataset_ids": [], "config": {"steer": SECRET}, "limit_usd": 1}),
    ],
)
async def test_an_error_and_the_log_never_hold_a_text(tools, caplog, tool, args):
    caplog.set_level(logging.DEBUG, logger="fastmcp")
    async with tools("editor_key") as c:
        with pytest.raises(ToolError) as e:
            await c.call_tool(tool, args)
    assert SECRET not in str(e.value)
    server = [r for r in caplog.records if "client" not in r.name]
    assert not any(SECRET in r.getMessage() or SECRET in str(r.exc_info) for r in server)


async def test_a_bug_does_not_show_its_message(tools, world, monkeypatch, caplog):
    async def broken(*_args, **_kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(mcp.runs, "list_runs", broken)
    async with tools("viewer_key") as c:
        with pytest.raises(ToolError) as e:
            await c.call_tool("list_runs")
    assert SECRET not in str(e.value)
    assert SECRET not in caplog.text


@pytest.fixture
def tools(app, world):
    """`async with tools("editor_key") as client`: an MCP client with that key, over HTTP into the app."""
    import httpx

    def factory(headers=None, timeout=None, auth=None, **_):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ORIGIN, headers=headers, auth=auth)

    def make(name: str) -> Client:
        return Client(
            StreamableHttpTransport(f"{ORIGIN}/mcp", headers=world.headers[name], httpx_client_factory=factory)
        )

    return make
