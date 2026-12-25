"""Every route and every tool, called by every kind of caller. A route or a tool that has no row here fails the test."""

import json

import pytest
from conftest import PASSWORD
from fastmcp.exceptions import ToolError
from starlette.routing import Mount

from clustering_service.access import create_invite

CALLERS = ("viewer", "editor", "owner", "outsider", "admin", "viewer_key", "editor_key", "other_key", "nothing")
MEMBERS = {
    "viewer": {"viewer", "editor", "owner", "viewer_key", "editor_key"},
    "editor": {"editor", "owner", "editor_key"},
    "owner": {"owner"},
}
SECRET = "a secret text"

CONFIG = {"model": "fake", "k": 2}
FILE = {"files": {"file": ("a.csv", b"review\nfine", "text/csv")}}
PLAN = {"json": {"datasets": ["{dataset_id}"], "config": CONFIG}}
RUN = {"json": {"datasets": ["{dataset_id}"], "config": CONFIG, "limit_usd": 1}}

# (method, path) -> who may call it, and what to send. Who: the lowest role of a member, or
#   signed_in: every person and key | admin: only the admin | public: nobody has to sign in
#   page: a member, and a person who is signed out goes to /login | page_editor: the same, for an editor
API, PROJECT, RUNS = "/api/v1", "/api/v1/projects/{project_id}", "/api/v1/runs/{run_id}"
ROUTES = {
    ("GET", "/health"): ("public", {}),
    ("GET", f"{API}/me"): ("signed_in", {}),
    ("GET", f"{API}/projects"): ("signed_in", {}),
    ("POST", f"{API}/projects"): ("admin", {"json": {"name": "New"}}),
    ("GET", PROJECT): ("viewer", {}),
    ("PATCH", PROJECT): ("owner", {"json": {"name": "New"}}),
    ("DELETE", PROJECT): ("owner", {}),
    ("GET", f"{PROJECT}/members"): ("viewer", {}),
    ("PATCH", f"{PROJECT}/members/{{user_id}}"): ("owner", {"json": {"role": "editor"}}),
    ("DELETE", f"{PROJECT}/members/{{user_id}}"): ("owner", {}),
    ("GET", f"{PROJECT}/invites"): ("owner", {}),
    ("POST", f"{PROJECT}/invites"): ("owner", {"json": {"role": "viewer"}}),
    ("DELETE", f"{PROJECT}/invites/{{invite_id}}"): ("owner", {}),
    ("GET", f"{PROJECT}/keys"): ("owner", {}),
    ("POST", f"{PROJECT}/keys"): ("owner", {"json": {"name": "agent", "role": "viewer"}}),
    ("DELETE", f"{PROJECT}/keys/{{key_id}}"): ("owner", {}),
    ("GET", f"{PROJECT}/events"): ("viewer", {}),
    ("GET", f"{PROJECT}/datasets"): ("viewer", {}),
    ("POST", f"{PROJECT}/datasets"): ("editor", FILE | {"data": {"text_column": "review"}}),
    ("POST", f"{PROJECT}/datasets/preview"): ("editor", FILE),
    ("GET", f"{API}/datasets/{{dataset_id}}"): ("viewer", {}),
    ("DELETE", f"{API}/datasets/{{dataset_id}}"): ("editor", {}),
    ("POST", f"{API}/datasets/{{dataset_id}}/texts"): ("editor", {"json": {"texts": [{"text": "more"}]}}),
    ("GET", f"{PROJECT}/items"): ("viewer", {}),
    ("PUT", f"{API}/items/{{item_id}}/note"): ("editor", {"json": {"text": "a note"}}),
    ("GET", f"{PROJECT}/runs"): ("viewer", {}),
    ("POST", f"{PROJECT}/runs"): ("editor", RUN),
    ("POST", f"{PROJECT}/runs/estimate"): ("viewer", PLAN),
    ("GET", RUNS): ("viewer", {}),
    ("PATCH", RUNS): ("editor", {"json": {"name": "New"}}),
    ("DELETE", RUNS): ("editor", {}),
    ("POST", f"{RUNS}/cancel"): ("editor", {"ids": {"run_id": "queued_id"}}),
    ("GET", f"{RUNS}/export"): ("viewer", {"params": {"format": "json"}}),
    ("GET", f"{RUNS}/themes"): ("viewer", {}),
    ("GET", f"{RUNS}/points"): ("viewer", {}),
    ("PATCH", f"{RUNS}/points/{{position}}"): ("editor", {"json": {"theme_id": None}}),
    ("PATCH", f"{API}/themes/{{theme_id}}"): ("editor", {"json": {"label": "New"}}),
    ("POST", f"{API}/themes/{{theme_id}}/merge"): ("editor", {"json": {"into": "{into}"}}),
    ("GET", "/p/{project_id}/api/runs"): ("viewer", {}),
    ("GET", "/p/{project_id}/api/runs/{run_id}"): ("viewer", {}),
    ("PUT", "/p/{project_id}/api/runs/{run_id}/notes/{entry_id}"): ("editor", {"json": {"text": "a note"}}),
    ("GET", "/static/app.js"): ("public", {}),
    ("GET", "/login"): ("public", {}),
    ("POST", "/login"): ("public", {"data": {"user": "nobody", "password": "wrong"}, "status": 401}),
    ("POST", "/logout"): ("public", {"status": 303}),
    ("GET", "/invite/{token}"): ("public", {}),
    ("POST", "/invite/{token}"): (
        "public", {"data": {"how": "new", "name": "{new_name}", "password": PASSWORD}, "status": 303}
    ),
    ("GET", "/"): ("home", {}),
    ("GET", "/p/{project_id}/"): ("page", {}),
    ("GET", "/p/{project_id}/data"): ("page", {}),
    ("GET", "/p/{project_id}/new"): ("page_editor", {}),
    ("GET", "/p/{project_id}/settings"): ("page", {}),
}  # fmt: skip

# tool -> the lowest role, and the arguments. A key opens one project, so another key reaches its own project
# with a tool that takes no id of ours: those are in OWN.
TOOLS = {
    "get_project": ("viewer", {}),
    "list_datasets": ("viewer", {}),
    "add_texts": ("editor", {"dataset_id": "{dataset_id}", "texts": [{"text": "more"}]}),
    "search_texts": ("viewer", {}),
    "write_note": ("editor", {"text_id": "{item_id}", "note": "a note"}),
    "estimate_run": ("viewer", {"dataset_ids": ["{dataset_id}"], "config": CONFIG}),
    "start_run": ("editor", {"dataset_ids": ["{dataset_id}"], "config": CONFIG, "limit_usd": 1}),
    "get_run": ("viewer", {"run_id": "{run_id}"}),
    "list_runs": ("viewer", {}),
    "cancel_run": ("editor", {"run_id": "{queued_id}"}),
    "get_themes": ("viewer", {"run_id": "{run_id}"}),
    "get_theme_points": ("viewer", {"run_id": "{run_id}"}),
    "rename_theme": ("editor", {"theme_id": "{theme_id}", "label": "New"}),
    "merge_themes": ("editor", {"theme_id": "{theme_id}", "into": "{into}"}),
    "move_point": ("editor", {"run_id": "{run_id}", "position": 0, "theme_id": None}),
    "list_events": ("viewer", {}),
}
OWN = {"get_project", "list_datasets", "search_texts", "list_runs", "list_events"}


@pytest.fixture
def things(world):
    """`await things()` makes one new thing of each kind in the project, and gives their ids for the paths."""
    count = 0

    async def make() -> dict[str, object]:
        nonlocal count
        count += 1
        dataset, [item, other] = await world.texts([SECRET, "another one"])
        run, labels = await world.done_run([item, other], ["A", "B"])
        person = await world.person(f"person {count}", "viewer")
        key = await world.key(f"key {count}", "viewer")
        made = await create_invite(world.db, world.callers["owner"], world.project, role="viewer")
        return {
            "project_id": world.project, "dataset_id": dataset, "item_id": item, "entry_id": item, "position": 0,
            "run_id": run, "queued_id": await world.run([item]), "theme_id": labels["A"], "into": labels["B"],
            "user_id": person.user_id, "key_id": key.key_id, "invite_id": made["id"], "token": made["token"],
            "new_name": f"new {count}",
        }  # fmt: skip

    return make


def fill(value, ids):
    """Put the ids into the names in braces. A value that is only one name keeps the type of its id."""
    if isinstance(value, dict):
        return {k: fill(v, ids) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, ids) for v in value]
    if isinstance(value, str) and value.startswith("{"):
        got = ids[value.strip("{}")]
        return got if isinstance(got, int) else str(got)
    return value


def expected(who: str, caller: str, status: int) -> int:
    """The status that this caller gets."""
    if who == "public":
        return status
    if who == "home":
        return 303 if caller == "nothing" else 200
    if who.startswith("page"):
        if caller == "nothing":
            return 303
        who = "editor" if who == "page_editor" else "viewer"
    if caller == "nothing":
        return 401
    if who == "signed_in":
        return 200
    if who == "admin":
        return 200 if caller == "admin" else 403
    if caller in MEMBERS[who]:
        return 200
    return 403 if caller in MEMBERS["viewer"] else 404


def test_the_table_has_every_route(app):
    # FastAPI keeps the routes of a router that it includes in one entry, which lists them.
    routes = [r for entry in app.routes for r in getattr(entry, "effective_route_contexts", lambda e=entry: [e])()]
    [mcp] = [r for r in routes if isinstance(r, Mount)]
    assert {(method, r.path) for r in routes if r is not mcp for method in r.methods} == set(ROUTES)
    assert {r.path for r in mcp.app.routes} == {"/mcp"}


async def test_the_table_has_every_tool(tools):
    async with tools("editor_key") as c:
        assert {t.name for t in await c.list_tools()} == set(TOOLS)


@pytest.mark.parametrize("method, path", ROUTES, ids=lambda v: v.replace("/api/v1", ""))
async def test_who_can_call_a_route(world, client, signed_in, things, method, path):
    who, given = ROUTES[method, path]
    # Those who can do it come last: one of them can delete the project.
    order = sorted(CALLERS, key=lambda c: expected(who, c, 200) == 200)
    for caller in order:
        ids = await things()
        ids |= {name: ids[of] for name, of in given.get("ids", {}).items()}
        send = fill({k: v for k, v in given.items() if k not in ("ids", "status", "files")}, ids)
        if "files" in given:
            send["files"] = given["files"]
        headers = world.headers[caller] if caller in world.headers else await signed_in(caller)
        if who == "public" and method == "POST":
            headers = headers | {"Origin": str(client.base_url)}
        got = await client.request(method, path.format(**ids), headers=headers, **send)
        want = expected(who, caller, given.get("status", 200))
        assert (caller, got.status_code) == (caller, want), got.text
        if want in (401, 403, 404):
            assert SECRET not in got.text
            assert "Cafe" not in got.text or caller in MEMBERS["viewer"]
        if want == 303 and who != "public":
            assert got.headers["location"] == "/login"


@pytest.mark.parametrize(
    "method, path", [k for k in ROUTES if "{project_id}/" in k[1] and "_id}" in k[1].split("{project_id}/")[1]]
)
async def test_the_id_of_another_project_does_not_work_in_a_path(world, client, signed_in, things, method, path):
    """The outsider is an owner of the other project, and names it in the path with an id of ours."""
    ids = await things() | {"project_id": world.other_project}
    send = fill(ROUTES[method, path][1], ids)
    got = await client.request(method, path.format(**ids), headers=await signed_in("outsider"), **send)
    assert got.status_code == 404, got.text


@pytest.mark.parametrize("path", [f"{PROJECT}/runs", f"{PROJECT}/runs/estimate"])
async def test_a_run_takes_no_dataset_of_another_project(world, client, signed_in, things, path):
    ids = await things()
    got = await client.post(
        path.format(project_id=world.other_project), headers=await signed_in("outsider"), **fill(ROUTES["POST", path][1], ids)
    )  # fmt: skip
    assert got.status_code == 404, got.text


@pytest.mark.parametrize("method, path", [k for k in ROUTES if k[0] != "GET"], ids=lambda v: v.replace("/api/v1", ""))
async def test_the_cookie_changes_nothing_from_another_site(world, client, signed_in, things, method, path):
    who, given = ROUTES[method, path]
    ids = await things()
    send = fill({k: v for k, v in given.items() if k not in ("ids", "status", "files")}, ids)
    if "files" in given:
        send["files"] = given["files"]
    cookie = {"Cookie": (await signed_in("admin" if who == "admin" else "owner"))["Cookie"]}
    for origin in (
        {},
        {"Origin": "https://bad.example"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
    ):
        got = await client.request(method, path.format(**ids), headers=cookie | origin, **send)
        assert got.status_code == 403, got.text


@pytest.mark.parametrize("tool", TOOLS)
async def test_who_can_call_a_tool(world, client, signed_in, tools, things, tool):
    who, arguments = TOOLS[tool]
    for caller in ("other_key", "viewer_key", "editor_key"):
        async with tools(caller) as c:
            call = c.call_tool(tool, fill(arguments, await things()))
            if caller in MEMBERS[who]:
                await call
            elif caller == "other_key" and tool in OWN:
                assert SECRET not in (text := (await call).content[0].text) and "Cafe" not in text
            else:
                with pytest.raises(ToolError, match="not_found" if caller == "other_key" else "forbidden") as e:
                    await call
                assert SECRET not in str(e.value)
    # MCP takes a key only: a person, or nobody, gets nothing.
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": {}}}
    accept = {"Accept": "application/json, text/event-stream"}
    for caller in ("viewer", "editor", "owner", "outsider", "nothing"):
        headers = {} if caller == "nothing" else await signed_in(caller)
        got = await client.post("/mcp", content=json.dumps(body), headers=accept | headers)
        assert (caller, got.status_code) == (caller, 401)
