import json

import pytest

from clustering_service import http

CSV = b"text,city,code\nGood coffee,Pune,1\nSlow service,Goa,2\n,Goa,3\n"


@pytest.fixture
def call(client, world):
    """`await call("GET", path)`: a call under /api/v1 with the editor key. Gives (status, json)."""

    async def make(method, path, who="editor_key", headers=None, **more):
        got = await client.request(method, f"/api/v1{path}", headers=world.headers[who] | (headers or {}), **more)
        return got.status_code, got.json()

    return make


async def test_from_a_file_to_an_export(call, client, world):
    here = f"/projects/{world.project}"
    file = {"file": ("reviews.csv", CSV)}
    status, seen = await call("POST", f"{here}/datasets/preview", files=file)
    assert (status, seen["columns"], seen["rows"][0]["city"]) == (200, ["text", "city", "code"], "Pune")
    assert (await call("GET", f"{here}/datasets"))[1] == []
    data = {"text_column": "text", "id_column": "code"}
    _, dataset = await call("POST", f"{here}/datasets", files=file, data=data)
    assert (dataset["name"], dataset["items"], dataset["skipped"]) == ("reviews.csv", 2, 1)
    more = {"texts": [{"text": "Again", "id": "2"}, {"text": "New", "metadata": {"city": "Goa"}}]}
    assert (await call("POST", f"/datasets/{dataset['id']}/texts", json=more))[1] == {"added": 1, "skipped": 1}
    assert (await call("GET", f"/datasets/{dataset['id']}"))[1]["items"] == 3

    query = {"meta.city": "Goa", "dataset": dataset["id"], "has_note": "false", "limit": 1}
    _, page = await call("GET", f"{here}/items", params=query)
    assert ([i["text"] for i in page["items"]], page["next"]) == (["Slow service"], page["items"][0]["id"])
    _, page = await call("GET", f"{here}/items", params=query | {"cursor": page["next"]})
    assert ([i["text"] for i in page["items"]], page["next"]) == (["New"], None)

    ask = {"datasets": [dataset["id"]], "config": {"model": "fake", "k": 2}, "filter": {"city": "Goa"}}
    assert (await call("POST", f"{here}/runs/estimate", json=ask))[1]["texts"] == 2
    start = {"json": ask | {"limit_usd": 1, "name": "First"}, "headers": {"Idempotency-Key": "one"}}
    _, run = await call("POST", f"{here}/runs", **start)
    assert (await call("POST", f"{here}/runs", **start))[1]["id"] == run["id"]
    assert (await call("PATCH", f"/runs/{run['id']}", json={"name": "Second"}))[1]["name"] == "Second"
    assert (await call("POST", f"/runs/{run['id']}/cancel"))[1]["status"] == "cancelled"
    assert (await call("POST", f"/runs/{run['id']}/cancel"))[0] == 409
    assert len((await call("GET", f"{here}/runs"))[1]) == 1
    _, log = await call("GET", f"{here}/events", params={"after": 0})
    assert {"run_started", "run_cancelled"} <= {e["kind"] for e in log["events"]}
    assert (await call("DELETE", f"/datasets/{dataset['id']}"))[1]["runs"] == 1
    assert (await call("GET", f"/runs/{run['id']}"))[0] == 404


async def test_the_edits_and_the_exports_of_a_run(call, client, world):
    _, ids = await world.texts(["a", "b", "c"])
    run, made = await world.done_run(ids, ["A", "B", None])
    assert (await call("PATCH", f"/themes/{made['A']}", json={"label": "New"}))[1]["label"] == "New"
    assert (await call("PATCH", f"/runs/{run}/points/2", json={"theme_id": made["A"]}))[0] == 200
    assert (await call("PATCH", f"/runs/{run}/points/2", json={}))[0] == 422  # null must be on purpose
    assert (await call("POST", f"/themes/{made['A']}/merge", json={"into": made["B"]}))[1]["count"] == 3
    assert [t["label"] for t in (await call("GET", f"/runs/{run}/themes"))[1]] == ["B"]
    assert len((await call("GET", f"/runs/{run}/points", params={"theme": made["B"], "limit": 2}))[1]["points"]) == 2
    for format, kind in (("csv", "text/csv"), ("json", "application/json"), ("html", "text/html")):
        got = await client.get(f"/api/v1/runs/{run}/export?format={format}", headers=world.headers["viewer_key"])
        assert got.headers["content-type"].startswith(kind)
        assert got.headers["content-disposition"] == f'attachment; filename="a-run.{format}"'
    assert (await call("GET", f"/runs/{run}/export", params={"format": "exe"}))[0] == 422


async def test_an_owner_shares_the_project(client, world, signed_in):
    owner, here = await signed_in("owner"), f"/api/v1/projects/{world.project}"
    made = (await client.post(f"{here}/invites", json={"role": "viewer", "note": "Sam"}, headers=owner)).json()
    assert made["link"].startswith("https://testserver/invite/") and "token" not in made
    assert (await client.get(made["link"])).status_code == 200
    (listed,) = (await client.get(f"{here}/invites", headers=owner)).json()
    assert listed["note"] == "Sam" and "link" not in listed
    key = (await client.post(f"{here}/keys", json={"name": "k", "role": "viewer"}, headers=owner)).json()["key"]
    assert key not in (await client.get(f"{here}/keys", headers=owner)).text
    mine = {"Authorization": f"Bearer {key}"}
    assert (await client.get("/api/v1/me", headers=mine)).json()["role"] == "viewer"
    got = await client.post(f"{here}/keys", json={"name": "k", "role": "owner"}, headers=owner)
    assert got.status_code == 422


async def test_a_note_that_changed_comes_back(call, client, world, signed_in):
    _, (item,) = await world.texts(["a"])
    run, _ = await world.done_run([item], ["A"])
    _, first = await call("PUT", f"/items/{item}/note", json={"text": "first"})
    status, got = await call("PUT", f"/items/{item}/note", json={"text": "second", "seen": "2020"})
    assert (status, got["error"]["code"], got["error"]["data"]["text"]) == (409, "conflict", "first")
    path, editor = f"/p/{world.project}/api/runs/{run}", await signed_in("editor")
    assert (await client.get(path, headers=editor)).json()["notes"][str(item)]["text"] == "first"
    note = {"text": "second", "seen": None}
    got = await client.put(f"{path}/notes/{item}", json=note, headers=editor)
    assert (got.status_code, got.json()["text"], got.json()["updated"]) == (409, "first", first["updated"])
    got = await client.put(f"{path}/notes/{item}", json=note | {"seen": first["updated"]}, headers=editor)
    assert got.json()["text"] == "second"
    empty = await client.put(f"{path}/notes/{item}", json={"text": "", "seen": got.json()["updated"]}, headers=editor)
    assert (empty.status_code, empty.json()) == (200, None)
    assert (await client.get(f"/p/{world.project}/api/runs", headers=editor)).json()[0]["id"] == str(run)


@pytest.mark.parametrize("headers", [{}, {"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "same-site"}])
async def test_the_cookie_works_only_from_our_own_pages(client, world, signed_in, headers):
    owner, path = await signed_in("owner"), f"/api/v1/projects/{world.project}"
    cookie = {"Cookie": owner["Cookie"]}
    assert (await client.patch(path, json={"name": "New"}, headers=cookie | headers)).status_code == 403
    assert (await client.get(path, headers=cookie | headers)).json()["name"] == "Cafe"
    assert (await client.patch(path, json={"name": "New"}, headers=owner)).status_code == 200


async def test_an_error_never_holds_what_came_in(client, world, caplog):
    secret = "a text of a user"
    for path, body in (
        (f"/datasets/{world.project}/texts", {"texts": [{"words": secret}]}),
        (f"/datasets/{world.project}/texts", {"texts": secret}),
        (f"/projects/{world.project}/runs", {"config": {"k": secret}, "datasets": [], "limit_usd": 1}),
        (f"/projects/{world.project}/runs", {"config": {"model": secret}, "datasets": [], "limit_usd": 1}),
    ):
        got = await client.post(f"/api/v1{path}", json=body, headers=world.headers["editor_key"])
        assert got.status_code == 422 and set(got.json()["error"]) == {"code", "message"}
        assert secret not in got.text + caplog.text


async def test_a_body_that_is_too_large_is_not_read(client, world, monkeypatch):
    monkeypatch.setattr(http, "MAX_BODY", 100)
    path = f"/api/v1/projects/{world.project}/datasets/preview"
    got = await client.post(path, files={"file": ("a.csv", b"x" * 200)})
    assert (got.status_code, "20 MB" in got.json()["error"]["message"]) == (422, True)

    async def parts():
        yield b"x"

    assert (await client.post(path, content=parts())).status_code == 422


async def test_a_number_that_is_too_large_is_refused(call, world):
    for method, path in (("GET", f"/projects/{world.project}/items?cursor={10**30}"), ("PUT", f"/items/{10**30}/note")):
        status, got = await call(method, path, json={"text": "x"})
        assert (status, got["error"]["code"], "10000" in str(got)) == (422, "invalid", False)


async def test_an_unknown_path_is_a_json_error(client):
    got = await client.get("/api/v1/nothing")
    assert (got.status_code, json.loads(got.text)["error"]["code"]) == (404, "not_found")
