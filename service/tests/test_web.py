import re

import pytest
from conftest import ADMIN, ORIGIN, PASSWORD

from clustering_service import access, web
from clustering_service.access import COOKIE
from clustering_service.core import projects

HERE = {"Origin": ORIGIN}
LOGIN = {"user": ADMIN["name"], "password": ADMIN["password"]}


async def test_a_sign_in_gives_the_cookie_and_sign_out_ends_it(client, world):
    assert (await client.get("/")).headers["location"] == "/login"
    got = await client.post("/login", data=LOGIN, headers=HERE)
    assert (got.status_code, got.headers["location"]) == (303, "/")
    cookie = got.headers["set-cookie"]
    assert all(p in cookie for p in (f"{COOKIE}=", "HttpOnly", "Secure", "SameSite=lax", "Path=/", "Max-Age=2592000"))
    assert "Domain" not in cookie
    token = client.cookies[COOKIE]
    home = await client.get("/")
    assert (home.status_code, "Sign out" in home.text) == (200, True)
    await client.post("/logout", headers=HERE)
    client.cookies.set(COOKIE, token)
    assert (await client.get("/")).headers["location"] == "/login"


async def test_a_wrong_sign_in_says_only_that_it_is_wrong(client):
    got = await client.post("/login", data=LOGIN | {"password": "<wrong>"}, headers=HERE)
    assert (got.status_code, "set-cookie" in got.headers, "&lt;wrong" in got.text) == (401, False, False)


async def test_too_many_wrong_passwords_wait(client):
    for _ in range(10):
        await client.post("/login", data=LOGIN | {"password": "wrong"}, headers=HERE)
    assert (await client.post("/login", data=LOGIN, headers=HERE)).status_code == 429


@pytest.mark.parametrize("path", ["/login", "/logout", "/invite/x"])
@pytest.mark.parametrize(
    "headers",
    [{}, {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site", "Origin": ORIGIN}],
)
async def test_a_form_of_another_site_does_nothing(client, path, headers):
    got = await client.post(path, data=LOGIN | {"how": "new"}, headers=headers)
    assert (got.status_code, "set-cookie" in got.headers) == (403, False)


@pytest.mark.parametrize("path", ["", "data", "new", "settings"])
async def test_the_pages_of_a_project(client, world, signed_in, path):
    url = f"/p/{world.project}/{path}"
    assert (await client.get(url)).headers["location"] == "/login"
    outsider = await client.get(url, headers=await signed_in("outsider"))
    assert (outsider.status_code, "Cafe" in outsider.text) == (404, False)
    page = await client.get(url, headers=await signed_in("editor"))
    assert page.status_code == 200
    assert "Cafe" in page.text and f'<a href="{path or "./"}" aria-current=true>' in page.text
    assert not re.search(r"<!-- (project|account|title|page) -->|/\* viewer style \*/", page.text)


async def test_a_viewer_has_no_page_to_start_a_run(client, world, signed_in):
    viewer = await signed_in("viewer")
    assert (await client.get(f"/p/{world.project}/new", headers=viewer)).status_code == 403
    assert 'href="new"' not in (await client.get(f"/p/{world.project}/", headers=viewer)).text


async def test_a_name_goes_into_a_page_as_text(client, world, signed_in):
    name = "<script>alert(1)</script><!-- account -->"
    await projects.update_project(world.db, world.callers["owner"], world.project, name=name)
    owner = await signed_in("owner")
    for path in ("", "settings"):
        page = (await client.get(f"/p/{world.project}/{path}", headers=owner)).text
        assert "<script>alert" not in page and "&lt;script&gt;alert(1)" in page
    invite = await access.create_invite(world.db, world.callers["owner"], world.project, role="viewer")
    assert "<script>alert" not in (await client.get(f"/invite/{invite['token']}")).text


@pytest.fixture
async def invite(world):
    made = await access.create_invite(world.db, world.callers["owner"], world.project, role="editor")
    return f"/invite/{made['token']}"


async def test_a_new_person_joins_with_an_invite(client, world, invite):
    page = await client.get(invite)
    assert "Join Cafe as editor" in page.text and "Create my account" in page.text
    new = {"how": "new", "name": "Sam", "password": PASSWORD}
    short = await client.post(invite, data=new | {"password": "short"}, headers=HERE)
    assert (short.status_code, "12 characters" in short.text) == (422, True)
    got = await client.post(invite, data=new, headers=HERE)
    assert (got.status_code, got.headers["location"]) == (303, f"/p/{world.project}/")
    assert "Cafe" in (await client.get(got.headers["location"])).text
    used = await client.get(invite)
    assert (used.status_code, "does not work" in used.text) == (404, True)


async def test_a_person_with_an_account_joins(client, world, invite, signed_in):
    outsider = await signed_in("outsider")
    assert "Join as outsider" in (await client.get(invite, headers=outsider)).text
    got = await client.post(invite, data={"how": "me"}, headers=outsider)
    assert got.headers["location"] == f"/p/{world.project}/"
    assert (await projects.get_project(world.db, world.callers["outsider"], world.project))["role"] == "editor"


async def test_a_person_signs_in_on_the_page_of_the_invite(client, world, invite):
    wrong = await client.post(invite, data={"how": "old", "name": "admin", "password": "wrong"}, headers=HERE)
    assert (wrong.status_code, "set-cookie" in wrong.headers) == (422, False)
    old = {"how": "old", "name": ADMIN["name"], "password": ADMIN["password"]}
    got = await client.post(invite, data=old, headers=HERE)
    assert got.headers["location"] == f"/p/{world.project}/"
    assert "Cafe" in (await client.get(got.headers["location"])).text


async def test_an_invite_asks_a_visitor_with_no_session_to_sign_in(client, invite):
    got = await client.post(invite, data={"how": "me"}, headers=HERE)
    assert got.headers["location"] == invite


def test_the_pages_put_no_text_in_as_html():
    for name in ("app.js", "home.html", "data.html", "new.html", "settings.html"):
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", web._pages(name))


async def test_a_bug_shows_no_message_in_the_answer_or_in_the_log(client, world, signed_in, monkeypatch, caplog):
    text = "a text of a user"

    async def broken(*_args):
        raise RuntimeError(text)

    monkeypatch.setattr(web.projects, "get_project", broken)
    got = await client.get(f"/p/{world.project}/data", headers=await signed_in("owner"))
    assert (got.status_code, got.headers["x-frame-options"]) == (500, "DENY")
    assert "a text of" not in (got.text + caplog.text)
    assert "RuntimeError" in caplog.text and "web.py" in caplog.text
