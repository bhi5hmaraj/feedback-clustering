import pytest
from fastapi.testclient import TestClient

from feedback_clustering import web
from feedback_clustering.store import RunStore
from feedback_clustering.web import app_from_env, create_app

LOGIN = {"user": "me", "password": "a long pass phrasé"}
API = ["/api/runs", "/api/runs/r1", "/api/runs/none"]


@pytest.fixture
def store(tmp_path):
    (tmp_path / "r1.json").write_text('{"id": "r1", "started": "2026", "items": [{"text": "secret review"}]}')
    return RunStore(tmp_path)


def browser(app):
    return TestClient(app, base_url="https://testserver")


def is_locked(client):
    home = client.get("/", follow_redirects=False)
    return (home.status_code, home.headers.get("location")) == (303, "/login") and all(
        (got := client.get(path)).status_code == 401 and "secret" not in got.text for path in API
    )


def test_the_login_opens_the_page_and_the_runs(store):
    client = browser(create_app(store, **LOGIN))
    assert 'name="password"' in client.get("/").text
    got = client.post("/login", data=LOGIN)
    assert (got.url.path, "Sign out" in got.text) == ("/", True)
    cookie = got.history[0].headers["set-cookie"]
    assert all(part in cookie for part in ("__Host-session=", "HttpOnly", "Secure", "SameSite=strict", "Path=/"))
    assert client.get("/api/runs").json() == [{"id": "r1", "started": "2026", "split": False}]
    got = client.get("/api/runs/r1")
    assert got.json()["items"] == [{"text": "secret review"}]
    assert got.headers["cache-control"] == "no-store"
    assert client.get("/api/runs/none").status_code == 404


@pytest.mark.parametrize(
    "given", [{}, LOGIN | {"password": "wrong"}, LOGIN | {"user": "other"}, {"user": "", "password": ""}]
)
def test_a_wrong_login_opens_nothing(store, given):
    client = browser(create_app(store, **LOGIN))
    assert is_locked(client)
    got = client.post("/login", data=given)
    assert (got.status_code, "Wrong user or password." in got.text, "set-cookie" in got.headers) == (401, True, False)
    client.cookies.set(web.COOKIE, "made-up")
    assert is_locked(client)


def test_sign_out_ends_the_session_on_the_server(store):
    client = browser(create_app(store, **LOGIN))
    client.post("/login", data=LOGIN)
    token = client.cookies[web.COOKIE]
    assert client.post("/logout").url.path == "/login"
    client.cookies.set(web.COOKIE, token)
    assert is_locked(client)


def test_a_session_ends_after_its_time(store, monkeypatch):
    client = browser(create_app(store, **LOGIN))
    client.post("/login", data=LOGIN)
    token = client.cookies[web.COOKIE]
    later = web.time.time() + web.SESSION_SECONDS + 1
    monkeypatch.setattr(web.time, "time", lambda: later)
    assert is_locked(TestClient(client.app, base_url="https://testserver", cookies={web.COOKIE: token}))


@pytest.mark.parametrize(("user", "password"), [("", ""), ("me", ""), ("me", "short"), ("", LOGIN["password"])])
def test_a_server_without_a_good_login_is_locked(store, user, password):
    client = browser(create_app(store, user, password))
    replies = [client.post("/login", data={"user": user, "password": password})]
    replies += [client.get(path) for path in ["/", "/login", *API]]
    assert {r.status_code for r in replies} == {503}
    assert not any("secret" in r.text for r in replies)


def test_the_variables_set_the_login_and_the_folder(store, monkeypatch):
    for name, value in {"APP_USER": "me", "APP_PASSWORD": LOGIN["password"], "RUNS_DIR": str(store.folder)}.items():
        monkeypatch.setenv(name, value)
    client = browser(app_from_env())
    assert client.get("/health").json() == {"ok": True}
    assert client.get("/docs").status_code == client.get("/openapi.json").status_code == 404
    client.post("/login", data=LOGIN)
    assert client.get("/api/runs/r1").status_code == 200
