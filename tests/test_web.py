import pytest
from fastapi.testclient import TestClient

from feedback_clustering.store import RunStore
from feedback_clustering.web import app_from_env, create_app

LOGIN = ("me", "a long pass phrase")
PAGES = ["/", "/api/runs", "/api/runs/r1", "/api/runs/none"]


@pytest.fixture
def store(tmp_path):
    (tmp_path / "r1.json").write_text('{"id": "r1", "started": "2026", "items": [{"text": "secret review"}]}')
    return RunStore(tmp_path)


def test_the_login_opens_the_page_and_the_runs(store):
    client = TestClient(create_app(store, *LOGIN))
    client.auth = LOGIN
    assert "<title>Feedback themes</title>" in client.get("/").text
    assert client.get("/api/runs").json() == [{"id": "r1", "started": "2026", "split": False}]
    got = client.get("/api/runs/r1")
    assert got.json()["items"] == [{"text": "secret review"}]
    assert got.headers["cache-control"] == "no-store"
    assert client.get("/api/runs/none").status_code == 404


@pytest.mark.parametrize("path", PAGES)
@pytest.mark.parametrize("auth", [None, ("me", "wrong"), ("other", LOGIN[1]), ("", "")])
def test_nothing_shows_without_the_login(store, path, auth):
    got = TestClient(create_app(store, *LOGIN)).get(path, auth=auth)
    assert (got.status_code, "secret" in got.text) == (401, False)
    assert got.headers["www-authenticate"].startswith("Basic")


@pytest.mark.parametrize(
    ("user", "password"), [("", ""), ("me", ""), ("me", "short"), ("", LOGIN[1]), ("me", "a long pass phrasé")]
)
@pytest.mark.parametrize("path", PAGES)
def test_a_server_without_a_good_login_is_locked(store, path, user, password):
    got = TestClient(create_app(store, user, password)).get(path, auth=LOGIN)
    assert (got.status_code, "secret" in got.text) == (503, False)


def test_the_variables_set_the_login_and_the_folder(store, monkeypatch):
    for name, value in {"APP_USER": "me", "APP_PASSWORD": "a long pass phrase", "RUNS_DIR": str(store.folder)}.items():
        monkeypatch.setenv(name, value)
    client = TestClient(app_from_env())
    assert client.get("/health").json() == {"ok": True}
    assert client.get("/docs").status_code == client.get("/openapi.json").status_code == 404
    assert client.get("/api/runs/r1", auth=("me", "a long pass phrase")).status_code == 200
