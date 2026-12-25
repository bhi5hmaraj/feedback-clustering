"""A real Postgres (TEST_DATABASE_URL), one project with each kind of caller, and the fake model.

Each session makes its own database on that server and drops it at the end. Each test starts with empty tables.
"""

import asyncio
import os
from dataclasses import dataclass, field
from uuid import UUID, uuid4

import asyncpg
import httpx
import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from clustering_service import access
from clustering_service.access import COOKIE, Caller, password_mark, token_hash
from clustering_service.app import create_app
from clustering_service.db import connect, migrate

ADMIN = {"name": "admin", "password": "the password of the admin"}
PASSWORD = "a long enough password"
ORIGIN = "https://testserver"


@pytest.fixture(scope="session")
def database_url():
    server = os.environ.get("TEST_DATABASE_URL")
    if not server:
        pytest.exit("Set TEST_DATABASE_URL to a Postgres where the tests can make a database.", 2)
    name = f"test_{uuid4().hex[:12]}"

    async def run(sql):
        conn = await asyncpg.connect(server)
        try:
            await conn.execute(sql)
        finally:
            await conn.close()

    asyncio.run(run(f'CREATE DATABASE "{name}"'))
    url = server.rsplit("/", 1)[0] + "/" + name
    asyncio.run(migrate(url))
    yield url
    asyncio.run(run(f'DROP DATABASE "{name}" WITH (FORCE)'))


@pytest.fixture(autouse=True)
def env(monkeypatch, database_url):
    access._wrong.clear()
    for name in ("MODELS", "ANTHROPIC_API_KEY", "RAILWAY_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM", "fake")
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("APP_USER", ADMIN["name"])
    monkeypatch.setenv("APP_PASSWORD", ADMIN["password"])


@pytest.fixture
async def db(database_url):
    pool = await connect(database_url)
    await pool.execute("TRUNCATE users, projects CASCADE")
    yield pool
    await pool.close()


@dataclass
class World:
    """One project, another project, and one caller of each kind. `callers` and `headers` have the same names."""

    db: asyncpg.Pool
    project: UUID
    other_project: UUID
    callers: dict[str, Caller | None] = field(default_factory=dict)
    headers: dict[str, dict[str, str]] = field(default_factory=dict)  # for HTTP
    keys: dict[str, str] = field(default_factory=dict)  # for MCP

    async def person(self, name: str, role: str | None = None, project: UUID | None = None, admin=False) -> Caller:
        user = await self.db.fetchval("INSERT INTO users (name, is_admin) VALUES ($1, $2) RETURNING id", name, admin)
        if role:
            await self.db.execute(
                "INSERT INTO project_members (project_id, user_id, role) VALUES ($1, $2, $3)",
                project or self.project, user, role,
            )  # fmt: skip
        return Caller(user_id=user, is_admin=admin)

    async def key(self, name: str, role: str, project: UUID | None = None) -> Caller:
        project = project or self.project
        self.keys[name] = f"fck_{name:_<43}"
        self.headers[name] = {"Authorization": f"Bearer {self.keys[name]}"}
        key_id = await self.db.fetchval(
            "INSERT INTO api_keys (project_id, name, prefix, key_hash, role) VALUES ($1, $2, $3, $4, $5) RETURNING id",
            project, name, self.keys[name][:8], token_hash(self.keys[name]), role,
        )  # fmt: skip
        return Caller(key_id=key_id, key_project=project, key_role=role)

    async def texts(self, texts: list[str], *, name="reviews", project: UUID | None = None, metadata=None):
        """A dataset with these texts, by SQL. `metadata[i]` goes with `texts[i]`. Gives (dataset id, [item id])."""
        project = project or self.project
        dataset = await self.db.fetchval(
            "INSERT INTO datasets (project_id, name) VALUES ($1, $2) RETURNING id", project, name
        )
        ids = [
            await self.db.fetchval(
                "INSERT INTO items (project_id, dataset_id, external_id, text, metadata) VALUES ($1, $2, $3, $4, $5)"
                " RETURNING id",
                project, dataset, str(i), text, metadata[i] if metadata else {},
            )
            for i, text in enumerate(texts)
        ]  # fmt: skip
        return dataset, ids

    async def run(self, item_ids: list[int], *, project: UUID | None = None, status="queued", limit=5, **config):
        """A run by SQL, in the queue unless `status` says more. `config` changes the options."""
        config = {
            "model": "fake", "assign_model": "fake", "domain": "", "k": 3, "steer": None, "strategy": "induce_assign",
            "split": False, "kind": None, "rollup_key": None, "seed": 0,
        } | config  # fmt: skip
        return await self.db.fetchval(
            "INSERT INTO runs (project_id, name, config, item_ids, status, limit_usd) VALUES ($1, 'a run', $2, $3, $4, $5)"
            " RETURNING id",
            project or self.project, config, item_ids, status, limit,
        )  # fmt: skip

    async def done_run(self, item_ids: list[int], labels: list[str | None], *, project: UUID | None = None, **config):
        """A finished run with no split: `labels[i]` is the theme of `item_ids[i]`, None is OTHER.
        Gives (run id, {label: theme id})."""
        run = await self.run(item_ids, project=project, status="done", **config)
        themes = {
            label: await self.db.fetchval(
                "INSERT INTO themes (run_id, label, model_label, description) VALUES ($1, $2, $2, $3) RETURNING id",
                run, label, f"About {label}",
            )
            for label in dict.fromkeys(filter(None, labels))
        }  # fmt: skip
        for position, (item, label) in enumerate(zip(item_ids, labels, strict=True)):
            await self.db.execute(
                "INSERT INTO run_items (run_id, position, item_id, text, model_theme_id, theme_id, fit, dist)"
                " SELECT $1, $2, id, text, $4, $4, 0.9, $5 FROM items WHERE id = $3",
                run, position, item, themes.get(label), {label or "OTHER": 0.9},
            )  # fmt: skip
        return run, themes


@pytest.fixture
async def world(db):
    """Callers: admin (a person, no member), owner, editor, viewer, outsider (owner of the other project),
    viewer_key, editor_key, other_key (an editor key of the other project), nothing."""
    project = await db.fetchval("INSERT INTO projects (name) VALUES ('Cafe') RETURNING id")
    other = await db.fetchval("INSERT INTO projects (name) VALUES ('Other') RETURNING id")
    w = World(db, project, other)
    w.callers["admin"] = await w.person(ADMIN["name"], admin=True)
    for role in ("owner", "editor", "viewer"):
        w.callers[role] = await w.person(role, role)
    w.callers["outsider"] = await w.person("outsider", "owner", other)
    w.callers["viewer_key"] = await w.key("viewer_key", "viewer")
    w.callers["editor_key"] = await w.key("editor_key", "editor")
    w.callers["other_key"] = await w.key("other_key", "editor", other)
    w.callers["nothing"], w.headers["nothing"] = None, {}
    return w


@pytest.fixture
async def app(db, world):
    """The app, started, on the pool of the test."""
    app = create_app(db)
    started, stop = asyncio.Event(), asyncio.Event()

    async def live():  # one task for the start and the stop: MCP needs that, and pytest uses two
        async with app.router.lifespan_context(app):
            started.set()
            await stop.wait()

    task = asyncio.create_task(live())
    await asyncio.wait([task, asyncio.create_task(started.wait())], return_when=asyncio.FIRST_COMPLETED)
    yield app
    stop.set()
    await task


@pytest.fixture
async def client(app):
    """An HTTP client with no sign-in. Use `headers=world.headers[...]` for a key, or `signed_in` for a person."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ORIGIN) as client:
        yield client


@pytest.fixture
def signed_in(world):
    """`await signed_in("editor")` gives the headers of a signed-in person: the cookie, and the origin of the page."""

    async def make(name: str) -> dict[str, str]:
        token = f"session-{name}-{uuid4()}"
        user = world.callers[name].user_id
        await world.db.execute(
            "INSERT INTO sessions (token_hash, user_id, password_mark, expires_at)"
            " VALUES ($1, $2, $3, now() + interval '1 day')",
            token_hash(token), user, password_mark(world.callers[name].is_admin, None),
        )  # fmt: skip
        return {"Cookie": f"{COOKIE}={token}", "Origin": ORIGIN}

    return make


@pytest.fixture
def tools(app, world):
    """`async with tools("editor_key") as client`: an MCP client with that key, over HTTP into the app."""

    def factory(headers=None, timeout=None, auth=None, **_):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ORIGIN, headers=headers, auth=auth)

    def make(name: str) -> Client:
        return Client(
            StreamableHttpTransport(f"{ORIGIN}/mcp", headers=world.headers[name], httpx_client_factory=factory)
        )

    return make
