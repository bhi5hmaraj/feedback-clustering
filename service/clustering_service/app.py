"""The whole web side as one app: REST, the viewer routes, the pages and MCP."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from clustering_service import access, api, http, mcp, web
from clustering_service.db import connect


def create_app(db: asyncpg.Pool | None = None) -> FastAPI:
    """With no pool, the app opens one on DATABASE_URL when it starts. The schema must be there: see db.migrate()."""
    tools = mcp.build(lambda: app.state.db).http_app(path="/mcp", stateless_http=True, json_response=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = db or await connect(os.environ["DATABASE_URL"])
        try:
            await access.ensure_admin(app.state.db)
            async with tools.lifespan(app):
                yield
        finally:
            if db is None:
                await app.state.db.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    http.install(app)

    @app.get("/health")
    async def health(db: http.Database) -> dict:
        await db.fetchval("SELECT 1")
        return {"ok": True}

    app.include_router(api.router)
    app.include_router(web.router)
    tools.add_exception_handler(http.HTTPException, http.http_error)  # each path with no route ends there
    app.mount("/", tools)
    return app
