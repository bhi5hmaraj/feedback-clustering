"""The viewer for a public server: the same page and routes as `server.py`, behind a login.

    APP_USER=me APP_PASSWORD=... RUNS_DIR=/data uvicorn --factory feedback_clustering.web:app_from_env

Needs the `web` extra. It only reads runs. The browser asks for the login (HTTP Basic), so put it behind HTTPS.
"""

from __future__ import annotations

import os
import secrets
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from feedback_clustering.server import page
from feedback_clustering.store import RunStore

MIN_PASSWORD = 12


def app_from_env() -> FastAPI:
    return create_app(
        RunStore(os.environ.get("RUNS_DIR", "runs")),
        os.environ.get("APP_USER", ""),
        os.environ.get("APP_PASSWORD", ""),
    )


def create_app(store: RunStore, user: str, password: str) -> FastAPI:
    """Without a user, or with a short password, every page is locked."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # Browsers do not agree on how to send other letters, so such a login would never open.
    ready = bool(user) and len(password) >= MIN_PASSWORD and (user + password).isascii()

    def login(given: Annotated[HTTPBasicCredentials | None, Depends(HTTPBasic(auto_error=False))]) -> None:
        if not ready:
            raise HTTPException(503, f"Set APP_USER, and APP_PASSWORD with {MIN_PASSWORD} or more plain characters.")
        # Compare both parts each time, so that the time of the answer tells nothing.
        right = given is not None and (
            secrets.compare_digest(given.username.encode(), user.encode())
            & secrets.compare_digest(given.password.encode(), password.encode())
        )
        if not right:
            raise HTTPException(401, "Wrong login.", {"WWW-Authenticate": 'Basic realm="Feedback themes"'})

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "X-Robots-Tag": "noindex",
            }
        )
        return response

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/", dependencies=[Depends(login)])
    def viewer() -> HTMLResponse:
        return HTMLResponse(page())

    @app.get("/api/runs", dependencies=[Depends(login)])
    def runs() -> list[dict]:
        return store.runs()

    @app.get("/api/runs/{run_id}", dependencies=[Depends(login)])
    def run(run_id: str) -> dict:
        try:
            return store.get(run_id)
        except KeyError:
            raise HTTPException(404, "Not found.") from None

    return app
