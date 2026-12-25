"""The viewer for a public server: the same page and routes as `server.py`, behind a login page.

    APP_USER=me APP_PASSWORD=... RUNS_DIR=/data NOTES_FILE=/data/notes.db uvicorn --factory feedback_clustering.web:app_from_env

Needs the `web` extra. It only reads runs. People can write notes on the raw entries when `NOTES_FILE` is set. Put it behind HTTPS. Run one process: the sessions are in its memory,
so a restart signs everyone out.
"""

from __future__ import annotations

import os
import secrets
import time
from importlib.resources import files
from typing import Annotated

from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from feedback_clustering.notes import Conflict, NoteStore, raw_entries
from feedback_clustering.server import page
from feedback_clustering.store import RunStore

MIN_PASSWORD = 12
SESSION_SECONDS = 7 * 24 * 3600
COOKIE = "__Host-session"  # a browser takes this name only with Secure, Path=/ and no Domain
_ERROR = "<!-- error -->"
_ACCOUNT = "<!-- account -->"
_SIGN_OUT = '<form method="post" action="/logout"><button>Sign out</button></form>'


class NoteIn(BaseModel):
    text: str = Field(max_length=10_000)
    seen: str | None = None


def app_from_env() -> FastAPI:
    notes = os.environ.get("NOTES_FILE")
    return create_app(
        RunStore(os.environ.get("RUNS_DIR", "runs")),
        os.environ.get("APP_USER", ""),
        os.environ.get("APP_PASSWORD", ""),
        NoteStore(notes) if notes else None,
    )


def create_app(store: RunStore, user: str, password: str, notes: NoteStore | None = None) -> FastAPI:
    """Without a user, or with a short password, every page is locked."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    sessions: dict[str, float] = {}  # token -> when it ends

    def is_set_up() -> None:
        if not user or len(password) < MIN_PASSWORD:
            raise HTTPException(503, f"Set APP_USER, and APP_PASSWORD with {MIN_PASSWORD} characters or more.")

    def signed_in(request: Request) -> bool:
        return sessions.get(request.cookies.get(COOKIE, ""), 0) > time.time()

    def session(request: Request) -> None:
        if not signed_in(request):
            raise HTTPException(401, "Sign in first.")

    def find(run_id: str) -> dict:
        try:
            return store.get(run_id)
        except KeyError:
            raise HTTPException(404, "Not found.") from None

    def login_page(error: str = "", status: int = 200) -> HTMLResponse:
        html = files("feedback_clustering").joinpath("login.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace(_ERROR, error), status)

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

    @app.get("/login", dependencies=[Depends(is_set_up)])
    def ask() -> HTMLResponse:
        return login_page()

    @app.post("/login", dependencies=[Depends(is_set_up)])
    def sign_in(
        given_user: Annotated[str, Form(alias="user")] = "", given: Annotated[str, Form(alias="password")] = ""
    ):
        # Compare both parts each time, so that the time of the answer tells nothing.
        right = secrets.compare_digest(given_user.encode(), user.encode()) & secrets.compare_digest(
            given.encode(), password.encode()
        )
        if not right:
            return login_page("Wrong user or password.", 401)
        now = time.time()
        for token in [t for t, end in sessions.items() if end <= now]:
            sessions.pop(token, None)
        token = secrets.token_urlsafe(32)
        sessions[token] = now + SESSION_SECONDS
        response = RedirectResponse("/", 303)
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, secure=True, httponly=True, samesite="strict")
        return response

    @app.post("/logout")
    def sign_out(request: Request) -> Response:
        sessions.pop(request.cookies.get(COOKIE, ""), None)
        response = RedirectResponse("/login", 303)
        response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
        return response

    @app.get("/", dependencies=[Depends(is_set_up)])
    def viewer(request: Request) -> Response:
        if not signed_in(request):
            return RedirectResponse("/login", 303)
        return HTMLResponse(page().replace(_ACCOUNT, _SIGN_OUT, 1))

    @app.get("/api/runs", dependencies=[Depends(is_set_up), Depends(session)])
    def runs() -> list[dict]:
        return store.runs()

    @app.get("/api/runs/{run_id}", dependencies=[Depends(is_set_up), Depends(session)])
    def run(run_id: str) -> dict:
        got = find(run_id)
        return got | {"notes": notes.of(got)} if notes else got

    @app.put("/api/runs/{run_id}/notes/{entry_id}", dependencies=[Depends(is_set_up), Depends(session)])
    def write_note(run_id: str, entry_id: str, note: NoteIn) -> Response:
        entry = next((e for e in raw_entries(find(run_id)) if str(e["id"]) == entry_id), None)
        if notes is None or entry is None:
            raise HTTPException(404, "Not found.")
        try:
            return JSONResponse(notes.save(entry, note.text, note.seen))
        except Conflict as conflict:
            return JSONResponse(conflict.note, 409)

    return app
