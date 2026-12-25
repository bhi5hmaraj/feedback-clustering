"""Sign-in, and the pages of the web app."""

from __future__ import annotations

from html import escape
from importlib.resources import files
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Form, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse

from clustering_service import access
from clustering_service.access import COOKIE, SESSION_DAYS, Refused
from clustering_service.core import projects
from clustering_service.http import Database, check_origin, find_caller
from feedback_clustering.server import page as viewer_page

router = APIRouter()

_SIGN_OUT = '<form method="post" action="/logout"><button>Sign out</button></form>'
_OLD_INVITE = "This invite does not work. It was used or revoked, or it is older than 7 days. Ask for a new link."


def _read(package: str, name: str) -> str:
    return files(package).joinpath(name).read_text(encoding="utf-8")


def _pages(name: str) -> str:
    return _read("clustering_service", f"pages/{name}")


def _shell(title: str, body: str, slot: str = "", status: int = 200) -> HTMLResponse:
    """A page that looks like the viewer: it takes its style from there."""
    style = viewer_page().split("<style>")[1].split("</style>")[0]
    parts = {"/* viewer style */": style, "<!-- title -->": title, "<!-- project -->": slot}
    html = _pages("shell.html")
    for mark, part in (parts | {"<!-- account -->": _SIGN_OUT, "<!-- page -->": body}).items():
        html = html.replace(mark, part)
    return HTMLResponse(html, status)


def _slot(project: dict, here: str) -> str:
    """The project in the sidebar: its name and its pages."""
    links = {"./": "Runs", "data": "Data", "new": "New run", "settings": "Settings"}
    if project["role"] == "viewer":
        del links["new"]
    items = "".join(
        f'<li><a href="{to}"{" aria-current=true" if to == here else ""}>{name}</a></li>' for to, name in links.items()
    )
    return f'<a class="soft" href="/">‹ All projects</a><h2 class="cut">{escape(project["name"])}</h2><ul>{items}</ul>'


def _with_session(to: str, token: str) -> Response:
    response = RedirectResponse(to, 303)
    response.set_cookie(
        COOKIE, token, max_age=SESSION_DAYS * 24 * 3600, secure=True, httponly=True, samesite="lax", path="/"
    )
    return response


def _login_page(error: str = "", status: int = 200) -> HTMLResponse:
    return HTMLResponse(_read("feedback_clustering", "login.html").replace("<!-- error -->", escape(error)), status)


@router.get("/static/app.js")
async def script() -> Response:
    return Response(_pages("app.js"), media_type="text/javascript")


@router.get("/login")
async def login_page() -> Response:
    return _login_page()


@router.post("/login", dependencies=[Depends(check_origin)])
async def login(
    db: Database, name: Annotated[str, Form(alias="user")] = "", password: Annotated[str, Form()] = ""
) -> Response:
    try:
        return _with_session("/", await access.sign_in(db, name, password))
    except Refused as e:
        return _login_page(e.message, 429 if e.code == "limit" else 401)


@router.post("/logout", dependencies=[Depends(check_origin)])
async def logout(request: Request, db: Database) -> Response:
    await access.sign_out(db, request.cookies.get(COOKIE, ""))
    response = RedirectResponse("/login", 303)
    response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="lax")
    return response


async def _invite_page(request: Request, db: Database, token: str, error: str = "", status: int = 200) -> Response:
    head = _read("feedback_clustering", "login.html").split("<main>")[0].replace("Sign in", "Invite", 1)
    try:
        invite = await access.read_invite(db, token)
    except Refused:
        return HTMLResponse(f"{head}<main><p>{_OLD_INVITE}</p></main></body></html>", 404)
    join = ""
    if who := await find_caller(request):
        me = await access.me(db, who)
        join = f'<form method="post"><button name="how" value="me">Join as {escape(me["name"])}</button></form>'
    title = f"Join {escape(invite['project'])} as {escape(invite['role'])}"
    parts = {"<!-- title -->": title, "<!-- error -->": escape(error), "<!-- join -->": join}
    html = head + _pages("invite.html")
    for mark, part in parts.items():
        html = html.replace(mark, part)
    return HTMLResponse(html, status)


@router.get("/invite/{token}")
async def invite_page(request: Request, db: Database, token: str) -> Response:
    return await _invite_page(request, db, token)


@router.post("/invite/{token}", dependencies=[Depends(check_origin)])
async def accept(
    request: Request,
    db: Database,
    token: str,
    how: Annotated[Literal["new", "old", "me"], Form()],
    name: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
) -> Response:
    try:
        project = (await access.read_invite(db, token))["project_id"]
        if how == "new":
            return _with_session(f"/p/{project}/", await access.join(db, token, name=name, password=password))
        session = await access.sign_in(db, name, password) if how == "old" else request.cookies.get(COOKIE, "")
        if (who := await access.session_caller(db, session)) is None:
            return RedirectResponse(f"/invite/{token}", 303)
        await access.accept_invite(db, who, token)
        return _with_session(f"/p/{project}/", session)
    except Refused as e:
        return await _invite_page(request, db, token, e.message, 429 if e.code == "limit" else 422)


@router.get("/")
async def home(request: Request) -> Response:
    if await find_caller(request) is None:
        return RedirectResponse("/login", 303)
    return _shell("Projects", _pages("home.html"))


async def _project_page(request: Request, db: Database, project_id: UUID, here: str, title: str) -> Response:
    if (who := await find_caller(request)) is None:
        return RedirectResponse("/login", 303)
    try:
        project = await projects.get_project(db, who, project_id)
    except Refused as e:
        return _shell("Not found", f'<p>{escape(e.message)}</p><p><a href="/">All projects</a></p>', status=404)
    if here == "./":
        html = viewer_page().replace("<!-- project -->", _slot(project, here), 1)
        return HTMLResponse(html.replace("<!-- account -->", _SIGN_OUT, 1))
    if here == "new" and project["role"] == "viewer":
        return _shell(title, "<p>A viewer cannot start a run.</p>", _slot(project, here), 403)
    return _shell(title, _pages(f"{here}.html"), _slot(project, here))


@router.get("/p/{project_id}/")
async def viewer(request: Request, db: Database, project_id: UUID) -> Response:
    return await _project_page(request, db, project_id, "./", "Runs")


@router.get("/p/{project_id}/data")
async def data(request: Request, db: Database, project_id: UUID) -> Response:
    return await _project_page(request, db, project_id, "data", "Data")


@router.get("/p/{project_id}/new")
async def new_run(request: Request, db: Database, project_id: UUID) -> Response:
    return await _project_page(request, db, project_id, "new", "New run")


@router.get("/p/{project_id}/settings")
async def settings(request: Request, db: Database, project_id: UUID) -> Response:
    return await _project_page(request, db, project_id, "settings", "Settings")
