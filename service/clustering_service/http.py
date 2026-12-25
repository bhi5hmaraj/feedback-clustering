"""What REST, the viewer routes and the pages share: the caller of a request, the same-origin rule, and the errors."""

from __future__ import annotations

import logging
import traceback
from typing import Annotated
from urllib.parse import urlsplit

import asyncpg
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from clustering_service import access
from clustering_service.access import COOKIE, Caller, Refused

log = logging.getLogger(__name__)

STATUS = {"signed_out": 401, "not_found": 404, "forbidden": 403, "invalid": 422, "conflict": 409, "limit": 409}
MAX_BODY = 21 * 1024 * 1024  # a file of 20 MB, and the form around it. Nothing larger is read, also with no sign-in.
OUT_OF_RANGE = "One of the values is not possible, such as a number that is too large."
HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-Robots-Tag": "noindex",
}


def database(request: Request) -> asyncpg.Pool:
    return request.app.state.db


def same_origin(request: Request) -> bool:
    """True when a page of this service made the request."""
    if site := request.headers.get("sec-fetch-site"):
        return site == "same-origin"
    origin = request.headers.get("origin", "")
    return bool(origin) and urlsplit(origin).netloc == request.headers.get("host")


def check_origin(request: Request) -> None:
    """For each form or call that changes something with the cookie, and for the sign-in."""
    if request.method not in ("GET", "HEAD") and not same_origin(request):
        raise Refused("forbidden", "This request came from another site.")


async def find_caller(request: Request) -> Caller | None:
    """The person of the cookie or the key of the bearer token. A bad key never falls back to the cookie."""
    db = database(request)
    if header := request.headers.get("authorization"):
        kind, _, key = header.partition(" ")
        return await access.key_caller(db, key.strip()) if kind.lower() == "bearer" else None
    token = request.cookies.get(COOKIE)
    who = await access.session_caller(db, token) if token else None
    if who:
        check_origin(request)
    return who


async def need_caller(request: Request) -> Caller:
    who = await find_caller(request)
    if who is None:
        raise Refused("signed_out", "Sign in first, or send a project key.")
    return who


Database = Annotated[asyncpg.Pool, Depends(database)]
Who = Annotated[Caller, Depends(need_caller)]


def error(code: str, message: str, status: int, data: object | None = None) -> JSONResponse:
    body = {"code": code, "message": message} | ({"data": data} if data is not None else {})
    return JSONResponse({"error": body}, status)


async def http_error(_request: Request, e: HTTPException) -> JSONResponse:
    code = {404: "not_found", 401: "signed_out", 403: "forbidden"}.get(e.status_code, "invalid")
    return error(code, str(e.detail), e.status_code)


def log_error(e: Exception) -> None:
    """Where a bug is, without its message: that can hold a text of a user."""
    log.error("%s\n%s", type(e).__name__, "".join(traceback.format_tb(e.__traceback__)))


def install(app: FastAPI) -> None:
    """The errors as {"error": {"code", "message"}}, and the security headers on every answer."""

    @app.exception_handler(Refused)
    async def refused(_request: Request, e: Refused) -> JSONResponse:
        return error(e.code, e.message, STATUS[e.code], e.data)

    @app.exception_handler(asyncpg.DataError)
    async def out_of_range(_request: Request, _e: asyncpg.DataError) -> JSONResponse:
        return error("invalid", OUT_OF_RANGE, 422)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, e: RequestValidationError) -> JSONResponse:
        # Only the place and the rule: the input can hold a text of a user.
        what = "; ".join(f"{'.'.join(str(p) for p in x['loc'][1:]) or 'body'}: {x['msg']}" for x in e.errors())
        return error("invalid", what, 422)

    app.add_exception_handler(HTTPException, http_error)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        size, stream = request.headers.get("content-length", "0"), "transfer-encoding" in request.headers
        too_large = int(size) > MAX_BODY if size.isdigit() else True
        try:
            if too_large or (stream and request.url.path != "/mcp"):
                response = error("invalid", "Send at most 20 MB, with the header Content-Length.", 422)
            else:
                response = await call_next(request)
        except Exception as e:  # noqa: BLE001
            log_error(e)
            response = error("error", "Something went wrong on the server.", 500)
        response.headers.update(HEADERS)
        return response
