"""The viewer over a `RunStore`: two JSON routes and one page, with only the standard library."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit

from feedback_clustering.store import RunStore

_LOCAL = {"localhost", "127.0.0.1", "::1"}
_NO_DATA = '<script id="data" type="application/json">null</script>'


def page(runs: list[dict] | None = None) -> str:
    """The viewer page. With `runs` it holds their data and works as one file with no server."""
    html = files("feedback_clustering").joinpath("viewer.html").read_text(encoding="utf-8")
    if runs is None:
        return html
    data = json.dumps(runs, ensure_ascii=False).replace("<", "\\u003c")  # a text may hold "</script>"
    return html.replace(_NO_DATA, _NO_DATA.replace("null", data))


def make_server(store: RunStore, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """A read-only server. Call `serve_forever()` on it."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            # Another website must not reach a local server through a DNS name of its own.
            asked = urlsplit(f"//{self.headers.get('Host', '')}").hostname
            if host in _LOCAL and asked not in _LOCAL:
                return self._send(HTTPStatus.FORBIDDEN, "text/plain", "Open this page on localhost.")
            path = urlsplit(self.path).path
            if path == "/":
                return self._send(HTTPStatus.OK, "text/html", page())
            if path == "/api/runs":
                return self._json(store.runs())
            if path.startswith("/api/runs/"):
                try:
                    return self._json(store.get(path.removeprefix("/api/runs/")))
                except KeyError:
                    pass
            self._send(HTTPStatus.NOT_FOUND, "text/plain", "Not found.")

        def _json(self, value: object) -> None:
            self._send(HTTPStatus.OK, "application/json", json.dumps(value, ensure_ascii=False))

        def _send(self, status: HTTPStatus, kind: str, body: str) -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args: object) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler)
