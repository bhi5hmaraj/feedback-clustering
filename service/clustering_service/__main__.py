"""Command line: `python -m clustering_service serve | worker | migrate | import-runs`. It reads DATABASE_URL."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
from pathlib import Path

import uvicorn

from clustering_service.access import ensure_admin
from clustering_service.app import create_app
from clustering_service.db import connect, migrate
from clustering_service.legacy import import_runs
from clustering_service.worker import work


async def serve(args: argparse.Namespace) -> None:
    """The web side, and a worker beside it unless `--no-worker`."""
    await migrate(args.database)
    db = await connect(args.database)
    # No access log: the path of an invite link is a secret.
    server = uvicorn.Server(
        uvicorn.Config(create_app(db), host=args.host, port=args.port, access_log=False, forwarded_allow_ips="*")
    )
    stop = asyncio.Event()
    worker = None if args.no_worker else asyncio.create_task(work(db, stop))
    if worker:  # a server whose worker died must stop too, so that the host starts it again

        def ended(_task: asyncio.Task) -> None:
            server.should_exit = True

        worker.add_done_callback(ended)
    try:
        await server.serve()
    finally:
        stop.set()
        if worker:
            await worker
        await db.close()


async def worker(args: argparse.Namespace) -> None:
    """Only the worker. The schema must be there."""
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(signum, stop.set)
    db = await connect(args.database)
    try:
        await work(db, stop)
    finally:
        await db.close()


async def migrate_only(args: argparse.Namespace) -> None:
    print("New migrations:", ", ".join(await migrate(args.database)) or "none")


async def bring_in(args: argparse.Namespace) -> None:
    await migrate(args.database)
    db = await connect(args.database)
    try:
        await ensure_admin(db)
        print(await import_runs(db, args.folder, notes=args.notes, project=args.project))
    finally:
        await db.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="clustering_service")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("serve", help="migrate, then the web app, REST, MCP and a worker in one process")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    p.add_argument("--no-worker", action="store_true", help="another process runs the worker")
    p.set_defaults(do=serve)

    p = commands.add_parser("worker", help="only the worker")
    p.set_defaults(do=worker)

    p = commands.add_parser("migrate", help="only the migrations")
    p.set_defaults(do=migrate_only)

    p = commands.add_parser("import-runs", help="bring in the runs and the notes of the old viewer, once")
    p.add_argument("folder", type=Path, help="the folder of the run files; it does not change")
    p.add_argument("--notes", type=Path, help="the SQLite file with the notes")
    p.add_argument("--project", required=True, help="the name of the new project; the admin owns it")
    p.set_defaults(do=bring_in)

    args = parser.parse_args(argv)
    if not (url := os.environ.get("DATABASE_URL")):
        parser.error("set DATABASE_URL, for example postgresql://localhost/themes")
    args.database = url
    asyncio.run(args.do(args))


if __name__ == "__main__":
    main()
