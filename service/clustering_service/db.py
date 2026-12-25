"""The pool of connections, and the migrations."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from importlib.resources import files
from uuid import UUID

import asyncpg

type Db = asyncpg.Pool | asyncpg.Connection

_LOCK = 7_260_142  # any number that only this service uses


async def _codecs(conn: asyncpg.Connection) -> None:
    await conn.set_type_codec("jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


async def connect(url: str, max_size: int = 10) -> asyncpg.Pool:
    """A pool that reads and writes jsonb as Python values."""
    return await asyncpg.create_pool(url, min_size=1, max_size=max_size, init=_codecs)


def _plain(value: object) -> object:
    match value:
        case UUID():
            return str(value)
        case datetime():
            return value.isoformat()
        case Decimal():
            return float(value)
    return value


def plain(row: asyncpg.Record, *leave_out: str) -> dict:
    """A row as plain JSON types: ids as strings, times as ISO text, money as numbers."""
    return {key: _plain(value) for key, value in row.items() if key not in leave_out}


def clean(text: str) -> str:
    """The text without the few characters that Postgres cannot hold."""
    return text.replace("\0", "").encode("utf-8", "replace").decode()


async def migrate(url: str) -> list[str]:
    """Run each new file of `migrations/`, in order, and return their names. Two processes can call it at once."""
    conn = await asyncpg.connect(url)
    try:
        await conn.execute("SELECT pg_advisory_lock($1)", _LOCK)
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS migrations (name text PRIMARY KEY, at timestamptz DEFAULT now())"
        )
        done = {row["name"] for row in await conn.fetch("SELECT name FROM migrations")}
        folder = files("clustering_service").joinpath("migrations")
        new = sorted(
            (f for f in folder.iterdir() if f.name.endswith(".sql") and f.name not in done), key=lambda f: f.name
        )
        for file in new:
            async with conn.transaction():
                await conn.execute(file.read_text(encoding="utf-8"))
                await conn.execute("INSERT INTO migrations (name) VALUES ($1)", file.name)
        return [f.name for f in new]
    finally:
        await conn.close()  # gives back the lock too
