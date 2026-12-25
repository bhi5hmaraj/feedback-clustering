"""Brings in the runs and the notes of the old single viewer."""

from __future__ import annotations

from pathlib import Path

import asyncpg


async def import_runs(db: asyncpg.Pool, folder: Path, *, notes: Path | None = None, project: str) -> dict:
    """Make one project from the files of a RunStore. Gives how many of each thing it made; 0 the second time."""
    raise NotImplementedError
