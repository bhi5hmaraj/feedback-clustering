"""Datasets: the raw texts of a project."""

from __future__ import annotations

from uuid import UUID

from clustering_service.access import Caller
from clustering_service.db import Db

MAX_FILE = 20 * 1024 * 1024
MAX_TEXTS = 50_000
MAX_CHARS = 20_000
MAX_ADD = 500


async def preview_file(db: Db, who: Caller, project_id: UUID, *, filename: str, data: bytes) -> dict:
    """{columns: [name], rows: [first 5 rows], count}. Saves nothing."""
    raise NotImplementedError


async def create_dataset(
    db: Db, who: Caller, project_id: UUID, *,
    name: str, filename: str, data: bytes, text_column: str, id_column: str | None = None,
) -> dict:  # fmt: skip
    """A new dataset from a .csv, .json or .jsonl file: get_dataset() and {skipped} (rows with no text)."""
    raise NotImplementedError


async def list_datasets(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """[{id, project_id, name, texts, runs, metadata_keys: [name], created_at}], `runs`: the runs that a delete takes"""
    raise NotImplementedError


async def get_dataset(db: Db, who: Caller, dataset_id: UUID) -> dict:
    raise NotImplementedError


async def delete_dataset(db: Db, who: Caller, dataset_id: UUID) -> dict:
    """{deleted, runs}: the number of runs that went with it."""
    raise NotImplementedError


async def add_texts(db: Db, who: Caller, dataset_id: UUID, texts: list[dict]) -> dict:
    """`texts`: [{text, id?, metadata?}], 500 at most. {added, skipped}: the same id is skipped."""
    raise NotImplementedError
