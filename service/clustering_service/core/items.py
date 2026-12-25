"""The raw texts of a project, one by one, and the notes on them."""

from __future__ import annotations

from uuid import UUID

from clustering_service.access import Caller
from clustering_service.db import Db


async def search_items(
    db: Db, who: Caller, project_id: UUID, *,
    q: str = "", dataset: UUID | None = None, has_note: bool | None = None, meta: dict[str, str] | None = None,
    cursor: int | None = None, limit: int = 50,
) -> dict:  # fmt: skip
    """{items: [{id, dataset_id, external_id, text, metadata, note}], next}. note: {text, updated, by} or None."""
    raise NotImplementedError


async def write_note(db: Db, who: Caller, item_id: int, *, text: str, seen: str | None = None) -> dict | None:
    """Write the one note of a text. An empty text removes it (None).

    `seen` is the `updated` that the writer read, or None for no note. When it is old, raise Refused("conflict") with
    the other note in `data`.
    """
    raise NotImplementedError
