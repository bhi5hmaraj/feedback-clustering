"""The raw texts of a project, one by one, and the notes on them."""

from __future__ import annotations

from uuid import UUID

import asyncpg

from clustering_service.access import Caller, Refused, add_event, allow, not_found
from clustering_service.db import Db, clean, plain

MAX_NOTE = 10_000
MAX_PAGE = 200

_NOTE = (
    "SELECT n.item_id, n.text, n.updated_at AS updated, coalesce(u.name, k.name) AS by FROM notes n"
    " LEFT JOIN users u ON u.id = n.user_id LEFT JOIN api_keys k ON k.id = n.api_key_id"
)


async def notes_of(db: Db, item_ids: list[int]) -> dict[int, dict]:
    """The notes on these texts: item id -> {text, updated, by}."""
    rows = await db.fetch(f"{_NOTE} WHERE n.item_id = ANY($1::bigint[])", item_ids)
    return {row["item_id"]: plain(row, "item_id") for row in rows}


async def search_items(
    db: Db, who: Caller, project_id: UUID, *,
    q: str = "", dataset: UUID | None = None, has_note: bool | None = None, meta: dict[str, str] | None = None,
    cursor: int | None = None, limit: int = 50,
) -> dict:  # fmt: skip
    """{items: [{id, dataset_id, external_id, text, metadata, note}], next}. note: {text, updated, by} or None.

    `q` takes words, "phrases" and -words. `next` is the cursor of the next page, or None at the end.
    """
    await allow(db, who, project_id, "viewer")
    limit = max(1, min(limit, MAX_PAGE))
    rows = await db.fetch(
        "SELECT i.id, i.dataset_id, i.external_id, i.text, i.metadata FROM items i"
        " CROSS JOIN websearch_to_tsquery('simple', $2) AS query"
        " WHERE i.project_id = $1 AND (numnode(query) = 0 OR i.search @@ query)"
        " AND ($3::uuid IS NULL OR i.dataset_id = $3) AND i.metadata @> $4 AND i.id > $5"
        " AND ($6::bool IS NULL OR EXISTS (SELECT 1 FROM notes n WHERE n.item_id = i.id) = $6)"
        " ORDER BY i.id LIMIT $7",
        project_id, clean(q), dataset, {clean(k): clean(v) for k, v in (meta or {}).items()}, cursor or 0, has_note,
        limit + 1,
    )  # fmt: skip
    page = rows[:limit]
    notes = await notes_of(db, [r["id"] for r in page])
    return {
        "items": [plain(r) | {"note": notes.get(r["id"])} for r in page],
        "next": page[-1]["id"] if len(rows) > limit else None,
    }


async def _note(db: asyncpg.Connection, item_id: int) -> dict | None:
    return (await notes_of(db, [item_id])).get(item_id)


async def write_note(db: Db, who: Caller, item_id: int, *, text: str, seen: str | None = None) -> dict | None:
    """Write the one note of a text. An empty text removes it (None).

    `seen` is the `updated` that the writer read, or None for no note. When it is old, raise Refused("conflict") with
    the other note in `data`.
    """
    project_id = await db.fetchval("SELECT project_id FROM items WHERE id = $1", item_id)
    if project_id is None:
        raise not_found()
    await allow(db, who, project_id, "editor")
    text = clean(text)
    if len(text) > MAX_NOTE:
        raise Refused("invalid", f"A note can have {MAX_NOTE:,} characters at most.")
    async with db.acquire() as conn, conn.transaction():
        if await conn.fetchval("SELECT 1 FROM items WHERE id = $1 FOR NO KEY UPDATE", item_id) is None:
            raise not_found()  # another person deleted the dataset
        there = await _note(conn, item_id)
        if (there and there["updated"]) != seen:
            raise Refused("conflict", "Another person changed this note after you read it.", there)
        if text.strip() == "":
            if there:
                await conn.execute("DELETE FROM notes WHERE item_id = $1", item_id)
                await add_event(conn, who, project_id, "note_removed", item_id=item_id)
            return None
        await conn.execute(
            "INSERT INTO notes (item_id, text, updated_at, user_id, api_key_id) VALUES ($1, $2, clock_timestamp(), $3, $4)"
            " ON CONFLICT (item_id) DO UPDATE SET text = excluded.text, updated_at = excluded.updated_at,"
            " user_id = excluded.user_id, api_key_id = excluded.api_key_id",
            item_id, text, who.user_id, who.key_id,
        )  # fmt: skip
        await add_event(conn, who, project_id, "note_written", item_id=item_id)
        return await _note(conn, item_id)
