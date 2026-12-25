"""The themes and the points of a run, and the edits of people. The answer of the model stays beside each edit."""

from __future__ import annotations

from uuid import UUID

import asyncpg
from feedback_clustering.cluster_core import OTHER

from clustering_service.access import Caller, Refused, not_found
from clustering_service.core.events import add_event
from clustering_service.core.runs import project_of
from clustering_service.db import Db

MAX_LABEL = 200
MAX_DESCRIPTION = 2_000


async def get_themes(db: Db, who: Caller, run_id: UUID) -> list[dict]:
    """[{id, label, model_label, description, count, fit}], the largest first. OTHER has the id None."""
    await project_of(db, who, run_id, "viewer")
    rows = await db.fetch(
        "SELECT t.id, t.label, t.model_label, t.description, count(i.run_id) AS count, avg(i.fit) AS fit"
        " FROM themes t LEFT JOIN run_items i ON i.run_id = t.run_id AND i.theme_id = t.id"
        " WHERE t.run_id = $1 AND t.merged_into IS NULL GROUP BY t.id"
        " UNION ALL SELECT NULL, $2, $2, '', count(*), avg(fit) FROM run_items"
        " WHERE run_id = $1 AND theme_id IS NULL HAVING count(*) > 0 ORDER BY count DESC, id",
        run_id, OTHER,
    )  # fmt: skip
    return [dict(r) | {"fit": None if r["fit"] is None else round(r["fit"], 2)} for r in rows]


def _point(row: asyncpg.Record) -> dict:
    return dict(row) | {"fit": round(row["fit"], 3)}


_POINT = "position, item_id, text, kind, quote, theme_id, model_theme_id, fit"


async def get_points(
    db: Db, who: Caller, run_id: UUID, *, theme: str | None = None, cursor: int | None = None, limit: int = 100
) -> dict:
    """{points: [{position, item_id, text, kind, quote, theme_id, model_theme_id, fit}], next}.
    `theme`: the id of a theme, or "other"."""
    await project_of(db, who, run_id, "viewer")
    theme_id = None
    if theme not in (None, "other"):
        try:
            theme_id = int(theme)
        except ValueError:
            raise Refused("invalid", "theme: give the id of a theme, or other.") from None
    limit = max(1, min(limit, 500))
    rows = await db.fetch(
        f"SELECT {_POINT} FROM run_items WHERE run_id = $1 AND position > $2"
        " AND ($3::text IS NULL OR theme_id IS NOT DISTINCT FROM $4::bigint) ORDER BY position LIMIT $5",
        run_id, -1 if cursor is None else cursor, theme, theme_id, limit + 1,
    )  # fmt: skip
    points = [_point(r) for r in rows[:limit]]
    return {"points": points, "next": points[-1]["position"] if len(rows) > limit else None}


async def _theme(db: Db, who: Caller, theme_id: int, need: str) -> tuple[UUID, UUID]:
    """(project, run) of a theme."""
    run_id = await db.fetchval("SELECT run_id FROM themes WHERE id = $1", theme_id)
    if run_id is None:
        raise not_found()
    return await project_of(db, who, run_id, need), run_id


async def _lock(conn: asyncpg.Connection, run_id: UUID, *theme_ids: int) -> None:
    """One edit of a run at a time. The themes must be in this run, and not merged."""
    await conn.execute("SELECT 1 FROM runs WHERE id = $1 FOR UPDATE", run_id)
    there = await conn.fetchval(
        "SELECT count(*) FROM themes WHERE run_id = $1 AND id = ANY($2) AND merged_into IS NULL", run_id, theme_ids
    )
    if there != len(theme_ids):
        raise Refused("not_found", "This theme is not in the run. It may have been merged.")


async def _get(db: Db, who: Caller, run_id: UUID, theme_id: int) -> dict:
    return next(t for t in await get_themes(db, who, run_id) if t["id"] == theme_id)


async def edit_theme(
    db: Db, who: Caller, theme_id: int, *, label: str | None = None, description: str | None = None
) -> dict:
    """`conflict` when another theme of the run has this label."""
    project_id, run_id = await _theme(db, who, theme_id, "editor")
    if label is not None:
        label = label.strip()
        if not label or len(label) > MAX_LABEL or label.upper() == OTHER:
            raise Refused("invalid", f"label: give a name of 1 to {MAX_LABEL} characters that is not {OTHER}.")
    if description is not None and len(description) > MAX_DESCRIPTION:
        raise Refused("invalid", f"description: {MAX_DESCRIPTION:,} characters at most.")
    async with db.acquire() as conn, conn.transaction():
        await _lock(conn, run_id, theme_id)
        if await conn.fetchval(
            "SELECT 1 FROM themes WHERE run_id = $1 AND id <> $2 AND label = $3 AND merged_into IS NULL",
            run_id, theme_id, label,
        ):  # fmt: skip
            raise Refused("conflict", "Another theme has this name. Merge the two themes instead.")
        await conn.execute(
            "UPDATE themes SET label = coalesce($2, label), description = coalesce($3, description) WHERE id = $1",
            theme_id, label, description,
        )  # fmt: skip
        await add_event(conn, who, project_id, "theme.edited", run_id=run_id, theme=theme_id)
    return await _get(db, who, run_id, theme_id)


async def merge_themes(db: Db, who: Caller, theme_id: int, *, into: int) -> dict:
    """Move all the points of a theme into another theme of the same run. Gives the other theme."""
    project_id, run_id = await _theme(db, who, theme_id, "editor")
    if into == theme_id:
        raise Refused("invalid", "into: give another theme.")
    async with db.acquire() as conn, conn.transaction():
        await _lock(conn, run_id, theme_id, into)
        await conn.execute(
            "UPDATE run_items SET theme_id = $3 WHERE run_id = $1 AND theme_id = $2", run_id, theme_id, into
        )
        await conn.execute("UPDATE themes SET merged_into = $2 WHERE id = $1", theme_id, into)
        await add_event(conn, who, project_id, "theme.merged", run_id=run_id, theme=theme_id, into=into)
    return await _get(db, who, run_id, into)


async def move_point(db: Db, who: Caller, run_id: UUID, position: int, *, theme_id: int | None) -> dict:
    """None is OTHER."""
    project_id = await project_of(db, who, run_id, "editor")
    async with db.acquire() as conn, conn.transaction():
        await _lock(conn, run_id, *([] if theme_id is None else [theme_id]))
        row = await conn.fetchrow(
            f"UPDATE run_items SET theme_id = $3 WHERE run_id = $1 AND position = $2 RETURNING {_POINT}",
            run_id, position, theme_id,
        )  # fmt: skip
        if row is None:
            raise not_found()
        await add_event(conn, who, project_id, "point.moved", run_id=run_id, position=position, theme=theme_id)
    return _point(row)
