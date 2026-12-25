"""What happened in a project, for people and for agents that poll."""

from __future__ import annotations

from uuid import UUID

from clustering_service.access import Caller, allow
from clustering_service.db import Db


async def add_event(
    db: Db, who: Caller | None, project_id: UUID, kind: str, *, run_id: UUID | None = None, **data: object
) -> None:
    """Write one event. `data` holds ids, names and numbers, never a text. The worker has no caller."""
    who = who or Caller()
    await db.execute(
        "INSERT INTO events (project_id, kind, user_id, api_key_id, run_id, data) VALUES ($1, $2, $3, $4, $5, $6)",
        project_id, kind, who.user_id, who.key_id, run_id, data,
    )  # fmt: skip


async def list_events(db: Db, who: Caller, project_id: UUID, *, after: int = 0, limit: int = 100) -> dict:
    """{events: [{id, kind, by, run_id, data, created_at}], next}: the oldest first. Send `next` back as `after`."""
    await allow(db, who, project_id, "viewer")
    rows = await db.fetch(
        "SELECT e.id, e.kind, coalesce(u.name, k.name) AS by, e.run_id, e.data, e.created_at FROM events e"
        " LEFT JOIN users u ON u.id = e.user_id LEFT JOIN api_keys k ON k.id = e.api_key_id"
        " WHERE e.project_id = $1 AND e.id > $2 ORDER BY e.id LIMIT $3",
        project_id, after, max(1, min(limit, 500)),
    )  # fmt: skip
    events = [
        dict(r) | {"run_id": str(r["run_id"]) if r["run_id"] else None, "created_at": r["created_at"].isoformat()}
        for r in rows
    ]
    return {"events": events, "next": rows[-1]["id"] if rows else after}
