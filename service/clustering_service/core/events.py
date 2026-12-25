"""What happened in a project, for people and for agents that poll."""

from __future__ import annotations

from uuid import UUID

from clustering_service.access import Caller, add_event, allow
from clustering_service.db import Db, plain

__all__ = ["add_event", "list_events"]


async def list_events(db: Db, who: Caller, project_id: UUID, *, after: int = 0, limit: int = 100) -> dict:
    """{events: [{id, kind, by, run_id, data, created_at}], next}: the oldest first. Send `next` back as `after`."""
    await allow(db, who, project_id, "viewer")
    rows = await db.fetch(
        "SELECT e.id, e.kind, coalesce(u.name, k.name) AS by, e.run_id, e.data, e.created_at FROM events e"
        " LEFT JOIN users u ON u.id = e.user_id LEFT JOIN api_keys k ON k.id = e.api_key_id"
        " WHERE e.project_id = $1 AND e.id > $2 ORDER BY e.id LIMIT $3",
        project_id, after, max(1, min(limit, 500)),
    )  # fmt: skip
    return {"events": [plain(r) for r in rows], "next": rows[-1]["id"] if rows else after}
