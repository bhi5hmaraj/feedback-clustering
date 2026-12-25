"""Projects."""

from __future__ import annotations

from uuid import UUID

from clustering_service.access import Caller, Refused, add_event, allow, one_line
from clustering_service.db import Db, plain

MAX_LIMIT_USD = 1_000_000


def dollars(value: float) -> float:
    """A limit in dollars, with cents. Raise `invalid` when it is no sum of money."""
    if not 0 <= value <= MAX_LIMIT_USD:  # also true for NaN
        raise Refused("invalid", f"The limit is a number of dollars from 0 to {MAX_LIMIT_USD:,}.")
    return round(value, 2)


async def spent_this_month(db: Db, project_id: UUID) -> float:
    """The dollars of the project in this calendar month, in UTC."""
    spent = await db.fetchval(
        "SELECT coalesce(sum(cost_usd), 0) FROM spend WHERE project_id = $1"
        " AND created_at >= date_trunc('month', now() AT TIME ZONE 'utc') AT TIME ZONE 'utc'",
        project_id,
    )
    return float(spent)


async def list_projects(db: Db, who: Caller) -> list[dict]:
    """The projects of the caller: [{id, name, domain, role, created_at}]"""
    if who.key_id is not None:
        rows = await db.fetch(
            "SELECT id, name, domain, $2::text AS role, created_at FROM projects WHERE id = $1",
            who.key_project, who.key_role,
        )  # fmt: skip
    else:
        rows = await db.fetch(
            "SELECT p.id, p.name, p.domain, m.role, p.created_at FROM projects p JOIN project_members m"
            " ON m.project_id = p.id WHERE m.user_id = $1 ORDER BY lower(p.name), p.created_at",
            who.user_id,
        )
    return [plain(r) for r in rows]


async def create_project(db: Db, who: Caller, *, name: str, domain: str = "") -> dict:
    """Only the admin, who becomes the owner."""
    if not who.is_admin:
        raise Refused("forbidden", "Only the admin can make a project.")
    name, domain = one_line(name, "the name", 200), one_line(domain, "the domain", 500, empty=True)
    async with db.acquire() as conn, conn.transaction():
        project_id = await conn.fetchval(
            "INSERT INTO projects (name, domain) VALUES ($1, $2) RETURNING id", name, domain
        )
        await conn.execute(
            "INSERT INTO project_members (project_id, user_id, role) VALUES ($1, $2, 'owner')", project_id, who.user_id
        )
        await add_event(conn, who, project_id, "project_made", name=name)
    return await get_project(db, who, project_id)


async def get_project(db: Db, who: Caller, project_id: UUID) -> dict:
    """{id, name, domain, role, counts: {datasets, items, runs, notes}, monthly_limit_usd, spent_this_month_usd,
    created_at}"""
    role = await allow(db, who, project_id, "viewer")
    row = await db.fetchrow(
        "SELECT id, name, domain, monthly_limit_usd, created_at FROM projects WHERE id = $1", project_id
    )
    counts = await db.fetchrow(
        "SELECT (SELECT count(*) FROM datasets WHERE project_id = $1) AS datasets,"
        " (SELECT count(*) FROM items WHERE project_id = $1) AS items,"
        " (SELECT count(*) FROM runs WHERE project_id = $1) AS runs,"
        " (SELECT count(*) FROM notes n JOIN items i ON i.id = n.item_id WHERE i.project_id = $1) AS notes",
        project_id,
    )
    spent = await spent_this_month(db, project_id)
    return plain(row) | {"role": role, "counts": dict(counts), "spent_this_month_usd": spent}


async def update_project(
    db: Db, who: Caller, project_id: UUID, *,
    name: str | None = None, domain: str | None = None, monthly_limit_usd: float | None = None,
) -> dict:  # fmt: skip
    """An owner changes the name and the domain. Only the admin, as an owner, changes the limit."""
    await allow(db, who, project_id, "owner")
    changes: dict[str, object] = {}
    if name is not None:
        changes["name"] = one_line(name, "the name", 200)
    if domain is not None:
        changes["domain"] = one_line(domain, "the domain", 500, empty=True)
    if monthly_limit_usd is not None:
        if not who.is_admin:
            raise Refused("forbidden", "Only the admin can change the limit: the runs spend the money of the admin.")
        changes["monthly_limit_usd"] = dollars(monthly_limit_usd)
    async with db.acquire() as conn, conn.transaction():
        await conn.execute(
            "UPDATE projects SET name = coalesce($2, name), domain = coalesce($3, domain),"
            " monthly_limit_usd = coalesce($4::float8::numeric, monthly_limit_usd) WHERE id = $1",
            project_id, changes.get("name"), changes.get("domain"), changes.get("monthly_limit_usd"),
        )  # fmt: skip
        await add_event(conn, who, project_id, "project_changed", **changes)
    return await get_project(db, who, project_id)


async def delete_project(db: Db, who: Caller, project_id: UUID) -> dict:
    await allow(db, who, project_id, "owner")
    await db.execute("DELETE FROM projects WHERE id = $1", project_id)
    return {"deleted": str(project_id)}
