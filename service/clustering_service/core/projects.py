"""Projects."""

from __future__ import annotations

from uuid import UUID

from clustering_service.access import Caller
from clustering_service.db import Db


async def list_projects(db: Db, who: Caller) -> list[dict]:
    """The projects of the caller: [{id, name, domain, role, created_at}]"""
    raise NotImplementedError


async def create_project(db: Db, who: Caller, *, name: str, domain: str = "") -> dict:
    """Only the admin, who becomes the owner."""
    raise NotImplementedError


async def get_project(db: Db, who: Caller, project_id: UUID) -> dict:
    """{id, name, domain, role, counts: {datasets, texts, runs, notes}, monthly_limit_usd, spent_this_month_usd}"""
    raise NotImplementedError


async def update_project(
    db: Db, who: Caller, project_id: UUID, *,
    name: str | None = None, domain: str | None = None, monthly_limit_usd: float | None = None,
) -> dict:  # fmt: skip
    """An owner changes the name and the domain. Only the admin, as an owner, changes the limit."""
    raise NotImplementedError


async def delete_project(db: Db, who: Caller, project_id: UUID) -> dict:
    raise NotImplementedError
