"""The themes and the points of a run, and the edits of people. The answer of the model stays beside each edit."""

from __future__ import annotations

from uuid import UUID

from clustering_service.access import Caller
from clustering_service.db import Db


async def get_themes(db: Db, who: Caller, run_id: UUID) -> list[dict]:
    """[{id, label, model_label, description, count, fit}], the largest first. OTHER has the id None."""
    raise NotImplementedError


async def get_points(
    db: Db, who: Caller, run_id: UUID, *, theme: str | None = None, cursor: int | None = None, limit: int = 100
) -> dict:
    """{points: [{position, item_id, text, kind, quote, theme_id, model_theme_id, fit}], next}.
    `theme`: the id of a theme, or "other"."""
    raise NotImplementedError


async def edit_theme(
    db: Db, who: Caller, theme_id: int, *, label: str | None = None, description: str | None = None
) -> dict:
    """`conflict` when another theme of the run has this label."""
    raise NotImplementedError


async def merge_themes(db: Db, who: Caller, theme_id: int, *, into: int) -> dict:
    """Move all the points of a theme into another theme of the same run. Gives the other theme."""
    raise NotImplementedError


async def move_point(db: Db, who: Caller, run_id: UUID, position: int, *, theme_id: int | None) -> dict:
    """None is OTHER."""
    raise NotImplementedError
