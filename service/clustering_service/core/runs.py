"""Runs: estimate, start, watch, cancel, export, and the format that the viewer reads."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clustering_service.access import Caller
from clustering_service.db import Db

MAX_RUN_TEXTS = 20_000


class RunConfig(BaseModel):
    """The options of a run, as `runs.config` holds them."""

    model_config = ConfigDict(extra="forbid")

    model: str  # a name from MODELS
    assign_model: str | None = None  # None: the same as `model`. Stored filled in.
    domain: str = Field("", max_length=500)
    k: int = Field(12, ge=2, le=40)
    steer: str | None = Field(None, max_length=2000)
    strategy: Literal["induce_assign", "kmeans_name"] = "induce_assign"
    split: bool = False
    kind: Literal["praise", "complaint", "request"] | None = None
    rollup_key: str | None = Field(None, max_length=200)
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _kind_needs_split(self) -> RunConfig:
        if self.kind and not self.split:
            raise ValueError("kind works only with split")
        return self


async def estimate_run(
    db: Db, who: Caller, project_id: UUID, *, datasets: list[UUID], config: dict, filter: dict[str, str] | None = None
) -> dict:
    """{texts, llm_calls, cost_usd}: about what the run needs."""
    raise NotImplementedError


async def start_run(
    db: Db, who: Caller, project_id: UUID, *,
    datasets: list[UUID], config: dict, limit_usd: float, name: str = "", filter: dict[str, str] | None = None,
    idempotency_key: str | None = None,
) -> dict:  # fmt: skip
    """Put a run in the queue and answer at once with get_run()."""
    raise NotImplementedError


async def list_runs(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """The newest first, each as in get_run()."""
    raise NotImplementedError


async def get_run(db: Db, who: Caller, run_id: UUID) -> dict:
    """{id, project_id, name, status, config, texts, steps, error, seconds, limit_usd, cost_usd, created_at,
    finished_at}. No text of a user and no example."""
    raise NotImplementedError


async def rename_run(db: Db, who: Caller, run_id: UUID, *, name: str) -> dict:
    raise NotImplementedError


async def delete_run(db: Db, who: Caller, run_id: UUID) -> dict:
    raise NotImplementedError


async def cancel_run(db: Db, who: Caller, run_id: UUID) -> dict:
    """Set the status to cancelled at once. The worker sees it before its next call. `conflict` when it has ended."""
    raise NotImplementedError


async def export_run(
    db: Db, who: Caller, run_id: UUID, *, format: Literal["csv", "json", "html"]
) -> tuple[str, str, str]:
    """(file name, media type, body)"""
    raise NotImplementedError


# The format of RunStore, for the viewer.


async def run_records(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """As RunStore.runs(): no texts and no results, with `split`."""
    raise NotImplementedError


async def run_record(db: Db, who: Caller, project_id: UUID, run_id: UUID) -> dict:
    """As RunStore.get(), and also `notes` {entry id: {text, updated}}, `edit` (an editor can change things) and
    `theme_ids` {label: id}. The position of `items[i]` is `i`. An entry is one of `originals`, or of `items` when the
    run has no `originals`. A theme that was merged is not there."""
    raise NotImplementedError


async def write_entry_note(
    db: Db, who: Caller, project_id: UUID, run_id: UUID, entry_id: str, *, text: str, seen: str | None = None
) -> dict | None:
    """write_note() for an entry of run_record()."""
    raise NotImplementedError
