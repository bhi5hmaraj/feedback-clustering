"""Runs saved as JSON files, one for each run, with the raw texts and what happened at each step.

`record_run` is `run_clustering` with a recorder on its ports, so a run can be watched
while it works and read after it. `RunStore` writes the record to a file.
The viewer reads these files through `server.py`.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from feedback_clustering.cluster_core import AssignmentSchema, PointsSchema
from feedback_clustering.cluster_pipeline import (
    ClusterConfig,
    ClusterItem,
    ClusterResult,
    Enricher,
    FetchFn,
    run_clustering,
    with_provider_model,
)
from feedback_clustering.cluster_strategies import EmbedFn
from feedback_clustering.llm import LlmFn

WriteFn = Callable[[dict], Awaitable[None]]  # saves the record of a run as it is now

_BIG_KEYS = ("items", "originals", "results", "examples")  # left out of the list of runs
_WRITE_EVERY = 1.0  # seconds between two writes while the LLM calls run


class RunStore:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def runs(self) -> list[dict]:
        """Every run, newest first, without its texts and results."""
        records = [json.loads(path.read_text()) for path in self.folder.glob("*.json")]
        records.sort(key=lambda r: r["started"], reverse=True)
        return [{k: v for k, v in r.items() if k not in _BIG_KEYS} | {"split": "originals" in r} for r in records]

    def get(self, run_id: str) -> dict:
        """One whole run. Raise KeyError when there is none."""
        path = self.folder / f"{run_id}.json"
        if not re.fullmatch(r"[\w-]+", run_id) or not path.exists():
            raise KeyError(run_id)
        return json.loads(path.read_text())

    async def run(
        self,
        config: ClusterConfig,
        *,
        fetch: FetchFn,
        embed: EmbedFn,
        llm: LlmFn,
        enrich: Enricher | None = None,
        name: str = "",
    ) -> ClusterResult:
        """`run_clustering`, saved step by step. A run that fails is saved with its error."""

        async def write(record: dict) -> None:
            self._write(record)

        return await record_run(config, fetch=fetch, embed=embed, llm=llm, write=write, enrich=enrich, name=name)

    def save(self, config: ClusterConfig, items: list[ClusterItem], result: ClusterResult, name: str = "") -> str:
        """Save a run that was made without the store, and return its id. It has no steps."""
        record = _new_record(config, name)
        record["items"] = [asdict(item) for item in items]
        _finish(record, result)
        self._write(record)
        return record["id"]

    def _write(self, record: dict) -> None:
        record["updated"] = datetime.now(UTC).isoformat()
        self.folder.mkdir(parents=True, exist_ok=True)
        # Rename at the end, so that a reader never sees half a file.
        with tempfile.NamedTemporaryFile("w", dir=self.folder, suffix=".part", delete=False, encoding="utf-8") as part:
            json.dump(record, part, ensure_ascii=False)
        os.replace(part.name, self.folder / f"{record['id']}.json")


async def record_run(
    config: ClusterConfig,
    *,
    fetch: FetchFn,
    embed: EmbedFn,
    llm: LlmFn,
    write: WriteFn,
    enrich: Enricher | None = None,
    name: str = "",
) -> ClusterResult:
    """`run_clustering` with a recorder on its ports. It calls `write` at each step, at most once a second between
    the steps, and at the end. `write` gets the same record each time, so it must read it before its first `await`."""
    config = with_provider_model(config, llm)  # the recorder below hides the provider
    record = _new_record(config, name)
    began = last_write = time.monotonic()

    async def recorded_fetch(selector: dict) -> list[ClusterItem]:
        items = await fetch(selector)
        record["items"] = [asdict(item) for item in items]
        return items

    async def recorded_enrich(items: list[ClusterItem], llm: LlmFn) -> list[ClusterItem]:
        assert enrich is not None
        made = await enrich(items, llm)
        record["originals"], record["items"] = record["items"], [asdict(item) for item in made]
        return made

    async def recorded_llm(prompt: str, schema: type[BaseModel] | None = None) -> str:
        nonlocal last_write
        reply = await llm(prompt, schema)
        step = record["steps"][-1]
        step["llm_calls"] += 1
        # The many calls that split or assign texts have their answers in the results: keep one as an example.
        kind = schema.__name__ if schema else ""
        if schema not in (AssignmentSchema, PointsSchema) or all(e["schema"] != kind for e in record["examples"]):
            record["examples"].append({"stage": step["stage"], "schema": kind, "prompt": prompt, "reply": reply})
        if time.monotonic() - last_write > _WRITE_EVERY:
            last_write = time.monotonic()  # before the write: other calls end while it works
            await write(record)
        return reply

    async def on_stage(stage: str) -> None:
        record["steps"].append({"stage": str(stage), "at_seconds": round(time.monotonic() - began, 1), "llm_calls": 0})
        await write(record)

    if enrich is not None:
        recorded_enrich.key = enrich.key  # type: ignore[attr-defined]
    try:
        result = await run_clustering(
            config,
            fetch=recorded_fetch,
            embed=embed,
            llm=recorded_llm,
            enrich=recorded_enrich if enrich else None,  # type: ignore[arg-type]
            on_stage=on_stage,
        )
    except BaseException as e:  # a cancelled run must not look like one that still works
        record.update(status="failed", error=f"{type(e).__name__}: {e}")
        await write(record)
        raise
    record["seconds"] = round(time.monotonic() - began, 1)
    _finish(record, result)
    await write(record)
    return result


def _new_record(config: ClusterConfig, name: str) -> dict:
    now = datetime.now(UTC)
    return {
        "id": f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}",
        "name": name or config.source or config.domain or "Untitled run",
        "status": "running",
        "started": now.isoformat(),
        "config": asdict(config),
        "steps": [],
        "examples": [],
        "items": [],
    }


def _finish(record: dict, result: ClusterResult) -> None:
    record.update(status="done", inputs_hash=result.inputs_hash, summary=result.summary, results=result.to_results())
