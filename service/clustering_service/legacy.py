"""Brings in the runs and the notes of the old single viewer."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import UUID

import asyncpg
from feedback_clustering.cluster_core import OTHER
from feedback_clustering.notes import entry_key, raw_entries

from clustering_service.access import Caller, Refused, add_event, one_line
from clustering_service.core.datasets import insert_items


def _external_id(entry: dict) -> str:
    # The old id is only the number of a row in one file, so two files can give two texts the same one.
    facts = json.dumps([entry["id"], entry["text"], entry["metadata"]], sort_keys=True)
    return f"{entry['id']}-{hashlib.sha256(facts.encode()).hexdigest()[:16]}"


def _read_notes(file: Path) -> dict[str, tuple[str, str]]:
    """key -> (text, updated). Opens the file only to read."""
    with closing(sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True)) as db:
        return {key: (text, updated) for key, text, updated in db.execute("SELECT key, text, updated FROM notes")}


async def import_runs(db: asyncpg.Pool, folder: Path, *, notes: Path | None = None, project: str) -> dict:
    """Make one project from the files of a RunStore. Gives how many of each thing it made; 0 the second time.

    It reads the old files and never changes them. A run that did not end comes in as failed.
    """
    name = one_line(project, "the name of the project", 200)
    records = sorted((json.loads(p.read_text("utf-8")) for p in folder.glob("*.json")), key=lambda r: r["started"])
    if not records:
        raise Refused("invalid", "This folder has no run files.")
    old_notes = _read_notes(notes) if notes else {}
    entries = {
        _external_id(e): e for r in records for e in raw_entries(r) if isinstance(e["text"], str) and e["text"].strip()
    }

    async with db.acquire() as conn, conn.transaction():
        admin = await conn.fetchval("SELECT id FROM users WHERE is_admin")
        if admin is None:
            raise Refused("invalid", "Set APP_USER first: the admin owns the project.")
        project_id = await conn.fetchval(
            "INSERT INTO projects (name, import_key) VALUES ($1, $1) ON CONFLICT (import_key) DO NOTHING RETURNING id",
            name,
        )
        if project_id is None:
            return {"runs": 0, "texts": 0, "notes": 0}
        await conn.execute(
            "INSERT INTO project_members (project_id, user_id, role) VALUES ($1, $2, 'owner')", project_id, admin
        )
        dataset_id = await conn.fetchval(
            "INSERT INTO datasets (project_id, name) VALUES ($1, 'Imported texts') RETURNING id", project_id
        )
        rows = [(key, e["text"], e["metadata"]) for key, e in entries.items()]
        await insert_items(conn, project_id, dataset_id, rows)
        ids = dict(await conn.fetch("SELECT external_id, id FROM items WHERE dataset_id = $1", dataset_id))
        written = [
            (ids[key], old_notes[k][0], datetime.fromisoformat(old_notes[k][1]), admin)
            for key, e in entries.items()
            if (k := entry_key(e)) in old_notes
        ]
        await conn.executemany(
            "INSERT INTO notes (item_id, text, updated_at, user_id) VALUES ($1, $2, $3, $4)", written
        )
        for record in records:
            await _insert_run(conn, project_id, admin, record, ids)
        made = {"runs": len(records), "texts": len(entries), "notes": len(written)}
        await add_event(conn, Caller(user_id=admin), project_id, "runs_imported", **made)
        return made


def _error(record: dict) -> str:
    # Only the type of the old error: its message can hold a text.
    return f"The run failed: {error.split(':')[0]}." if (error := record.get("error")) else "The run did not end."


async def _insert_run(db: asyncpg.Connection, project_id: UUID, admin: UUID, record: dict, ids: dict[str, int]) -> None:
    done = record["status"] == "done"
    item_of = {str(e["id"]): ids[key] for e in raw_entries(record) if (key := _external_id(e)) in ids}
    config = record["config"] | {
        "assign_model": record["config"]["model"],
        "split": "originals" in record,
        "kind": None,
    }
    updated = datetime.fromisoformat(record["updated"])
    run_id = await db.fetchval(
        "INSERT INTO runs (project_id, name, config, item_ids, entry_ids, inputs_hash, status, steps, examples, error,"
        " seconds, limit_usd, created_by, created_at, updated_at, finished_at)"
        " VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, 0, $12, $13, $14, $14) RETURNING id",
        project_id, record["name"], config, list(item_of.values()), [int(i) for i in item_of],
        record.get("inputs_hash"), "done" if done else "failed", record["steps"], record["examples"],
        None if done else _error(record), record.get("seconds"), admin,
        datetime.fromisoformat(record["started"]), updated,
    )  # fmt: skip
    if not done:
        return
    themes = {OTHER: None}
    for theme in record["results"]["themes"]:
        if theme["label"] != OTHER:
            themes[theme["label"]] = await db.fetchval(
                "INSERT INTO themes (run_id, label, model_label, description) VALUES ($1, $2, $2, $3) RETURNING id",
                run_id, theme["label"], theme["description"],
            )  # fmt: skip
    points = []
    for position, (item, given) in enumerate(zip(record["items"], record["results"]["assignments"], strict=True)):
        # Only a point knows the text that it came from. With no split, the item is the text.
        facts = item["metadata"] if config["split"] else {"original_id": str(item["id"])}
        points.append(
            (run_id, position, item_of[facts["original_id"]], item["text"], facts.get("kind"), facts.get("quote"),
             themes[given["theme"]], given["fit"], given["dist"])
        )  # fmt: skip
    await db.executemany(
        "INSERT INTO run_items (run_id, position, item_id, text, kind, quote, model_theme_id, theme_id, fit, dist)"
        " VALUES ($1, $2, $3, $4, $5, $6, $7, $7, $8, $9)",
        points,
    )
