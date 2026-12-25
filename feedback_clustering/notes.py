"""What people write about the raw entries, in one SQLite file."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


class Conflict(Exception):
    """The note changed after the writer read it. `note` is the one in the file, or None."""

    def __init__(self, note: dict | None) -> None:
        self.note = note


def entry_key(entry: dict) -> str:
    # Not the run: a new run over the same texts keeps their notes.
    return hashlib.sha256(json.dumps([str(entry["id"]), entry["text"]]).encode()).hexdigest()


def raw_entries(run: dict) -> list[dict]:
    """The texts as they came in: from before the split, if there was one."""
    return run.get("originals") or run.get("items") or []


class NoteStore:
    def __init__(self, file: str | Path) -> None:
        self.file = file  # its folder must exist, so that a missing disk stops the server and not the notes
        with self._open() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS notes (key TEXT PRIMARY KEY, text TEXT NOT NULL, updated TEXT NOT NULL)"
            )

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.file, timeout=10, isolation_level=None)
        try:
            yield db
        finally:
            db.close()

    def of(self, run: dict) -> dict[str, dict]:
        """The notes of a run: raw entry id -> its text and when it changed."""
        with self._open() as db:
            notes = {k: {"text": t, "updated": u} for k, t, u in db.execute("SELECT key, text, updated FROM notes")}
        return {str(e["id"]): notes[k] for e in raw_entries(run) if (k := entry_key(e)) in notes}

    def save(self, entry: dict, text: str, seen: str | None) -> dict | None:
        """Write the note of a raw entry. An empty text removes it. `seen` is the `updated` that the writer read."""
        key = entry_key(entry)
        with self._open() as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT text, updated FROM notes WHERE key = ?", (key,)).fetchone()
            if (row[1] if row else None) != seen:
                raise Conflict({"text": row[0], "updated": row[1]} if row else None)
            if not text.strip():
                db.execute("DELETE FROM notes WHERE key = ?", (key,))
                return None
            now = datetime.now(UTC).isoformat()
            db.execute("INSERT OR REPLACE INTO notes VALUES (?, ?, ?)", (key, text, now))
            return {"text": text, "updated": now}
