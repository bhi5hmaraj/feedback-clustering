"""Datasets: the raw texts of a project."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from pathlib import PurePath
from uuid import UUID, uuid4

import asyncpg

from clustering_service.access import Caller, Refused, add_event, allow, not_found, one_line
from clustering_service.db import Db, clean, plain

MAX_FILE = 20 * 1024 * 1024
MAX_TEXTS = 50_000
MAX_CHARS = 20_000
MAX_ADD = 500
MAX_ID = 200

type Row = tuple[str, str, dict[str, str]]  # (external id, text, metadata)


def _value(value: object) -> str:
    """A cell as a string, so that a filter on the metadata always compares strings."""
    if value is None:
        return ""
    return clean(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))


def _read(filename: str, data: bytes) -> tuple[list[str], list[dict[str, str]]]:
    """The columns and the rows of a file. The errors name a place, never a text."""
    kind = PurePath(filename).suffix.lower()
    if kind not in (".csv", ".json", ".jsonl"):
        raise Refused("invalid", "Choose a .csv, .json or .jsonl file.")
    if len(data) > MAX_FILE:
        raise Refused("invalid", f"A file can have {MAX_FILE // 1024 // 1024} MB at most.")
    try:
        text = data.decode("utf-8-sig")
        if kind == ".csv":
            rows = list(csv.DictReader(io.StringIO(text, newline="")))
        elif kind == ".json":
            rows = json.loads(text)
        else:
            rows = [json.loads(line) for line in text.split("\n") if line.strip()]
    except UnicodeDecodeError:
        raise Refused("invalid", "The file is not in UTF-8. Save it as UTF-8 first.") from None
    except (ValueError, RecursionError, csv.Error):
        raise Refused("invalid", f"The file is no correct {kind} file.") from None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise Refused("invalid", "The file must hold a list of objects, one for each text.")
    if not rows:
        raise Refused("invalid", "The file has no rows.")
    # In a CSV, None is the key of the cells after the last column.
    rows = [{clean(k): _value(v) for k, v in row.items() if k is not None} for row in rows]
    return list(dict.fromkeys(k for row in rows for k in row)), rows


def _texts(rows: list[dict[str, str]], text_column: str, id_column: str | None) -> list[Row]:
    """The rows that have a text. Without an id column, the id is the number of the row."""
    out = []
    for number, row in enumerate(rows, 1):
        if not row.get(text_column, "").strip():
            continue
        external_id = row.get(id_column, "").strip() if id_column else str(number)
        metadata = {k: v for k, v in row.items() if v and k not in (text_column, id_column)}
        out.append(_checked(f"Row {number}", external_id, row[text_column], metadata))
    if not out:
        raise Refused("invalid", "No row has a text in this column.")
    if len(out) > MAX_TEXTS:
        raise Refused("invalid", _too_many())
    return out


def _checked(place: str, external_id: str, text: str, metadata: dict[str, str]) -> Row:
    if not text.strip():
        raise Refused("invalid", f"{place} has no text.")
    if len(text) > MAX_CHARS:
        raise Refused("invalid", f"{place} is too long: a text can have {MAX_CHARS:,} characters at most.")
    if not external_id:
        raise Refused("invalid", f"{place} has no id.")
    if len(external_id) > MAX_ID:
        raise Refused("invalid", f"{place} has a long id: an id can have {MAX_ID} characters at most.")
    return external_id, text, metadata


def _too_many() -> str:
    return f"A dataset can have {MAX_TEXTS:,} texts at most."


async def insert_items(db: asyncpg.Connection, project_id: UUID, dataset_id: UUID, rows: list[Row]) -> int:
    """Add the texts in their order, and count them. An id that is there already is left out."""
    done = await db.execute(
        "INSERT INTO items (project_id, dataset_id, external_id, text, metadata)"
        " SELECT $1, $2, u.id, u.text, u.metadata::jsonb"
        " FROM unnest($3::text[], $4::text[], $5::text[]) WITH ORDINALITY u(id, text, metadata, n) ORDER BY u.n"
        " ON CONFLICT DO NOTHING",
        project_id, dataset_id, [r[0] for r in rows], [r[1] for r in rows], [json.dumps(r[2]) for r in rows],
    )  # fmt: skip
    return int(done.split()[-1])


async def preview_file(db: Db, who: Caller, project_id: UUID, *, filename: str, data: bytes) -> dict:
    """{columns: [name], rows: [first 5 rows], count}. Saves nothing."""
    await allow(db, who, project_id, "editor")
    columns, rows = await asyncio.to_thread(_read, filename, data)
    return {"columns": columns, "rows": [{k: v[:300] for k, v in row.items()} for row in rows[:5]], "count": len(rows)}


async def create_dataset(
    db: Db, who: Caller, project_id: UUID, *,
    name: str, filename: str, data: bytes, text_column: str, id_column: str | None = None,
) -> dict:  # fmt: skip
    """A new dataset from a .csv, .json or .jsonl file: get_dataset() and `skipped`, the rows with no text or with an
    id that came before."""
    await allow(db, who, project_id, "editor")
    name = one_line(name, "the name", 200)
    columns, rows = await asyncio.to_thread(_read, filename, data)
    if text_column not in columns or (id_column and id_column not in columns):
        raise Refused("invalid", "The file has no column with this name.")
    texts = _texts(rows, text_column, id_column)
    async with db.acquire() as conn, conn.transaction():
        dataset_id = await conn.fetchval(
            "INSERT INTO datasets (project_id, name) VALUES ($1, $2) RETURNING id", project_id, name
        )
        added = await insert_items(conn, project_id, dataset_id, texts)
        await add_event(conn, who, project_id, "dataset_added", dataset_id=str(dataset_id), name=name, texts=added)
    return await get_dataset(db, who, dataset_id) | {"skipped": len(rows) - added}


_USED = "SELECT DISTINCT r.id, i.dataset_id FROM runs r, unnest(r.item_ids) AS x JOIN items i ON i.id = x"
_DATASETS = (
    f"WITH used AS ({_USED} WHERE r.project_id = $1)"
    " SELECT d.id, d.project_id, d.name, d.created_at,"
    " (SELECT count(*) FROM items i WHERE i.dataset_id = d.id) AS items,"
    " (SELECT count(*) FROM used WHERE dataset_id = d.id) AS runs,"
    " ARRAY(SELECT DISTINCT jsonb_object_keys(i.metadata) FROM items i WHERE i.dataset_id = d.id ORDER BY 1)"
    " AS metadata_keys FROM datasets d WHERE d.project_id = $1"
)


async def list_datasets(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """[{id, project_id, name, items, runs, metadata_keys: [name], created_at}]. `runs`: how many go with it"""
    await allow(db, who, project_id, "viewer")
    return [plain(r) for r in await db.fetch(f"{_DATASETS} ORDER BY d.created_at DESC, d.id", project_id)]


async def _project_of(db: Db, who: Caller, dataset_id: UUID, need: str) -> UUID:
    project_id = await db.fetchval("SELECT project_id FROM datasets WHERE id = $1", dataset_id)
    if project_id is None:
        raise not_found()
    await allow(db, who, project_id, need)
    return project_id


async def get_dataset(db: Db, who: Caller, dataset_id: UUID) -> dict:
    project_id = await _project_of(db, who, dataset_id, "viewer")
    row = await db.fetchrow(f"{_DATASETS} AND d.id = $2", project_id, dataset_id)
    if row is None:
        raise not_found()
    return plain(row)


async def delete_dataset(db: Db, who: Caller, dataset_id: UUID) -> dict:
    """{deleted, runs}: the number of runs that went with it. The saved replies and embeddings of the project go too,
    because a reply can hold any of its texts."""
    project_id = await _project_of(db, who, dataset_id, "editor")
    async with db.acquire() as conn, conn.transaction():
        # start_run() takes the same lock, so that no run starts on texts that go away.
        await conn.execute("SELECT 1 FROM projects WHERE id = $1 FOR NO KEY UPDATE", project_id)
        runs = await conn.fetch(
            f"DELETE FROM runs WHERE id IN (SELECT id FROM ({_USED} WHERE r.project_id = $1 AND i.dataset_id = $2) u)"
            " RETURNING id",
            project_id, dataset_id,
        )  # fmt: skip
        name = await conn.fetchval("DELETE FROM datasets WHERE id = $1 RETURNING name", dataset_id)
        if name is None:
            raise not_found()
        await conn.execute("DELETE FROM llm_replies WHERE project_id = $1", project_id)
        await conn.execute("DELETE FROM embeddings WHERE project_id = $1", project_id)
        await add_event(
            conn, who, project_id, "dataset_deleted", dataset_id=str(dataset_id), name=name, runs=len(runs)
        )  # fmt: skip
    return {"deleted": str(dataset_id), "runs": len(runs)}


async def add_texts(db: Db, who: Caller, dataset_id: UUID, texts: list[dict]) -> dict:
    """`texts`: [{text, id?, metadata?}], 500 at most. {added, skipped}: the same id is skipped."""
    project_id = await _project_of(db, who, dataset_id, "editor")
    if not 0 < len(texts) <= MAX_ADD:
        raise Refused("invalid", f"Send 1 to {MAX_ADD} texts.")
    rows = []
    for number, given in enumerate(texts, 1):
        metadata = given.get("metadata") or {}
        if not isinstance(given.get("text"), str) or not isinstance(metadata, dict):
            raise Refused("invalid", f"Text {number} needs `text`, a string. Its `metadata` is an object.")
        external_id = uuid4().hex if given.get("id") is None else _value(given["id"]).strip()
        values = {clean(k): value for k, v in metadata.items() if (value := _value(v))}
        rows.append(_checked(f"Text {number}", external_id, clean(given["text"]), values))
    async with db.acquire() as conn, conn.transaction():
        # The lock keeps two calls from passing the limit together.
        if await conn.fetchval("SELECT 1 FROM datasets WHERE id = $1 FOR NO KEY UPDATE", dataset_id) is None:
            raise not_found()
        added = await insert_items(conn, project_id, dataset_id, rows)
        if await conn.fetchval("SELECT count(*) FROM items WHERE dataset_id = $1", dataset_id) > MAX_TEXTS:
            raise Refused("invalid", _too_many())
        await add_event(conn, who, project_id, "texts_added", dataset_id=str(dataset_id), texts=added)
    return {"added": added, "skipped": len(rows) - added}
