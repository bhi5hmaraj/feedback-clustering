"""Who can do what: callers, roles, people, sessions, invites, members and API keys."""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal
from uuid import UUID

import asyncpg

from clustering_service import llm
from clustering_service.db import Db, clean, plain

Role = Literal["viewer", "editor", "owner"]
RANK: dict[str, int] = {"viewer": 1, "editor": 2, "owner": 3}
COOKIE = "__Host-session"  # a browser takes this name only with Secure, Path=/ and no Domain
SESSION_DAYS = 30
INVITE_DAYS = 7
MIN_PASSWORD = 12
MAX_NAME = 100
MAX_WRONG = 10  # wrong passwords for one name in WAIT_SECONDS
WAIT_SECONDS = 15 * 60


@dataclass(frozen=True)
class Caller:
    """A person (`user_id`), or a project key (`key_id`, `key_project`, `key_role`)."""

    user_id: UUID | None = None
    is_admin: bool = False
    key_id: UUID | None = None
    key_project: UUID | None = None
    key_role: Role | None = None


class Refused(Exception):
    """An action that a rule stops. `code`: not_found, forbidden, invalid, conflict or limit."""

    def __init__(self, code: str, message: str, data: object | None = None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


def not_found() -> Refused:
    return Refused("not_found", "There is nothing here, or you have no access to it.")


async def allow(db: Db, who: Caller, project_id: UUID, need: Role) -> Role:
    """The role of the caller in the project. Raise Refused when it has none, or a lower one than `need`."""
    if who.key_id is not None:
        role = who.key_role if who.key_project == project_id else None
    else:
        role = await db.fetchval(
            "SELECT role FROM project_members WHERE project_id = $1 AND user_id = $2", project_id, who.user_id
        )
    if role is None:
        raise not_found()
    if RANK[role] < RANK[need]:
        raise Refused("forbidden", f"This needs the role {need}. You are {role}.")
    return role


async def add_event(
    db: Db, who: Caller | None, project_id: UUID, kind: str, *, run_id: UUID | None = None, **data: object
) -> None:
    """Write one event. `data` holds ids, names and numbers, never a text. The worker has no caller."""
    who = who or Caller()
    await db.execute(
        "INSERT INTO events (project_id, kind, user_id, api_key_id, run_id, data) VALUES ($1, $2, $3, $4, $5, $6)",
        project_id, kind, who.user_id, who.key_id, run_id, data,
    )  # fmt: skip


def one_line(text: str, what: str, limit: int, *, empty: bool = False) -> str:
    """A short text that a person typed, such as a name. Raise `invalid` when it is empty or too long."""
    text = " ".join(clean(text).split())
    if not text and not empty:
        raise Refused("invalid", f"Give {what}.")
    if len(text) > limit:
        raise Refused("invalid", f"{what[0].upper()}{what[1:]} can have {limit} characters at most.")
    return text


def token_hash(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8", "replace")).digest()


async def key_caller(db: Db, key: str) -> Caller | None:
    """The caller of a project key, or None. Notes the time of the use."""
    row = await db.fetchrow(
        "UPDATE api_keys SET last_used_at = now() WHERE key_hash = $1 AND revoked_at IS NULL"
        " RETURNING id, project_id, role",
        token_hash(key),
    )
    return Caller(key_id=row["id"], key_project=row["project_id"], key_role=row["role"]) if row else None


# People and sessions.


async def ensure_admin(db: Db) -> None:
    """Make the admin from APP_USER, at each start. The password stays in APP_PASSWORD."""
    if name := os.environ.get("APP_USER", "").strip():
        await db.execute(
            "INSERT INTO users (name, is_admin) VALUES ($1, true)"
            " ON CONFLICT (is_admin) WHERE is_admin DO UPDATE SET name = excluded.name",
            name,
        )


def password_mark(is_admin: bool, password_hash: str | None) -> bytes:
    """Ties a session to the password: a new password makes another mark."""
    return token_hash((os.environ.get("APP_PASSWORD") if is_admin else password_hash) or "")


def _scrypt(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode("utf-8", "replace"), salt=salt, n=2**14, r=8, p=5, dklen=32).hex()


async def _new_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}:{await asyncio.to_thread(_scrypt, password, salt)}"


_NOBODY = f"{'00' * 16}:{'00' * 32}"  # no password gives this hash, and the check of it takes the same time
_wrong: dict[str, list[float]] = {}  # name -> when the wrong passwords came. In memory: one process serves the pages.


async def _is_right(user: asyncpg.Record | None, password: str) -> bool:
    salt, _, known = ((user and user["password_hash"]) or _NOBODY).partition(":")
    right = secrets.compare_digest(await asyncio.to_thread(_scrypt, password, bytes.fromhex(salt)), known)
    if user and user["is_admin"]:
        return secrets.compare_digest(token_hash(password), password_mark(True, None))
    return right


async def sign_in(db: Db, name: str, password: str) -> str:
    """A new session token. Raise Refused: `forbidden` for a wrong name or password, `limit` after too many."""
    if len(os.environ.get("APP_PASSWORD", "")) < MIN_PASSWORD:
        raise Refused("forbidden", f"Set APP_USER, and APP_PASSWORD with {MIN_PASSWORD} characters or more.")
    name, now = clean(name).strip(), time.monotonic()
    for old in [n for n, times in _wrong.items() if times[-1] <= now - WAIT_SECONDS]:
        del _wrong[old]
    key = name.lower()[:MAX_NAME]
    times = [t for t in _wrong.get(key, []) if t > now - WAIT_SECONDS]
    if len(times) >= MAX_WRONG:
        raise Refused("limit", "Too many wrong passwords for this name. Wait 15 minutes.")
    _wrong[key] = [*times, now]  # before the check, so that many tries at once count too
    user = await db.fetchrow("SELECT id, is_admin, password_hash FROM users WHERE lower(name) = lower($1)", name)
    if not await _is_right(user, password):
        raise Refused("forbidden", "Wrong name or password.")
    _wrong.pop(key, None)
    return await _new_session(db, user["id"], password_mark(user["is_admin"], user["password_hash"]))


async def _new_session(db: Db, user_id: UUID, mark: bytes) -> str:
    token = secrets.token_urlsafe(32)
    await db.execute("DELETE FROM sessions WHERE expires_at <= now()")
    await db.execute(
        "INSERT INTO sessions (token_hash, user_id, password_mark, expires_at) VALUES ($1, $2, $3, now() + $4)",
        token_hash(token), user_id, mark, timedelta(days=SESSION_DAYS),
    )  # fmt: skip
    return token


async def session_caller(db: Db, token: str) -> Caller | None:
    row = await db.fetchrow(
        "SELECT u.id, u.is_admin, u.password_hash, s.password_mark FROM sessions s JOIN users u ON u.id = s.user_id"
        " WHERE s.token_hash = $1 AND s.expires_at > now()",
        token_hash(token),
    )
    if row is None or row["password_mark"] != password_mark(row["is_admin"], row["password_hash"]):
        return None
    return Caller(user_id=row["id"], is_admin=row["is_admin"])


async def sign_out(db: Db, token: str) -> None:
    await db.execute("DELETE FROM sessions WHERE token_hash = $1", token_hash(token))


async def me(db: Db, who: Caller) -> dict:
    """{user_id: str|None, name, is_admin, project_id, role, can_create_projects, models: [name], runs_off: str|None}"""
    if who.key_id is not None:
        name = await db.fetchval("SELECT name FROM api_keys WHERE id = $1", who.key_id)
    else:
        name = await db.fetchval("SELECT name FROM users WHERE id = $1", who.user_id)
    return {
        "user_id": str(who.user_id) if who.user_id else None,
        "name": name,
        "is_admin": who.is_admin,
        "project_id": str(who.key_project) if who.key_project else None,
        "role": who.key_role,
        "can_create_projects": who.is_admin,
        "models": list(llm.models()),
        "runs_off": llm.runs_off(),
    }


# Members.

_MEMBERS = (
    "SELECT u.id AS user_id, u.name, m.role, m.created_at FROM project_members m JOIN users u ON u.id = m.user_id"
)


def _check_role(role: str, roles: Iterable[str]) -> None:
    if role not in roles:
        raise Refused("invalid", f"The role is one of: {', '.join(roles)}.")


async def list_members(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """[{user_id, name, role, created_at}]"""
    await allow(db, who, project_id, "viewer")
    rows = await db.fetch(f"{_MEMBERS} WHERE m.project_id = $1 ORDER BY m.created_at, u.name", project_id)
    return [plain(r) for r in rows]


async def _member_to_change(
    db: asyncpg.Connection, who: Caller, project_id: UUID, user_id: UUID, role: Role | None
) -> dict:
    """The member who gets another role, or None to leave. The last owner stays. Needs a transaction."""
    # The lock keeps two owners from leaving at the same time.
    await db.execute("SELECT 1 FROM projects WHERE id = $1 FOR UPDATE", project_id)
    member = await db.fetchrow(f"{_MEMBERS} WHERE m.project_id = $1 AND m.user_id = $2", project_id, user_id)
    if member is None:
        raise not_found()
    if member["role"] == "owner" and role != "owner":
        others = "SELECT 1 FROM project_members WHERE project_id = $1 AND role = 'owner' AND user_id <> $2"
        if not await db.fetchval(others, project_id, user_id):
            raise Refused("conflict", "A project needs an owner. Make another person an owner first.")
        await _end_access_from(db, who, project_id, user_id)
    return plain(member)


async def _end_access_from(db: asyncpg.Connection, who: Caller, project_id: UUID, user_id: UUID) -> None:
    """End the keys and the open invites of a person who is no longer an owner: they would be a way back in."""
    for row in await db.fetch(
        "UPDATE api_keys SET revoked_at = now() WHERE project_id = $1 AND created_by = $2 AND revoked_at IS NULL"
        " RETURNING name",
        project_id, user_id,
    ):  # fmt: skip
        await add_event(db, who, project_id, "key_revoked", name=row["name"])
    for row in await db.fetch(
        f"DELETE FROM project_invites WHERE project_id = $1 AND invited_by = $2 AND {_OPEN} RETURNING role",
        project_id, user_id,
    ):  # fmt: skip
        await add_event(db, who, project_id, "invite_revoked", role=row["role"])


async def set_role(db: Db, who: Caller, project_id: UUID, user_id: UUID, *, role: Role) -> dict:
    async with db.acquire() as conn, conn.transaction():
        await allow(conn, who, project_id, "owner")
        _check_role(role, RANK)
        member = await _member_to_change(conn, who, project_id, user_id, role)
        await conn.execute(
            "UPDATE project_members SET role = $3 WHERE project_id = $1 AND user_id = $2", project_id, user_id, role
        )
        await add_event(conn, who, project_id, "member_changed", name=member["name"], role=role)
    return member | {"role": role}


async def remove_member(db: Db, who: Caller, project_id: UUID, user_id: UUID) -> dict:
    """An owner removes anyone. Each person can leave."""
    async with db.acquire() as conn, conn.transaction():
        await allow(conn, who, project_id, "viewer" if who.user_id == user_id else "owner")
        member = await _member_to_change(conn, who, project_id, user_id, None)
        await conn.execute("DELETE FROM project_members WHERE project_id = $1 AND user_id = $2", project_id, user_id)
        await add_event(conn, who, project_id, "member_removed", name=member["name"])
    return {"removed": str(user_id)}


# Invites.

_OPEN = "accepted_at IS NULL AND expires_at > now()"


async def list_invites(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """The open invites: [{id, role, note, created_at, expires_at}]"""
    await allow(db, who, project_id, "owner")
    rows = await db.fetch(
        f"SELECT id, role, note, created_at, expires_at FROM project_invites WHERE project_id = $1 AND {_OPEN}"
        " ORDER BY created_at",
        project_id,
    )
    return [plain(r) for r in rows]


async def create_invite(db: Db, who: Caller, project_id: UUID, *, role: Role, note: str = "") -> dict:
    """The invite, with its `token`, once. The link is /invite/{token}."""
    await allow(db, who, project_id, "owner")
    _check_role(role, RANK)
    note, token = one_line(note, "the note", 200, empty=True), secrets.token_urlsafe(32)
    async with db.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            "INSERT INTO project_invites (project_id, token_hash, note, role, invited_by, expires_at)"
            " VALUES ($1, $2, $3, $4, $5, now() + $6) RETURNING id, role, note, created_at, expires_at",
            project_id, token_hash(token), note, role, who.user_id, timedelta(days=INVITE_DAYS),
        )  # fmt: skip
        await add_event(conn, who, project_id, "invite_made", role=role)
    return plain(row) | {"token": token}


async def delete_invite(db: Db, who: Caller, project_id: UUID, invite_id: UUID) -> dict:
    await allow(db, who, project_id, "owner")
    async with db.acquire() as conn, conn.transaction():
        role = await conn.fetchval(
            f"DELETE FROM project_invites WHERE id = $1 AND project_id = $2 AND {_OPEN} RETURNING role",
            invite_id, project_id,
        )  # fmt: skip
        if role is None:
            raise not_found()
        await add_event(conn, who, project_id, "invite_revoked", role=role)
    return {"revoked": str(invite_id)}


async def _invite(db: Db, token: str, *, lock: bool = False) -> asyncpg.Record:
    row = await db.fetchrow(
        "SELECT i.id, i.role, i.project_id, p.name AS project FROM project_invites i JOIN projects p"
        f" ON p.id = i.project_id WHERE token_hash = $1 AND {_OPEN} {'FOR UPDATE OF i' if lock else ''}",
        token_hash(token),
    )
    if row is None:
        raise Refused("not_found", "This invite does not work any more. Ask for a new one.")
    return row


async def read_invite(db: Db, token: str) -> dict:
    """What the page of the invite shows: {project_id, project, role}. Raise `not_found` when it is used or old."""
    return plain(await _invite(db, token), "id")


async def _take(db: asyncpg.Connection, invite: asyncpg.Record, user_id: UUID) -> Role:
    """Use up a locked invite. A member keeps the higher role. Needs a transaction."""
    role = await db.fetchval(
        "INSERT INTO project_members AS m (project_id, user_id, role) VALUES ($1, $2, $3)"
        " ON CONFLICT (project_id, user_id) DO UPDATE SET role = CASE WHEN m.role = 'owner' OR excluded.role = 'viewer'"
        " THEN m.role ELSE excluded.role END RETURNING role",
        invite["project_id"], user_id, invite["role"],
    )  # fmt: skip
    await db.execute(
        "UPDATE project_invites SET accepted_by = $2, accepted_at = now() WHERE id = $1", invite["id"], user_id
    )
    await add_event(db, Caller(user_id=user_id), invite["project_id"], "member_joined", role=role)
    return role


async def accept_invite(db: Db, who: Caller, token: str) -> dict:
    """A person with an account joins: {project_id, role}."""
    if who.user_id is None:
        raise Refused("forbidden", "An invite is for a person, not for a key.")
    async with db.acquire() as conn, conn.transaction():
        invite = await _invite(conn, token, lock=True)
        return {"project_id": str(invite["project_id"]), "role": await _take(conn, invite, who.user_id)}


async def join(db: Db, token: str, *, name: str, password: str) -> str:
    """A new person takes the invite. Gives a session token."""
    name = one_line(name, "the name", MAX_NAME)
    if len(password) < MIN_PASSWORD:
        raise Refused("invalid", f"The password needs {MIN_PASSWORD} characters or more.")
    await _invite(db, token)  # before the slow hash
    password_hash = await _new_hash(password)
    try:
        async with db.acquire() as conn, conn.transaction():
            invite = await _invite(conn, token, lock=True)
            user_id = await conn.fetchval(
                "INSERT INTO users (name, password_hash) VALUES ($1, $2) RETURNING id", name, password_hash
            )
            await _take(conn, invite, user_id)
            return await _new_session(conn, user_id, password_mark(False, password_hash))
    except asyncpg.UniqueViolationError:
        raise Refused("conflict", "Another person has this name. Choose another one, or sign in.") from None


# API keys.

_KEY = "id, name, prefix, role, created_at, last_used_at"


async def list_keys(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """[{id, name, prefix, role, created_at, last_used_at}]"""
    await allow(db, who, project_id, "owner")
    rows = await db.fetch(
        f"SELECT {_KEY} FROM api_keys WHERE project_id = $1 AND revoked_at IS NULL ORDER BY created_at", project_id
    )
    return [plain(r) for r in rows]


async def create_key(db: Db, who: Caller, project_id: UUID, *, name: str, role: Role) -> dict:
    """The key row, with the whole `key`, once."""
    await allow(db, who, project_id, "owner")
    _check_role(role, ("viewer", "editor"))
    name, key = one_line(name, "the name", MAX_NAME), "fck_" + secrets.token_urlsafe(32)
    async with db.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            "INSERT INTO api_keys (project_id, name, prefix, key_hash, role, created_by) VALUES ($1, $2, $3, $4, $5, $6)"
            f" RETURNING {_KEY}",
            project_id, name, key[:8], token_hash(key), role, who.user_id,
        )  # fmt: skip
        await add_event(conn, who, project_id, "key_made", name=name, role=role)
    return plain(row) | {"key": key}


async def revoke_key(db: Db, who: Caller, project_id: UUID, key_id: UUID) -> dict:
    await allow(db, who, project_id, "owner")
    async with db.acquire() as conn, conn.transaction():
        name = await conn.fetchval(
            "UPDATE api_keys SET revoked_at = now() WHERE id = $1 AND project_id = $2 AND revoked_at IS NULL"
            " RETURNING name",
            key_id, project_id,
        )  # fmt: skip
        if name is None:
            raise not_found()
        await add_event(conn, who, project_id, "key_revoked", name=name)
    return {"revoked": str(key_id)}
