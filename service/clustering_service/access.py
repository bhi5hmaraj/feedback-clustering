"""Who can do what: callers, roles, people, sessions, invites, members and API keys."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from clustering_service.db import Db

Role = Literal["viewer", "editor", "owner"]
RANK: dict[str, int] = {"viewer": 1, "editor": 2, "owner": 3}
COOKIE = "__Host-session"  # a browser takes this name only with Secure, Path=/ and no Domain
SESSION_DAYS = 30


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


def token_hash(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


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
    if name := os.environ.get("APP_USER", ""):
        await db.execute(
            "INSERT INTO users (name, is_admin) VALUES ($1, true)"
            " ON CONFLICT (is_admin) WHERE is_admin DO UPDATE SET name = excluded.name",
            name,
        )


def password_mark(is_admin: bool, password_hash: str | None) -> bytes:
    """Ties a session to the password: a new password makes another mark."""
    return token_hash((os.environ.get("APP_PASSWORD") if is_admin else password_hash) or "")


async def sign_in(db: Db, name: str, password: str) -> str:
    """A new session token. Raise Refused: `forbidden` for a wrong name or password, `limit` after too many."""
    raise NotImplementedError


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
    raise NotImplementedError


# Members.


async def list_members(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """[{user_id, name, role, created_at}]"""
    raise NotImplementedError


async def set_role(db: Db, who: Caller, project_id: UUID, user_id: UUID, *, role: Role) -> dict:
    raise NotImplementedError


async def remove_member(db: Db, who: Caller, project_id: UUID, user_id: UUID) -> dict:
    raise NotImplementedError


# Invites.


async def list_invites(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """The open invites: [{id, role, note, created_at, expires_at}]"""
    raise NotImplementedError


async def create_invite(db: Db, who: Caller, project_id: UUID, *, role: Role, note: str = "") -> dict:
    """The invite, with its `token`, once. The link is /invite/{token}."""
    raise NotImplementedError


async def delete_invite(db: Db, who: Caller, project_id: UUID, invite_id: UUID) -> dict:
    raise NotImplementedError


async def read_invite(db: Db, token: str) -> dict:
    """What the page of the invite shows: {project_id, project, role}. Raise `not_found` when it is used or old."""
    raise NotImplementedError


async def accept_invite(db: Db, who: Caller, token: str) -> dict:
    """A person with an account joins: {project_id, role}."""
    raise NotImplementedError


async def join(db: Db, token: str, *, name: str, password: str) -> str:
    """A new person takes the invite. Gives a session token."""
    raise NotImplementedError


# API keys.


async def list_keys(db: Db, who: Caller, project_id: UUID) -> list[dict]:
    """[{id, name, prefix, role, created_at, last_used_at}]"""
    raise NotImplementedError


async def create_key(db: Db, who: Caller, project_id: UUID, *, name: str, role: Role) -> dict:
    """The key row, with the whole `key`, once."""
    raise NotImplementedError


async def revoke_key(db: Db, who: Caller, project_id: UUID, key_id: UUID) -> dict:
    raise NotImplementedError
