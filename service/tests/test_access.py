import asyncio
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
from conftest import ADMIN, PASSWORD

from clustering_service import access
from clustering_service.access import Refused
from clustering_service.core import projects


async def refused(code, call):
    with pytest.raises(Refused) as e:
        await call
    assert e.value.code == code
    return e.value


async def invite(w, role="viewer", **more):
    return await access.create_invite(w.db, w.callers["owner"], w.project, role=role, **more)


async def roles(w):
    return {m["name"]: m["role"] for m in await access.list_members(w.db, w.callers["viewer"], w.project)}


# Sessions and passwords.


async def test_the_admin_signs_in_with_the_password_of_the_environment(world, monkeypatch):
    token = await access.sign_in(world.db, "ADMIN", ADMIN["password"])
    assert await access.session_caller(world.db, token) == world.callers["admin"]
    assert await world.db.fetchval("SELECT token_hash FROM sessions") == access.token_hash(token)
    monkeypatch.setenv("APP_PASSWORD", "another long password")
    assert await access.session_caller(world.db, token) is None


@pytest.mark.parametrize("password", ["", "short"])
async def test_a_short_admin_password_opens_nothing(world, monkeypatch, password):
    monkeypatch.setenv("APP_PASSWORD", password)
    assert "APP_PASSWORD" in (await refused("forbidden", access.sign_in(world.db, "admin", password))).message


async def test_a_new_person_signs_in_and_out_and_a_new_password_ends_the_session(world):
    made = await invite(world, "editor")
    first = await access.join(world.db, made["token"], name=" Ana ", password=PASSWORD)
    row = await world.db.fetchrow("SELECT * FROM users WHERE name = 'Ana'")
    assert PASSWORD not in row["password_hash"]
    assert (await access.session_caller(world.db, first)).user_id == row["id"]
    second = await access.sign_in(world.db, "ana", PASSWORD)
    await access.sign_out(world.db, first)
    assert await access.session_caller(world.db, first) is None
    assert (await access.session_caller(world.db, second)).user_id == row["id"]
    await world.db.execute("UPDATE users SET password_hash = 'new' WHERE id = $1", row["id"])
    assert await access.session_caller(world.db, second) is None


async def test_a_session_ends_after_30_days(world):
    token = await access.sign_in(world.db, **ADMIN)
    days = await world.db.fetchval("SELECT extract(epoch FROM expires_at - now()) / 86400 FROM sessions")
    assert round(days, 2) == 30
    await world.db.execute("UPDATE sessions SET expires_at = now()")
    assert await access.session_caller(world.db, token) is None


async def test_a_wrong_password_and_an_unknown_name_get_the_same_answer(world):
    errors = {
        (await refused("forbidden", access.sign_in(world.db, name, "a wrong password"))).message
        for name in ("admin", "viewer", "nobody", "\0")
    }
    assert len(errors) == 1


async def test_a_name_waits_after_10_wrong_passwords(world, monkeypatch):
    tries = [access.sign_in(world.db, "Admin", "a wrong password") for _ in range(12)]
    codes = [e.code for e in await asyncio.gather(*tries, return_exceptions=True)]
    assert (codes.count("forbidden"), codes.count("limit")) == (10, 2)
    await refused("limit", access.sign_in(world.db, **ADMIN))
    await refused("forbidden", access.sign_in(world.db, "viewer", "a wrong password"))
    monkeypatch.setattr(access, "WAIT_SECONDS", 0)
    assert await access.sign_in(world.db, **ADMIN)


async def test_the_right_password_forgets_the_wrong_ones(world, monkeypatch):
    monkeypatch.setattr(access, "MAX_WRONG", 2)
    for _ in range(2):
        await refused("forbidden", access.sign_in(world.db, "admin", "a wrong password"))
        await access.sign_in(world.db, **ADMIN)


# Invites.


async def test_an_invite_works_for_one_person_and_is_stored_as_a_hash(world):
    made = await invite(world, "editor", note="for Ana")
    [listed] = await access.list_invites(world.db, world.callers["owner"], world.project)
    assert (listed["role"], listed["note"], "token" in listed) == ("editor", "for Ana", False)
    shown = await access.read_invite(world.db, made["token"])
    assert shown == {"project_id": str(world.project), "project": "Cafe", "role": "editor"}
    tries = [access.join(world.db, made["token"], name=n, password=PASSWORD) for n in ("ana", "ben")]
    done = await asyncio.gather(*tries, return_exceptions=True)
    assert sorted(type(d).__name__ for d in done) == ["Refused", "str"]
    await refused("not_found", access.read_invite(world.db, made["token"]))
    await refused("not_found", access.accept_invite(world.db, world.callers["outsider"], made["token"]))
    assert await access.list_invites(world.db, world.callers["owner"], world.project) == []
    assert await world.db.fetchval("SELECT count(*) FROM users WHERE name IN ('ana', 'ben')") == 1


async def test_an_invite_ends_after_7_days_and_when_an_owner_revokes_it(world):
    owner = world.callers["owner"]
    old, gone = await invite(world), await invite(world)
    assert await world.db.fetchval("SELECT max(expires_at - created_at) = interval '7 days' FROM project_invites")
    await world.db.execute("UPDATE project_invites SET expires_at = now() WHERE id = $1", UUID(old["id"]))
    await access.delete_invite(world.db, owner, world.project, UUID(gone["id"]))
    for made in (old, gone):
        await refused("not_found", access.accept_invite(world.db, world.callers["outsider"], made["token"]))
        await refused("not_found", access.join(world.db, made["token"], name="ana", password=PASSWORD))
    await refused("not_found", access.delete_invite(world.db, owner, world.project, UUID(gone["id"])))


@pytest.mark.parametrize(
    "who, role, after", [("editor", "viewer", "editor"), ("viewer", "editor", "editor"), ("outsider", "owner", "owner")]
)
async def test_an_invite_never_lowers_a_role(world, who, role, after):
    made = await invite(world, role)
    got = await access.accept_invite(world.db, world.callers[who], made["token"])
    assert got == {"project_id": str(world.project), "role": after}
    assert (await roles(world))[who] == after


@pytest.mark.parametrize("name, password", [("ana", "eleven char"), ("", PASSWORD), ("a" * 101, PASSWORD)])
async def test_a_new_person_needs_a_name_and_12_characters(world, name, password):
    made = await invite(world)
    await refused("invalid", access.join(world.db, made["token"], name=name, password=password))
    assert await access.read_invite(world.db, made["token"])


async def test_a_name_belongs_to_one_person(world):
    made = await invite(world)
    await refused("conflict", access.join(world.db, made["token"], name="Admin", password=PASSWORD))
    assert await access.join(world.db, made["token"], name="ana", password=PASSWORD)


async def test_a_key_cannot_take_an_invite(world):
    made = await invite(world)
    await refused("forbidden", access.accept_invite(world.db, world.callers["other_key"], made["token"]))


# Members.


async def test_the_last_owner_stays(world):
    owner, editor = world.callers["owner"], world.callers["editor"]
    await refused("conflict", access.set_role(world.db, owner, world.project, owner.user_id, role="editor"))
    await refused("conflict", access.remove_member(world.db, owner, world.project, owner.user_id))
    await access.set_role(world.db, owner, world.project, editor.user_id, role="owner")
    both = [access.remove_member(world.db, w, world.project, w.user_id) for w in (owner, editor)]
    done = await asyncio.gather(*both, return_exceptions=True)
    assert sorted(type(d).__name__ for d in done) == ["Refused", "dict"]


async def test_a_person_can_leave_and_only_an_owner_removes_others(world):
    viewer, editor, owner = (world.callers[n] for n in ("viewer", "editor", "owner"))
    await refused("forbidden", access.remove_member(world.db, editor, world.project, viewer.user_id))
    await access.remove_member(world.db, editor, world.project, editor.user_id)
    assert await roles(world) == {"owner": "owner", "viewer": "viewer"}
    await access.remove_member(world.db, owner, world.project, viewer.user_id)
    await refused("not_found", access.list_members(world.db, viewer, world.project))
    await refused("not_found", access.remove_member(world.db, owner, world.project, viewer.user_id))
    await refused("not_found", access.set_role(world.db, owner, world.project, uuid4(), role="viewer"))


@pytest.mark.parametrize("how", ["removed", "demoted"])
async def test_the_keys_and_invites_of_a_former_owner_stop(world, how):
    owner, editor = world.callers["owner"], world.callers["editor"]
    await access.set_role(world.db, owner, world.project, editor.user_id, role="owner")
    made = [
        (
            (await access.create_key(world.db, who, world.project, name="agent", role="editor"))["key"],
            (await access.create_invite(world.db, who, world.project, role="owner"))["token"],
        )
        for who in (owner, editor)
    ]
    if how == "removed":
        await access.remove_member(world.db, owner, world.project, editor.user_id)
    else:
        await access.set_role(world.db, owner, world.project, editor.user_id, role="viewer")
    (key, invite_of_owner), (old_key, old_invite) = made
    assert await access.key_caller(world.db, old_key) is None
    await refused("not_found", access.read_invite(world.db, old_invite))
    assert await access.key_caller(world.db, key)
    assert await access.read_invite(world.db, invite_of_owner)


# Keys.


async def test_a_key_is_shown_once_and_stops_when_it_is_revoked(world):
    owner = world.callers["owner"]
    made = await access.create_key(world.db, owner, world.project, name="agent", role="editor")
    assert made["key"].startswith("fck_") and len(made["key"]) == 47
    assert made["key"] not in str([tuple(r) for r in await world.db.fetch("SELECT * FROM api_keys")])
    who = await access.key_caller(world.db, made["key"])
    assert (who.key_project, who.key_role, who.user_id) == (world.project, "editor", None)
    listed = {k["name"]: k for k in await access.list_keys(world.db, owner, world.project)}
    assert "key" not in listed["agent"] and listed["agent"]["last_used_at"] and "other_key" not in listed
    await access.revoke_key(world.db, owner, world.project, UUID(made["id"]))
    assert await access.key_caller(world.db, made["key"]) is None
    assert "agent" not in {k["name"] for k in await access.list_keys(world.db, owner, world.project)}
    await refused("not_found", access.revoke_key(world.db, owner, world.project, UUID(made["id"])))


async def test_a_key_is_never_an_owner(world):
    make = access.create_key(world.db, world.callers["owner"], world.project, name="agent", role="owner")
    await refused("invalid", make)


async def test_only_an_owner_handles_invites_and_keys(world):
    for who in ("editor", "viewer", "editor_key"):
        for call in (access.list_invites, access.list_keys):
            await refused("forbidden", call(world.db, world.callers[who], world.project))


async def test_me(world):
    person, key = [await access.me(world.db, world.callers[n]) for n in ("admin", "viewer_key")]
    assert (person["name"], person["can_create_projects"], person["models"]) == ("admin", True, ["fake"])
    assert (key["user_id"], key["project_id"], key["role"]) == (None, str(world.project), "viewer")
    assert key["can_create_projects"] is False and key["runs_off"] is None


# Projects.


async def test_only_the_admin_makes_a_project_and_becomes_its_owner(world):
    await refused("forbidden", projects.create_project(world.db, world.callers["owner"], name="New"))
    made = await projects.create_project(world.db, world.callers["admin"], name=" New ", domain="reviews")
    assert (made["name"], made["domain"], made["role"], made["monthly_limit_usd"]) == ("New", "reviews", "owner", 20.0)
    assert [p["name"] for p in await projects.list_projects(world.db, world.callers["admin"])] == ["New"]
    await refused("invalid", projects.create_project(world.db, world.callers["admin"], name=" "))


async def test_the_admin_finds_nothing_in_a_project_of_others(world):
    admin = world.callers["admin"]
    await refused("not_found", projects.get_project(world.db, admin, world.project))
    await refused("not_found", projects.update_project(world.db, admin, world.project, monthly_limit_usd=1))
    await refused("not_found", projects.delete_project(world.db, admin, world.project))


async def test_only_the_admin_changes_the_limit(world):
    owner, admin = world.callers["owner"], world.callers["admin"]
    await refused("forbidden", projects.update_project(world.db, owner, world.project, name="X", monthly_limit_usd=99))
    assert (await projects.update_project(world.db, owner, world.project, name="Cafe 2"))["name"] == "Cafe 2"
    await access.accept_invite(world.db, admin, (await invite(world, "owner"))["token"])
    got = await projects.update_project(world.db, admin, world.project, monthly_limit_usd=7.5)
    assert (got["name"], got["monthly_limit_usd"]) == ("Cafe 2", 7.5)
    for bad in (-1, float("nan"), float("inf"), 1e12):
        await refused("invalid", projects.update_project(world.db, admin, world.project, monthly_limit_usd=bad))


async def test_a_project_counts_its_things_and_the_dollars_of_this_month(world):
    _, [item, _] = await world.texts(["one", "two"])
    await world.done_run([item], [None])
    await world.db.execute("INSERT INTO notes (item_id, text) VALUES ($1, 'x')", item)
    await world.db.executemany(
        "INSERT INTO spend (project_id, model, input_tokens, output_tokens, cost_usd, created_at)"
        " VALUES ($1, 'fake', 1, 1, 0.25, date_trunc('month', now() AT TIME ZONE 'utc') AT TIME ZONE 'utc' + $2)",
        [(world.project, timedelta(seconds=s)) for s in (-1, 0, 1)],
    )
    got = await projects.get_project(world.db, world.callers["viewer"], world.project)
    assert got["counts"] == {"datasets": 1, "items": 2, "runs": 1, "notes": 1}
    assert (got["spent_this_month_usd"], got["role"]) == (0.5, "viewer")


async def test_a_key_lists_only_its_project_and_a_delete_takes_everything(world):
    assert [p["name"] for p in await projects.list_projects(world.db, world.callers["other_key"])] == ["Other"]
    _, ids = await world.texts(["one"])
    await world.done_run(ids, ["A"])
    await projects.delete_project(world.db, world.callers["owner"], world.project)
    assert await projects.list_projects(world.db, world.callers["owner"]) == []
    assert await world.db.fetchval("SELECT count(*) FROM items") == 0
    assert await access.key_caller(world.db, world.keys["viewer_key"]) is None
