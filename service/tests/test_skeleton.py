import asyncio

import pytest

from clustering_service.access import Caller, Refused, allow
from clustering_service.db import migrate


async def test_migrate_runs_each_file_once_also_from_two_processes(database_url):
    assert await asyncio.gather(migrate(database_url), migrate(database_url)) == [[], []]


@pytest.mark.parametrize(
    "who, best",
    [("owner", 3), ("editor", 2), ("viewer", 1), ("editor_key", 2), ("viewer_key", 1)]
    + [("admin", 0), ("outsider", 0), ("other_key", 0)],
)
async def test_a_lower_role_is_forbidden_and_an_outsider_finds_nothing(world, who, best):
    for rank, need in enumerate(("viewer", "editor", "owner"), 1):
        if rank <= best:
            await allow(world.db, world.callers[who], world.project, need)
        else:
            with pytest.raises(Refused) as e:
                await allow(world.db, world.callers[who], world.project, need)
            assert e.value.code == ("forbidden" if best else "not_found")


async def test_a_caller_with_no_identity_finds_nothing(world):
    with pytest.raises(Refused, match="nothing here"):
        await allow(world.db, Caller(), world.project, "viewer")


async def test_health_needs_no_sign_in_and_has_the_security_headers(client):
    got = await client.get("/health")
    assert (got.status_code, got.json()) == (200, {"ok": True})
    assert (got.headers["cache-control"], got.headers["x-frame-options"]) == ("no-store", "DENY")
