"""Takes runs from the queue and runs them."""

from __future__ import annotations

import asyncio

import asyncpg


async def work(db: asyncpg.Pool, stop: asyncio.Event, *, poll: float = 1.0, once: bool = False) -> None:
    """Take one run at a time until `stop` is set. With `once`, return when the queue is empty."""
    raise NotImplementedError
