"""The MCP server at /mcp."""

from __future__ import annotations

from collections.abc import Callable

import asyncpg
from fastmcp import FastMCP


def build(db: Callable[[], asyncpg.Pool]) -> FastMCP:
    """A new server. `db` gives the pool, which is there only after the app has started."""
    return FastMCP("feedback-clustering")
