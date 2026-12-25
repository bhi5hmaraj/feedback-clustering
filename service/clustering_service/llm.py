"""The models and their prices, the saved replies, and the spending limits."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    """One entry of MODELS. The prices are in dollars for a million tokens."""

    id: str
    input: float
    output: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input + output_tokens * self.output) / 1_000_000


def is_fake() -> bool:
    return os.environ.get("LLM") == "fake"


def models() -> dict[str, Model]:
    """The models that a run can name. With LLM=fake and no MODELS there is one, `fake`."""
    if not (text := os.environ.get("MODELS")):
        return {"fake": Model("fake", 1, 5)} if is_fake() else {}
    return {name: Model(m["id"], float(m["input"]), float(m["output"])) for name, m in json.loads(text).items()}


def runs_off() -> str | None:
    """Why no run can start, or None when it can."""
    if is_fake():
        return "LLM=fake does not work on Railway." if os.environ.get("RAILWAY_ENVIRONMENT") else None
    missing = [name for name in ("MODELS", "ANTHROPIC_API_KEY") if not os.environ.get(name)]
    return f"Runs are off: set {' and '.join(missing)}." if missing else None
