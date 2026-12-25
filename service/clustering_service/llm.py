"""The models and their prices, the saved replies, and the spending limits."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from typing import Protocol

import asyncpg
from feedback_clustering.anthropic_api import AnthropicLlm, Reply
from feedback_clustering.cluster_core import AssignmentSchema, PointsSchema, ThemesSchema, parse_reply
from feedback_clustering.llm import LlmError, LlmProvider, LlmRefused
from pydantic import BaseModel

from clustering_service.db import clean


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


class Api(Protocol):
    """One call to a model, with what it cost."""

    async def call(self, prompt: str, schema: type[BaseModel] | None) -> Reply: ...


class FakeApi:
    """Answers like a model, with no network: it groups texts by the words that they share.

    FAKE_LLM_SECONDS is how long each call takes.
    """

    def __init__(self, model: Model):
        self.model = model

    async def call(self, prompt: str, schema: type[BaseModel] | None) -> Reply:
        await asyncio.sleep(float(os.environ.get("FAKE_LLM_SECONDS", "0")))
        text = json.dumps(self._answer(prompt, schema))
        used = len(prompt) // 4 + 1, len(text) // 4 + 1
        return Reply(text, *used, self.model.cost(*used))

    def _answer(self, prompt: str, schema: type[BaseModel] | None) -> dict:
        if schema is PointsSchema:
            texts = json.loads(prompt[prompt.index("Texts:\n") + 7 : prompt.rindex("\n\nReturn ONLY")])
            points = []
            for t in texts:
                for part in re.split(r"[.!?]\s+|, but ", t["text"])[:3]:
                    if words := _words(part):
                        kind = ("praise", "complaint", "request")[len(part) % 3]
                        point = {"text": t["number"], "kind": kind, "aspect": words[0], "point": part, "quote": part}
                        points.append(point)
            return {"points": points}
        if schema is AssignmentSchema:
            labels = re.findall(r"About (\w+)", prompt.split("\n", 1)[0])
            words = _words(prompt[prompt.index("Feedback: ") + 10 : prompt.rindex("\n\nReturn ONLY")])
            label = next((w for w in labels if w in words), None)
            return {"labels": [{"label": f"About {label}" if label else "OTHER", "prob": 0.9}]}
        sample = prompt.split("Sample:\n")[-1].split("\nFor contrast")[0]
        counts: dict[str, int] = {}
        for line in re.findall(r"^- (.*)", sample, re.MULTILINE):
            for word in dict.fromkeys(_words(line)):
                counts[word] = counts.get(word, 0) + 1
        themes = [
            {"label": f"About {word}", "description": f"Texts that say {word}"}
            for word in sorted(counts, key=lambda w: (-counts[w], w))
        ]
        if schema is ThemesSchema:
            k = re.search(r"Propose at most (\d+)", prompt)
            return {"themes": themes[: int(k[1]) if k else 1]}
        return themes[0] if themes else {"label": "About nothing", "description": ""}


def _words(text: str) -> list[str]:
    return re.findall(r"\w{4,}", text.lower())


@cache
def _anthropic(model: Model) -> AnthropicLlm:
    return AnthropicLlm(model.id, input_price=model.input, output_price=model.output)


def api_for(model: Model) -> Api:
    return FakeApi(model) if is_fake() else _anthropic(model)


class Stopped(LlmError):
    """The run is cancelled, or another worker has it, or this worker stops: make no more calls."""

    def __init__(self) -> None:
        super().__init__("The run stopped.", retryable=False)


class RunLlm(LlmProvider):
    """The LLM of one run: it reads the saved replies, keeps to the limits, and saves each reply with its cost.

    The calls that split or assign texts go to `assign_model`, the others to `model`. The base class retries.
    """

    def __init__(
        self,
        db: asyncpg.Pool,
        run: asyncpg.Record,
        *,
        stopping: Callable[[], bool] = lambda: False,
        on_refused: Callable[[], None] = lambda: None,
        retry_delay: float = 2.0,
    ):
        known = models()
        for name in (run["config"]["model"], run["config"]["assign_model"]):
            if name not in known:
                raise LlmError(f"The model {name} is not in MODELS.", retryable=False)
        self.theme_model = known[run["config"]["model"]]
        self.assign_model = known[run["config"]["assign_model"]]
        # This name goes into the hash of the inputs.
        super().__init__("+".join(dict.fromkeys((self.theme_model.id, self.assign_model.id))), retry_delay=retry_delay)
        self.db, self.run_id, self.project_id, self.worker = db, run["id"], run["project_id"], run["worker"]
        self.stopping, self.on_refused = stopping, on_refused
        self._asking: dict[bytes, asyncio.Lock] = {}

    async def __call__(self, prompt: str, schema: type[BaseModel] | None = None) -> str:
        try:
            return await super().__call__(prompt, schema)
        except LlmRefused:
            if schema is not AssignmentSchema:
                raise
            self.on_refused()
            return '{"labels": []}'  # no label is OTHER

    async def complete(self, prompt: str, schema: type[BaseModel] | None) -> str:
        model = self.assign_model if schema in (AssignmentSchema, PointsSchema) else self.theme_model
        shape = schema.model_json_schema() if schema else None
        key = hashlib.sha256(json.dumps([model.id, shape, prompt], sort_keys=True).encode()).digest()
        async with self._asking.setdefault(key, asyncio.Lock()):  # two equal texts ask the same thing: pay once
            reply = await self._saved(key)
            if reply is None:
                got = await api_for(model).call(prompt, schema)
                got = replace(got, text=_storable(got.text))
                await self._save(key, model, got, schema)
                if not got.refused:
                    return got.text
        if not reply:  # a saved refusal is empty
            raise LlmRefused()
        return reply

    async def _saved(self, key: bytes) -> str | None:
        """The saved reply, or None when a call can start. Raise when the run must stop."""
        row = await self.db.fetchrow(
            "SELECT r.status = 'running' AND r.worker = $2 AS mine, r.cost_usd, r.limit_usd, p.monthly_limit_usd,"
            " (SELECT coalesce(sum(cost_usd), 0) FROM spend WHERE project_id = p.id"
            "  AND created_at >= date_trunc('month', now(), 'UTC')) AS spent,"
            " (SELECT reply FROM llm_replies WHERE project_id = p.id AND key = $3) AS reply"
            " FROM runs r JOIN projects p ON p.id = r.project_id WHERE r.id = $1",
            self.run_id, self.worker, key,
        )  # fmt: skip
        if row is None or not row["mine"] or self.stopping():
            raise Stopped()
        if row["reply"] is None:
            if row["cost_usd"] >= row["limit_usd"]:
                raise LlmError(f"The run reached its limit of ${row['limit_usd']}.", retryable=False)
            if row["spent"] >= row["monthly_limit_usd"]:
                raise LlmError(
                    f"The project reached its limit of ${row['monthly_limit_usd']} for this month.", retryable=False
                )
        return row["reply"]

    async def _save(self, key: bytes, model: Model, got: Reply, schema: type[BaseModel] | None) -> None:
        """Save what it cost, also when the run stopped in the meantime, and the reply if it is of use."""
        async with self.db.acquire() as conn, conn.transaction():
            run_id = await conn.fetchval(
                "UPDATE runs SET cost_usd = cost_usd + $2::float8::numeric WHERE id = $1 RETURNING id",
                self.run_id, got.cost_usd,
            )  # fmt: skip
            await conn.execute(
                "INSERT INTO spend (project_id, run_id, model, input_tokens, output_tokens, cost_usd)"
                " SELECT id, $2, $3, $4, $5, $6::float8::numeric FROM projects WHERE id = $1",
                self.project_id, run_id, model.id, got.input_tokens, got.output_tokens, got.cost_usd,
            )  # fmt: skip
            # A run that is gone took its replies with it. After a reply that does not fit, the base class asks again.
            if run_id and (got.refused or _fits(got.text, schema)):
                await conn.execute(
                    "INSERT INTO llm_replies (project_id, key, reply) VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
                    self.project_id, key, "" if got.refused else got.text,
                )  # fmt: skip


def _storable(reply: str) -> str:
    """The reply without the characters that Postgres cannot hold, also when JSON writes them as an escape."""
    if "\\u" in reply:
        try:
            reply = json.dumps(json.loads(reply), ensure_ascii=False).replace("\\u0000", "")
        except ValueError:
            pass  # not JSON: it does not fit any schema
    return clean(reply)


def _fits(reply: str, schema: type[BaseModel] | None) -> bool:
    try:
        return bool(reply) and (schema is None or bool(parse_reply(reply, schema)))
    except ValueError:
        return False
