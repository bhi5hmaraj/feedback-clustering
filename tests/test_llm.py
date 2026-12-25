import asyncio

import pytest

from feedback_clustering.cluster_core import AssignmentSchema
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, inputs_hash, run_clustering
from feedback_clustering.llm import LlmError, LlmProvider

GOOD = '{"labels": [{"label": "Export", "prob": 1.0}]}'


class FakeLlm(LlmProvider):
    """Gives each preset reply in order; an exception in the list is raised."""

    def __init__(self, *replies, **kw):
        super().__init__("fake-model", retry_delay=0, **kw)
        self.replies = list(replies)
        self.seen = 0

    async def complete(self, prompt, schema):
        self.seen += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


async def test_retries_a_failed_call_and_a_reply_that_does_not_fit_the_schema():
    llm = FakeLlm(LlmError("busy"), "not json", '{"themes": []}', GOOD)
    assert await llm("p", AssignmentSchema) == GOOD
    assert llm.seen == 4


async def test_gives_up_after_the_last_attempt():
    llm = FakeLlm("bad", "bad", GOOD, attempts=2)
    with pytest.raises(LlmError, match="AssignmentSchema"):
        await llm("p", AssignmentSchema)
    assert llm.seen == 2


async def test_does_not_retry_an_error_that_cannot_pass():
    llm = FakeLlm(LlmError("bad key", retryable=False), GOOD)
    with pytest.raises(LlmError, match="bad key"):
        await llm("p", AssignmentSchema)
    assert llm.seen == 1


async def test_no_schema_means_no_check():
    assert await FakeLlm("plain words")("p") == "plain words"


def test_caps_calls_in_flight_and_works_in_a_second_event_loop():
    class Slow(LlmProvider):
        now = peak = 0

        async def complete(self, prompt, schema):
            self.now += 1
            self.peak = max(self.peak, self.now)
            await asyncio.sleep(0.001)
            self.now -= 1
            return "ok"

    llm = Slow("fake-model", max_concurrency=2)

    async def burst():
        await asyncio.gather(*(llm("p") for _ in range(10)))

    asyncio.run(burst())
    asyncio.run(burst())
    assert llm.peak == 2


async def test_the_cache_key_names_the_providers_model():
    async def fetch(_selector):
        return [ClusterItem(1, "add pdf export")]

    async def embed(_text):
        return [1.0, 0.0]

    llm = FakeLlm('{"themes": [{"label": "Export"}]}', GOOD)
    config = ClusterConfig(k=1, model="another-model")
    result = await run_clustering(config, fetch=fetch, embed=embed, llm=llm)
    assert result.themes[0]["label"] == "Export"
    assert result.inputs_hash == inputs_hash(ClusterConfig(k=1, model="fake-model"), [1])
    assert config.model == "another-model"  # the caller's config is left alone


async def test_a_reply_that_does_not_fit_is_not_quoted_in_the_error():
    with pytest.raises(LlmError) as e:
        await FakeLlm("SECRET", attempts=1)("p", AssignmentSchema)
    assert "SECRET" not in str(e.value)
