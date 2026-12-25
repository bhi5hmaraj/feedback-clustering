import json

import anthropic
import httpx2
import pytest

from feedback_clustering.anthropic_api import AnthropicLlm
from feedback_clustering.cluster_core import AssignmentSchema, ThemesSchema
from feedback_clustering.llm import LlmError, LlmRefused

GOOD = '{"labels": [{"label": "Export", "prob": 1.0}]}'


def answer(text=GOOD, stop="end_turn"):
    content = [{"type": "text", "text": text}] if text else []
    usage = {"input_tokens": 1000, "output_tokens": 100}
    body = {"id": "m", "type": "message", "role": "assistant", "model": "some-model", "content": content}
    return httpx2.Response(200, json=body | {"stop_reason": stop, "stop_sequence": None, "usage": usage})


def failure(status, message="busy"):
    return httpx2.Response(status, json={"type": "error", "error": {"type": "some_error", "message": message}})


@pytest.fixture
def api():
    """A fake API behind the real SDK: it plays the answers in order and keeps the requests."""
    answers, seen = [], []

    def handle(request):
        seen.append(json.loads(request.content))
        got = answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    client = anthropic.AsyncAnthropic(api_key="test", max_retries=0, http_client=http)
    return AnthropicLlm("some-model", input_price=4, output_price=20, retry_delay=0, client=client), answers, seen


async def test_the_api_gets_the_schema_low_effort_and_no_tools(api):
    llm, answers, seen = api
    answers += [answer(), answer('{"themes": []}')]
    assert await llm("assign", AssignmentSchema) == GOOD
    await llm("induce", ThemesSchema)
    for request in seen:
        assert request["model"] == "some-model"
        assert request["output_config"]["effort"] == "low"
        assert request["output_config"]["format"]["type"] == "json_schema"
        assert not {"tools", "tool_choice"} & set(request)
    assert seen[0]["output_config"]["format"]["schema"]["required"] == ["labels"]
    assert seen[0]["messages"] == [{"role": "user", "content": "assign"}]


async def test_the_cost_comes_from_the_usage(api):
    llm, answers, _ = api
    answers += [answer(), answer()]
    reply = await llm.call("p", AssignmentSchema)
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.refused) == (GOOD, 1000, 100, False)
    assert reply.cost_usd == pytest.approx(0.006)  # 1000 * $4 / 1M + 100 * $20 / 1M
    await llm("p", AssignmentSchema)
    assert (llm.calls, llm.cost_usd) == (2, pytest.approx(0.012))


async def test_a_refusal_is_its_own_error_and_still_costs(api):
    llm, answers, seen = api
    answers.append(answer(text="", stop="refusal"))
    with pytest.raises(LlmRefused):
        await llm("p", AssignmentSchema)
    assert (len(seen), llm.cost_usd) == (1, pytest.approx(0.006))


@pytest.mark.parametrize("passing", [failure(429), failure(529), httpx2.ConnectError("no network"), answer("not json")])
async def test_the_base_class_retries_a_passing_failure(api, passing):
    llm, answers, seen = api
    answers += [passing, answer()]
    assert await llm("p", AssignmentSchema) == GOOD
    assert len(seen) == 2


async def test_a_bad_request_stops_at_once_and_its_error_holds_no_text(api):
    llm, answers, seen = api
    answers.append(failure(400, "bad prompt: SECRET"))
    with pytest.raises(LlmError, match="400") as e:
        await llm("SECRET", AssignmentSchema)
    assert len(seen) == 1 and "SECRET" not in str(e.value)
