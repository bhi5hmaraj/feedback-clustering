import pytest
from claude_agent_sdk import CLINotFoundError, ResultError, ResultMessage

from feedback_clustering import agent_sdk
from feedback_clustering.agent_sdk import AgentSdkLlm
from feedback_clustering.cluster_core import AssignmentSchema, ThemesSchema
from feedback_clustering.llm import LlmError

GOOD = '{"labels": [{"label": "Export", "prob": 1.0}]}'


def _result(text, **kw):
    fields = {"subtype": "success", "duration_ms": 1, "duration_api_ms": 1, "is_error": False, "num_turns": 1}
    return ResultMessage(**{**fields, "session_id": "s", "total_cost_usd": 0.01, "result": text, **kw})


@pytest.fixture
def sdk(monkeypatch):
    """Replace the SDK's `query`: each call plays the next script, a list of messages and exceptions."""
    scripts, seen = [], []

    async def query(*, prompt, options):
        seen.append((prompt, options))
        for step in scripts.pop(0):
            if isinstance(step, Exception):
                raise step
            yield step

    monkeypatch.setattr(agent_sdk, "query", query)
    return scripts, seen


def _llm(**kw):
    return AgentSdkLlm("some-model", retry_delay=0, **kw)


async def test_returns_the_result_and_adds_up_the_cost(sdk):
    scripts, seen = sdk
    scripts += [[_result(GOOD)], [_result('{"themes": []}')]]
    llm = _llm()
    assert await llm("assign", AssignmentSchema) == GOOD
    await llm("induce", ThemesSchema)
    assert (llm.calls, llm.cost_usd) == (2, pytest.approx(0.02))
    assert [(p, o.model, o.effort) for p, o in seen] == [
        ("assign", "some-model", "low"),
        ("induce", "some-model", "high"),
    ]


async def test_the_model_gets_nothing_to_act_with(sdk):
    scripts, seen = sdk
    scripts.append([_result(GOOD)])
    await _llm()("p", AssignmentSchema)
    options = seen[0][1]
    assert options.tools == [] and options.setting_sources == [] and options.mcp_servers == {}
    assert options.strict_mcp_config and options.verbatim_prompts


@pytest.mark.parametrize("status", [None, 429, 529])
async def test_retries_a_passing_failure(sdk, status):
    scripts, seen = sdk
    failed = {"is_error": True, "api_error_status": status}
    # The SDK gives the failed result, then raises when the process ends.
    scripts += [[_result("busy", **failed), ResultError("busy", data=failed)], [_result(GOOD)]]
    assert await _llm()("p", AssignmentSchema) == GOOD
    assert len(seen) == 2


@pytest.mark.parametrize(
    "script",
    [
        [CLINotFoundError()],
        [ResultError("bad key", data={"api_error_status": 401})],
        [_result("no such model", is_error=True, api_error_status=404)],
    ],
)
async def test_stops_at_once_when_a_retry_cannot_help(sdk, script):
    scripts, seen = sdk
    scripts.append(script)
    with pytest.raises(LlmError):
        await _llm()("p", AssignmentSchema)
    assert len(seen) == 1
