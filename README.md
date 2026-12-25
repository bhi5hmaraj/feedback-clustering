# feedback-clustering

Groups short texts, such as user feedback, into themes. Each theme gets a name, a description, a count and the items in it.

A run uses one of two strategies:

- `induce_assign` (the default): an LLM proposes themes from a varied sample, then puts every item in one of them. Items that fit none go to `OTHER`. A `steer` text changes which themes it proposes.
- `kmeans_name` (Clio): k-means groups the items by their embeddings, then an LLM names each group.

With `hierarchy_k` of 2 or more, either strategy rolls its themes up into that many parent themes.

## Use

The library does no I/O of its own. You pass the reads, the embeddings and the LLM calls as async functions:

```python
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, run_clustering

async def fetch(selector: dict) -> list[ClusterItem]:
    return [ClusterItem(id=i, text=t) for i, t in enumerate(texts)]

async def embed(text: str) -> list[float]: ...

async def llm(prompt: str, schema) -> str: ...  # the raw reply; JSON for `schema` when it is set

result = await run_clustering(
    ClusterConfig(k=12, domain="user feedback", strategy="induce_assign"),
    fetch=fetch,
    embed=embed,
    llm=llm,
)
result.themes  # [{label, description, count, pct, fit, metadata_mix}, ...]
```

## Choose the LLM

`llm` is any async function that takes a prompt and a schema and returns the raw reply. With a plain function, `ClusterConfig.model` only goes into the run's cache key, so set it to the model that your function calls.

### Claude, through the Claude Agent SDK

```bash
uv add "feedback-clustering[agent-sdk] @ git+https://github.com/bhi5hmaraj/feedback-clustering"
```

```python
from feedback_clustering.agent_sdk import AgentSdkLlm

llm = AgentSdkLlm(model="opus")
result = await run_clustering(ClusterConfig(k=12, domain="user feedback"), fetch=fetch, embed=embed, llm=llm)
print(llm.calls, llm.cost_usd)
```

It uses your Claude Code login, or `ANTHROPIC_API_KEY`. It makes one call for each item, plus one to propose the themes. The model gets no tools, because the texts come from strangers. The Agent SDK has no embeddings, so you still pass `embed`.

### Another provider

Subclass `LlmProvider` and write `complete`. The base class retries, caps the calls in flight, and checks that each reply fits the schema. The run's cache key takes the provider's `model`.

```python
from feedback_clustering.llm import LlmError, LlmProvider

class MyLlm(LlmProvider):
    async def complete(self, prompt, schema) -> str:
        ...  # one call; raise LlmError(..., retryable=False) when a retry cannot help
```

## Test

```bash
uv run pytest
```

The code comes from the closed Littlebird PRs #8089 and #8092.
