# feedback-clustering

Groups short texts, such as user feedback, into themes. Each theme gets a name, a description, a count and the items in it.

A run uses one of two strategies:

- `induce_assign` (the default): an LLM proposes themes from a varied sample, then puts every item in one of them. Items that fit none go to `OTHER`. A `steer` text changes which themes it proposes.
- `kmeans_name` (Clio): k-means groups the items by their embeddings, then an LLM names each group.

With `hierarchy_k` of 2 or more, either strategy rolls its themes up into that many parent themes.

## Use

You pass the reads, the embeddings and the LLM calls as async functions. The pipeline does no I/O of its own:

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

It uses your Claude Code login, or `ANTHROPIC_API_KEY`. It makes one call for each item, plus one to propose the themes. The model gets no tools, because the texts come from strangers. The Agent SDK has no embeddings: pass your own `embed`, or [MiniLM](#choose-the-embeddings).

### Another provider

Subclass `LlmProvider` and write `complete`. The base class retries, caps the calls in flight, and checks that each reply fits the schema. The run's cache key takes the provider's `model`.

```python
from feedback_clustering.llm import LlmError, LlmProvider

class MyLlm(LlmProvider):
    async def complete(self, prompt, schema) -> str:
        ...  # one call; raise LlmError(..., retryable=False) when a retry cannot help
```

## Choose the embeddings

`embed` is any async function from a text to a vector. For local embeddings with no API key, install the `minilm` extra:

```python
from feedback_clustering.minilm import MiniLmEmbedder

result = await run_clustering(config, fetch=fetch, embed=MiniLmEmbedder(), llm=llm)
```

It runs all-MiniLM-L6-v2 on the CPU. The first use downloads 80 MB into `~/.cache/feedback-clustering`. The model is mostly for English and reads about the first 200 words of a text.

With `induce_assign`, the embeddings only pick the sample that the LLM reads to propose themes. With `kmeans_name`, they decide the groups, so their quality matters more.

## Test

```bash
uv run pytest
RUN_MODEL_TESTS=1 uv run pytest  # also downloads and runs the real MiniLM
```

The code comes from the closed Littlebird PRs #8089 and #8092.
