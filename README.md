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

`ClusterConfig.model` only goes into the run's cache key. The `llm` function picks the model.

## Test

```bash
uv run pytest
```

The code comes from the closed Littlebird PRs #8089 and #8092.
