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

### Claude, through the Messages API

Install the `anthropic` extra and set `ANTHROPIC_API_KEY`. The prices are dollars for a million tokens:

```python
from feedback_clustering.anthropic_api import AnthropicLlm

llm = AnthropicLlm(model="<model id>", input_price=4, output_price=20)
```

The API holds each reply to its schema. A refusal raises `LlmRefused`. With `PointSplitter(on_refused=...)`, a text that the model refuses has no points, and the run goes on.

### Another provider

Subclass `LlmProvider` and write `complete`. The base class retries, caps the calls in flight, and checks that each reply fits the schema. The run's cache key takes the provider's `model`.

```python
from feedback_clustering.llm import LlmError, LlmProvider


class MyLlm(LlmProvider):
    # One call. Raise LlmError(..., retryable=False) when a retry cannot help.
    async def complete(self, prompt, schema) -> str: ...
```

## Choose the embeddings

`embed` is any async function from a text to a vector. For local embeddings with no API key, install the `minilm` extra:

```python
from feedback_clustering.minilm import MiniLmEmbedder

result = await run_clustering(config, fetch=fetch, embed=MiniLmEmbedder(), llm=llm)
```

It runs all-MiniLM-L6-v2 on the CPU. The first use downloads 80 MB into `~/.cache/feedback-clustering`. The model is mostly for English and reads about the first 200 words of a text.

With `induce_assign`, the embeddings only pick the sample that the LLM reads to propose themes. With `kmeans_name`, they decide the groups, so their quality matters more.

## Split texts into points first

One review often praises one thing and complains about another. `PointSplitter` is an optional step before the embeddings: an LLM splits each text into its separate points, in plain English, with a quote for each. Then the pipeline clusters the points.

```python
from feedback_clustering.enrich import PointSplitter

splitter = PointSplitter(domain="reviews of trekking companies")
everything = await run_clustering(config, fetch=fetch, embed=embed, llm=llm, enrich=splitter)
complaints = await run_clustering(config, fetch=fetch, embed=embed, llm=llm, enrich=splitter.only("complaint"))
```

- A point keeps the metadata of its text and adds `kind` (praise, complaint or request), `quote` and `original_id`.
- A point is left out when its quote is not in the text.
- A text with no point in it stays as it is. With `only`, it is left out.
- The splitter remembers what it has split, so the second run above makes no new calls to split.

It adds one LLM call for each 8 texts, and then one assign call for each point in place of one for each text. On 160 travel reviews, the five nearest neighbours of a point had its theme 36% of the time, and 23% with the raw reviews.

For your own step, write any `Enricher`: an async callable from items to items, with a `key` for the cache.

## See a run in the browser

This clusters a `.csv`, `.json` or `.jsonl` file with Claude and MiniLM, and saves the run in the folder `runs`:

```bash
uv run --extra agent-sdk --extra minilm python -m feedback_clustering run reviews.csv --text comment --k 12 --domain "app reviews"
uv run python -m feedback_clustering serve
```

Add `--split` to split the texts into points first, or `--split apart` for one run each of praise, complaints and requests.

The page lists the texts by theme. Open one for its original text and its properties, or open **Run details** for what happened at each step, with the prompts. `/` searches, `J` and `K` move, and `Esc` closes. Start `serve` first to watch a run while it works. **Download CSV** saves the texts that the theme, the filters and the search show. `export out.html` writes the page and the runs into one file that needs no server. That file holds all the raw texts, and so does the folder `runs`.

From Python, use `RunStore` in place of `run_clustering`. It takes the same ports and gives the same result:

```python
from feedback_clustering.server import make_server
from feedback_clustering.store import RunStore

store = RunStore("runs")
result = await store.run(config, name="App reviews", fetch=fetch, embed=embed, llm=llm)
store.runs()  # every run, newest first
store.get(run_id)  # one run: settings, raw texts, steps, prompts, themes
make_server(store).serve_forever()
```

`record_run` in the same file takes an async `write(record)`, to save the runs in another place.

## Put the runs on a server

For projects that people share, with a REST API, an MCP server and runs that start from the page, use [the service](service/README.md). For one person who only reads runs, this is enough:

`feedback_clustering/web.py` is the same page behind a login page, for a server that others can reach. It only reads runs, from the folder `RUNS_DIR`. People who sign in can write a note on each raw text. The notes stay in the SQLite file `NOTES_FILE`, and a new run over the same texts shows them again. The `Dockerfile` starts it on `PORT`:

```bash
docker build -t feedback-themes .
docker run -p 8080:8080 -v "$PWD/runs:/data" -e APP_USER=me -e APP_PASSWORD="12 or more characters" feedback-themes
```

Without `APP_USER` and `APP_PASSWORD`, every page stays locked. Put HTTPS in front. A login lasts 7 days, or until the server restarts.

## Test

```bash
uv run pytest
RUN_MODEL_TESTS=1 uv run pytest  # also downloads and runs the real MiniLM
```

The code comes from the closed Littlebird PRs #8089 and #8092.
