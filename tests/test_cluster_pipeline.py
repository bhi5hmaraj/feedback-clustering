import asyncio
import json

from feedback_clustering.cluster_core import Assignment, Theme
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, inputs_hash, run_clustering, shape_result


def test_inputs_hash_is_order_independent_and_input_sensitive():
    c = ClusterConfig(model="m", k=5, steer=None)
    assert inputs_hash(c, [3, 1, 2]) == inputs_hash(c, [1, 2, 3])  # id order doesn't matter
    assert inputs_hash(c, [1, 2]) != inputs_hash(c, [1, 2, 3])  # corpus change flips it
    assert inputs_hash(c, [1, 2, 3]) != inputs_hash(ClusterConfig(model="m", k=6), [1, 2, 3])  # param change flips it


def test_run_clustering_shapes_results_rolls_up_and_hashes():
    items = [
        ClusterItem(1, "pdf export please", {"feedback_type": "feature"}),
        ClusterItem(2, "the app is so slow", {"feedback_type": "bug"}),
        ClusterItem(3, "add pdf export", {"feedback_type": "feature"}),
    ]

    async def fetch(_selector):
        return items

    async def embed(text):
        return [float(len(text)), 0.0]

    async def llm(prompt, _schema=None):
        if "Propose at most" in prompt:
            return '{"themes":[{"label":"Export","description":""},{"label":"Speed","description":""}]}'
        return json.dumps({"labels": [{"label": "Export" if "pdf" in prompt.lower() else "Speed", "prob": 1.0}]})

    result = asyncio.run(
        run_clustering(ClusterConfig(k=2, rollup_key="feedback_type"), fetch=fetch, embed=embed, llm=llm)
    )

    assert result.summary["n_items"] == 3
    assert {t["label"] for t in result.themes} == {"Export", "Speed"}
    export = next(t for t in result.themes if t["label"] == "Export")
    assert export["count"] == 2 and export["metadata_mix"] == {"feature": 2}  # rolled up by the chosen metadata key
    assert result.assignments[0] == {
        "item_id": 1,
        "theme": "Export",
        "fit": 1.0,
        "dist": {"Export": 1.0},
        "metadata": {"feedback_type": "feature"},
    }
    assert len(result.inputs_hash) == 64


def test_run_clustering_reuses_cache_on_hash_hit():
    calls = {"llm": 0}

    async def fetch(_selector):
        return [ClusterItem(1, "hi", {}), ClusterItem(2, "yo", {})]

    async def embed(text):
        return [float(len(text)), 0.0]

    async def llm(prompt, _schema=None):
        calls["llm"] += 1
        return "{}"

    from feedback_clustering.cluster_pipeline import ClusterResult

    cached = ClusterResult("h", {"n_items": 2, "n_themes": 1}, [{"label": "X"}], [])

    async def cache_lookup(_h):
        return cached

    result = asyncio.run(run_clustering(ClusterConfig(), fetch=fetch, embed=embed, llm=llm, cache_lookup=cache_lookup))
    assert result is cached  # returned the cached result
    assert calls["llm"] == 0  # never touched the LLM


def test_the_strategy_and_the_seed_count_in_the_hash():
    hashes = {inputs_hash(ClusterConfig(**c), [1]) for c in ({}, {"seed": 1}, {"strategy": "kmeans_name"})}
    assert len(hashes) == 3


def test_a_label_that_comes_twice_is_one_theme():
    themes = [Theme("Export", "first"), Theme("Export", "second"), Theme("OTHER", "no")]
    items = [ClusterItem(1, "a"), ClusterItem(2, "b")]
    given = [Assignment("Export", {}, 1.0), Assignment("OTHER", {}, 1.0)]
    result = shape_result(ClusterConfig(), "h", items, themes, given)
    assert [(t["label"], t["description"], t["count"]) for t in result.themes] == [
        ("Export", "first", 1),
        ("OTHER", "", 1),
    ]
    assert result.summary == {"n_items": 2, "n_themes": 1}
