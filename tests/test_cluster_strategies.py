import asyncio
import json

import numpy as np
import pytest

from feedback_clustering.cluster_core import OTHER, Theme
from feedback_clustering.cluster_strategies import (
    ClioClusterer,
    ClusterFusion,
    Stage,
    build_hierarchy,
    gather_capped,
)


def _replies(*responses):
    """Fake async llm returning each preset reply in order, ignoring prompt/schema."""
    it = iter(responses)

    async def fn(_prompt, _schema=None):
        return next(it)

    return fn


def _dist_json(*pairs):
    """Serialize (label, prob) pairs as the assignment schema JSON the model returns."""
    return json.dumps({"labels": [{"label": label, "prob": prob} for label, prob in pairs]})


def _assign_by_text(mapping: dict[str, list], default: list):
    """Fake async llm returning a label distribution keyed off the feedback text.

    Deterministic under the concurrent assign gather (reply depends only on prompt).
    """

    async def fn(prompt, _schema=None):
        for key, pairs in mapping.items():
            if key in prompt:
                return _dist_json(*pairs)
        return _dist_json(*default)

    return fn


async def _embed_by_len(text):
    """Trivial deterministic embedding so sampling has something to partition."""
    return [float(len(text)), 0.0]


def _clusterer(llm, *, k=2, embed=_embed_by_len, **kw):
    return ClusterFusion(embed=embed, llm=llm, k=k, **kw)


def test_induce_parses_and_caps_to_k():
    reply = (
        '{"themes": ['
        '{"label": "PDF export", "description": "wants pdf"},'
        '{"label": "Dark mode", "description": "wants dark theme"},'
        '{"label": "Speed", "description": "too slow"}]}'
    )
    themes = asyncio.run(_clusterer(_replies(reply), k=2).induce(["a", "b"], np.zeros((2, 2))))
    assert themes == [Theme("PDF export", "wants pdf"), Theme("Dark mode", "wants dark theme")]


def test_induce_raises_when_no_json():
    with pytest.raises(ValueError):
        asyncio.run(_clusterer(_replies("sorry, I cannot help"), k=3).induce(["a"], np.zeros((1, 2))))


def test_assign_takes_mode_and_keeps_dist_per_item():
    themes = [Theme("Export", ""), Theme("Speed", "")]
    fake = _assign_by_text(
        {"t1": [("Export", 0.9), ("Speed", 0.1)], "t2": [("Speed", 1.0)]},
        default=[("nonsense", 1.0)],
    )
    res = asyncio.run(_clusterer(fake).assign(["t1", "t2", "t3"], themes))
    assert [a.label for a in res] == ["Export", "Speed", OTHER]
    assert res[0].dist["Export"] > res[0].dist["Speed"]
    assert abs(sum(res[0].dist.values()) - 1.0) < 1e-9
    assert res[2].dist == {OTHER: 1.0}  # unrecognized label falls through to OTHER


def test_run_does_embed_induce_assign_end_to_end():
    texts = ["please add pdf export", "the app is so slow", "pdf export is missing"]

    async def fake_llm(prompt, _schema=None):
        if "Propose at most" in prompt:
            return '{"themes": [{"label": "Export", "description": ""}, {"label": "Speed", "description": ""}]}'
        return _dist_json(("Export" if "pdf" in prompt.lower() else "Speed", 1.0))

    themes, assignments = asyncio.run(_clusterer(fake_llm, k=2).run(texts))
    assert [t.label for t in themes] == ["Export", "Speed"]
    assert [a.label for a in assignments] == ["Export", "Speed", "Export"]
    assert all(abs(sum(a.dist.values()) - 1.0) < 1e-9 for a in assignments)


def test_run_recurse_other_subclusters_the_residual():
    texts = ["pdf export", "pdf export please", "totally unrelated alpha", "another unrelated topic"]

    async def fake_llm(prompt, _schema=None):
        if "Propose at most" in prompt:  # induce: main sample has pdf, the OTHER sub-sample does not
            label = "Export" if "pdf" in prompt.lower() else "Alpha"
            return f'{{"themes": [{{"label": "{label}", "description": ""}}]}}'
        if "pdf" in prompt.lower():
            return _dist_json(("Export", 1.0))
        if "unrelated" in prompt.lower():
            return _dist_json(("Alpha", 1.0))
        return _dist_json((OTHER, 1.0))

    themes, assignments = asyncio.run(_clusterer(fake_llm, k=1).run(texts, recurse_other=True, other_k=1))
    # the two unrelated items start as OTHER (Alpha unknown to the main run), then the
    # recursion induces "Alpha" from the residual and re-assigns them.
    assert [a.label for a in assignments] == ["Export", "Export", "Alpha", "Alpha"]
    assert "Alpha" in {t.label for t in themes}


def test_run_on_empty_input_is_empty():
    assert asyncio.run(_clusterer(_replies()).run([])) == ([], [])


def test_run_emits_stages_in_order():
    async def fake_llm(prompt, _schema=None):
        if "Propose at most" in prompt:
            return '{"themes": [{"label": "Export", "description": ""}, {"label": "Speed", "description": ""}]}'
        return _dist_json(("Export", 1.0))

    stages: list[str] = []

    async def on_stage(stage):
        stages.append(stage)

    asyncio.run(_clusterer(fake_llm, k=2).run(["add pdf export", "so slow"], on_stage=on_stage))
    assert stages == [Stage.EMBEDDING, Stage.INDUCING, Stage.ASSIGNING]


def test_run_recurse_emits_reclustering_stage_after_assign():
    texts = ["pdf export", "pdf export please", "totally unrelated alpha", "another unrelated topic"]

    async def fake_llm(prompt, _schema=None):
        if "Propose at most" in prompt:
            label = "Export" if "pdf" in prompt.lower() else "Alpha"
            return f'{{"themes": [{{"label": "{label}", "description": ""}}]}}'
        if "pdf" in prompt.lower():
            return _dist_json(("Export", 1.0))
        if "unrelated" in prompt.lower():
            return _dist_json(("Alpha", 1.0))
        return _dist_json((OTHER, 1.0))

    stages: list[str] = []

    async def on_stage(stage):
        stages.append(stage)

    asyncio.run(_clusterer(fake_llm, k=1).run(texts, recurse_other=True, other_k=1, on_stage=on_stage))
    assert stages == [Stage.EMBEDDING, Stage.INDUCING, Stage.ASSIGNING, Stage.RECLUSTERING]


def test_clio_clusterer_covers_every_item_with_a_named_theme():
    # two well-separated groups; k-means forms the clusters, the LLM names them, all items assigned.
    texts = ["pdf export", "add pdf export", "the app is slow", "very laggy and slow"]

    async def fake_embed(text):
        return [0.0, 0.0] if "pdf" in text else [9.0, 9.0]

    async def fake_llm(prompt, _schema=None):
        members = prompt.split("For contrast")[0].lower()  # name off the members block, not the contrast
        return '{"label": "Export", "description": ""}' if "pdf" in members else '{"label": "Speed", "description": ""}'

    themes, assignments = asyncio.run(ClioClusterer(embed=fake_embed, llm=fake_llm, k=2, seed=0).run(texts))
    theme_labels = {t.label for t in themes}
    assert theme_labels and theme_labels <= {"Export", "Speed"}
    assert len(assignments) == 4
    assert all(a.label in theme_labels for a in assignments)  # Clio covers everything, no OTHER
    assert all(abs(sum(a.dist.values()) - 1.0) < 1e-9 for a in assignments)  # dist is a softmax


def test_build_hierarchy_groups_themes_into_named_parents():
    themes = [
        Theme("PDF export", "export to pdf"),
        Theme("CSV export", "export to csv"),
        Theme("Dark mode", "night theme"),
        Theme("Light theme", "bright theme"),
    ]

    async def fake_embed(text):
        return [0.0, 0.0] if "export" in text.lower() else [9.0, 9.0]

    async def fake_llm(prompt, _schema=None):
        members = prompt.split("For contrast")[0].lower()  # name off the members, not the contrast block
        return (
            '{"label": "Exporting", "description": ""}'
            if "export" in members
            else '{"label": "Theming", "description": ""}'
        )

    parents = asyncio.run(build_hierarchy(themes, embed=fake_embed, llm=fake_llm, parent_k=2, seed=0))
    labels = {p.label for p in parents}
    assert labels and labels <= {"Exporting", "Theming"}
    # every base theme is a child of exactly one parent
    assert sorted(c for p in parents for c in p.children) == sorted(t.label for t in themes)


def test_after_an_error_no_new_item_starts_and_the_started_ones_finish():
    started, ended = [], []

    async def work(i):
        started.append(i)
        await asyncio.sleep(0.001 * (i + 1))
        if i == 0:
            raise RuntimeError("first")
        ended.append(i)

    async def run():
        await gather_capped(list(range(6)), work, 2)

    with pytest.raises(RuntimeError, match="first"):
        asyncio.run(run())
    assert (started, ended) == ([0, 1], [1])
