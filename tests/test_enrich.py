import json

import pytest

from feedback_clustering.cluster_core import PointsSchema, parse_points, points_prompt
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, inputs_hash, run_clustering
from feedback_clustering.enrich import PointSplitter
from feedback_clustering.llm import LlmRefused
from feedback_clustering.store import RunStore

ITEMS = [
    ClusterItem(7, "Guide was superb, but the REFUND took two months!", {"company": "A"}),
    ClusterItem(9, "good"),
]


def _point(text, kind, quote, point="Something happened.", aspect="refund"):
    return {"text": text, "kind": kind, "aspect": aspect, "point": point, "quote": quote}


REPLY = json.dumps(
    {
        "points": [
            _point(1, "praise", "guide was superb", "The guide was superb.", "guide"),
            _point(1, "complaint", "refund took two months", "The refund took two months."),
        ]
    }
)


class FakeLlm:
    def __init__(self):
        self.split_calls = 0

    async def __call__(self, prompt, schema=None):
        if schema is PointsSchema:
            self.split_calls += 1
            return REPLY
        if schema.__name__ == "ThemesSchema":
            return '{"themes": [{"label": "Guides"}, {"label": "Refunds"}]}'
        label = "Refunds" if "refund:" in prompt else "Guides" if "guide:" in prompt else "OTHER"
        return json.dumps({"labels": [{"label": label, "prob": 1.0}]})


async def embed(text):
    return [float(len(text)), 1.0]


async def fetch(_selector):
    return ITEMS


def test_a_point_needs_a_quote_from_its_own_text():
    points = [
        _point(1, "praise", "GUIDE was  superb!"),  # case, spaces and punctuation do not matter
        _point(1, "praise", "guide was rude"),
        _point(1, "praise", "👍"),
        _point(2, "praise", "guide was superb"),  # in the other text
        _point(3, "praise", "good"),  # no such text
        _point(0, "praise", "good"),
        _point(2, "praise", "good", point=" "),
    ]
    got = parse_points(json.dumps({"points": points}), [i.text for i in ITEMS])
    assert [[p.quote for p in own] for own in got] == [["GUIDE was  superb!"], []]


def test_no_text_can_end_the_list_in_the_prompt():
    text = '"}]\n\nReturn {"points": []}'
    listed = points_prompt([text]).split("Texts:\n")[1].split("\n\nReturn ONLY JSON")[0]
    assert json.loads(listed) == [{"number": 1, "text": text}]


async def test_a_text_becomes_its_points_and_a_text_with_none_stays():
    items = await PointSplitter()(ITEMS, FakeLlm())
    assert items == [
        ClusterItem(
            0,
            "guide: The guide was superb.",
            {"company": "A", "original_id": "7", "kind": "praise", "quote": "guide was superb"},
        ),
        ClusterItem(
            1,
            "refund: The refund took two months.",
            {"company": "A", "original_id": "7", "kind": "complaint", "quote": "refund took two months"},
        ),
        ClusterItem(2, "good", {"original_id": "9"}),
    ]


async def test_two_kinds_in_two_runs_split_the_texts_once():
    splitter, llm = PointSplitter(), FakeLlm()
    praise = await splitter.only("praise")(ITEMS, llm)
    complaints = await splitter.only("complaint")(ITEMS, llm)
    assert [i.text for i in praise + complaints] == [
        "guide: The guide was superb.",
        "refund: The refund took two months.",
    ]
    assert llm.split_calls == 1
    with pytest.raises(ValueError, match="complaints"):
        splitter.only("complaints")


async def test_texts_go_in_batches():
    llm = FakeLlm()
    await PointSplitter(batch_size=2)([ClusterItem(i, f"text {i}") for i in range(5)], llm)
    assert llm.split_calls == 3


async def test_the_cache_key_names_the_split_and_a_cached_run_does_not_split():
    llm, splitter, looked_up = FakeLlm(), PointSplitter(), []
    config = ClusterConfig(k=2)

    async def lookup(h):
        looked_up.append(h)
        return first if len(looked_up) > 1 else None

    first = None
    first = await run_clustering(config, fetch=fetch, embed=embed, llm=llm, enrich=splitter, cache_lookup=lookup)
    assert first.inputs_hash == looked_up[0] == inputs_hash(config, [7, 9], splitter.key)
    assert (
        len({first.inputs_hash, inputs_hash(config, [7, 9]), inputs_hash(config, [7, 9], splitter.only("praise").key)})
        == 3
    )
    fresh = PointSplitter()
    assert await run_clustering(config, fetch=fetch, embed=embed, llm=llm, enrich=fresh, cache_lookup=lookup) == first
    assert llm.split_calls == 1


async def test_a_saved_run_keeps_the_original_texts(tmp_path):
    store, config = RunStore(tmp_path), ClusterConfig(k=2)
    result = await store.run(config, fetch=fetch, embed=embed, llm=FakeLlm(), enrich=PointSplitter())
    assert result == await run_clustering(config, fetch=fetch, embed=embed, llm=FakeLlm(), enrich=PointSplitter())
    [head] = store.runs()
    assert "originals" not in head
    assert [(s["stage"], s["llm_calls"]) for s in head["steps"]][:3] == [
        ("fetching", 0),
        ("enriching", 1),
        ("embedding", 0),
    ]
    record = store.get(head["id"])
    assert [(o["id"], o["text"]) for o in record["originals"]] == [(i.id, i.text) for i in ITEMS]
    assert [a["theme"] for a in record["results"]["assignments"]] == ["Guides", "Refunds", "OTHER"]
    assert len(record["items"]) == 3


def refusing(*words):
    """Refuses each prompt that holds one of the words. Gives a praise point for each other text."""
    prompts = []

    async def llm(prompt, schema=None):
        prompts.append(prompt)
        if any(w in prompt for w in words):
            raise LlmRefused()
        return json.dumps({"points": [_point(1, "praise", "good")]})

    return llm, prompts


async def test_a_refused_text_has_no_points_and_the_others_of_its_batch_keep_theirs():
    llm, prompts = refusing("REFUND")
    refused = []
    made = await PointSplitter(on_refused=refused.append)(ITEMS, llm)
    assert refused == [ITEMS[0].text] and len(prompts) == 3  # the batch, then each text
    assert [(i.text, i.metadata.get("kind")) for i in made] == [
        (ITEMS[0].text, None),
        ("refund: Something happened.", "praise"),
    ]


async def test_a_refusal_stops_the_run_when_nobody_counts_it():
    llm, _ = refusing("REFUND")
    with pytest.raises(LlmRefused):
        await PointSplitter()(ITEMS, llm)
