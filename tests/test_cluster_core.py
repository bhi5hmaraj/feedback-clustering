import json

import numpy as np
import pytest

from feedback_clustering.cluster_core import (
    OTHER,
    Assignment,
    parse_assignment,
    sample_exemplars,
)


def _dist_json(*pairs):
    """Serialize (label, prob) pairs as the assignment schema JSON the model returns."""
    return json.dumps({"labels": [{"label": label, "prob": prob} for label, prob in pairs]})


def test_sample_exemplars_picks_one_item_per_separated_cluster():
    embeddings = np.array([[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 9.9], [0.0, 20.0], [0.1, 20.1]])
    picks = set(sample_exemplars(embeddings, 3, seed=0))
    assert len(picks) == 3
    assert len(picks & {0, 1}) == 1
    assert len(picks & {2, 3}) == 1
    assert len(picks & {4, 5}) == 1


def test_sample_exemplars_returns_all_when_n_exceeds_total():
    embeddings = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert sample_exemplars(embeddings, 5) == [0, 1]


def test_sample_exemplars_rejects_nonpositive_n():
    with pytest.raises(ValueError):
        sample_exemplars(np.array([[0.0, 0.0]]), 0)


def test_parse_assignment_normalizes_and_takes_mode():
    a = parse_assignment(_dist_json(("Speed", 2.0), ("Export", 1.0)), ["Export", "Speed"])
    assert a.label == "Speed"
    assert abs(a.dist["Speed"] - 2 / 3) < 1e-9
    assert abs(a.dist["Export"] - 1 / 3) < 1e-9


def test_parse_assignment_is_case_insensitive_and_tolerates_extra_words():
    assert parse_assignment(_dist_json(("the export theme", 1.0)), ["Export"]).label == "Export"


def test_parse_assignment_falls_back_to_other_on_bad_json():
    assert parse_assignment("sorry, not json", ["Export"]) == Assignment(OTHER, {OTHER: 1.0}, 1.0)
