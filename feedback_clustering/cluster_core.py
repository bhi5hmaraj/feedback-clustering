"""Pure decisions for clustering: types, prompts, LLM-reply parsers, embedding geometry.

No I/O here. The async orchestration is `cluster_strategies`; the fetch/persist
shell is `cluster_pipeline`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ValidationError
from scipy.cluster.vq import kmeans2

# Sentinel label for items that fit no theme.
OTHER = "OTHER"


@dataclass(frozen=True)
class Theme:
    label: str
    description: str


class ThemeSchema(BaseModel):
    """LLM reply schema for one theme — reused wherever the LLM proposes or names one."""

    label: str
    description: str = ""


class ThemesSchema(BaseModel):
    """LLM reply schema for theme induction."""

    themes: list[ThemeSchema]


@dataclass(frozen=True)
class Assignment:
    """A single-label assignment: the chosen label, the distribution behind it, and a
    `fit` in [0, 1] for how decisively the item belongs to that label."""

    label: str  # the mode (argmax of dist): a known theme label or OTHER
    dist: dict[str, float]  # normalized weights over known labels (+ OTHER)
    fit: float  # decisiveness; each strategy documents its measure (parse_assignment / assign_by_centroid)


class _LabelProb(BaseModel):
    label: str
    prob: float


class AssignmentSchema(BaseModel):
    """LLM reply schema for assignment — a sparse distribution over labels."""

    labels: list[_LabelProb]


class PointSchema(BaseModel):
    """One thing that one text says."""

    text: int  # the number of the text in the prompt
    kind: Literal["praise", "complaint", "request"]
    aspect: str
    point: str
    quote: str


class PointsSchema(BaseModel):
    """LLM reply schema for the split of a batch of texts into points."""

    points: list[PointSchema]


def points_prompt(texts: list[str], *, domain: str = "", max_points: int = 3) -> str:
    """Prompt asking the LLM to split each text into its separate points."""
    numbered = json.dumps([{"number": i, "text": t} for i, t in enumerate(texts, 1)], ensure_ascii=False, indent=1)
    return (
        f"Below are {domain or 'pieces of feedback'}, as a JSON list. Split each text into its separate points, "
        f"at most {max_points} for each text, the most important first.\n\n"
        "For each point give:\n"
        "- text: the number of the text\n"
        "- kind: praise, complaint or request, from what the text says\n"
        "- aspect: the part of the product or service that the point is about, in 1 to 3 plain words. "
        "Use the same words for the same part\n"
        "- point: one plain English sentence of 8 to 20 words that makes sense without the text: what happened, "
        "and to what kind of thing. Translate other languages. Leave out the names of companies, people and places\n"
        "- quote: 3 to 12 words, copied exactly from the text, that show the point\n\n"
        'Give no point for a text with no reason in it, such as "good". Do not guess a reason that is not there.\n\n'
        f"Texts:\n{numbered}\n\n"
        'Return ONLY JSON: {"points": [{"text": 1, "kind": "complaint", "aspect": "...", "point": "...", "quote": "..."}]}'
    )


def parse_points(raw: str, texts: list[str], max_points: int = 3) -> list[list[PointSchema]]:
    """The points of each text. A point whose quote is not in its text is made up, so it is left out."""
    out: list[list[PointSchema]] = [[] for _ in texts]
    for p in parse_reply(raw, PointsSchema).points:
        if not 1 <= p.text <= len(texts) or not p.point.strip():
            continue
        quote, own = _words(p.quote), out[p.text - 1]
        if quote and quote in _words(texts[p.text - 1]) and len(own) < max_points:
            own.append(p)
    return out


def _words(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def induction_sample_size(n_items: int, k: int) -> int:
    """How many exemplars induction reads: enough to see ~15 per wanted theme, at least 150."""
    return min(n_items, max(150, k * 15))


def sample_exemplars(embeddings: np.ndarray, n: int, *, seed: int = 0) -> list[int]:
    """Pick `n` diverse item indices for theme induction (ClusterFusion stage 1).

    k-means here is only a sampler: it partitions the embedding space so the
    induction prompt sees the whole space, not just the head topics. It does not
    decide the final clusters — the LLM does. Returns up to `n` indices (fewer if
    k-means leaves empty clusters).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    total = len(embeddings)
    if n >= total:
        return list(range(total))

    arr = np.asarray(embeddings, dtype=np.float64)
    # The better start costs total * n * n: minutes for a large corpus, and for a sample a random start is good enough.
    centroids, labels = kmeans2(arr, n, minit="++" if total <= 2000 else "points", seed=seed)
    picks: set[int] = set()
    for c in range(len(centroids)):
        members = np.where(labels == c)[0]
        if members.size == 0:
            continue
        nearest = members[np.argmin(np.linalg.norm(arr[members] - centroids[c], axis=1))]
        picks.add(int(nearest))
    return sorted(picks)


def induce_prompt(sample_texts: list[str], k: int, *, domain: str = "", steer: str | None = None) -> str:
    """Prompt asking the LLM to propose up to `k` themes from a sample.

    `domain` frames what the items are and the grouping goal (source-supplied, e.g.
    "user product feedback, grouped for feature prioritization"); `steer` is optional
    per-run guidance layered on top.
    """
    items = "\n".join(f"- {t}" for t in sample_texts)
    subject = domain or "items"
    steer_line = f"\nGrouping guidance: {steer}" if steer else ""
    return (
        f"Below is a representative sample of {subject}. Propose at most {k} distinct "
        f"themes that group them; labels short and imperative.{steer_line}\n\n"
        f"Sample:\n{items}\n\n"
        f'Return ONLY JSON: {{"themes": [{{"label": "...", "description": "one line"}}]}}'
    )


def parse_themes(raw: str, k: int) -> list[Theme]:
    """Validate an induction reply into at most `k` themes."""
    parsed = parse_reply(raw, ThemesSchema)
    return [Theme(t.label.strip(), t.description.strip()) for t in parsed.themes if t.label.strip()][:k]


def assign_prompt(text: str, labels: list[str]) -> str:
    return (
        f"Themes: {labels}\n\n"
        f"Give a probability distribution over the theme labels for this feedback: list "
        f"only the labels that plausibly apply (most likely first) with probabilities that "
        f"sum to about 1. Use {OTHER} if it may not fit any theme.\n\n"
        f"Feedback: {text}\n\n"
        f'Return ONLY JSON: {{"labels": [{{"label": "...", "prob": 0.0}}]}}'
    )


def parse_assignment(raw: str, labels: list[str]) -> Assignment:
    """Parse the LLM's label distribution into a normalized `Assignment`.

    Maps each returned label to a known one (case-insensitive, substring-tolerant),
    sums and normalizes their probabilities, and takes the mode as the single
    label. Unrecognized labels are dropped; if nothing maps, it is OTHER. `fit`
    is the top label's normalized probability — the LLM's own decisiveness.
    """
    lookup = {label.lower(): label for label in labels}
    scores: dict[str, float] = {}
    try:
        for lp in parse_reply(raw, AssignmentSchema).labels:
            canon = _match_label(lp.label, lookup)
            if canon is not None and lp.prob > 0:
                scores[canon] = scores.get(canon, 0.0) + lp.prob
    except (ValidationError, ValueError):
        pass
    if not scores:
        return Assignment(OTHER, {OTHER: 1.0}, 1.0)
    total = sum(scores.values())
    dist = {label: prob / total for label, prob in scores.items()}
    best = max(dist, key=dist.__getitem__)
    return Assignment(best, dist, dist[best])


def _match_label(raw_label: str, lookup: dict[str, str]) -> str | None:
    """Map a model-returned label to a known theme label, OTHER, or None."""
    pick = raw_label.strip().strip("`\"' ").lower()
    if pick in lookup:
        return lookup[pick]
    if pick == OTHER.lower():
        return OTHER
    for low, label in lookup.items():  # tolerate words echoed around the label
        if low and low in pick:
            return label
    return None


def name_cluster_prompt(members: list[str], contrast: list[str], *, domain: str = "", steer: str | None = None) -> str:
    """Clio-style contrastive naming: describe the members, set apart from nearby other clusters."""
    subject = domain or "items"
    steer_line = f"\nFocus the label on: {steer}" if steer else ""
    members_block = "\n".join(f"- {t}" for t in members)
    contrast_block = "\n".join(f"- {t}" for t in contrast)
    return (
        f"These {subject} all belong to ONE cluster:\n{members_block}\n\n"
        f"For contrast, these belong to OTHER clusters — do NOT describe them:\n{contrast_block}\n\n"
        f"Give a short imperative label and a one-line description that fit ONLY the first group "
        f"and set it apart from the rest.{steer_line}\n"
        f'Return ONLY JSON: {{"label": "...", "description": "..."}}'
    )


def closest_members(members: np.ndarray, embeddings: np.ndarray, centroid: np.ndarray, n: int) -> list[int]:
    """The `n` cluster members nearest the centroid — the clearest representatives."""
    d = np.linalg.norm(embeddings[members] - centroid, axis=1)
    return [int(members[i]) for i in np.argsort(d)[:n]]


def contrastive_neighbors(
    c: int, embeddings: np.ndarray, centroid: np.ndarray, labels: np.ndarray, n: int
) -> list[int]:
    """The `n` items from OTHER clusters nearest this centroid — the boundary cases."""
    others = np.where(labels != c)[0]
    if others.size == 0:
        return []
    d = np.linalg.norm(embeddings[others] - centroid, axis=1)
    return [int(others[i]) for i in np.argsort(d)[:n]]


def assign_by_centroid(
    embeddings: np.ndarray, centroids: np.ndarray, theme_by_cluster: dict[int, Theme]
) -> list[Assignment]:
    """Assign each item to its nearest named centroid.

    `dist` is a softmax over centroid distances, for display. `fit` is the margin between the
    nearest and second-nearest centroid: 1 when the item sits squarely in one cluster, ~0 on a
    boundary. The raw softmax makes a poor confidence (near-uniform over many centroids in
    high-dim space), so `fit` uses the margin instead.
    """
    if not theme_by_cluster:
        return [Assignment(OTHER, {OTHER: 1.0}, 1.0) for _ in embeddings]
    named = sorted(theme_by_cluster)
    labels = [theme_by_cluster[c].label for c in named]
    named_centroids = centroids[named]
    out: list[Assignment] = []
    for emb in embeddings:
        d = np.linalg.norm(named_centroids - emb, axis=1)
        order = np.argsort(d)
        nearest = d[order[0]]
        second = d[order[1]] if len(d) > 1 else nearest * 2
        fit = float(1 - nearest / second) if second > 0 else 1.0
        dist = {labels[i]: round(float(p), 3) for i, p in enumerate(_softmax(-d))}
        out.append(Assignment(labels[int(order[0])], dist, round(fit, 3)))
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def parse_reply[M: BaseModel](raw: str, model: type[M]) -> M:
    """Validate an LLM reply against `model`.

    Primary path: the reply is schema-constrained JSON (Gemini `response_schema`),
    so validate it directly. Fallback: a provider that ignored the schema may wrap
    the JSON in prose, so extract and validate that.
    """
    try:
        return model.model_validate_json(raw)
    except (ValidationError, ValueError):
        return model.model_validate(_extract_json(raw))


def _extract_json(text: str) -> object:
    """Parse JSON from an LLM reply, tolerating prose or code fences around it."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in LLM reply: {text[:200]}")
    return json.loads(match.group())
