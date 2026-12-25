"""Clustering shell: fetch items, run a strategy, roll up and persist the results.

All I/O is injected as ports (`fetch`, `embed`, `llm`, `persist`, `cache_lookup`);
`ClusterConfig` is plain/serializable.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Protocol

from feedback_clustering.cluster_core import OTHER, Assignment, Theme
from feedback_clustering.cluster_strategies import (
    ClioClusterer,
    ClusterFusion,
    ClusterStrategy,
    EmbedFn,
    Stage,
    StageFn,
    build_hierarchy,
)
from feedback_clustering.llm import LlmFn, LlmProvider


@dataclass
class ClusterItem:
    id: int
    text: str
    metadata: dict[str, str] = field(default_factory=dict)  # opaque facets for rollup/display


@dataclass
class ClusterConfig:
    source: str = ""
    domain: str = ""  # prompt framing, supplied by the Source
    model: str = "gemini-2.5-flash-lite"  # cache key only; an `LlmProvider` replaces it with its own model
    strategy: str = "induce_assign"  # "induce_assign" (LLM taxonomy) | "kmeans_name" (Clio-style)
    k: int = 20
    steer: str | None = None
    rollup_key: str | None = None  # which metadata key to tally (feedback_type / agent / app)
    selector: dict = field(default_factory=dict)  # opaque source query (limit/since/ids/...)
    recurse_other: bool = False
    other_k: int = 8
    hierarchy_k: int = 0  # >=2 rolls base themes up into that many parent clusters (0 = flat)
    concurrency: int = 24
    sample_size: int | None = None
    seed: int = 0


@dataclass
class ClusterResult:
    inputs_hash: str
    summary: dict
    themes: list[dict]
    assignments: list[dict]
    parents: list[dict] = field(default_factory=list)  # optional roll-up level (parent -> child themes)

    def to_results(self) -> dict:
        """The `results` JSON persisted on the job / read by the explorer."""
        return {"themes": self.themes, "assignments": self.assignments, "parents": self.parents}

    @classmethod
    def from_results(cls, inputs_hash: str, summary: dict, results: dict) -> ClusterResult:
        return cls(
            inputs_hash,
            summary,
            results.get("themes", []),
            results.get("assignments", []),
            results.get("parents", []),
        )


class Enricher(Protocol):
    """An optional step before the embeddings: it turns the items into the ones to cluster."""

    key: str  # goes into the cache key: change it when the same items would come out different

    async def __call__(self, items: list[ClusterItem], llm: LlmFn) -> list[ClusterItem]: ...


FetchFn = Callable[[dict], Awaitable[list[ClusterItem]]]  # (selector) -> items
PersistFn = Callable[[ClusterResult], Awaitable[None]]
CacheLookupFn = Callable[[str], Awaitable["ClusterResult | None"]]  # (inputs_hash) -> cached result | None


def inputs_hash(config: ClusterConfig, item_ids: list[int], enrich_key: str = "") -> str:
    """Fingerprint a run's output determinants: model, strategy, k, seed, steer, domain, the corpus, and the enricher
    if any. The key of a `PointSplitter` holds the kinds of points that it keeps.

    limit/source/filters only decide *which* ids come back, and the ids are hashed
    directly — so two queries that select the same corpus dedup correctly.
    """
    payload = json.dumps(
        {
            "model": config.model,
            "strategy": config.strategy,
            "k": config.k,
            "seed": config.seed,
            "steer": config.steer,
            "domain": config.domain,
            "ids": sorted(item_ids),
            **({"enrich": enrich_key} if enrich_key else {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def with_provider_model(config: ClusterConfig, llm: LlmFn) -> ClusterConfig:
    """The cache key must name the model that answers, and a provider knows its model."""
    return replace(config, model=llm.model) if isinstance(llm, LlmProvider) else config


async def run_clustering(
    config: ClusterConfig,
    *,
    fetch: FetchFn,
    embed: EmbedFn,
    llm: LlmFn,
    enrich: Enricher | None = None,
    persist: PersistFn | None = None,
    cache_lookup: CacheLookupFn | None = None,
    on_stage: StageFn | None = None,
) -> ClusterResult:
    config = with_provider_model(config, llm)

    async def stage(s: Stage) -> None:
        if on_stage is not None:
            await on_stage(s)

    await stage(Stage.FETCHING)
    items = await fetch(config.selector)
    h = inputs_hash(config, [item.id for item in items], enrich.key if enrich else "")
    if cache_lookup is not None:
        cached = await cache_lookup(h)
        if cached is not None:  # identical inputs already clustered — reuse, skip the LLM pass
            if persist is not None:
                await stage(Stage.PERSISTING)
                await persist(cached)
            return cached
    if enrich is not None:
        await stage(Stage.ENRICHING)
        items = await enrich(items, llm)
    strategy_cls = ClioClusterer if config.strategy == "kmeans_name" else ClusterFusion
    clusterer: ClusterStrategy = strategy_cls(
        embed=embed,
        llm=llm,
        k=config.k,
        steer=config.steer,
        domain=config.domain,
        concurrency=config.concurrency,
        sample_size=config.sample_size,
        seed=config.seed,
    )
    themes, assignments = await clusterer.run(
        [item.text for item in items],
        recurse_other=config.recurse_other,
        other_k=config.other_k,
        on_stage=on_stage,
    )
    result = shape_result(config, h, items, themes, assignments)
    if config.hierarchy_k >= 2:
        parents = await build_hierarchy(
            themes,
            embed=embed,
            llm=llm,
            parent_k=config.hierarchy_k,
            domain=config.domain,
            concurrency=config.concurrency,
            seed=config.seed,
        )
        result.parents = [{"label": p.label, "description": p.description, "children": p.children} for p in parents]
    if persist is not None:
        await stage(Stage.PERSISTING)
        await persist(result)
    return result


def shape_result(
    config: ClusterConfig, h: str, items: list[ClusterItem], themes: list[Theme], assignments: list[Assignment]
) -> ClusterResult:
    """Turn raw themes + per-item assignments into the persisted/served rows:
    per-theme rollups (count/pct/fit/metadata_mix) plus per-item assignments."""
    rows: list[dict] = []
    members: dict[str, list[dict]] = {}
    for item, a in zip(items, assignments):
        row = {
            "item_id": item.id,
            "theme": a.label,
            "fit": round(a.fit, 3),
            "dist": {k: round(v, 3) for k, v in a.dist.items()},
            "metadata": item.metadata,
        }
        rows.append(row)
        members.setdefault(a.label, []).append(row)

    # One row for each label: the model can give the same one twice, or OTHER.
    descriptions: dict[str, str] = {}
    for t in [*(t for t in themes if t.label != OTHER), Theme(OTHER, "")]:
        descriptions.setdefault(t.label, t.description)
    total = len(rows)
    nodes = [
        {
            "label": label,
            "description": description,
            "count": len(group),
            "pct": round(100 * len(group) / total) if total else 0,
            "fit": round(sum(m["fit"] for m in group) / len(group), 2),
            "metadata_mix": _metadata_mix(group, config.rollup_key),
        }
        for label, description in descriptions.items()
        if (group := members.get(label, []))
    ]
    nodes.sort(key=lambda n: n["count"], reverse=True)
    return ClusterResult(
        inputs_hash=h,
        summary={"n_items": total, "n_themes": sum(1 for n in nodes if n["label"] != OTHER)},
        themes=nodes,
        assignments=rows,
    )


def _metadata_mix(group: list[dict], rollup_key: str | None) -> dict[str, int]:
    if not rollup_key:
        return {}
    return dict(Counter((m["metadata"].get(rollup_key) or "unknown") for m in group))
