"""Clustering strategies: async orchestration of `embed`/`llm` calls over `cluster_core`.

- `ClusterFusion`: the LLM induces themes from a diverse sample, then classifies every item.
- `ClioClusterer`: k-means forms the clusters, the LLM names each (Anthropic's Clio).

`build_hierarchy` rolls either strategy's themes up into named parent clusters.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from scipy.cluster.vq import kmeans2

from feedback_clustering.cluster_core import (
    OTHER,
    Assignment,
    AssignmentSchema,
    Theme,
    ThemeSchema,
    ThemesSchema,
    assign_by_centroid,
    assign_prompt,
    closest_members,
    contrastive_neighbors,
    induce_prompt,
    induction_sample_size,
    name_cluster_prompt,
    parse_assignment,
    parse_reply,
    parse_themes,
    sample_exemplars,
)
from feedback_clustering.llm import LlmFn

# The injected embedding port; the LLM port is `LlmFn`.
EmbedFn = Callable[[str], Awaitable[list[float]]]  # text -> embedding vector

# Cap on concurrent LLM/embed calls — one call per item would otherwise flood the
# provider. Tune to the provider's rate limit.
DEFAULT_CONCURRENCY = 24

# Observer for stage transitions; the shell wires it to persist progress, tests record it.
StageFn = Callable[[str], Awaitable[None]]


class Stage(StrEnum):
    """Pipeline stages for live run progress; the shell emits FETCHING, ENRICHING
    and PERSISTING, the strategies the rest."""

    FETCHING = "fetching"
    ENRICHING = "enriching"
    EMBEDDING = "embedding"
    INDUCING = "inducing"
    ASSIGNING = "assigning"
    RECLUSTERING = "reclustering_other"
    PERSISTING = "persisting"


async def _emit(on_stage: StageFn | None, stage: Stage) -> None:
    if on_stage is not None:
        await on_stage(stage)


class ClusterStrategy(Protocol):
    """A clustering algorithm over the `embed`/`llm` ports; the shell picks one from config.

    `recurse_other` / `other_k` only apply to strategies that can leave an OTHER residual.
    """

    async def run(
        self, texts: list[str], *, recurse_other: bool = False, other_k: int = 8, on_stage: StageFn | None = None
    ) -> tuple[list[Theme], list[Assignment]]: ...


async def gather_capped[I, R](items: list[I], fn: Callable[[I], Awaitable[R]], concurrency: int) -> list[R]:
    """Run `fn` over items concurrently, capped at `concurrency`, order preserved.

    After an error no new item starts. The ones that work finish first, because their calls are paid.
    """
    sem = asyncio.Semaphore(concurrency)
    errors: list[Exception] = []

    async def capped(item: I) -> R | None:
        async with sem:
            if not errors:
                try:
                    return await fn(item)
                except Exception as e:  # noqa: BLE001 (raised below)
                    errors.append(e)
        return None

    out = await asyncio.gather(*(capped(item) for item in items))
    if errors:
        raise errors[0]
    return out  # type: ignore[return-value]


@dataclass
class ClusterFusion:
    """Embed -> sample -> induce -> assign: the LLM defines the themes, then
    classifies every item."""

    embed: EmbedFn
    llm: LlmFn
    k: int = 20
    steer: str | None = None
    domain: str = ""
    concurrency: int = DEFAULT_CONCURRENCY
    sample_size: int | None = None
    seed: int = 0

    async def run(
        self, texts: list[str], *, recurse_other: bool = False, other_k: int = 8, on_stage: StageFn | None = None
    ) -> tuple[list[Theme], list[Assignment]]:
        """Returns the induced themes and a per-text `Assignment` aligned to `texts`.

        With `recurse_other`, the OTHER residual is re-clustered once into up to
        `other_k` sub-themes (reusing the embeddings already computed). `on_stage`, if
        given, is called with each `Stage` as the pipeline crosses it, for live progress.
        """
        if not texts:
            return [], []
        await _emit(on_stage, Stage.EMBEDDING)
        embeddings = await self.embed_all(texts)
        await _emit(on_stage, Stage.INDUCING)
        themes = await self.induce(texts, embeddings)
        await _emit(on_stage, Stage.ASSIGNING)
        assignments = await self.assign(texts, themes)
        if recurse_other:
            await _emit(on_stage, Stage.RECLUSTERING)
            return await self._recurse_other(texts, embeddings, themes, assignments, other_k)
        return themes, assignments

    async def embed_all(self, texts: list[str]) -> np.ndarray:
        return np.asarray(await gather_capped(texts, self.embed, self.concurrency), dtype=np.float64)

    async def induce(self, texts: list[str], embeddings: np.ndarray) -> list[Theme]:
        size = self.sample_size or induction_sample_size(len(texts), self.k)
        # In a thread, as k-means can take seconds and the event loop may serve others.
        picks = await asyncio.to_thread(sample_exemplars, embeddings, size, seed=self.seed)
        sample = [texts[i] for i in picks]
        return parse_themes(
            await self.llm(induce_prompt(sample, self.k, domain=self.domain, steer=self.steer), ThemesSchema), self.k
        )

    async def assign(self, texts: list[str], themes: list[Theme]) -> list[Assignment]:
        labels = [t.label for t in themes]

        async def one(text: str) -> Assignment:
            return parse_assignment(await self.llm(assign_prompt(text, labels), AssignmentSchema), labels)

        return await gather_capped(texts, one, self.concurrency)

    async def _recurse_other(
        self,
        texts: list[str],
        embeddings: np.ndarray,
        themes: list[Theme],
        assignments: list[Assignment],
        other_k: int,
    ) -> tuple[list[Theme], list[Assignment]]:
        """Induce+assign again over just the OTHER items; `run` documents when this fires."""
        idx = [i for i, a in enumerate(assignments) if a.label == OTHER]
        if len(idx) < 2:
            return themes, assignments
        sub = ClusterFusion(embed=self.embed, llm=self.llm, k=other_k, concurrency=self.concurrency, seed=self.seed)
        sub_texts = [texts[i] for i in idx]
        sub_themes = await sub.induce(sub_texts, embeddings[idx])
        sub_assignments = await sub.assign(sub_texts, sub_themes)
        known = {t.label for t in themes}
        # a sub-theme that re-derives an existing label merges into that theme
        merged = themes + [t for t in sub_themes if t.label not in known]
        for j, i in enumerate(idx):
            assignments[i] = sub_assignments[j]
        return merged, assignments


@dataclass
class ClioClusterer:
    """k-means forms the clusters, the LLM names each, items go to their nearest
    centroid (Anthropic's Clio).

    `fit` is the centroid margin (see `assign_by_centroid`), not comparable to
    `ClusterFusion`'s. `recurse_other`/`other_k` are ignored — no OTHER residual.
    """

    embed: EmbedFn
    llm: LlmFn
    k: int = 20
    steer: str | None = None
    domain: str = ""
    concurrency: int = DEFAULT_CONCURRENCY
    sample_size: int | None = None  # unused; kept for interface parity with ClusterFusion
    seed: int = 0

    async def run(
        self, texts: list[str], *, recurse_other: bool = False, other_k: int = 8, on_stage: StageFn | None = None
    ) -> tuple[list[Theme], list[Assignment]]:
        if not texts:
            return [], []
        await _emit(on_stage, Stage.EMBEDDING)
        embeddings = np.asarray(await gather_capped(texts, self.embed, self.concurrency), dtype=np.float64)
        await _emit(on_stage, Stage.INDUCING)
        centroids, labels = await asyncio.to_thread(
            kmeans2, embeddings, min(self.k, len(texts)), minit="++", seed=self.seed
        )
        theme_by_cluster = await self._name_clusters(texts, embeddings, centroids, labels)
        await _emit(on_stage, Stage.ASSIGNING)
        assignments = assign_by_centroid(embeddings, centroids, theme_by_cluster)
        return list(theme_by_cluster.values()), assignments

    async def _name_clusters(
        self, texts: list[str], embeddings: np.ndarray, centroids: np.ndarray, labels: np.ndarray
    ) -> dict[int, Theme]:
        async def name_one(c: int) -> tuple[int, Theme] | None:
            members = np.where(labels == c)[0]
            if members.size == 0:
                return None
            member_texts = [texts[i] for i in closest_members(members, embeddings, centroids[c], 8)]
            contrast_texts = [texts[i] for i in contrastive_neighbors(c, embeddings, centroids[c], labels, 6)]
            raw = await self.llm(
                name_cluster_prompt(member_texts, contrast_texts, domain=self.domain, steer=self.steer), ThemeSchema
            )
            parsed = parse_reply(raw, ThemeSchema)
            label = parsed.label.strip()
            return (c, Theme(label, parsed.description.strip())) if label else None

        named = await gather_capped(list(range(len(centroids))), name_one, self.concurrency)
        return {pair[0]: pair[1] for pair in named if pair is not None}


@dataclass(frozen=True)
class Parent:
    """A higher-level cluster grouping base themes into a tree level."""

    label: str
    description: str
    children: list[str]  # base theme labels rolled up under this parent


async def build_hierarchy(
    themes: list[Theme],
    *,
    embed: EmbedFn,
    llm: LlmFn,
    parent_k: int,
    domain: str = "",
    concurrency: int = DEFAULT_CONCURRENCY,
    seed: int = 0,
) -> list[Parent]:
    """Roll base themes up one level, Clio-style: embed each theme's description,
    k-means into `parent_k` groups, LLM names each contrastively. Returns [] when
    there are too few themes to roll up."""
    if parent_k < 2 or len(themes) <= parent_k:
        return []
    descs = [f"{t.label}. {t.description}".strip(". ") for t in themes]
    embs = np.asarray(await gather_capped(descs, embed, concurrency), dtype=np.float64)
    centroids, labels = kmeans2(embs, parent_k, minit="++", seed=seed)

    async def name_parent(c: int) -> Parent | None:
        members = np.where(labels == c)[0]
        if members.size == 0:
            return None
        member_descs = [descs[i] for i in members]
        contrast = [descs[i] for i in contrastive_neighbors(c, embs, centroids[c], labels, 4)]
        parsed = parse_reply(
            await llm(name_cluster_prompt(member_descs, contrast, domain=domain), ThemeSchema), ThemeSchema
        )
        label = parsed.label.strip()
        return Parent(label, parsed.description.strip(), [themes[i].label for i in members]) if label else None

    named = await gather_capped(list(range(len(centroids))), name_parent, concurrency)
    return [p for p in named if p is not None]
