"""Split each text into its separate points, before the embeddings.

One review often praises one thing and complains about another, in the words of its
company or language. A point is one plain English sentence about one thing, so texts
that mean the same sit closer together.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from feedback_clustering.cluster_core import PointSchema, PointsSchema, parse_points, points_prompt
from feedback_clustering.cluster_pipeline import ClusterItem
from feedback_clustering.cluster_strategies import DEFAULT_CONCURRENCY, gather_capped
from feedback_clustering.llm import LlmFn, LlmRefused

KINDS = ("praise", "complaint", "request")


@dataclass
class PointSplitter:
    """An `Enricher`: each item becomes one item for each point in it.

    A point keeps the metadata of its text, and adds `kind`, `quote` and `original_id`.
    A text with no point in it, such as "good", stays as it is, so that nothing is lost.

    The splitter remembers the texts that it has split. So praise and complaints can go in
    two runs, with `only`, and the second run makes no new calls to split.

    A batch that the model refuses is split again, one text at a time.
    """

    domain: str = ""  # what the texts are, for the prompt
    kinds: Sequence[str] = ()  # keep only the points of these kinds; empty = all, and the texts with no point
    batch_size: int = 8
    max_points: int = 3
    concurrency: int = DEFAULT_CONCURRENCY
    # Gets each text that the model refuses, which then has no points. Without it, a refusal stops the run.
    on_refused: Callable[[str], None] | None = None
    _done: dict[str, list[PointSchema]] = field(default_factory=dict, repr=False)

    @property
    def key(self) -> str:
        return f"points|{self.domain}|{','.join(sorted(self.kinds))}|{self.max_points}"

    def only(self, *kinds: str) -> PointSplitter:
        """The same splitter, with the same memory, for the points of some kinds."""
        if unknown := set(kinds) - set(KINDS):
            raise ValueError(f"unknown kinds {sorted(unknown)}; choose from {KINDS}")
        return replace(self, kinds=kinds)

    async def __call__(self, items: list[ClusterItem], llm: LlmFn) -> list[ClusterItem]:
        new = list(dict.fromkeys(item.text for item in items if item.text not in self._done))

        async def split(texts: list[str]) -> None:
            try:
                raw = await llm(points_prompt(texts, domain=self.domain, max_points=self.max_points), PointsSchema)
            except LlmRefused:
                if len(texts) > 1:
                    for text in texts:
                        await split([text])
                    return
                if self.on_refused is None:
                    raise
                self.on_refused(texts[0])
                raw = PointsSchema(points=[]).model_dump_json()
            self._done.update(zip(texts, parse_points(raw, texts, self.max_points)))

        await gather_capped(
            [new[i : i + self.batch_size] for i in range(0, len(new), self.batch_size)], split, self.concurrency
        )

        out: list[tuple[str, dict[str, str]]] = []
        for item in items:
            origin = {**item.metadata, "original_id": str(item.id)}
            points = self._done[item.text]
            if not points and not self.kinds:
                out.append((item.text, origin))
            for p in points:
                if not self.kinds or p.kind in self.kinds:
                    text = f"{p.aspect.strip()}: {p.point.strip()}" if p.aspect.strip() else p.point.strip()
                    out.append((text, {**origin, "kind": p.kind, "quote": p.quote}))
        return [ClusterItem(i, text, metadata) for i, (text, metadata) in enumerate(out)]
