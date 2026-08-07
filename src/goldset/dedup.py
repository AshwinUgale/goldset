"""Deduplication by embedding similarity (spec §III.5 Dedup, deep-design Tool 3 Trap 3).

Merging near-duplicate inputs keeps the suite lean, but the threshold is an **equivalence
judgment**, not a fact: set it too high and genuinely distinct cases stay separate (bloat), too low
and distinct-but-similar cases are wrongly merged (a lost test). There is no universal value. So the
tool does three honest things (Trap 3): (1) the threshold is **exposed** with a sane default; (2)
pairs merge only at or above it; (3) pairs in a **review band** just below it are **surfaced as
borderline for a human**, never silently merged or silently dropped.

Merging is a union-find over the ``sim >= threshold`` graph; each group's representative is its
medoid (the most central member), so the kept case is the typical one, not an arbitrary first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .embedding import Embedder, default_embedder
from .models import LogEntry


class _UnionFind:
    def __init__(self, ids: list[str]):
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass
class DedupResult:
    """The outcome of a dedup pass.

    - ``groups`` — each a list of merged ids, representative first.
    - ``representative_of`` — maps every non-representative id to its representative.
    - ``borderline`` — ``(id_a, id_b, sim)`` pairs in ``[threshold - review_band, threshold)``:
      similar enough to *question*, not similar enough to auto-merge. Surfaced for human review.
    """

    groups: list[list[str]] = field(default_factory=list)
    representative_of: dict[str, str] = field(default_factory=dict)
    borderline: list[tuple[str, str, float]] = field(default_factory=list)
    threshold: float = 0.9
    review_band: float = 0.05

    @property
    def representatives(self) -> list[str]:
        return [g[0] for g in self.groups]

    @property
    def duplicates_removed(self) -> int:
        return sum(len(g) - 1 for g in self.groups)

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "review_band": self.review_band,
            "n_groups": len(self.groups),
            "duplicates_removed": self.duplicates_removed,
            "borderline": [
                {"a": a, "b": b, "sim": round(s, 4)} for a, b, s in self.borderline
            ],
        }


def dedupe_vectors(
    ids: list[str],
    vectors: np.ndarray,
    *,
    threshold: float = 0.9,
    review_band: float = 0.05,
) -> DedupResult:
    """Union-find dedup over cosine similarity of pre-embedded (L2-normalized) ``vectors``.

    ``ids[i]`` labels row ``i``. Pairs at or above ``threshold`` merge; pairs within the review band
    below it are recorded as borderline (only when the two are not already merged transitively).
    """
    n = len(ids)
    uf = _UnionFind(ids)
    borderline: list[tuple[str, str, float]] = []
    if n > 1:
        sims = vectors @ vectors.T
        low = threshold - review_band
        for i in range(n):
            for j in range(i + 1, n):
                s = float(sims[i, j])
                if s >= threshold:
                    uf.union(ids[i], ids[j])
                elif s >= low:
                    borderline.append((ids[i], ids[j], s))

    # Assemble groups in stable order; representative = medoid within the group.
    index = {i: r for r, i in enumerate(ids)}
    grouped: dict[str, list[str]] = {}
    for i in ids:
        grouped.setdefault(uf.find(i), []).append(i)

    groups: list[list[str]] = []
    representative_of: dict[str, str] = {}
    for members in grouped.values():
        rep = _medoid_id(members, vectors, index)
        ordered = [rep] + [m for m in members if m != rep]
        groups.append(ordered)
        for m in ordered[1:]:
            representative_of[m] = rep

    # Drop borderline pairs that ended up merged anyway (transitively same group).
    borderline = [(a, b, s) for a, b, s in borderline if uf.find(a) != uf.find(b)]

    return DedupResult(
        groups=groups,
        representative_of=representative_of,
        borderline=borderline,
        threshold=threshold,
        review_band=review_band,
    )


def _medoid_id(members: list[str], vectors: np.ndarray, index: dict[str, int]) -> str:
    if len(members) == 1:
        return members[0]
    rows = [index[m] for m in members]
    sub = vectors[rows]
    scores = (sub @ sub.T).sum(axis=1)
    return members[int(np.argmax(scores))]


def dedupe_entries(
    entries: list[LogEntry],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.9,
    review_band: float = 0.05,
) -> DedupResult:
    """Convenience: embed ``entries`` and dedupe them by input similarity."""
    embedder = embedder or default_embedder()
    if not entries:
        return DedupResult(threshold=threshold, review_band=review_band)
    vectors = embedder.embed([e.input for e in entries])
    return dedupe_vectors(
        [e.id for e in entries], vectors, threshold=threshold, review_band=review_band
    )
