"""Drift detection on new traffic (spec §III.5 Drift detector, §III.2 drift).

Once a suite exists, the question is whether *new* traffic still looks like the traffic it was built
from. Drift = new inputs whose intent is unrepresented in the current clusters. The detector embeds
each new entry and finds its nearest existing cluster centroid; an entry whose best similarity falls
below ``threshold`` is **novel** — a candidate new intent the suite does not yet cover.

This is a risk signal, not a verdict (the same honesty as relative coverage): a novel entry might be
a genuinely new behaviour, or just an outlier phrasing of a known one near the threshold. The report
surfaces the nearest cluster and the similarity so a human can judge, and groups the novel entries
so they can be fed back through ingest → cluster → label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .clustering import NOISE_ID
from .embedding import Embedder, default_embedder
from .models import LogEntry

if TYPE_CHECKING:
    from .workspace import Workspace


@dataclass
class DriftEntry:
    entry_id: str
    input: str
    nearest_cluster: str | None
    similarity: float
    novel: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "input": self.input,
            "nearest_cluster": self.nearest_cluster,
            "similarity": round(self.similarity, 4),
            "novel": self.novel,
        }


@dataclass
class DriftReport:
    entries: list[DriftEntry] = field(default_factory=list)
    threshold: float = 0.5

    @property
    def novel(self) -> list[DriftEntry]:
        return [e for e in self.entries if e.novel]

    @property
    def covered(self) -> list[DriftEntry]:
        return [e for e in self.entries if not e.novel]

    @property
    def novel_fraction(self) -> float:
        return len(self.novel) / len(self.entries) if self.entries else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "n_new": len(self.entries),
            "n_novel": len(self.novel),
            "novel_fraction": round(self.novel_fraction, 4),
            "novel": [e.to_dict() for e in self.novel],
        }


def cluster_centroids(workspace: Workspace, embedder: Embedder) -> dict[str, np.ndarray]:
    """Recompute the (L2-normalized) centroid of each non-noise cluster from its members."""
    clustering = workspace.clustering
    if clustering is None or not workspace.entries:
        return {}
    vectors = embedder.embed([e.input for e in workspace.entries])
    row = {e.id: i for i, e in enumerate(workspace.entries)}
    centroids: dict[str, np.ndarray] = {}
    for cluster in clustering.non_noise:
        rows = [row[eid] for eid in cluster.entry_ids if eid in row]
        if not rows:
            continue
        c = vectors[rows].mean(axis=0)
        n = np.linalg.norm(c)
        centroids[cluster.id] = c / n if n > 0 else c
    return centroids


def detect_drift(
    workspace: Workspace,
    new_entries: list[LogEntry],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.5,
) -> DriftReport:
    """Classify each new entry as covered by an existing intent or **novel** (drift)."""
    embedder = embedder or default_embedder()
    centroids = cluster_centroids(workspace, embedder)
    report = DriftReport(threshold=threshold)
    if not new_entries:
        return report

    ids = list(centroids.keys())
    if not ids:
        # No taxonomy to compare against: everything is novel by definition (fail-closed honesty).
        for e in new_entries:
            report.entries.append(DriftEntry(e.id, e.input, None, 0.0, novel=True))
        return report

    matrix = np.vstack([centroids[i] for i in ids])
    new_vecs = embedder.embed([e.input for e in new_entries])
    for e, v in zip(new_entries, new_vecs, strict=True):
        sims = matrix @ v
        best = int(np.argmax(sims))
        best_sim = float(sims[best])
        nearest = ids[best]
        novel = best_sim < threshold
        report.entries.append(
            DriftEntry(e.id, e.input, None if nearest == NOISE_ID else nearest, best_sim, novel)
        )
    return report
