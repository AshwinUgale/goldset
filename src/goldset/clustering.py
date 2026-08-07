"""Cluster inputs by intent (spec §III.5 Embed + cluster).

Groups the ingested inputs into intent clusters so candidate selection, coverage, and drift have a
taxonomy to work against. The core is a **deterministic greedy leader** clusterer (dependency-free):
process entries in a stable order, assign each to the nearest existing cluster centroid if the
cosine similarity clears ``threshold``, otherwise open a new cluster. It needs no ``k`` and no
sklearn, and — because the order and tie-breaks are fixed — the same inputs always yield the same
clusters. HDBSCAN (the ``[cluster]`` extra) is the density-based upgrade for real corpora; this
module exposes a slot for it but does not depend on it.

Each cluster gets a **candidate intent label** (spec §III.5: "summarize each cluster into a
candidate intent label") — here the salient shared tokens of its members, with the medoid input as
a human-readable exemplar. Labels are *candidates* for a human to rename, never asserted as the
true intent. ``min_cluster_size`` marks small clusters as ``noise`` (like HDBSCAN); priority
preservation (Phase 3) is what rescues a small-but-important cluster from being discarded.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .embedding import Embedder, default_embedder
from .models import LogEntry, stable_id

NOISE_ID = "noise"

# A small stopword list so labels surface salient tokens, not "the"/"a"/"how".
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "for", "with", "at",
    "by", "from", "up", "about", "into", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "how", "what", "why", "when", "where", "who", "i", "you", "my", "me",
    "we", "it", "this", "that", "can", "could", "would", "should", "will", "please", "there",
}
_WORD = re.compile(r"\w+")


@dataclass
class Cluster:
    """One intent cluster: its members, a medoid exemplar, and a candidate label."""

    id: str
    label: str
    entry_ids: list[str]
    medoid_id: str
    noise: bool = False

    @property
    def size(self) -> int:
        return len(self.entry_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "entry_ids": list(self.entry_ids),
            "medoid_id": self.medoid_id,
            "noise": self.noise,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Cluster:
        return cls(
            id=data["id"],
            label=data.get("label", ""),
            entry_ids=list(data.get("entry_ids") or []),
            medoid_id=data.get("medoid_id", ""),
            noise=bool(data.get("noise", False)),
        )


@dataclass
class Clustering:
    """The full clustering result: clusters, per-entry assignment, and the params used."""

    clusters: list[Cluster] = field(default_factory=list)
    assignments: dict[str, str] = field(default_factory=dict)  # entry_id -> cluster_id
    params: dict[str, Any] = field(default_factory=dict)

    def cluster_for(self, entry_id: str) -> str | None:
        return self.assignments.get(entry_id)

    @property
    def non_noise(self) -> list[Cluster]:
        return [c for c in self.clusters if not c.noise]

    def to_dict(self) -> dict[str, Any]:
        return {
            "clusters": [c.to_dict() for c in self.clusters],
            "assignments": dict(self.assignments),
            "params": self.params,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Clustering:
        return cls(
            clusters=[Cluster.from_dict(c) for c in (data.get("clusters") or [])],
            assignments=dict(data.get("assignments") or {}),
            params=data.get("params") or {},
        )


def _label_for(texts: list[str], top_k: int = 3) -> str:
    """A candidate intent label: the most frequent salient tokens shared across ``texts``."""
    counter: Counter[str] = Counter()
    for t in texts:
        seen = {w for w in _WORD.findall(t.lower()) if w not in _STOPWORDS and len(w) > 2}
        counter.update(seen)
    common = [w for w, _ in counter.most_common(top_k)]
    return ", ".join(common) if common else "(unlabeled)"


def _medoid(indices: list[int], vectors: np.ndarray) -> int:
    """Return the index (within ``indices``) whose vector is most central (max summed cosine)."""
    if len(indices) == 1:
        return indices[0]
    sub = vectors[indices]  # (m, d), already L2-normalized -> cosine = dot
    sims = sub @ sub.T
    scores = sims.sum(axis=1)
    return indices[int(np.argmax(scores))]


def cluster_entries(
    entries: list[LogEntry],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.5,
    min_cluster_size: int = 1,
) -> Clustering:
    """Greedy leader clustering of ``entries`` by cosine on their input embeddings.

    ``threshold`` is the cosine cutoff to join an existing cluster; ``min_cluster_size`` marks
    smaller clusters as noise. Deterministic in the input order. Returns a :class:`Clustering`.
    """
    embedder = embedder or default_embedder()
    if not entries:
        return Clustering(params={"threshold": threshold, "min_cluster_size": min_cluster_size})

    vectors = embedder.embed([e.input for e in entries])
    centroids: list[np.ndarray] = []
    members: list[list[int]] = []

    for i in range(len(entries)):
        v = vectors[i]
        best_c, best_sim = -1, threshold
        for ci, centroid in enumerate(centroids):
            sim = float(np.dot(v, centroid))
            if sim >= best_sim:
                best_c, best_sim = ci, sim
        if best_c == -1:
            centroids.append(v.copy())
            members.append([i])
        else:
            members[best_c].append(i)
            # Update centroid to the (renormalized) mean of its members.
            m = vectors[members[best_c]].mean(axis=0)
            n = np.linalg.norm(m)
            centroids[best_c] = m / n if n > 0 else m

    clusters: list[Cluster] = []
    assignments: dict[str, str] = {}
    noise_idxs: list[int] = []  # all members of sub-threshold clusters, merged into one bucket
    for idxs in members:
        if len(idxs) < min_cluster_size:
            noise_idxs.extend(idxs)
            continue
        medoid_i = _medoid(idxs, vectors)
        cid = stable_id(entries[medoid_i].input, prefix="k_")
        # Disambiguate the rare id collision between two non-noise clusters.
        if any(c.id == cid for c in clusters):
            cid = stable_id(entries[medoid_i].input, len(clusters), prefix="k_")
        clusters.append(
            Cluster(
                id=cid,
                label=_label_for([entries[i].input for i in idxs]),
                entry_ids=[entries[i].id for i in idxs],
                medoid_id=entries[medoid_i].id,
                noise=False,
            )
        )
        for i in idxs:
            assignments[entries[i].id] = cid

    if noise_idxs:
        medoid_i = _medoid(noise_idxs, vectors)
        clusters.append(
            Cluster(
                id=NOISE_ID,
                label="(noise / below min_cluster_size)",
                entry_ids=[entries[i].id for i in noise_idxs],
                medoid_id=entries[medoid_i].id,
                noise=True,
            )
        )
        for i in noise_idxs:
            assignments[entries[i].id] = NOISE_ID

    return Clustering(
        clusters=clusters,
        assignments=assignments,
        params={"threshold": threshold, "min_cluster_size": min_cluster_size, "method": "greedy"},
    )
