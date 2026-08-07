"""Candidate selection (spec §III.5 Candidate selection).

Turns the clustered corpus into a small, diverse pool of **candidate** cases for a human to confirm.
Per cluster it takes the medoid (the representative case), the boundary case (the most atypical
member — where the intent shades into another), and MMR-diversified fill so the pool is not three
paraphrases of the same query. Across the whole corpus it unions in every **priority-preserved**
entry (signal-mined failures and rare intents, §III.5 / Trap 4) so critical one-offs are never lost.
Finally it **dedupes** the pool (§III.5 / Trap 3) so near-identical picks collapse to one, with
borderline pairs surfaced for review.

Everything produced here is an *unconfirmed* :class:`GoldenCase` — a candidate, never golden. The
logged output rides along as ``suggested_output`` only; the human confirmation step (Phase 4) is
what can make any of it golden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .dedup import DedupResult, dedupe_vectors
from .embedding import Embedder, default_embedder
from .models import GoldenCase
from .priority import Preservation, preserve

if TYPE_CHECKING:
    from .workspace import Workspace

MEDOID = "medoid"
BOUNDARY = "boundary"
MMR = "mmr"


@dataclass
class SelectionResult:
    """The candidate pool plus the provenance of how it was built."""

    cases: list[GoldenCase] = field(default_factory=list)
    dedup: DedupResult | None = None
    preservation: Preservation | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_candidates": len(self.cases),
            "stats": self.stats,
            "dedup": self.dedup.to_dict() if self.dedup else None,
            "preservation": self.preservation.to_dict() if self.preservation else None,
        }


def _mmr_fill(
    member_rows: list[int],
    centroid: np.ndarray,
    vectors: np.ndarray,
    seeded: list[int],
    k: int,
    lam: float,
) -> list[int]:
    """Maximal-marginal-relevance picks from ``member_rows`` beyond the ``seeded`` rows.

    Each step adds the row maximizing ``lam*cos(row, centroid) - (1-lam)*max cos(row, chosen)`` —
    high relevance to the intent, low redundancy with what is already chosen. Deterministic:
    stable iteration, strict-greater tie-break keeps the earliest candidate.
    """
    chosen = list(seeded)
    remaining = [r for r in member_rows if r not in chosen]
    added: list[int] = []
    while remaining and len(chosen) < k:
        best, best_score = remaining[0], -np.inf
        for r in remaining:
            rel = float(np.dot(vectors[r], centroid))
            div = max((float(np.dot(vectors[r], vectors[c])) for c in chosen), default=0.0)
            score = lam * rel - (1.0 - lam) * div
            if score > best_score:
                best, best_score = r, score
        chosen.append(best)
        added.append(best)
        remaining.remove(best)
    return added


def select_candidates(
    workspace: Workspace,
    embedder: Embedder | None = None,
    *,
    per_cluster: int = 3,
    dedup_threshold: float = 0.92,
    review_band: float = 0.05,
    preserve_signals: bool = True,
    cost_threshold: float | None = None,
    mmr_lambda: float = 0.7,
) -> SelectionResult:
    """Build the candidate pool from a clustered workspace. Requires ``workspace.clustering``."""
    entries = workspace.entries
    clustering = workspace.clustering
    if not entries or clustering is None:
        return SelectionResult()

    embedder = embedder or default_embedder()
    vectors = embedder.embed([e.input for e in entries])
    row = {e.id: i for i, e in enumerate(entries)}

    # reason set per selected entry id (an entry can be selected for several reasons)
    reasons: dict[str, set[str]] = {}

    def mark(entry_id: str, reason: str) -> None:
        reasons.setdefault(entry_id, set()).add(reason)

    # -- per-cluster: medoid + boundary + MMR fill --------------------------------------------
    for cluster in clustering.non_noise:
        member_rows = [row[eid] for eid in cluster.entry_ids]
        centroid = vectors[member_rows].mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm

        mark(cluster.medoid_id, MEDOID)
        seeded = [row[cluster.medoid_id]]

        if cluster.size >= 2:
            # boundary = member least similar to the centroid (the atypical edge of the intent)
            sims = vectors[member_rows] @ centroid
            boundary_row = member_rows[int(np.argmin(sims))]
            boundary_id = entries[boundary_row].id
            if boundary_id != cluster.medoid_id:
                mark(boundary_id, BOUNDARY)
                seeded.append(boundary_row)

        for r in _mmr_fill(member_rows, centroid, vectors, seeded, per_cluster, mmr_lambda):
            mark(entries[r].id, MMR)

    # -- priority preservation: union in signal-mined + rare-intent entries -------------------
    preservation = (
        preserve(entries, clustering, cost_threshold=cost_threshold)
        if preserve_signals
        else Preservation()
    )
    for entry_id, rs in preservation.reasons.items():
        for r in rs:
            mark(entry_id, r)

    # -- dedup the candidate pool -------------------------------------------------------------
    candidate_ids = list(reasons)
    cand_rows = [row[i] for i in candidate_ids]
    dedup = dedupe_vectors(
        candidate_ids, vectors[cand_rows], threshold=dedup_threshold, review_band=review_band
    )
    # fold each merged duplicate's reasons into its representative
    for dupe_id, rep_id in dedup.representative_of.items():
        reasons[rep_id] |= reasons.get(dupe_id, set())

    # -- build unconfirmed candidate cases ----------------------------------------------------
    cases: list[GoldenCase] = []
    by_reason: dict[str, int] = {}
    for rep_id in dedup.representatives:
        entry = entries[row[rep_id]]
        case = GoldenCase.from_log_entry(entry)
        rs = sorted(reasons[rep_id])
        case.metadata.labels = {
            "cluster_id": clustering.cluster_for(rep_id),
            "selection_reasons": rs,
        }
        cases.append(case)
        for r in rs:
            by_reason[r] = by_reason.get(r, 0) + 1

    return SelectionResult(
        cases=cases,
        dedup=dedup,
        preservation=preservation,
        stats={
            "n_candidates": len(cases),
            "n_deduped": dedup.duplicates_removed,
            "n_borderline": len(dedup.borderline),
            "signals_present": preservation.signals_present,
            "by_reason": dict(sorted(by_reason.items())),
        },
    )
