"""Coverage over the intent taxonomy (spec §III.5 coverage model, §III.8 gate 2).

Coverage = the fraction of taxonomy nodes with at least one **confirmed** golden case. The trap
(deep-design Tool 3 Trap 2) is that when the taxonomy is *derived from the traffic itself* — the
clusters — coverage is **relative**: it can only ever measure representation of intents that already
appeared, never behaviours users have not yet tried. So a report built from clusters is labeled
``relative`` and says so on its face; supplying an external taxonomy (Phase 6) is what turns this
into absolute coverage-vs-spec.

A node counts as *covered* when some confirmed golden case belongs to it. A case belongs to a
cluster when its ``source_trace`` entry is in that cluster (or it carries a ``cluster_id`` label).
Until the labeling phase confirms cases, coverage is honestly ~0 and every cluster is a gap — the
report shows the shape of the work, not a fabricated green.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .clustering import NOISE_ID, Clustering
from .embedding import Embedder, default_embedder
from .taxonomy import TaxonomyNode

if TYPE_CHECKING:
    from .workspace import Workspace


@dataclass
class CoverageNode:
    """One taxonomy node (an intent cluster) and how well the suite covers it."""

    id: str
    label: str
    size: int  # number of ingested entries in this intent
    confirmed_cases: int  # confirmed golden cases belonging to it
    noise: bool = False

    @property
    def covered(self) -> bool:
        return self.confirmed_cases > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "size": self.size,
            "confirmed_cases": self.confirmed_cases,
            "covered": self.covered,
            "noise": self.noise,
        }


@dataclass
class CoverageReport:
    """A coverage summary. ``relative`` is True whenever the taxonomy came from the traffic."""

    nodes: list[CoverageNode] = field(default_factory=list)
    relative: bool = True
    taxonomy_source: str = "derived_clusters"

    @property
    def total_nodes(self) -> int:
        return len(self.nodes)

    @property
    def covered_nodes(self) -> int:
        return sum(1 for n in self.nodes if n.covered)

    @property
    def coverage_fraction(self) -> float:
        return self.covered_nodes / self.total_nodes if self.nodes else 0.0

    @property
    def gaps(self) -> list[CoverageNode]:
        """Uncovered nodes, largest first — the priority list for labeling."""
        return sorted(
            (n for n in self.nodes if not n.covered), key=lambda n: n.size, reverse=True
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative": self.relative,
            "taxonomy_source": self.taxonomy_source,
            "total_nodes": self.total_nodes,
            "covered_nodes": self.covered_nodes,
            "coverage_fraction": round(self.coverage_fraction, 4),
            "label": (
                "relative coverage (observed traffic only)"
                if self.relative
                else "absolute coverage (external taxonomy)"
            ),
            "nodes": [n.to_dict() for n in self.nodes],
            "gaps": [{"id": n.id, "label": n.label, "size": n.size} for n in self.gaps],
        }


def relative_coverage(workspace: Workspace, *, include_noise: bool = False) -> CoverageReport:
    """Build a **relative** coverage report from the workspace's clustering and confirmed cases.

    Requires that clustering has run; if it has not, the report is empty (the CLI treats that as a
    fail-closed "cluster first"). Noise is excluded from the denominator by default so coverage is
    measured over real intents, not the below-threshold bucket.
    """
    clustering = workspace.clustering
    if clustering is None:
        return CoverageReport(nodes=[], relative=True)

    confirmed_per_cluster = _confirmed_case_counts(workspace, clustering)
    nodes: list[CoverageNode] = []
    for cluster in clustering.clusters:
        if cluster.noise and not include_noise:
            continue
        nodes.append(
            CoverageNode(
                id=cluster.id,
                label=cluster.label,
                size=cluster.size,
                confirmed_cases=confirmed_per_cluster.get(cluster.id, 0),
                noise=cluster.noise,
            )
        )
    return CoverageReport(nodes=nodes, relative=True)


def absolute_coverage(
    workspace: Workspace,
    taxonomy: list[TaxonomyNode],
    embedder: Embedder | None = None,
    *,
    threshold: float = 0.4,
) -> CoverageReport:
    """Coverage of an **external** taxonomy (spec §III.8 gate 2) — the absolute, non-relative view.

    Each confirmed golden case is matched to the taxonomy node it is most similar to (by embedding
    cosine); a node is covered when at least one confirmed case matches it at or above the
    ``threshold``. Nodes with no match are real gaps — including intents that never appeared, which
    relative coverage is blind to. ``relative`` is False here.
    """
    embedder = embedder or default_embedder()
    confirmed = workspace.suite.golden_cases
    node_text = [n.text for n in taxonomy]
    node_vecs = embedder.embed(node_text)

    covered_counts = {n.id: 0 for n in taxonomy}
    if confirmed:
        case_vecs = embedder.embed([c.input for c in confirmed])
        sims = case_vecs @ node_vecs.T  # (n_cases, n_nodes)
        for r in range(sims.shape[0]):
            j = int(np.argmax(sims[r]))
            if float(sims[r, j]) >= threshold:
                covered_counts[taxonomy[j].id] += 1

    nodes = [
        CoverageNode(id=n.id, label=n.label, size=0, confirmed_cases=covered_counts[n.id])
        for n in taxonomy
    ]
    return CoverageReport(nodes=nodes, relative=False, taxonomy_source="external")


def _confirmed_case_counts(workspace: Workspace, clustering: Clustering) -> dict[str, int]:
    """Count confirmed golden cases per cluster id (via each case's source entry or label)."""
    counts: dict[str, int] = {}
    for case in workspace.suite.cases:
        if not case.is_golden:
            continue
        cluster_id = case.metadata.labels.get("cluster_id")
        if cluster_id is None and case.metadata.source_trace:
            cluster_id = clustering.cluster_for(case.metadata.source_trace)
        if cluster_id and cluster_id != NOISE_ID:
            counts[cluster_id] = counts.get(cluster_id, 0) + 1
    return counts
