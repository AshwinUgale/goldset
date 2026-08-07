"""Phase 2 — relative coverage over the derived taxonomy."""

from __future__ import annotations

from goldset.clustering import cluster_entries
from goldset.coverage import relative_coverage
from goldset.models import (
    Assertion,
    AssertionKind,
    GoldenCase,
    LogEntry,
    TrustTier,
)
from goldset.suite import Suite
from goldset.workspace import Workspace


def _ws() -> Workspace:
    entries = [
        LogEntry.create("cancel my subscription", "ok"),
        LogEntry.create("cancel subscription now", "ok"),
        LogEntry.create("what is the weather in Paris", "sunny"),
        LogEntry.create("weather in Paris tomorrow", "rain"),
    ]
    ws = Workspace(entries=entries)
    ws.clustering = cluster_entries(entries, threshold=0.35)
    return ws


def test_coverage_is_labeled_relative_and_all_gaps_before_confirmation():
    ws = _ws()
    report = relative_coverage(ws)
    assert report.relative is True
    assert "relative" in report.to_dict()["label"]
    # nothing confirmed yet -> zero coverage, every intent is a gap
    assert report.covered_nodes == 0
    assert report.coverage_fraction == 0.0
    assert len(report.gaps) == report.total_nodes


def test_confirmed_case_covers_its_cluster():
    ws = _ws()
    # confirm a golden case sourced from the first cancel entry
    cancel_entry = ws.entries[0]
    case = GoldenCase.from_log_entry(cancel_entry)
    case.assertions = [Assertion(AssertionKind.MUST_MENTION, "cancellation")]
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    ws.suite = Suite(cases=[case])

    report = relative_coverage(ws)
    assert report.covered_nodes == 1
    # the covered node is the cancel cluster
    cancel_cluster_id = ws.clustering.cluster_for(cancel_entry.id)
    covered = [n for n in report.nodes if n.covered]
    assert covered[0].id == cancel_cluster_id


def test_unconfirmed_case_does_not_cover():
    ws = _ws()
    case = GoldenCase.from_log_entry(ws.entries[0])  # unconfirmed candidate
    ws.suite = Suite(cases=[case])
    assert relative_coverage(ws).covered_nodes == 0


def test_no_clustering_yields_empty_report():
    ws = Workspace(entries=[LogEntry.create("x", "y")])
    assert relative_coverage(ws).total_nodes == 0
