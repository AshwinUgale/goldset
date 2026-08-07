"""Phase 6 — drift detection on new traffic."""

from __future__ import annotations

from goldset.clustering import cluster_entries
from goldset.drift import detect_drift
from goldset.models import LogEntry
from goldset.workspace import Workspace


def _clustered_ws() -> Workspace:
    entries = [
        LogEntry.create("how do I cancel my subscription", "x"),
        LogEntry.create("please cancel my subscription now", "x"),
        LogEntry.create("cancel subscription help", "x"),
        LogEntry.create("reset my password please", "x"),
        LogEntry.create("i forgot my password reset", "x"),
    ]
    ws = Workspace(entries=entries)
    ws.clustering = cluster_entries(entries, threshold=0.4)
    return ws


def test_known_intent_is_covered_novel_intent_is_flagged():
    ws = _clustered_ws()
    new = [
        LogEntry.create("cancel my subscription right away", "x"),  # known -> covered
        LogEntry.create("what is the airspeed velocity of a swallow", "x"),  # novel
    ]
    report = detect_drift(ws, new, threshold=0.3)
    by_id = {e.entry_id: e for e in report.entries}
    assert by_id[new[0].id].novel is False
    assert by_id[new[1].id].novel is True
    assert report.novel_fraction == 0.5


def test_no_clustering_makes_everything_novel():
    ws = Workspace(entries=[LogEntry.create("a", "x")])  # no clustering
    report = detect_drift(ws, [LogEntry.create("b", "x")], threshold=0.5)
    assert len(report.novel) == 1
    assert report.novel[0].nearest_cluster is None


def test_empty_new_traffic():
    ws = _clustered_ws()
    report = detect_drift(ws, [])
    assert report.entries == []
    assert report.novel_fraction == 0.0
