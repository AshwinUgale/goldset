"""Phase 3 — candidate selection: medoid + boundary + MMR + preserved, deduped."""

from __future__ import annotations

from goldset.clustering import cluster_entries
from goldset.models import LogEntry, TrustTier
from goldset.selection import MEDOID, select_candidates
from goldset.workspace import Workspace


def _clustered_ws(entries: list[LogEntry], *, threshold=0.4, min_cluster_size=1) -> Workspace:
    ws = Workspace(entries=entries)
    ws.clustering = cluster_entries(entries, threshold=threshold, min_cluster_size=min_cluster_size)
    return ws


def test_selects_unconfirmed_candidates_with_reasons():
    entries = [
        LogEntry.create("cancel my subscription", "ok"),
        LogEntry.create("please cancel subscription", "ok"),
        LogEntry.create("weather in Paris", "sunny"),
        LogEntry.create("Paris weather tomorrow", "rain"),
    ]
    ws = _clustered_ws(entries)
    result = select_candidates(ws, per_cluster=2)
    assert result.cases  # produced some candidates
    # everything is an UNCONFIRMED candidate (never golden out of selection)
    assert all(c.metadata.trust_tier is TrustTier.UNCONFIRMED for c in result.cases)
    assert all(not c.is_golden for c in result.cases)
    # each carries a cluster id + selection reasons; at least one medoid
    assert all("cluster_id" in c.metadata.labels for c in result.cases)
    all_reasons = {r for c in result.cases for r in c.metadata.labels["selection_reasons"]}
    assert MEDOID in all_reasons


def test_preserved_signal_case_is_selected_even_if_atypical():
    entries = [
        LogEntry.create("cancel my subscription", "ok"),
        LogEntry.create("please cancel subscription", "ok"),
        LogEntry.create("cancel subscription now", "ok"),
        # a rare escalation in its own tiny intent, marked noise, but signal-bearing
        LogEntry.create(
            "this is an emergency, a charge I never authorized!",
            "escalating",
            signals={"escalated": True, "thumbs_down": True},
        ),
    ]
    ws = _clustered_ws(entries, threshold=0.45, min_cluster_size=2)
    result = select_candidates(ws, per_cluster=2)
    ids = {c.id for c in result.cases}
    # the escalation entry must survive into the candidate pool despite being a noise singleton
    from goldset.models import stable_id

    escalation_case_id = stable_id(entries[3].input, prefix="c_")
    assert escalation_case_id in ids
    assert result.stats["signals_present"] is True


def test_dedup_collapses_duplicate_candidates():
    entries = [
        LogEntry.create("cancel my subscription", "ok"),
        LogEntry.create("cancel my subscription", "ok"),  # exact dup
        LogEntry.create("cancel my subscription!", "ok"),  # near dup
    ]
    ws = _clustered_ws(entries, threshold=0.4)
    result = select_candidates(ws, per_cluster=5, dedup_threshold=0.85)
    # despite 3 near-identical inputs, the pool collapses toward one representative
    assert len(result.cases) == 1
    assert result.stats["n_deduped"] >= 1


def test_no_signals_flag_disclosed():
    entries = [LogEntry.create("cancel please", "ok"), LogEntry.create("cancel now", "ok")]
    ws = _clustered_ws(entries, threshold=0.4)
    result = select_candidates(ws)
    assert result.stats["signals_present"] is False


def test_empty_or_unclustered_returns_nothing():
    assert select_candidates(Workspace()).cases == []
    ws = Workspace(entries=[LogEntry.create("x", "y")])  # no clustering
    assert select_candidates(ws).cases == []
