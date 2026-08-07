"""Phase 3 — priority preservation: signal-mined + rare intents (Trap 4)."""

from __future__ import annotations

from goldset.clustering import cluster_entries
from goldset.models import LogEntry
from goldset.priority import (
    ESCALATION,
    HIGH_COST,
    NEGATIVE_FEEDBACK,
    RARE_INTENT,
    SAFETY_INCIDENT,
    TOOL_ERROR,
    preserve,
    signals_present,
)


def test_detects_each_signal_kind():
    entries = [
        LogEntry.create("a", "x", signals={"thumbs_down": True}),
        LogEntry.create("b", "x", signals={"escalated": True}),
        LogEntry.create("c", "x", signals={"status": "error"}),
        LogEntry.create("d", "x", signals={"safety_flag": True}),
        LogEntry.create("e", "x", signals={"cost_usd": 1.5}),
        LogEntry.create("f", "x", signals={"rating": 1}),
    ]
    p = preserve(entries, cost_threshold=1.0)
    assert NEGATIVE_FEEDBACK in p.reasons[entries[0].id]
    assert ESCALATION in p.reasons[entries[1].id]
    assert TOOL_ERROR in p.reasons[entries[2].id]
    assert SAFETY_INCIDENT in p.reasons[entries[3].id]
    assert HIGH_COST in p.reasons[entries[4].id]
    assert NEGATIVE_FEEDBACK in p.reasons[entries[5].id]  # low rating -> negative


def test_cost_threshold_respected():
    entries = [LogEntry.create("a", "x", signals={"cost_usd": 0.2})]
    assert preserve(entries, cost_threshold=1.0).reasons == {}  # below threshold, not preserved


def test_rare_intent_from_noise_cluster():
    entries = [
        LogEntry.create("reset my password", "x"),
        LogEntry.create("reset password please", "x"),
        LogEntry.create("reset the password now", "x"),
        LogEntry.create("a wildly unique one-off about quantum giraffes", "x"),
    ]
    clustering = cluster_entries(entries, threshold=0.4, min_cluster_size=2)
    p = preserve(entries, clustering)
    assert RARE_INTENT in p.reasons[entries[3].id]  # the singleton -> noise -> rare intent


def test_signals_present_disclosure():
    assert not signals_present([LogEntry.create("a", "x")])
    assert signals_present([LogEntry.create("a", "x", signals={"thumbs_down": True})])
    # no signals -> nothing preserved, and the flag discloses the degraded (frequency-only) mode
    p = preserve([LogEntry.create("a", "x")])
    assert p.signals_present is False
    assert p.reasons == {}
