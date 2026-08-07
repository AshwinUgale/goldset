"""Phase 6 — failure-mining backlog view."""

from __future__ import annotations

from goldset.models import (
    Assertion,
    AssertionKind,
    GoldenCase,
    LogEntry,
    TrustTier,
)
from goldset.priority import mine_failures
from goldset.suite import Suite
from goldset.workspace import Workspace


def test_mining_lists_unconfirmed_signal_entries():
    e1 = LogEntry.create("angry about a charge", "x", signals={"thumbs_down": True})
    e2 = LogEntry.create("escalate this now", "x", signals={"escalated": True})
    e3 = LogEntry.create("happy path", "x")  # no signal
    ws = Workspace(entries=[e1, e2, e3])
    report = mine_failures(ws)
    assert report.signals_present is True
    ids = {u["entry_id"] for u in report.unconfirmed}
    assert e1.id in ids and e2.id in ids
    assert e3.id not in ids  # no signal, not in the backlog


def test_confirmed_source_leaves_backlog():
    e1 = LogEntry.create("angry about a charge", "x", signals={"thumbs_down": True})
    ws = Workspace(entries=[e1])
    # confirm a case sourced from e1 -> it drops off the backlog
    case = GoldenCase.from_log_entry(e1)
    case.assertions = [Assertion(AssertionKind.MUST_MENTION, "refund")]
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    ws.suite = Suite(cases=[case])
    report = mine_failures(ws)
    assert all(u["entry_id"] != e1.id for u in report.unconfirmed)


def test_no_signals_disclosed():
    ws = Workspace(entries=[LogEntry.create("plain", "x")])
    report = mine_failures(ws)
    assert report.signals_present is False
    assert report.unconfirmed == []
