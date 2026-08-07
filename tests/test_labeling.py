"""Phase 4 — human-in-the-loop labeling (the required confirmation step)."""

from __future__ import annotations

import pytest

from goldset.labeling import (
    LabelDecision,
    apply_decision,
    parse_assertion_line,
    run_labeling,
)
from goldset.models import AssertionKind, GoldenCase, LogEntry, TrustTier
from goldset.suite import Suite
from goldset.workspace import Workspace


def _candidate(text: str, output: str = "suggested") -> GoldenCase:
    case = GoldenCase.from_log_entry(LogEntry.create(text, output))
    case.metadata.labels = {"cluster_id": "k_x"}
    return case


class _ScriptedIO:
    """Feeds a fixed list of answers to input_fn and captures output."""

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.out: list[str] = []

    def input_fn(self, prompt: str = "") -> str:
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def output_fn(self, msg: str) -> None:
        self.out.append(msg)


def test_parse_assertion_lines():
    assert parse_assertion_line("must_mention: cancellation_date") == \
        parse_assertion_line("must_mention:cancellation_date")
    a = parse_assertion_line("must_mention: cancellation_date")
    assert a.kind is AssertionKind.MUST_MENTION and a.spec == "cancellation_date"

    tool = parse_assertion_line("tool_called: lookup_subscription")
    assert tool.kind is AssertionKind.TOOL_CALLED and tool.spec == {"name": "lookup_subscription"}

    state = parse_assertion_line("final_state: status=cancellation_pending")
    assert state.spec == {"status": "cancellation_pending"}

    with pytest.raises(ValueError):
        parse_assertion_line("no colon here")


def test_apply_decision_confirm_makes_golden():
    case = _candidate("cancel please")
    decision = LabelDecision(
        action="confirm", assertions=[parse_assertion_line("must_mention: settings")]
    )
    apply_decision(case, decision, confirmed_by="ashwin", now="2026-08-07T00:00:00Z")
    assert case.is_golden
    assert case.metadata.trust_tier is TrustTier.HUMAN_CONFIRMED
    assert case.metadata.confirmed_by == "ashwin"
    assert case.metadata.confirmed_at == "2026-08-07T00:00:00Z"


def test_cannot_confirm_empty_contract():
    case = _candidate("x")
    with pytest.raises(ValueError):
        apply_decision(case, LabelDecision(action="confirm"), confirmed_by="a")
    assert not case.is_golden  # unchanged


def test_retire_and_skip_never_make_golden():
    case = _candidate("x")
    apply_decision(case, LabelDecision(action="retire", retirement_reason="dupe"), confirmed_by="a")
    assert not case.is_golden
    assert case.metadata.retirement_reason == "dupe"

    case2 = _candidate("y")
    apply_decision(case2, LabelDecision(action="skip"), confirmed_by="a")
    assert not case2.is_golden
    assert case2.metadata.last_reviewed_at is not None


def test_run_labeling_confirms_via_scripted_io():
    ws = Workspace(suite=Suite(cases=[_candidate("how do I cancel"), _candidate("reset password")]))
    # case 1: assert -> two assertions -> blank; case 2: skip
    io = _ScriptedIO(
        ["a", "must_mention: settings", "must_not_claim: refund_completed", "", "s"]
    )
    summary = run_labeling(
        ws,
        confirmed_by="ashwin",
        input_fn=io.input_fn,
        output_fn=io.output_fn,
        now_fn=lambda: "2026-08-07T00:00:00Z",
    )
    assert summary.confirmed == 1
    assert summary.skipped == 1
    golden = ws.suite.golden_cases
    assert len(golden) == 1
    assert len(golden[0].assertions) == 2


def test_run_labeling_quit_leaves_rest_candidate():
    ws = Workspace(suite=Suite(cases=[_candidate("a"), _candidate("b")]))
    io = _ScriptedIO(["q"])
    summary = run_labeling(ws, confirmed_by="x", input_fn=io.input_fn, output_fn=io.output_fn)
    assert summary.quit_early
    assert ws.suite.golden_cases == []


def test_run_labeling_eof_is_graceful():
    ws = Workspace(suite=Suite(cases=[_candidate("a")]))
    io = _ScriptedIO([])  # immediate EOF
    summary = run_labeling(ws, confirmed_by="x", input_fn=io.input_fn, output_fn=io.output_fn)
    assert summary.quit_early
    assert summary.confirmed == 0
