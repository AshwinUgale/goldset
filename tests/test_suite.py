"""Phase 0 — the candidate-vs-golden gate (spec §III.8 gate 1)."""

from __future__ import annotations

import pytest

from goldset.models import Assertion, AssertionKind, GoldenCase, LogEntry, SetRole, TrustTier
from goldset.suite import NotGoldenError, Suite


def _candidate(input_text: str, output: str) -> GoldenCase:
    return GoldenCase.from_log_entry(LogEntry.create(input_text, output))


def _confirmed(input_text: str) -> GoldenCase:
    case = _candidate(input_text, "suggested")
    case.assertions = [Assertion(AssertionKind.MUST_MENTION, "x")]
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    return case


def test_empty_suite_cannot_export_golden():
    with pytest.raises(NotGoldenError):
        Suite().require_golden()


def test_suite_with_any_candidate_blocks_golden_export():
    suite = Suite(cases=[_confirmed("a"), _candidate("b", "past output")])
    assert not suite.is_fully_confirmed
    with pytest.raises(NotGoldenError) as ei:
        suite.require_golden()
    # the error names exactly the unconfirmed case, so the block is actionable
    (candidate,) = [c for c in suite.cases if not c.is_golden]
    assert ei.value.unconfirmed_ids == [candidate.id]


def test_fully_confirmed_suite_exports_golden():
    suite = Suite(cases=[_confirmed("a"), _confirmed("b")])
    assert suite.is_fully_confirmed
    exported = suite.require_golden()
    assert len(exported) == 2


def test_golden_and_candidate_partitions():
    good, bad = _confirmed("a"), _candidate("b", "out")
    suite = Suite(cases=[good, bad])
    assert suite.golden_cases == [good]
    assert suite.candidate_cases == [bad]


def test_counts_disclosure():
    suite = Suite(cases=[_confirmed("a"), _candidate("b", "out"), _candidate("c", "out")])
    counts = suite.counts()
    assert counts["total"] == 3
    assert counts["golden"] == 1
    assert counts["candidate"] == 2
    assert counts["by_trust_tier"][TrustTier.UNCONFIRMED.value] == 2
    assert counts["by_trust_tier"][TrustTier.HUMAN_CONFIRMED.value] == 1
    assert counts["by_set_role"][SetRole.CANDIDATE_POOL.value] == 3


def test_suite_round_trips_and_saves(tmp_path):
    suite = Suite(name="demo", cases=[_confirmed("a"), _candidate("b", "out")])
    path = tmp_path / "suite.json"
    suite.save(path)
    loaded = Suite.load(path)
    assert loaded.name == "demo"
    assert [c.id for c in loaded.cases] == [c.id for c in suite.cases]
    assert loaded.counts() == suite.counts()
