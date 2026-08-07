"""Phase 0 — data model: ids, round-trips, and the golden predicate."""

from __future__ import annotations

import pytest

from goldset.models import (
    Assertion,
    AssertionKind,
    CaseMetadata,
    GoldenCase,
    LogEntry,
    SetRole,
    TrustTier,
    stable_id,
)


def test_stable_id_is_deterministic_and_order_sensitive():
    assert stable_id("a", "b") == stable_id("a", "b")
    assert stable_id("a", "b") != stable_id("b", "a")
    assert stable_id("x", prefix="e_").startswith("e_")


def test_log_entry_create_derives_content_addressed_id():
    e1 = LogEntry.create("how do I cancel?", "You can cancel in settings.")
    e2 = LogEntry.create("how do I cancel?", "You can cancel in settings.")
    assert e1.id == e2.id  # same content -> same id (re-ingest stability)
    assert e1.id.startswith("e_")
    # different output -> different id
    assert LogEntry.create("how do I cancel?", "Different.").id != e1.id


def test_log_entry_round_trips_through_dict():
    e = LogEntry.create(
        "input text",
        "past output",
        meta={"model": "gpt-x"},
        timestamp=123.0,
        signals={"thumbs_down": True},
    )
    back = LogEntry.from_dict(e.to_dict())
    assert back == e


def test_log_entry_requires_input():
    with pytest.raises(ValueError):
        LogEntry.from_dict({"output": "no input here"})


def test_trust_tier_confirmed_semantics():
    assert not TrustTier.UNCONFIRMED.is_confirmed
    assert TrustTier.HUMAN_CONFIRMED.is_confirmed
    assert TrustTier.ORACLE_CONFIRMED.is_confirmed
    assert TrustTier.parse("nonsense") is TrustTier.UNCONFIRMED  # fail safe, not crash


def test_assertion_single_key_mapping_round_trip():
    a = Assertion.from_dict({"must_mention": "cancellation_date"})
    assert a.kind is AssertionKind.MUST_MENTION
    assert a.spec == "cancellation_date"
    assert a.to_dict() == {"must_mention": "cancellation_date"}


def test_assertion_rejects_multi_key_mapping():
    with pytest.raises(ValueError):
        Assertion.from_dict({"must_mention": "x", "must_not_claim": "y"})


def test_assertion_rejects_unknown_kind():
    with pytest.raises(ValueError):
        Assertion.from_dict({"telepathy": "value"})


def test_case_from_log_entry_is_unconfirmed_candidate():
    e = LogEntry.create("please cancel my plan", "Your plan is cancelled.")
    case = GoldenCase.from_log_entry(e)
    # the logged output is only a SUGGESTION, never the contract
    assert case.suggested_output == "Your plan is cancelled."
    assert case.expected_output is None
    assert case.assertions == []
    assert case.metadata.source_trace == e.id
    assert case.metadata.trust_tier is TrustTier.UNCONFIRMED
    assert case.metadata.set_role is SetRole.CANDIDATE_POOL
    # the spine predicate: not golden — no confirmation, no contract
    assert not case.has_contract
    assert not case.is_golden


def test_case_is_golden_requires_both_confirmation_and_contract():
    e = LogEntry.create("please cancel my plan", "Your plan is cancelled.")
    case = GoldenCase.from_log_entry(e)

    # confirmed but still no contract -> not golden
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    assert not case.is_golden

    # contract but reverted to unconfirmed -> not golden
    case.assertions = [Assertion(AssertionKind.MUST_MENTION, "cancellation")]
    case.metadata.trust_tier = TrustTier.UNCONFIRMED
    assert not case.is_golden

    # both -> golden
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    assert case.is_golden


def test_golden_case_round_trips_through_dict():
    case = GoldenCase(
        id="c_abc",
        input="cancel please",
        assertions=[
            Assertion(AssertionKind.MUST_MENTION, "cancellation_date"),
            Assertion(AssertionKind.TOOL_CALLED, {"name": "lookup_subscription"}),
        ],
        expected_output=None,
        suggested_output="ok cancelled",
        metadata=CaseMetadata(
            trust_tier=TrustTier.HUMAN_CONFIRMED,
            set_role=SetRole.REGRESSION,
            confirmed_by="ashwin",
            source_trace="e_123",
        ),
    )
    back = GoldenCase.from_dict(case.to_dict())
    assert back == case
