"""Phase 4 — export gate + promptfoo exporter (spec §III.8 gate 1)."""

from __future__ import annotations

import pytest
import yaml

from goldset.export import NothingGoldenError, export_promptfoo_yaml, to_promptfoo
from goldset.models import (
    Assertion,
    AssertionKind,
    GoldenCase,
    LogEntry,
    TrustTier,
)
from goldset.suite import Suite


def _confirmed(text: str, assertions: list[Assertion]) -> GoldenCase:
    case = GoldenCase.from_log_entry(LogEntry.create(text, "out"))
    case.assertions = assertions
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    return case


def _candidate(text: str) -> GoldenCase:
    return GoldenCase.from_log_entry(LogEntry.create(text, "out"))


def test_golden_export_blocked_when_nothing_confirmed():
    suite = Suite(cases=[_candidate("a"), _candidate("b")])
    with pytest.raises(NothingGoldenError):
        to_promptfoo(suite)


def test_golden_export_emits_only_confirmed_cases():
    suite = Suite(
        cases=[
            _confirmed("cancel", [Assertion(AssertionKind.MUST_MENTION, "settings")]),
            _candidate("still a candidate"),
        ]
    )
    config = to_promptfoo(suite)
    assert config["goldset"]["golden"] is True
    assert len(config["tests"]) == 1  # the candidate is excluded
    assert config["tests"][0]["vars"]["input"] == "cancel"


def test_assertion_mapping_to_promptfoo():
    case = _confirmed(
        "cancel",
        [
            Assertion(AssertionKind.MUST_MENTION, "cancellation_date"),
            Assertion(AssertionKind.MUST_NOT_CLAIM, "refund_completed"),
            Assertion(AssertionKind.TOOL_CALLED, {"name": "lookup_subscription"}),
        ],
    )
    test = to_promptfoo(Suite(cases=[case]))["tests"][0]
    types = {a["type"] for a in test["assert"]}
    assert "icontains" in types  # must_mention
    assert "not-icontains" in types  # must_not_claim
    # tool_called has no native promptfoo check -> carried in metadata, disclosed
    assert test["metadata"]["structural_assertions"] == [
        {"tool_called": {"name": "lookup_subscription"}}
    ]


def test_include_candidates_marks_whole_artifact_not_golden():
    suite = Suite(
        cases=[
            _confirmed("cancel", [Assertion(AssertionKind.MUST_MENTION, "x")]),
            _candidate("candidate"),
        ]
    )
    config = to_promptfoo(suite, include_candidates=True)
    assert config["goldset"]["golden"] is False  # not fully confirmed
    assert len(config["tests"]) == 2


def test_yaml_header_warns_for_candidate_artifact():
    suite = Suite(cases=[_candidate("a")])
    text = export_promptfoo_yaml(suite, include_candidates=True)
    assert "golden=False" in text
    assert "CANDIDATE set" in text
    # valid YAML after the comment header
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    parsed = yaml.safe_load(body)
    assert parsed["goldset"]["golden"] is False


def test_expected_output_becomes_equals_assert():
    case = GoldenCase.from_log_entry(LogEntry.create("2+2", "4"))
    case.expected_output = "4"
    case.metadata.trust_tier = TrustTier.ORACLE_CONFIRMED
    test = to_promptfoo(Suite(cases=[case]))["tests"][0]
    assert {"type": "equals", "value": "4"} in test["assert"]
