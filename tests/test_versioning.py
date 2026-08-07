"""Phase 5 — versioning policy (spec §III.7)."""

from __future__ import annotations

import pytest

from goldset.versioning import (
    apply_bump,
    bump,
    classify_bump,
    get_version,
    max_bump,
    parse_version,
)
from goldset.workspace import Workspace


def test_bump_resets_lower_components():
    assert bump("1.2.3", "patch") == "1.2.4"
    assert bump("1.2.3", "minor") == "1.3.0"
    assert bump("1.2.3", "major") == "2.0.0"


def test_parse_version_rejects_garbage():
    with pytest.raises(ValueError):
        parse_version("1.2")
    with pytest.raises(ValueError):
        parse_version("a.b.c")


def test_classify_bump_policy():
    # behaviour-changing -> major
    assert classify_bump(expected_outcome_changed=True) == "major"
    assert classify_bump(cases_removed=True) == "major"
    assert classify_bump(taxonomy_meaning_changed=True) == "major"
    # additive -> minor
    assert classify_bump(cases_added=True) == "minor"
    assert classify_bump(assertions_strengthened=True) == "minor"
    # non-behavioural -> patch
    assert classify_bump() == "patch"


def test_max_bump():
    assert max_bump("patch", "minor") == "minor"
    assert max_bump("major", "minor") == "major"


def test_apply_bump_records_history():
    ws = Workspace()
    assert get_version(ws).current == "0.1.0"
    apply_bump(ws, "minor", reason="added 12 cases", now="2026-08-07T00:00:00Z")
    apply_bump(ws, "major", reason="changed an expected outcome", now="2026-08-07T01:00:00Z")
    state = get_version(ws)
    assert state.current == "1.0.0"
    assert len(state.history) == 2
    assert state.history[0]["from"] == "0.1.0"
    assert state.history[1]["kind"] == "major"
    # persisted into workspace meta and survives a round-trip
    back = Workspace.from_dict(ws.to_dict())
    assert get_version(back).current == "1.0.0"
