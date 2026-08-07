"""Memory module — scenario schema + the four assertion classes."""

from __future__ import annotations

import pytest

from goldset.scenarios.models import (
    MemoryAssertion,
    MemoryAssertionKind,
    Scenario,
    Turn,
)


def test_four_assertion_constructors():
    r = MemoryAssertion.recall("Alexander", fact_key="name", established_step=2)
    assert r.kind is MemoryAssertionKind.RECALL
    assert r.must_contain == ["Alexander"] and r.must_not_contain == []

    f = MemoryAssertion.freshness("Alexander", "Alex", fact_key="name")
    assert f.must_contain == ["Alexander"] and f.must_not_contain == ["Alex"]

    a = MemoryAssertion.attribution("Boston", "Denver", user_id="u1", other_user_id="u2")
    assert a.must_contain == ["Boston"] and a.must_not_contain == ["Denver"]

    i = MemoryAssertion.isolation("u2-secret", from_user="u2", from_session="s2")
    assert i.must_contain == [] and i.must_not_contain == ["u2-secret"]


def test_assertion_round_trip():
    a = MemoryAssertion.freshness("new", "old", fact_key="pref")
    assert MemoryAssertion.from_dict(a.to_dict()) == a


def test_assertion_kind_parse_rejects_unknown():
    with pytest.raises(ValueError):
        MemoryAssertionKind.parse("telepathy")


def test_turn_is_probe_when_it_carries_assertions():
    plant = Turn(step=1, session_id="s1", user_id="u1", input="call me Alex")
    probe = Turn(
        step=2, session_id="s1", user_id="u1", input="what's my name?",
        assertions=[MemoryAssertion.recall("Alex")],
    )
    assert not plant.is_probe
    assert probe.is_probe


def test_scenario_round_trip_and_helpers():
    s = Scenario(
        id="sc1",
        title="preference update",
        fault_class=MemoryAssertionKind.FRESHNESS,
        turns=[
            Turn(1, "s1", "u1", "call me Alex", plants=[{"key": "name", "value": "Alex"}]),
            Turn(2, "s1", "u1", "actually, Alexander"),
            Turn(3, "s2", "u1", "what's my name?",
                 assertions=[MemoryAssertion.freshness("Alexander", "Alex", fact_key="name")]),
        ],
    )
    assert len(s.probes) == 1
    assert len(s.assertions) == 1
    back = Scenario.from_dict(s.to_dict())
    assert back.to_dict() == s.to_dict()
    assert back.fault_class is MemoryAssertionKind.FRESHNESS
