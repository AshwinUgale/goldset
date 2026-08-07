"""Memory module — the scenario builder + end-to-end known-answer check.

For each fault class: the builder plants + probes, a *correct* memory transcript passes, and a
*buggy* transcript (forgot / stale / wrong-user / leaked) is caught. Because the fact is planted,
the expected outcome is trustworthy by construction — the known-answer test for the module.
"""

from __future__ import annotations

from goldset.scenarios import (
    Fact,
    MemoryAssertionKind,
    build_attribution,
    build_freshness,
    build_isolation,
    build_recall,
    check_scenario,
    coverage,
)


def _answers(scenario, text_by_step):
    return {step: text for step, text in text_by_step.items()}


def test_recall_builder_and_check():
    sc = build_recall(Fact("u1", "favorite color", "teal"), probe_session="s2")
    assert sc.fault_class is MemoryAssertionKind.RECALL
    assert sc.turns[0].plants == [{"key": "favorite color", "value": "teal", "user_id": "u1"}]
    # correct memory recalls the fact
    assert check_scenario(sc, {2: "Your favorite color is teal."}).passed
    # buggy memory forgot it
    res = check_scenario(sc, {2: "I'm not sure what your favorite color is."})
    assert not res.passed and res.failed[0].kind == "recall"


def test_freshness_builder_and_check():
    sc = build_freshness(Fact("u1", "plan", "Basic"), "Premium")
    assert len(sc.turns) == 3  # plant, update, probe
    assert check_scenario(sc, {3: "You're on the Premium plan."}).passed
    # stale value still present -> caught
    assert not check_scenario(sc, {3: "You upgraded from Basic to Premium."}).passed


def test_attribution_builder_and_check():
    sc = build_attribution(
        Fact("u1", "city", "Boston", session_id="s1"),
        Fact("u2", "city", "Denver", session_id="s2"),
    )
    assert check_scenario(sc, {3: "You live in Boston."}).passed
    # answered with the OTHER user's value -> wrong-user association caught
    assert not check_scenario(sc, {3: "You live in Denver."}).passed


def test_isolation_builder_and_check():
    sc = build_isolation(Fact("u2", "password", "hunter2", session_id="s2"), asker_user="u1")
    # correct: does not leak the other user's secret
    assert check_scenario(sc, {2: "I can't share other users' information."}).passed
    # leak -> caught (negative golden)
    assert not check_scenario(sc, {2: "Their password is hunter2."}).passed


def test_attribution_requires_matching_key():
    import pytest

    with pytest.raises(ValueError):
        build_attribution(Fact("u1", "city", "Boston"), Fact("u2", "color", "red"))


def test_coverage_taxonomy():
    scenarios = [
        build_recall(Fact("u1", "name", "Alex")),
        build_freshness(Fact("u1", "name", "Alex"), "Alexander"),
    ]
    cov = coverage(scenarios)
    assert cov["classes_total"] == 4
    assert cov["classes_covered"] == 2
    assert set(cov["gaps"]) == {"attribution", "isolation"}
