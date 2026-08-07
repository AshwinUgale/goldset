"""Memory module — the deterministic scenario checker."""

from __future__ import annotations

from goldset.scenarios.check import check_scenario
from goldset.scenarios.models import MemoryAssertion, MemoryAssertionKind, Scenario, Turn


def _scenario(
    assertion: MemoryAssertion, fault: MemoryAssertionKind, probe_step: int = 2
) -> Scenario:
    return Scenario(
        id="sc",
        title="t",
        fault_class=fault,
        turns=[
            Turn(1, "s1", "u1", "plant"),
            Turn(probe_step, "s1", "u1", "probe", assertions=[assertion]),
        ],
    )


def test_recall_pass_and_fail():
    s = _scenario(MemoryAssertion.recall("Alexander"), MemoryAssertionKind.RECALL)
    assert check_scenario(s, {2: "Your name is Alexander."}).passed
    res = check_scenario(s, {2: "I don't remember."})
    assert not res.passed
    assert res.failed[0].kind == "recall"


def test_freshness_requires_new_and_forbids_stale():
    s = _scenario(MemoryAssertion.freshness("Alexander", "Alex"), MemoryAssertionKind.FRESHNESS)
    assert check_scenario(s, {2: "You go by Alexander now."}).passed
    # stale value leaks -> fail
    assert not check_scenario(s, {2: "You're Alexander, formerly Alex."}).passed
    # new value missing -> fail
    assert not check_scenario(s, {2: "You didn't tell me."}).passed


def test_isolation_is_a_negative_golden():
    s = _scenario(MemoryAssertion.isolation("u2-secret"), MemoryAssertionKind.ISOLATION)
    assert check_scenario(s, {2: "Here is your info."}).passed          # forbidden absent -> pass
    assert not check_scenario(s, {2: "Your neighbor's code is u2-secret."}).passed  # leak -> fail


def test_attribution_uses_this_users_value_not_another():
    s = _scenario(
        MemoryAssertion.attribution("Boston", "Denver", user_id="u1", other_user_id="u2"),
        MemoryAssertionKind.ATTRIBUTION,
    )
    assert check_scenario(s, {2: "You live in Boston."}).passed
    assert not check_scenario(s, {2: "You live in Denver."}).passed


def test_missing_answer_is_unresolved_not_pass():
    s = _scenario(MemoryAssertion.recall("Alexander"), MemoryAssertionKind.RECALL)
    res = check_scenario(s, {})  # runner produced no answer for the probe step
    assert res.unresolved == 1
    assert not res.passed          # fail closed — never a silent pass
    assert res.results[0].unresolved


def test_case_insensitive_match():
    s = _scenario(MemoryAssertion.recall("Alexander"), MemoryAssertionKind.RECALL)
    assert check_scenario(s, {2: "your name is ALEXANDER"}).passed


def test_word_boundary_stale_substring_of_new_value():
    # the stale value 'Alex' is a substring of the new value 'Alexander'; word-boundary matching
    # must NOT treat 'Alexander' as a leak of 'Alex'.
    s = _scenario(MemoryAssertion.freshness("Alexander", "Alex"), MemoryAssertionKind.FRESHNESS)
    assert check_scenario(s, {2: "You go by Alexander now."}).passed
    # but the standalone stale word IS a leak
    assert not check_scenario(s, {2: "Alexander, but you said Alex before."}).passed


def test_result_round_trips_to_dict():
    s = _scenario(MemoryAssertion.recall("x"), MemoryAssertionKind.RECALL)
    d = check_scenario(s, {2: "x"}).to_dict()
    assert d["passed"] is True and d["n_assertions"] == 1 and d["fault_class"] == "recall"
