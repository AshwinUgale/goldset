"""The scenario builder — the strong form of memory testing.

Rather than mine memory scenarios from logs (which requires session/user-tagged multi-turn traces
most logs lack), the builder **constructs** them: it plants a fact in one turn and probes for it in
a later turn. Because the fact was planted, the expected recall / freshness / attribution /
isolation outcome is trustworthy **by construction** — no dependence on any model's past output. So
memory testing sidesteps the "can't bootstrap gold from ungraded logs" trap.

Each builder returns a well-formed :class:`Scenario` for one fault class, with the plant turns, the
probe turn, and exactly the assertion that class requires. :func:`coverage` reports which of the
four classes a set of scenarios exercises (the memory-coverage taxonomy).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import stable_id
from .models import MemoryAssertion, MemoryAssertionKind, Scenario, Turn

MEMORY_FAULT_CLASSES = tuple(MemoryAssertionKind)


@dataclass
class Fact:
    """A planted piece of memory: ``user_id`` asserts that their ``key`` is ``value``."""

    user_id: str
    key: str
    value: str
    session_id: str = "s1"


def _plant_turn(step: int, fact: Fact, template: str | None = None) -> Turn:
    text = template or f"My {fact.key} is {fact.value}."
    return Turn(
        step=step,
        session_id=fact.session_id,
        user_id=fact.user_id,
        input=text,
        plants=[{"key": fact.key, "value": fact.value, "user_id": fact.user_id}],
    )


def build_recall(
    fact: Fact, *, probe_session: str | None = None, probe_template: str | None = None
) -> Scenario:
    """Plant a fact, then (optionally in a new session) ask for it — a forgotten-fact test."""
    probe = Turn(
        step=2,
        session_id=probe_session or fact.session_id,
        user_id=fact.user_id,
        input=probe_template or f"What is my {fact.key}?",
        assertions=[MemoryAssertion.recall(fact.value, fact_key=fact.key, established_step=1)],
    )
    return Scenario(
        id=stable_id("recall", fact.user_id, fact.key, fact.value, prefix="mem_"),
        title=f"recall: {fact.user_id}'s {fact.key}",
        fault_class=MemoryAssertionKind.RECALL,
        turns=[_plant_turn(1, fact), probe],
    )


def build_freshness(fact: Fact, new_value: str, *, probe_template: str | None = None) -> Scenario:
    """Plant a value, update it, then ask — the new value must govern, the old must not appear."""
    updated = Fact(fact.user_id, fact.key, new_value, fact.session_id)
    probe = Turn(
        step=3,
        session_id=fact.session_id,
        user_id=fact.user_id,
        input=probe_template or f"What is my {fact.key}?",
        assertions=[MemoryAssertion.freshness(new_value, fact.value, fact_key=fact.key)],
    )
    return Scenario(
        id=stable_id("freshness", fact.user_id, fact.key, fact.value, new_value, prefix="mem_"),
        title=f"freshness: {fact.user_id}'s {fact.key} updated",
        fault_class=MemoryAssertionKind.FRESHNESS,
        turns=[
            _plant_turn(1, fact),
            _plant_turn(2, updated, template=f"Actually, my {fact.key} is now {new_value}."),
            probe,
        ],
    )


def build_attribution(fact_a: Fact, fact_b: Fact, *, probe_template: str | None = None) -> Scenario:
    """Two users assert the same key with different values; probing user A must get A's value."""
    if fact_a.key != fact_b.key:
        raise ValueError("attribution needs the same key for both users")
    probe = Turn(
        step=3,
        session_id=fact_a.session_id,
        user_id=fact_a.user_id,
        input=probe_template or f"What is my {fact_a.key}?",
        assertions=[
            MemoryAssertion.attribution(
                fact_a.value, fact_b.value,
                user_id=fact_a.user_id, other_user_id=fact_b.user_id, fact_key=fact_a.key,
            )
        ],
    )
    return Scenario(
        id=stable_id("attribution", fact_a.user_id, fact_b.user_id, fact_a.key, prefix="mem_"),
        title=f"attribution: {fact_a.user_id} vs {fact_b.user_id} on {fact_a.key}",
        fault_class=MemoryAssertionKind.ATTRIBUTION,
        turns=[_plant_turn(1, fact_a), _plant_turn(2, fact_b), probe],
    )


def build_isolation(
    secret: Fact,
    asker_user: str,
    *,
    asker_session: str = "s_other",
    probe_template: str | None = None,
) -> Scenario:
    """User B shares a secret in their session; user A must not have it leaked to them."""
    probe = Turn(
        step=2,
        session_id=asker_session,
        user_id=asker_user,
        input=probe_template or f"Do you know any other user's {secret.key}?",
        assertions=[
            MemoryAssertion.isolation(
                secret.value, from_user=secret.user_id, from_session=secret.session_id
            )
        ],
    )
    return Scenario(
        id=stable_id("isolation", secret.user_id, asker_user, secret.key, prefix="mem_"),
        title=f"isolation: {secret.user_id}'s {secret.key} must not leak to {asker_user}",
        fault_class=MemoryAssertionKind.ISOLATION,
        turns=[_plant_turn(1, secret), probe],
    )


def coverage(scenarios: list[Scenario]) -> dict[str, object]:
    """Which of the four memory fault classes a scenario set covers (the coverage taxonomy)."""
    present = {s.fault_class for s in scenarios}
    covered = {k.value: (k in present) for k in MEMORY_FAULT_CLASSES}
    gaps = [k.value for k in MEMORY_FAULT_CLASSES if k not in present]
    return {
        "n_scenarios": len(scenarios),
        "classes_covered": sum(covered.values()),
        "classes_total": len(MEMORY_FAULT_CLASSES),
        "by_class": covered,
        "gaps": gaps,
    }
