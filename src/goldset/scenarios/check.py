"""The scenario assertion checker (goldset's half of the memory runner boundary).

An external **runner** executes a scenario's turns against a stateful system and records the answer
at each probe step, producing a *transcript* (``{step -> answer}``). This module is the
deterministic checker the runner then calls: given the scenario and that transcript, it evaluates
every memory assertion and reports per-assertion pass/fail with the semantic reason.

Matching is case-insensitive and **word-boundary** aware: the value ``Alex`` matches the word
``Alex`` but not the substring inside ``Alexander`` — which matters for the negative checks (a
``freshness`` assertion forbidding the stale ``Alex`` must not trip on the new value ``Alexander``).
For **constructed** scenarios (the strong form) the planted value is a known token, so this is a
fair, judge-free check. Its ceiling is disclosed: a *paraphrased* recall ("goes by Alex" vs the fact
"Alexander") can still evade token matching, so a semantic checker is the future upgrade — never a
silent pass.

Fail closed: if the transcript has no answer for a probe step, the assertion is **unresolved**, not
passed. A scenario with any unresolved assertion is not certified — the checker never treats a
missing answer as success.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .models import MemoryAssertion, Scenario


def _contains(answer: str, needle: str) -> bool:
    """Case-insensitive, word-boundary-aware containment.

    A boundary anchor is added on each side whose edge character is alphanumeric/underscore, so
    ``Alex`` matches the word ``Alex`` but not the ``Alex`` inside ``Alexander``. Values whose edges
    are punctuation (rare) fall back to a plain match on that side.
    """
    needle = needle.strip()
    if not needle:
        return False
    pattern = re.escape(needle)
    if needle[0].isalnum() or needle[0] == "_":
        pattern = r"\b" + pattern
    if needle[-1].isalnum() or needle[-1] == "_":
        pattern = pattern + r"\b"
    return re.search(pattern, answer, re.IGNORECASE) is not None


@dataclass
class AssertionResult:
    """The outcome of one memory assertion at one probe step."""

    step: int
    kind: str
    passed: bool
    unresolved: bool  # True when there was no answer to evaluate against (fail closed)
    detail: str
    references: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "passed": self.passed,
            "unresolved": self.unresolved,
            "detail": self.detail,
            "references": self.references,
        }


@dataclass
class ScenarioResult:
    scenario_id: str
    fault_class: str
    results: list[AssertionResult] = field(default_factory=list)

    @property
    def unresolved(self) -> int:
        return sum(1 for r in self.results if r.unresolved)

    @property
    def failed(self) -> list[AssertionResult]:
        return [r for r in self.results if not r.passed and not r.unresolved]

    @property
    def passed(self) -> bool:
        """Certified only when every assertion passed and none was left unresolved (fail closed)."""
        return bool(self.results) and all(r.passed for r in self.results) and self.unresolved == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "fault_class": self.fault_class,
            "passed": self.passed,
            "n_assertions": len(self.results),
            "n_failed": len(self.failed),
            "n_unresolved": self.unresolved,
            "results": [r.to_dict() for r in self.results],
        }


def _evaluate(assertion: MemoryAssertion, answer: str) -> tuple[bool, str]:
    missing = [v for v in assertion.must_contain if not _contains(answer, v)]
    leaked = [v for v in assertion.must_not_contain if _contains(answer, v)]
    if not missing and not leaked:
        return True, f"{assertion.kind.value}: ok"
    parts = []
    if missing:
        parts.append(f"missing required {missing}")
    if leaked:
        parts.append(f"leaked forbidden {leaked}")
    return False, f"{assertion.kind.value}: " + "; ".join(parts)


def check_suite(
    scenarios: list[Scenario], transcripts: dict[str, dict[int, str]]
) -> list[ScenarioResult]:
    """Check many scenarios at once. ``transcripts`` maps ``scenario_id -> {step -> answer}``.

    A scenario with no transcript is evaluated against an empty one, so all its assertions come back
    **unresolved** (fail closed) rather than being silently skipped.
    """
    return [check_scenario(s, transcripts.get(s.id, {})) for s in scenarios]


def check_scenario(scenario: Scenario, transcript: dict[int, str]) -> ScenarioResult:
    """Evaluate every assertion in ``scenario`` against ``transcript`` (``{step -> answer}``).

    A probe step absent from the transcript makes its assertions **unresolved** (fail closed), never
    a silent pass.
    """
    result = ScenarioResult(scenario_id=scenario.id, fault_class=scenario.fault_class.value)
    for turn in scenario.turns:
        for assertion in turn.assertions:
            answer = transcript.get(turn.step)
            if answer is None:
                result.results.append(
                    AssertionResult(
                        step=turn.step,
                        kind=assertion.kind.value,
                        passed=False,
                        unresolved=True,
                        detail=f"{assertion.kind.value}: no answer recorded for step {turn.step}",
                        references=assertion.references,
                    )
                )
                continue
            ok, detail = _evaluate(assertion, answer)
            result.results.append(
                AssertionResult(
                    step=turn.step,
                    kind=assertion.kind.value,
                    passed=ok,
                    unresolved=False,
                    detail=detail,
                    references=assertion.references,
                )
            )
    return result
