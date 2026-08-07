"""The scenario assertion checker (goldset's half of the memory runner boundary).

An external **runner** executes a scenario's turns against a stateful system and records the answer
at each probe step, producing a *transcript* (``{step -> answer}``). This module is the
deterministic checker the runner then calls: given the scenario and that transcript, it evaluates
every memory assertion and reports per-assertion pass/fail with the semantic reason.

Matching is case-insensitive and **word-boundary** aware: the value ``Alex`` matches the word
``Alex`` but not the substring inside ``Alexander`` — which matters for the negative checks (a
``freshness`` assertion forbidding the stale ``Alex`` must not trip on the new value ``Alexander``).
This lexical/exact result is the **top trust tier** — a verdict.

An **optional NLI entailment tier** (the ``[nli]`` extra, passed in as ``entailer``) rescues lexical
misses on the **positive / recall** side only: when the planted fact is not found literally, the
entailer judges whether the answer *entails* "the ``<field>`` is ``<fact>``". This is a distinct,
**lower (model-graded) tier**, labeled as such — it never folds into the exact green. **Negative /
leakage assertions never touch a model**: a leak is an exact fact, so those stay deterministic
(word-boundary, plus separator normalization for the privacy-critical isolation class), failing
closed. So NLI can only ever *rescue* a positive, never override a leak.

Fail closed: if the transcript has no answer for a probe step, the assertion is **unresolved**, not
passed. A scenario with any unresolved assertion is not certified — the checker never treats a
missing answer as success.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .models import MemoryAssertion, MemoryAssertionKind, Scenario
from .nli import Entailer

# The positive (recall) side of these classes is eligible for NLI rescue; isolation is never.
_NLI_ELIGIBLE = {
    MemoryAssertionKind.RECALL,
    MemoryAssertionKind.FRESHNESS,
    MemoryAssertionKind.ATTRIBUTION,
}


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


def _compact(text: str) -> str:
    """Lowercase and drop every non-alphanumeric char (spacing/punctuation canonicalization)."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _leaks(answer: str, needle: str, *, normalize: bool) -> bool:
    """Leak detection for negatives: word-boundary, plus (for isolation) a normalized form.

    Normalization canonicalizes separators/punctuation so ``123-45-6789`` and ``123 45 6789`` both
    match — but only for needles long enough that a compacted match can't be coincidental (>= 6
    chars), so short tokens still rely on the exact word-boundary check.
    """
    if _contains(answer, needle):
        return True
    if normalize:
        compact_needle = _compact(needle)
        if len(compact_needle) >= 6 and compact_needle in _compact(answer):
            return True
    return False


def _hypothesis(assertion: MemoryAssertion, value: str) -> str:
    """The NLI hypothesis for a positive assertion — explicit and inspectable, not clever."""
    field_name = assertion.references.get("fact_key") or "value"
    return f"the {field_name} is {value}"


@dataclass
class AssertionResult:
    """The outcome of one memory assertion at one probe step."""

    step: int
    kind: str
    passed: bool
    unresolved: bool  # True when there was no answer to evaluate against (fail closed)
    detail: str
    tier: str = "exact"  # "exact" (verdict) | "nli" (model-graded) | "unresolved"
    score: float | None = None  # entailment probability, when tier == "nli"
    references: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "passed": self.passed,
            "unresolved": self.unresolved,
            "tier": self.tier,
            "score": self.score,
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
    def uses_nli(self) -> bool:
        return any(r.tier == "nli" for r in self.results)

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


def _evaluate(
    assertion: MemoryAssertion, answer: str, entailer: Entailer | None
) -> tuple[bool, str, str, float | None]:
    """Return ``(passed, detail, tier, score)`` for one assertion against one answer.

    Order matters: the **negative / leakage** check runs first and is always deterministic
    (word-boundary, normalized for isolation) — a leak fails immediately and no model is consulted.
    Only then, if the positive side has a lexical miss and the class is NLI-eligible, does the
    entailer get used to *rescue* the miss (a distinct ``nli`` tier).
    """
    kind = assertion.kind
    normalize = kind is MemoryAssertionKind.ISOLATION
    leaked = [v for v in assertion.must_not_contain if _leaks(answer, v, normalize=normalize)]
    if leaked:
        return False, f"{kind.value}: leaked forbidden {leaked}", "exact", None

    missing = [v for v in assertion.must_contain if not _contains(answer, v)]
    if not missing:
        return True, f"{kind.value}: ok", "exact", None

    # Lexical missed a required value. Try to rescue via entailment — positive side, eligible class.
    if entailer is not None and kind in _NLI_ELIGIBLE:
        scores: list[float] = []
        for value in missing:
            hypothesis = _hypothesis(assertion, value)
            entailed, score = entailer.entails(answer, hypothesis)
            scores.append(score)
            if not entailed:
                return (
                    False,
                    f"{kind.value}: not entailed: {hypothesis!r} (p={score:.2f})",
                    "nli",
                    score,
                )
        worst = min(scores) if scores else None
        return True, f"{kind.value}: entailed (p>={worst:.2f})", "nli", worst

    return False, f"{kind.value}: missing required {missing}", "exact", None


def check_suite(
    scenarios: list[Scenario],
    transcripts: dict[str, dict[int, str]],
    *,
    entailer: Entailer | None = None,
) -> list[ScenarioResult]:
    """Check many scenarios at once. ``transcripts`` maps ``scenario_id -> {step -> answer}``.

    A scenario with no transcript is evaluated against an empty one, so all its assertions come back
    **unresolved** (fail closed) rather than being silently skipped. ``entailer`` (optional) enables
    the NLI recall tier.
    """
    return [check_scenario(s, transcripts.get(s.id, {}), entailer=entailer) for s in scenarios]


def check_scenario(
    scenario: Scenario, transcript: dict[int, str], *, entailer: Entailer | None = None
) -> ScenarioResult:
    """Evaluate every assertion in ``scenario`` against ``transcript`` (``{step -> answer}``).

    A probe step absent from the transcript makes its assertions **unresolved** (fail closed), never
    a silent pass. Pass ``entailer`` (an :class:`~goldset.scenarios.nli.Entailer`) to enable the NLI
    recall tier; without it the checker is purely lexical/deterministic, exactly as before.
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
                        tier="unresolved",
                        references=assertion.references,
                    )
                )
                continue
            ok, detail, tier, score = _evaluate(assertion, answer, entailer)
            result.results.append(
                AssertionResult(
                    step=turn.step,
                    kind=assertion.kind.value,
                    passed=ok,
                    unresolved=False,
                    detail=detail,
                    tier=tier,
                    score=score,
                    references=assertion.references,
                )
            )
    return result
