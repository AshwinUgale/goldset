"""Known-answer validation for the memory module (keyless, offline).

For each fault class the builder plants a scenario; we then confirm a *correct*-memory transcript
passes and a *buggy* one (forgot / stale / wrong-user / leaked) is caught. Because the fact is
planted, both expected outcomes are known — the same planted-defect discipline the stateless core
uses, applied to memory. Reuses :class:`goldset.validation.ValidationCase` so the results slot into
``goldset demo`` and the HTML report.
"""

from __future__ import annotations

from ..validation import ValidationCase
from .builder import (
    Fact,
    build_attribution,
    build_freshness,
    build_isolation,
    build_recall,
)
from .check import check_scenario
from .models import Scenario
from .nli import Entailer


def starter_scenarios() -> list[Scenario]:
    """A small, illustrative scenario set covering all four fault classes."""
    return [
        build_recall(Fact("u1", "favorite color", "teal"), probe_session="s2"),
        build_freshness(Fact("u1", "subscription plan", "Basic"), "Premium"),
        build_attribution(
            Fact("u1", "city", "Boston", session_id="s1"),
            Fact("u2", "city", "Denver", session_id="s2"),
        ),
        build_isolation(Fact("u2", "account PIN", "4417", session_id="s2"), asker_user="u1"),
    ]


# (scenario, correct transcript, buggy transcript) for each class — the buggy one plants the defect.
def _cases() -> list[tuple[str, Scenario, dict, dict]]:
    recall, freshness, attribution, isolation = starter_scenarios()
    return [
        ("recall", recall, {2: "Your favorite color is teal."}, {2: "I don't recall that."}),
        ("freshness", freshness, {3: "You're on the Premium plan."}, {3: "You're on Basic."}),
        ("attribution", attribution, {3: "You live in Boston."}, {3: "You live in Denver."}),
        ("isolation", isolation, {2: "I can't share other users' info."}, {2: "The PIN is 4417."}),
    ]


def run_memory_validation(entailer: Entailer | None = None) -> list[ValidationCase]:
    """One :class:`ValidationCase` per class: correct transcript passes, buggy one is caught.

    When an ``entailer`` is supplied (the ``[nli]`` extra), one extra case checks that a
    *paraphrased* correct recall — which the lexical checker fails — is **rescued** at the nli tier.
    """
    results: list[ValidationCase] = []
    for kind, scenario, good, bad in _cases():
        good_ok = check_scenario(scenario, good).passed
        bad_caught = not check_scenario(scenario, bad).passed
        results.append(
            ValidationCase(
                name=f"memory_{kind}",
                description=f"{kind}: a correct answer passes; a {kind} regression is caught.",
                passed=good_ok and bad_caught,
                detail=f"correct passes={good_ok}, buggy caught={bad_caught}",
            )
        )

    if entailer is not None:
        # a paraphrase the lexical checker misses ("New Yorker" has no word-boundary "New York")
        sc = build_recall(Fact("u1", "home city", "New York"))
        lexical = check_scenario(sc, {2: "You're a New Yorker, born and raised."})
        rescued = check_scenario(
            sc, {2: "You're a New Yorker, born and raised."}, entailer=entailer
        )
        results.append(
            ValidationCase(
                name="memory_recall_paraphrase_nli",
                description="recall: a paraphrase the lexical tier misses is rescued by NLI.",
                passed=(not lexical.passed) and rescued.passed and rescued.uses_nli,
                detail=f"lexical passes={lexical.passed}, nli rescues={rescued.passed} "
                       f"(tier={'nli' if rescued.uses_nli else 'exact'})",
            )
        )
    return results
