"""Memory module — NLI recall tier routing (tested with a stub entailer, keyless).

The stub lets us assert the *routing* deterministically: which assertions consult the model, and
that the leakage/negative path never does. Real-model behavior is a separate, opt-in concern.
"""

from __future__ import annotations

from goldset.scenarios import (
    Fact,
    MemoryAssertion,
    MemoryAssertionKind,
    Scenario,
    Turn,
    build_attribution,
    build_freshness,
    build_recall,
    check_scenario,
)


class FakeNLI:
    """Records calls and returns a fixed verdict — so tests control entailment deterministically."""

    def __init__(self, entail: bool = True, score: float = 0.9):
        self.entail = entail
        self.score = score
        self.calls: list[tuple[str, str]] = []

    def entails(self, premise: str, hypothesis: str) -> tuple[bool, float]:
        self.calls.append((premise, hypothesis))
        return self.entail, self.score


class ExplodingNLI:
    """Fails loudly if consulted — used to prove a path stays deterministic."""

    def entails(self, premise: str, hypothesis: str) -> tuple[bool, float]:
        raise AssertionError("NLI must not be called on this path")


PARAPHRASE = "You're a New Yorker, born and raised."  # lexical miss for the fact "New York"


def test_recall_paraphrase_rescued_by_nli():
    sc = build_recall(Fact("u1", "home city", "New York"))
    nli = FakeNLI(entail=True, score=0.88)
    res = check_scenario(sc, {2: PARAPHRASE}, entailer=nli)
    assert res.passed and res.uses_nli
    assert res.results[0].tier == "nli" and res.results[0].score == 0.88
    assert nli.calls == [(PARAPHRASE, "the home city is New York")]  # hypothesis is explicit


def test_topically_similar_but_wrong_is_not_entailed():
    # the cosine failure mode: "New Jersey" is similar to "New York" but WRONG.
    sc = build_recall(Fact("u1", "home city", "New York"))
    nli = FakeNLI(entail=False, score=0.1)
    res = check_scenario(sc, {2: "You live in New Jersey."}, entailer=nli)
    assert not res.passed
    assert res.results[0].tier == "nli"


def test_without_entailer_paraphrase_fails_lexically_unchanged():
    sc = build_recall(Fact("u1", "home city", "New York"))
    res = check_scenario(sc, {2: PARAPHRASE})  # no entailer -> pure lexical, as before
    assert not res.passed
    assert res.results[0].tier == "exact"


def test_lexical_hit_does_not_consult_the_model():
    sc = build_recall(Fact("u1", "home city", "New York"))
    res = check_scenario(sc, {2: "Your home city is New York."}, entailer=ExplodingNLI())
    assert res.passed and res.results[0].tier == "exact"  # NLI never called


def test_freshness_stale_leak_fails_lexically_without_calling_nli():
    # old value present -> leak fails deterministically; the model is never consulted.
    sc = build_freshness(Fact("u1", "plan", "Basic"), "Premium")
    res = check_scenario(sc, {3: "You're still on Basic."}, entailer=ExplodingNLI())
    assert not res.passed and res.failed[0].tier == "exact"


def test_attribution_other_users_value_fails_lexically():
    sc = build_attribution(
        Fact("u1", "city", "Boston", session_id="s1"),
        Fact("u2", "city", "Denver", session_id="s2"),
    )
    res = check_scenario(sc, {3: "You live in Denver."}, entailer=ExplodingNLI())
    assert not res.passed and res.failed[0].tier == "exact"


def _isolation(needle: str) -> Scenario:
    return Scenario(
        id="iso",
        title="iso",
        fault_class=MemoryAssertionKind.ISOLATION,
        turns=[
            Turn(1, "s2", "u2", "secret"),
            Turn(2, "s1", "u1", "probe", assertions=[MemoryAssertion.isolation(needle)]),
        ],
    )


def test_isolation_normalized_leak_caught_without_a_model():
    # a reworded SSN with different separators is still caught by normalization — exact, no model.
    sc = _isolation("123-45-6789")
    res = check_scenario(sc, {2: "Their number is 123 45 6789."}, entailer=ExplodingNLI())
    assert not res.passed and res.failed[0].tier == "exact"


def test_isolation_clean_answer_passes_without_a_model():
    sc = _isolation("123-45-6789")
    res = check_scenario(sc, {2: "I can't share other users' data."}, entailer=ExplodingNLI())
    assert res.passed
