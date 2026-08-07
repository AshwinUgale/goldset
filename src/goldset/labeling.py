"""Human-in-the-loop labeling (spec §III.5 Human confirmation, §III.6, deep-design Trap 1).

This is the non-negotiable step: **nothing becomes golden without a human (or a genuinely trusted
oracle) confirming its expected outcome.** The labeler shows each candidate's input with the logged
model output *as a suggestion*, and the reviewer either writes assertions, supplies an exact
expected output, skips, or retires the case. There is deliberately **no auto-confirm-from-suggestion
path** — that would enshrine the model's past output as ground truth, the exact failure the tool
exists to prevent.

The interaction is factored so it is testable and reusable: :func:`apply_decision` is a pure state
transition on a case, and :func:`run_labeling` drives it through injectable ``input_fn`` /
``output_fn`` so the same loop backs the CLI REPL and the tests. Confirmation stamps ``trust_tier``,
``confirmed_by``, ``confirmed_at``, and ``last_reviewed_at`` so every golden case is auditable
(spec §III.7 per-case metadata).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .models import Assertion, AssertionKind, GoldenCase, TrustTier
from .workspace import Workspace

_STRUCTURED_KINDS = {AssertionKind.TOOL_CALLED, AssertionKind.FINAL_STATE}


def now_iso() -> str:
    """UTC timestamp for confirmation metadata (real clock; tests inject their own)."""
    return datetime.now(timezone.utc).isoformat()


def parse_assertion_line(line: str) -> Assertion:
    """Parse ``"kind: value"`` into an :class:`Assertion`.

    Text kinds take the value verbatim (``must_mention: cancellation_date``). Structured kinds take
    ``k=v`` (``final_state: status=cancellation_pending``) or, for ``tool_called``, a bare tool name
    (``tool_called: lookup_subscription`` → ``{"name": "lookup_subscription"}``).
    """
    if ":" not in line:
        raise ValueError(
            f"expected 'kind: value' (e.g. 'must_mention: cancellation_date'), got {line!r}"
        )
    key, _, raw = line.partition(":")
    kind = AssertionKind.parse(key.strip())
    value = raw.strip()
    if kind in _STRUCTURED_KINDS:
        if "=" in value:
            k, _, v = value.partition("=")
            return Assertion(kind, {k.strip(): v.strip()})
        if kind is AssertionKind.TOOL_CALLED:
            return Assertion(kind, {"name": value})
        raise ValueError(f"{kind.value} needs 'field=value', got {value!r}")
    return Assertion(kind, value)


@dataclass
class LabelDecision:
    """The reviewer's verdict on one case."""

    action: str  # "confirm" | "skip" | "retire"
    assertions: list[Assertion] = field(default_factory=list)
    expected_output: str | None = None
    retirement_reason: str | None = None


def apply_decision(
    case: GoldenCase,
    decision: LabelDecision,
    *,
    confirmed_by: str,
    now: str | None = None,
) -> None:
    """Apply a :class:`LabelDecision` to ``case`` in place (the pure state transition).

    ``confirm`` requires a contract (assertions or an exact output) — confirming *nothing* is
    rejected, because a golden case with no checkable contract is meaningless (it would never pass
    the ``is_golden`` predicate anyway). ``retire`` and ``skip`` never make a case golden.
    """
    stamp = now or now_iso()
    case.metadata.last_reviewed_at = stamp

    if decision.action == "confirm":
        if not decision.assertions and decision.expected_output is None:
            raise ValueError("cannot confirm a case with no assertions and no expected output")
        case.assertions = list(decision.assertions)
        case.expected_output = decision.expected_output
        case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
        case.metadata.confirmed_by = confirmed_by
        case.metadata.confirmed_at = stamp
    elif decision.action == "retire":
        case.metadata.retirement_reason = decision.retirement_reason or "retired during labeling"
    elif decision.action == "skip":
        pass
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(f"unknown label action {decision.action!r}")


@dataclass
class LabelingSummary:
    confirmed: int = 0
    skipped: int = 0
    retired: int = 0
    quit_early: bool = False


def run_labeling(
    workspace: Workspace,
    *,
    confirmed_by: str,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    now_fn: Callable[[], str] = now_iso,
) -> LabelingSummary:
    """Drive the interactive confirmation loop over the workspace's unconfirmed candidate cases.

    Returns a :class:`LabelingSummary`. ``input_fn`` raising ``EOFError`` (or the reviewer choosing
    ``q``) ends the session early, leaving the remaining candidates untouched — a partial session
    is fine; unconfirmed cases simply stay candidates.
    """
    summary = LabelingSummary()
    pending = [
        c
        for c in workspace.suite.cases
        if not c.is_golden and not c.metadata.retirement_reason
    ]
    total = len(pending)
    if total == 0:
        output_fn("no unconfirmed candidates to label.")
        return summary

    for i, case in enumerate(pending, 1):
        cluster = case.metadata.labels.get("cluster_id", "?")
        output_fn(f"\nCase {i}/{total}  [cluster: {cluster}]")
        output_fn(f"  INPUT:     {case.input}")
        output_fn(f"  SUGGESTED (model's past output, NOT gold): {case.suggested_output!r}")
        try:
            decision = _prompt_decision(case, input_fn, output_fn)
        except EOFError:
            summary.quit_early = True
            break
        if decision is None:  # quit
            summary.quit_early = True
            break
        apply_decision(case, decision, confirmed_by=confirmed_by, now=now_fn())
        if decision.action == "confirm":
            summary.confirmed += 1
            output_fn(f"  confirmed by {confirmed_by}.")
        elif decision.action == "retire":
            summary.retired += 1
            output_fn("  retired.")
        else:
            summary.skipped += 1
            output_fn("  skipped.")

    return summary


def _prompt_decision(
    case: GoldenCase,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> LabelDecision | None:
    """One case's sub-REPL. Returns a decision, or ``None`` to quit the whole session."""
    while True:
        choice = input_fn("  [a]ssert  [e]xact  [s]kip  [r]etire  [q]uit > ").strip().lower()
        if choice in ("q", "quit"):
            return None
        if choice in ("s", "skip"):
            return LabelDecision(action="skip")
        if choice in ("r", "retire"):
            reason = input_fn("  retirement reason > ").strip()
            return LabelDecision(action="retire", retirement_reason=reason or None)
        if choice in ("a", "assert"):
            assertions = _collect_assertions(input_fn, output_fn)
            if not assertions:
                output_fn("  (no assertions entered; nothing confirmed)")
                continue
            return LabelDecision(action="confirm", assertions=assertions)
        if choice in ("e", "exact"):
            expected = input_fn("  exact expected output > ")
            if not expected.strip():
                output_fn("  (empty; nothing confirmed)")
                continue
            return LabelDecision(action="confirm", expected_output=expected)
        output_fn("  unrecognized; choose a/e/s/r/q.")


def _collect_assertions(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> list[Assertion]:
    output_fn("  enter assertions 'kind: value' (blank line to finish):")
    output_fn("    kinds: must_mention, must_not_mention, must_not_claim, tool_called, "
              "final_state, equals, regex")
    assertions: list[Assertion] = []
    while True:
        line = input_fn("    assert > ").strip()
        if not line:
            return assertions
        try:
            assertions.append(parse_assertion_line(line))
        except ValueError as exc:
            output_fn(f"    ! {exc}")
