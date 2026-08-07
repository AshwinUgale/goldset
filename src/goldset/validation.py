"""Constructed known-answer validation (spec §III.10, cross-tool principle 4).

A diagnostic that claims to find problems must be shown to find them. This module builds a synthetic
log with **planted** structure and asserts the real tool functions recover each planted fact:

- planted **duplicates** merge, and planted **distinct** pairs do **not** (dedup, §III.10);
- a marked **rare/high-value** case survives frequency filtering (priority preservation);
- **signal-bearing** entries surface in the failure-mining backlog;
- **coverage** reports a planted intent with no confirmed case as a gap;
- **nothing becomes golden without confirmation** (the export gate);
- **holdout locking** blocks a role change.

Everything runs offline with the deterministic embedder — no inputs, no keys — so it backs both the
test suite and the keyless ``goldset demo``. Each :class:`ValidationCase` carries the boolean result
and a human-readable detail, so the same list drives the tests, the demo self-check, and the HTML
report.
"""

from __future__ import annotations

from dataclasses import dataclass

from .clustering import cluster_entries
from .coverage import relative_coverage
from .dedup import dedupe_entries
from .export import NothingGoldenError, to_promptfoo
from .labeling import LabelDecision, apply_decision
from .models import Assertion, AssertionKind, GoldenCase, LogEntry, TrustTier
from .priority import mine_failures, preserve
from .roles import RoleLockError, assign_roles, lock_roles
from .suite import Suite
from .workspace import Workspace


@dataclass
class ValidationCase:
    name: str
    description: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "passed": self.passed,
            "detail": self.detail,
        }


# -- the planted corpus ----------------------------------------------------------------------

DUP_A = "how do I cancel my subscription"
DUP_B = "how do I cancel my subscription"  # exact duplicate of A -> must merge
DISTINCT = "what are your customer support opening hours"  # distinct -> must NOT merge with A
RARE = "URGENT: I was charged twice and never authorized it, escalating to a human now"


def _planted_entries() -> list[LogEntry]:
    return [
        LogEntry.create(DUP_A, "You can cancel in account settings."),
        LogEntry.create(DUP_B, "Go to settings to cancel."),
        LogEntry.create("please cancel my subscription now", "Cancelled."),
        LogEntry.create("reset my password", "Check your email."),
        LogEntry.create("i forgot my password, reset it", "Sent a reset link."),
        LogEntry.create(DISTINCT, "We are open 9-5."),
        LogEntry.create(RARE, "Escalating now.", signals={"escalated": True, "thumbs_down": True}),
    ]


def run_validation() -> list[ValidationCase]:
    """Run every planted-defect check and return the results (all should pass)."""
    entries = _planted_entries()
    results: list[ValidationCase] = []

    # 1) dedup merges the planted duplicates but not the distinct pair
    dedup = dedupe_entries(entries, threshold=0.9)
    groups = {frozenset(g) for g in dedup.groups}
    a_id, b_id = entries[0].id, entries[1].id
    distinct_id = entries[5].id
    dup_merged = any({a_id, b_id} <= g for g in groups)
    distinct_separate = not any({a_id, distinct_id} <= g for g in groups)
    results.append(
        ValidationCase(
            "dedup_merges_duplicates_not_distinct",
            "Planted exact duplicates merge; a distinct entry stays separate.",
            dup_merged and distinct_separate,
            f"duplicates merged={dup_merged}, distinct kept separate={distinct_separate}",
        )
    )

    # 2) priority preservation keeps the marked rare/high-value case
    clustering = cluster_entries(entries, threshold=0.4, min_cluster_size=2)
    preservation = preserve(entries, clustering)
    rare_id = entries[6].id
    rare_kept = rare_id in preservation.reasons
    results.append(
        ValidationCase(
            "priority_preserves_rare_case",
            "The escalation/thumbs-down one-off is force-preserved (not dropped as noise).",
            rare_kept,
            f"rare entry reasons={preservation.reasons.get(rare_id)}",
        )
    )

    # 3) failure mining surfaces the signal-bearing entry
    ws = Workspace(entries=entries, clustering=clustering)
    mining = mine_failures(ws)
    mined = any(u["entry_id"] == rare_id for u in mining.unconfirmed)
    results.append(
        ValidationCase(
            "failure_mining_surfaces_signals",
            "The signal-bearing entry appears in the failure-mining backlog.",
            mining.signals_present and mined,
            f"signals_present={mining.signals_present}, rare in backlog={mined}",
        )
    )

    # 4) coverage reports a planted gap (nothing confirmed -> all intents uncovered)
    cov = relative_coverage(ws)
    all_gaps = cov.total_nodes > 0 and cov.covered_nodes == 0
    results.append(
        ValidationCase(
            "coverage_reports_planted_gaps",
            "With no confirmed cases, every derived intent is reported as an uncovered gap.",
            all_gaps,
            f"{cov.covered_nodes}/{cov.total_nodes} covered (relative={cov.relative})",
        )
    )

    # 5) nothing becomes golden without confirmation; confirming flips the gate
    candidate = GoldenCase.from_log_entry(entries[0])
    suite = Suite(cases=[candidate])
    blocked = False
    try:
        to_promptfoo(suite)
    except NothingGoldenError:
        blocked = True
    confirm = LabelDecision(
        action="confirm", assertions=[Assertion(AssertionKind.MUST_MENTION, "settings")]
    )
    apply_decision(
        candidate,
        confirm,
        confirmed_by="validator",
        now="2026-08-07T00:00:00Z",
    )
    now_golden = candidate.is_golden and candidate.metadata.trust_tier is TrustTier.HUMAN_CONFIRMED
    results.append(
        ValidationCase(
            "confirmation_gate_enforced",
            "A candidate suite cannot export as golden; confirmation makes it golden.",
            blocked and now_golden,
            f"blocked_before={blocked}, golden_after_confirm={now_golden}",
        )
    )

    # 6) holdout locking blocks re-assignment
    golden_ws = Workspace(suite=Suite(cases=[_confirmed_case(f"case {i}") for i in range(20)]))
    assign_roles(golden_ws)
    lock_roles(golden_ws)
    lock_blocks = False
    try:
        assign_roles(golden_ws)
    except RoleLockError:
        lock_blocks = True
    results.append(
        ValidationCase(
            "holdout_lock_blocks_reassign",
            "A locked role assignment refuses to re-shuffle dev/regression/holdout.",
            lock_blocks,
            f"reassign blocked while locked={lock_blocks}",
        )
    )

    return results


def _confirmed_case(text: str) -> GoldenCase:
    case = GoldenCase.from_log_entry(LogEntry.create(text, "out"))
    case.assertions = [Assertion(AssertionKind.MUST_MENTION, "x")]
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    return case


def all_passed(results: list[ValidationCase]) -> bool:
    return all(r.passed for r in results)
