"""Phase 7 — the constructed planted-defect validation suite (spec §III.10)."""

from __future__ import annotations

from goldset.validation import all_passed, run_validation


def test_every_planted_defect_is_recovered():
    results = run_validation()
    # the six planted checks all pass — the tool recovers each planted problem
    names = {r.name for r in results}
    assert names == {
        "dedup_merges_duplicates_not_distinct",
        "priority_preserves_rare_case",
        "failure_mining_surfaces_signals",
        "coverage_reports_planted_gaps",
        "confirmation_gate_enforced",
        "holdout_lock_blocks_reassign",
    }
    for r in results:
        assert r.passed, f"{r.name} failed: {r.detail}"
    assert all_passed(results)
