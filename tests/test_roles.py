"""Phase 5 — dev/regression/holdout roles: deterministic split, locking, inspection."""

from __future__ import annotations

import pytest

from goldset.models import Assertion, AssertionKind, GoldenCase, LogEntry, SetRole, TrustTier
from goldset.roles import (
    RoleLockError,
    assign_roles,
    inspect_holdout,
    lock_roles,
    set_case_role,
)
from goldset.suite import Suite
from goldset.workspace import Workspace


def _confirmed(text: str) -> GoldenCase:
    case = GoldenCase.from_log_entry(LogEntry.create(text, "out"))
    case.assertions = [Assertion(AssertionKind.MUST_MENTION, "x")]
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    return case


def _ws(n: int = 40) -> Workspace:
    return Workspace(suite=Suite(cases=[_confirmed(f"case number {i}") for i in range(n)]))


def test_assignment_is_deterministic_and_covers_only_confirmed():
    ws = _ws()
    # add an unconfirmed candidate that must NOT be assigned a real role
    cand = GoldenCase.from_log_entry(LogEntry.create("unconfirmed", "out"))
    ws.suite.add(cand)

    a1 = assign_roles(ws, holdout_frac=0.2, regression_frac=0.4)
    a2 = assign_roles(ws, holdout_frac=0.2, regression_frac=0.4)
    assert a1.roles == a2.roles  # deterministic
    assert cand.id not in a1.roles  # candidate untouched
    assert cand.metadata.set_role is SetRole.CANDIDATE_POOL


def test_split_roughly_matches_fractions():
    ws = _ws(200)
    a = assign_roles(ws, holdout_frac=0.2, regression_frac=0.4)
    counts = a.counts()
    # ~20% holdout, ~40% regression, ~40% dev — allow slack for hashing granularity
    assert 0.10 <= counts[SetRole.HOLDOUT.value] / 200 <= 0.30
    assert 0.30 <= counts[SetRole.REGRESSION.value] / 200 <= 0.50


def test_lock_blocks_reassign_and_single_moves():
    ws = _ws()
    assign_roles(ws)
    lock_roles(ws)
    with pytest.raises(RoleLockError):
        assign_roles(ws)  # locked
    # force overrides
    assign_roles(ws, force=True)

    ws2 = _ws()
    assign_roles(ws2)
    lock_roles(ws2)
    some_id = ws2.suite.cases[0].id
    with pytest.raises(RoleLockError):
        set_case_role(ws2, some_id, SetRole.HOLDOUT)
    set_case_role(ws2, some_id, SetRole.HOLDOUT, force=True)
    assert ws2.suite.by_id(some_id).metadata.set_role is SetRole.HOLDOUT


def test_invalid_fractions_rejected():
    ws = _ws(4)
    with pytest.raises(ValueError):
        assign_roles(ws, holdout_frac=0.7, regression_frac=0.5)


def test_holdout_inspection_tracks_and_warns():
    ws = _ws(50)
    assign_roles(ws, holdout_frac=0.3, regression_frac=0.3)
    limit = 2
    last = None
    for i in range(limit + 1):
        ids, verdict = inspect_holdout(ws, now=f"2026-08-07T00:0{i}:00Z", limit=limit)
        last = verdict
    assert last.inspections == limit + 1
    assert last.compromised is True  # exceeded the limit
    assert ws.meta["holdout"]["inspections"] == limit + 1
    assert len(ws.meta["holdout"]["log"]) == limit + 1
