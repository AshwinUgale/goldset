"""Dev / regression / holdout split with enforced discipline (spec §III.5, §III.8 gate 4).

Golden cases flow into three roles: **development** (freely iterated on), **regression** (stable
checks), and **holdout** (rarely inspected, for honest evaluation). The leakage trap (spec §III.6):
if a team inspects holdout failures, tunes against them, and keeps reporting on the same set, the
holdout quietly degrades into a development set and every number it produces is inflated. The tool
can't enforce discipline outside itself, but inside it it does four things (spec §III.5): assign
roles, **lock** role changes, **control + record** holdout access, and **warn** when the holdout may
be compromised.

Assignment is **deterministic** — each case's role is a function of a stable hash of its id (no RNG,
so it reproduces and is not re-shuffled on every run). Only confirmed golden cases are assigned;
unconfirmed candidates stay in the candidate pool until they earn a role by being confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .models import SetRole, stable_id

if TYPE_CHECKING:
    from .workspace import Workspace

DEFAULT_HOLDOUT_INSPECTION_LIMIT = 3


class RoleLockError(Exception):
    """Raised when a locked role assignment would be changed without an explicit override."""


def _unit_hash(case_id: str) -> float:
    """Map a case id deterministically into ``[0, 1)`` for stable bucketing."""
    return int(stable_id(case_id, length=8), 16) / float(16**8)


@dataclass
class RoleAssignment:
    """The result of assigning roles: per-case role plus the split parameters used."""

    roles: dict[str, str]  # case_id -> SetRole value
    holdout_frac: float
    regression_frac: float
    locked: bool = False

    def counts(self) -> dict[str, int]:
        out = {r.value: 0 for r in SetRole}
        for v in self.roles.values():
            out[v] = out.get(v, 0) + 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "roles": self.roles,
            "holdout_frac": self.holdout_frac,
            "regression_frac": self.regression_frac,
            "locked": self.locked,
            "counts": self.counts(),
        }


def assign_roles(
    workspace: Workspace,
    *,
    holdout_frac: float = 0.2,
    regression_frac: float = 0.4,
    force: bool = False,
) -> RoleAssignment:
    """Deterministically assign dev/regression/holdout roles to the **confirmed** cases.

    A case with unit-hash ``h``: ``h < holdout_frac`` → holdout; ``< holdout_frac +
    regression_frac`` → regression; else development. Idempotent. Refuses to re-assign when a prior
    assignment is **locked** unless ``force`` (spec §III.5 role-change locking).
    """
    if not 0.0 <= holdout_frac <= 1.0 or not 0.0 <= regression_frac <= 1.0:
        raise ValueError("holdout_frac and regression_frac must be in [0, 1]")
    if holdout_frac + regression_frac > 1.0:
        raise ValueError("holdout_frac + regression_frac must be <= 1")

    prior = workspace.meta.get("roles")
    if prior and prior.get("locked") and not force:
        raise RoleLockError(
            "role assignment is locked; pass force=True to re-assign (this can move cases in and "
            "out of the holdout and compromise honest evaluation)."
        )

    roles: dict[str, str] = {}
    reg_cut = holdout_frac + regression_frac
    for case in workspace.suite.golden_cases:
        h = _unit_hash(case.id)
        if h < holdout_frac:
            role = SetRole.HOLDOUT
        elif h < reg_cut:
            role = SetRole.REGRESSION
        else:
            role = SetRole.DEVELOPMENT
        case.metadata.set_role = role
        roles[case.id] = role.value

    assignment = RoleAssignment(
        roles=roles,
        holdout_frac=holdout_frac,
        regression_frac=regression_frac,
        locked=bool(prior.get("locked")) if prior else False,
    )
    workspace.meta["roles"] = assignment.to_dict()
    return assignment


def lock_roles(workspace: Workspace) -> None:
    """Lock the current role assignment so subsequent ``assign_roles`` needs ``force``."""
    if "roles" not in workspace.meta:
        raise RoleLockError("no role assignment to lock; run `assign_roles` first.")
    workspace.meta["roles"]["locked"] = True


def set_case_role(
    workspace: Workspace, case_id: str, role: SetRole, *, force: bool = False
) -> None:
    """Move a single case to ``role``, honoring the lock (spec §III.5 role-change locking)."""
    meta_roles = workspace.meta.get("roles")
    if meta_roles and meta_roles.get("locked") and not force:
        raise RoleLockError(
            f"roles are locked; moving case {case_id!r} needs force=True (a manual holdout change "
            f"is exactly what compromises honest evaluation)."
        )
    case = workspace.suite.by_id(case_id)
    if case is None:
        raise KeyError(case_id)
    case.metadata.set_role = role
    if meta_roles is not None:
        meta_roles["roles"][case_id] = role.value
        meta_roles["counts"] = _recount(workspace)


def _recount(workspace: Workspace) -> dict[str, int]:
    out = {r.value: 0 for r in SetRole}
    for c in workspace.suite.cases:
        out[c.metadata.set_role.value] = out.get(c.metadata.set_role.value, 0) + 1
    return out


@dataclass
class HoldoutInspection:
    """The state and verdict of a holdout access."""

    inspections: int
    limit: int
    compromised: bool


def inspect_holdout(
    workspace: Workspace,
    *,
    now: str,
    limit: int = DEFAULT_HOLDOUT_INSPECTION_LIMIT,
) -> tuple[list[str], HoldoutInspection]:
    """Record a holdout inspection and return the holdout case ids + a compromise verdict.

    Every access is counted and timestamped (spec §III.5: "records inspections, and warns when the
    holdout may be compromised"). Once the count exceeds ``limit`` the holdout is flagged
    ``compromised`` — the honesty of any evaluation on it is no longer guaranteed (spec §III.8
    gate 4). The tool cannot prevent inspection, only disclose it.
    """
    state = workspace.meta.setdefault(
        "holdout", {"inspections": 0, "limit": limit, "log": []}
    )
    state["inspections"] += 1
    state["limit"] = limit
    state["log"].append(now)
    holdout_ids = [
        c.id for c in workspace.suite.cases if c.metadata.set_role is SetRole.HOLDOUT
    ]
    verdict = HoldoutInspection(
        inspections=state["inspections"],
        limit=limit,
        compromised=state["inspections"] > limit,
    )
    return holdout_ids, verdict
