"""The suite container and the candidate-vs-golden gate (spec §III.6, §III.8).

This module encodes the single non-negotiable rule of the tool: **nothing is exported as golden
until its expected outcome is confirmed** (spec §III.8, gate 1 — "No human/oracle confirmation →
candidate suite, not golden; block export-as-golden"). A :class:`Suite` holds cases; asking it for
a *golden* export when any case is still unconfirmed raises :class:`NotGoldenError` rather than
quietly shipping the model's own past outputs as ground truth.

The container also owns the honest accounting a curator needs: how many cases are confirmed vs
candidate, and the per-``set_role`` counts the dev/regression/holdout split (enforced later, §III.5)
will build on. Persistence is plain JSON — a versioned store arrives in a later phase; here the
contract is the gate, not the storage format.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import GoldenCase, SetRole, TrustTier


class NotGoldenError(Exception):
    """Raised when a golden-scoped operation is attempted on an unconfirmed suite.

    Carries the offending case ids so the caller can tell the curator exactly what still needs
    confirmation — the fail-closed block is actionable, not a dead end.
    """

    def __init__(self, unconfirmed_ids: list[str]):
        self.unconfirmed_ids = list(unconfirmed_ids)
        n = len(self.unconfirmed_ids)
        preview = ", ".join(self.unconfirmed_ids[:5])
        more = "" if n <= 5 else f" (+{n - 5} more)"
        super().__init__(
            f"{n} case(s) are not confirmed golden; export-as-golden is blocked until each "
            f"expected outcome is confirmed. Unconfirmed: {preview}{more}"
        )


@dataclass
class Suite:
    """An ordered collection of :class:`GoldenCase` with the golden gate built in.

    ``name`` is a human label; ``cases`` preserves insertion order (stable exports). All the
    "how much of this is real gold vs still a suggestion" accounting lives here so no other module
    can accidentally treat a candidate as golden.
    """

    name: str = "suite"
    cases: list[GoldenCase] = field(default_factory=list)

    # -- construction / membership -----------------------------------------------------------

    def add(self, case: GoldenCase) -> None:
        self.cases.append(case)

    def extend(self, cases: list[GoldenCase]) -> None:
        self.cases.extend(cases)

    def by_id(self, case_id: str) -> GoldenCase | None:
        return next((c for c in self.cases if c.id == case_id), None)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self):
        return iter(self.cases)

    # -- the gate ----------------------------------------------------------------------------

    @property
    def golden_cases(self) -> list[GoldenCase]:
        """Only the cases that pass the spine predicate (confirmed + contract-bearing)."""
        return [c for c in self.cases if c.is_golden]

    @property
    def candidate_cases(self) -> list[GoldenCase]:
        """Everything not yet golden — the curation backlog."""
        return [c for c in self.cases if not c.is_golden]

    @property
    def is_fully_confirmed(self) -> bool:
        """True iff every case is golden — the precondition for a golden export."""
        return bool(self.cases) and all(c.is_golden for c in self.cases)

    def require_golden(self) -> list[GoldenCase]:
        """Return the cases for a golden export, or fail closed (spec §III.8 gate 1).

        Raises :class:`NotGoldenError` listing every case that is still a candidate. This is the
        one place the "candidate suite, not golden" rule is enforced; exporters call it rather
        than deciding for themselves.
        """
        if not self.cases:
            raise NotGoldenError([])
        unconfirmed = [c.id for c in self.cases if not c.is_golden]
        if unconfirmed:
            raise NotGoldenError(unconfirmed)
        return list(self.cases)

    # -- honest accounting -------------------------------------------------------------------

    def counts(self) -> dict[str, Any]:
        """A disclosure summary: totals, trust tiers, and per-role counts."""
        trust = Counter(c.metadata.trust_tier.value for c in self.cases)
        roles = Counter(c.metadata.set_role.value for c in self.cases)
        return {
            "total": len(self.cases),
            "golden": len(self.golden_cases),
            "candidate": len(self.candidate_cases),
            "by_trust_tier": {t.value: trust.get(t.value, 0) for t in TrustTier},
            "by_set_role": {r.value: roles.get(r.value, 0) for r in SetRole},
        }

    # -- persistence (plain JSON; a versioned store comes later) -----------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "cases": [c.to_dict() for c in self.cases]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Suite:
        return cls(
            name=data.get("name", "suite"),
            cases=[GoldenCase.from_dict(c) for c in (data.get("cases") or [])],
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), "utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Suite:
        return cls.from_dict(json.loads(Path(path).read_text("utf-8")))
