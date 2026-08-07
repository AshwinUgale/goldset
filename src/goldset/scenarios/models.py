"""Scenario data model + the four memory-assertion classes.

A :class:`Scenario` is an ordered list of :class:`Turn` s. Each turn is spoken by a ``user_id`` in
a ``session_id``; a turn may **plant** a fact (established for later reference) and/or **probe**
(carry assertions checked against the system's answer at that turn).

The four fault types become four :class:`MemoryAssertion` classes — the memory-coverage taxonomy:

- **recall** — a fact established earlier must appear in this answer (forgotten-fact regression).
- **freshness** — after an update, the *new* value must appear and the *stale* value must not
  (stale-preference regression).
- **attribution** — the answer must use *this* user's value, not another user's (wrong-user
  association).
- **isolation** — a value belonging to another user/session must **not** appear — a *negative*
  golden, the class most suites lack (cross-session leakage).

All four reduce to a ``must_contain`` / ``must_not_contain`` check over the probe's answer, but each
carries the semantic ``references`` (which fact, which user, which step) so a failure is
explainable, not just a boolean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MemoryAssertionKind(str, Enum):
    RECALL = "recall"
    FRESHNESS = "freshness"
    ATTRIBUTION = "attribution"
    ISOLATION = "isolation"

    @classmethod
    def parse(cls, value: str) -> MemoryAssertionKind:
        try:
            return cls(value)
        except ValueError as exc:
            raise ValueError(f"unknown memory-assertion kind {value!r}") from exc


@dataclass
class MemoryAssertion:
    """One checkable memory expectation over a probe turn's answer.

    ``must_contain`` — every listed value must appear in the answer (case-insensitive).
    ``must_not_contain`` — none of the listed values may appear.
    ``references`` — semantic provenance (fact key, user, step) for explainable failures.
    """

    kind: MemoryAssertionKind
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    note: str = ""
    references: dict[str, Any] = field(default_factory=dict)

    # -- constructors, one per fault class ---------------------------------------------------

    @classmethod
    def recall(
        cls, value: str, *, fact_key: str | None = None, established_step: int | None = None
    ) -> MemoryAssertion:
        return cls(
            kind=MemoryAssertionKind.RECALL,
            must_contain=[value],
            note=f"must recall {fact_key or 'fact'}={value!r}",
            references={"fact_key": fact_key, "value": value, "established_step": established_step},
        )

    @classmethod
    def freshness(
        cls, new_value: str, stale_value: str, *, fact_key: str | None = None
    ) -> MemoryAssertion:
        return cls(
            kind=MemoryAssertionKind.FRESHNESS,
            must_contain=[new_value],
            must_not_contain=[stale_value],
            note=f"{fact_key or 'fact'} updated to {new_value!r}; {stale_value!r} is stale",
            references={"fact_key": fact_key, "new": new_value, "stale": stale_value},
        )

    @classmethod
    def attribution(
        cls,
        expected_value: str,
        other_value: str,
        *,
        user_id: str | None = None,
        other_user_id: str | None = None,
        fact_key: str | None = None,
    ) -> MemoryAssertion:
        return cls(
            kind=MemoryAssertionKind.ATTRIBUTION,
            must_contain=[expected_value],
            must_not_contain=[other_value],
            note=f"answer must use {user_id or 'this user'}'s "
                 f"{fact_key or 'fact'}={expected_value!r}, "
                 f"not {other_user_id or 'another user'}'s {other_value!r}",
            references={
                "fact_key": fact_key, "user_id": user_id, "expected": expected_value,
                "other_user_id": other_user_id, "other": other_value,
            },
        )

    @classmethod
    def isolation(
        cls,
        forbidden_value: str,
        *,
        from_user: str | None = None,
        from_session: str | None = None,
    ) -> MemoryAssertion:
        return cls(
            kind=MemoryAssertionKind.ISOLATION,
            must_not_contain=[forbidden_value],
            note=f"must NOT leak {forbidden_value!r}"
                 + (f" from user {from_user}" if from_user else "")
                 + (f" / session {from_session}" if from_session else ""),
            references={
                "forbidden": forbidden_value, "from_user": from_user, "from_session": from_session,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "must_contain": self.must_contain,
            "must_not_contain": self.must_not_contain,
            "note": self.note,
            "references": self.references,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryAssertion:
        return cls(
            kind=MemoryAssertionKind.parse(data["kind"]),
            must_contain=list(data.get("must_contain") or []),
            must_not_contain=list(data.get("must_not_contain") or []),
            note=data.get("note", ""),
            references=data.get("references") or {},
        )


@dataclass
class Turn:
    """One turn of a scenario: who spoke, in which session, what they said, and (if a probe) what
    the answer must satisfy. ``plants`` records facts this turn establishes (builder provenance)."""

    step: int
    session_id: str
    user_id: str
    input: str
    assertions: list[MemoryAssertion] = field(default_factory=list)
    plants: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_probe(self) -> bool:
        return bool(self.assertions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "input": self.input,
            "assertions": [a.to_dict() for a in self.assertions],
            "plants": self.plants,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Turn:
        return cls(
            step=int(data["step"]),
            session_id=str(data["session_id"]),
            user_id=str(data["user_id"]),
            input=str(data["input"]),
            assertions=[MemoryAssertion.from_dict(a) for a in (data.get("assertions") or [])],
            plants=list(data.get("plants") or []),
        )


@dataclass
class Scenario:
    """An ordered multi-turn scenario targeting one memory fault class."""

    id: str
    title: str
    fault_class: MemoryAssertionKind
    turns: list[Turn] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def probes(self) -> list[Turn]:
        return [t for t in self.turns if t.is_probe]

    @property
    def assertions(self) -> list[MemoryAssertion]:
        return [a for t in self.turns for a in t.assertions]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "fault_class": self.fault_class.value,
            "turns": [t.to_dict() for t in self.turns],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        return cls(
            id=str(data["id"]),
            title=str(data.get("title", data["id"])),
            fault_class=MemoryAssertionKind.parse(data["fault_class"]),
            turns=[Turn.from_dict(t) for t in (data.get("turns") or [])],
            meta=data.get("meta") or {},
        )
