"""Core data model (spec §III.2, §III.6, §III.7).

Three objects carry the whole tool:

- :class:`LogEntry` — one raw production record: an input, the model's *past* output, metadata,
  a timestamp, and outcome ``signals``. The past output is a **suggestion, never gold** — the
  distinction the entire tool is built to protect (spec §III.6 / deep-design Trap 1).
- :class:`Assertion` — the default contract shape for a golden case. For generative systems an
  exact reference output is usually the wrong contract, so a case is normally a *set of
  assertions* over the output/behaviour (spec §III.6); exact-output matching is reserved for
  deterministic tasks.
- :class:`GoldenCase` — an input plus a **confirmed** expected outcome (assertions and/or an
  exact output) plus :class:`CaseMetadata`. A case is only ``is_golden`` once a human/oracle has
  confirmed it (``trust_tier`` above ``UNCONFIRMED``) *and* it carries a contract. That predicate
  is the spine enforced by :mod:`goldset.suite`.

Everything is a plain typed dataclass with ``to_dict`` / ``from_dict`` so a store is just JSON.
IDs are content-addressed (:func:`stable_id`) so the same input yields the same id across runs —
dedup and versioning depend on it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


def stable_id(*parts: Any, prefix: str = "", length: int = 12) -> str:
    """A deterministic short id from ``parts`` (order-sensitive, content-addressed).

    Used for entry/case ids so re-ingesting the same log yields the same ids — dedup and
    versioning rely on this stability. Not cryptographic; just a stable digest.
    """
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}{digest}" if prefix else digest


# --------------------------------------------------------------------------------------------
# Trust and role vocabularies
# --------------------------------------------------------------------------------------------


class TrustTier(str, Enum):
    """How the expected outcome of a case was established (spec §0 principle 4, §III.7).

    The tool never asserts ground truth it did not get from a human/oracle:

    - ``UNCONFIRMED`` : mined from a log; the expected outcome is only the model's *past* output,
      shown as a suggestion. **Not golden** — cannot be exported as golden (fail-closed, §III.8).
    - ``HUMAN_CONFIRMED`` : a person reviewed the candidate and confirmed/edited the outcome.
    - ``ORACLE_CONFIRMED`` : a genuinely trusted programmatic grader set the outcome.
    """

    UNCONFIRMED = "unconfirmed"
    HUMAN_CONFIRMED = "human_confirmed"
    ORACLE_CONFIRMED = "oracle_confirmed"

    @property
    def is_confirmed(self) -> bool:
        return self is not TrustTier.UNCONFIRMED

    @classmethod
    def parse(cls, value: str | None) -> TrustTier:
        if value is None:
            return cls.UNCONFIRMED
        try:
            return cls(value)
        except ValueError:
            return cls.UNCONFIRMED


class SetRole(str, Enum):
    """Which evaluation slice a case belongs to (spec §III.5 set-role, §III.7).

    Cases flow ``CANDIDATE_POOL`` → ``DEVELOPMENT`` (freely iterated on) → ``REGRESSION`` (stable
    checks) → ``HOLDOUT`` (rarely inspected, for honest evaluation). Role changes are *locked* and
    holdout access is tracked in a later phase (§III.5); here the vocabulary and default are set.
    """

    CANDIDATE_POOL = "candidate_pool"
    DEVELOPMENT = "development"
    REGRESSION = "regression"
    HOLDOUT = "holdout"

    @classmethod
    def parse(cls, value: str | None) -> SetRole:
        if value is None:
            return cls.CANDIDATE_POOL
        try:
            return cls(value)
        except ValueError:
            return cls.CANDIDATE_POOL


# --------------------------------------------------------------------------------------------
# Raw log entry (ingest unit)
# --------------------------------------------------------------------------------------------


@dataclass
class LogEntry:
    """One production record to be curated (spec §III.2, §III.5 Ingest).

    - ``input`` : what the user/system sent (the case input).
    - ``output`` : the model's *past* response. A **suggestion only** — never treated as correct
      without confirmation (the whole point of the tool).
    - ``meta`` : free-form record metadata (model, latency, ids, ...).
    - ``timestamp`` : epoch seconds, if known (used for drift windows later).
    - ``signals`` : outcome signals used for priority preservation / failure mining — e.g.
      ``{"thumbs_down": true, "escalated": true, "tool_error": true, "cost_usd": 0.9}``. Absent
      signals cap edge-case mining to frequency only (spec §III.6, disclosed).
    - ``redacted`` : whether the PII pass has run on this entry (set by the ingest phase). Nothing
      is stored/displayed before redaction (deep-design Trap 5).
    """

    id: str
    input: str
    output: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    timestamp: float | None = None
    signals: dict[str, Any] = field(default_factory=dict)
    redacted: bool = False

    @classmethod
    def create(
        cls,
        input: str,
        output: str | None = None,
        *,
        meta: dict[str, Any] | None = None,
        timestamp: float | None = None,
        signals: dict[str, Any] | None = None,
        redacted: bool = False,
        id: str | None = None,
    ) -> LogEntry:
        """Build an entry, deriving a content-addressed id when one is not supplied."""
        eid = id or stable_id(input, output, prefix="e_")
        return cls(
            id=eid,
            input=input,
            output=output,
            meta=dict(meta or {}),
            timestamp=timestamp,
            signals=dict(signals or {}),
            redacted=redacted,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "output": self.output,
            "meta": self.meta,
            "timestamp": self.timestamp,
            "signals": self.signals,
            "redacted": self.redacted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogEntry:
        if "input" not in data:
            raise ValueError("LogEntry requires an 'input' field")
        return cls.create(
            input=data["input"],
            output=data.get("output"),
            meta=data.get("meta") or {},
            timestamp=data.get("timestamp"),
            signals=data.get("signals") or {},
            redacted=bool(data.get("redacted", False)),
            id=data.get("id"),
        )


# --------------------------------------------------------------------------------------------
# Assertion-based case contract (the default; spec §III.6)
# --------------------------------------------------------------------------------------------


class AssertionKind(str, Enum):
    """The kinds of assertion a case can carry (spec §III.6 example).

    These describe the *contract* the system's output must satisfy; goldset stores them, and an
    eval runner (promptfoo/deepeval, via the exporter) checks them. A tiny built-in evaluator is
    provided for the constructed validation suite, not as a production judge.
    """

    MUST_MENTION = "must_mention"
    MUST_NOT_MENTION = "must_not_mention"
    MUST_NOT_CLAIM = "must_not_claim"
    TOOL_CALLED = "tool_called"
    FINAL_STATE = "final_state"
    EQUALS = "equals"  # exact-output match — deterministic tasks only
    REGEX = "regex"

    @classmethod
    def parse(cls, value: str) -> AssertionKind:
        try:
            return cls(value)
        except ValueError as exc:
            raise ValueError(f"unknown assertion kind {value!r}") from exc


@dataclass
class Assertion:
    """One checkable expectation over a case's output/behaviour (spec §III.6).

    ``spec`` holds the kind-specific payload — a string for ``must_mention`` / ``regex`` /
    ``equals``, a mapping for ``tool_called`` (``{"name": ...}``) or ``final_state``
    (``{"status": ...}``). Kept deliberately generic so exporters can translate it per target.
    """

    kind: AssertionKind
    spec: Any

    def describe(self) -> str:
        return f"{self.kind.value}: {self.spec!r}"

    def to_dict(self) -> dict[str, Any]:
        return {self.kind.value: self.spec}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Assertion:
        """Parse a single-key mapping like ``{"must_mention": "cancellation_date"}``."""
        if len(data) != 1:
            raise ValueError(
                f"an assertion must be a single-key mapping, got keys {list(data)!r}"
            )
        (key, value), = data.items()
        return cls(kind=AssertionKind.parse(key), spec=value)


# --------------------------------------------------------------------------------------------
# Golden case + its provenance metadata
# --------------------------------------------------------------------------------------------


@dataclass
class CaseMetadata:
    """Per-case provenance and lifecycle metadata (spec §III.7).

    Every field answers "how much do I trust this case and where did it come from":
    ``confirmed_by`` / ``confirmed_at`` record the human/oracle confirmation; ``source_trace`` ties
    the case back to the :class:`LogEntry` it was mined from; ``trust_tier`` and ``set_role`` drive
    the export gate and the dev/regression/holdout split; ``retirement_reason`` records why a case
    left the suite (kept, not deleted, so history is auditable).
    """

    trust_tier: TrustTier = TrustTier.UNCONFIRMED
    set_role: SetRole = SetRole.CANDIDATE_POOL
    confirmed_by: str | None = None
    confirmed_at: str | None = None  # ISO-8601 string, set at confirmation time
    last_reviewed_at: str | None = None
    source_trace: str | None = None  # id of the originating LogEntry
    retirement_reason: str | None = None
    labels: dict[str, Any] = field(default_factory=dict)  # cluster/intent labels

    def to_dict(self) -> dict[str, Any]:
        return {
            "trust_tier": self.trust_tier.value,
            "set_role": self.set_role.value,
            "confirmed_by": self.confirmed_by,
            "confirmed_at": self.confirmed_at,
            "last_reviewed_at": self.last_reviewed_at,
            "source_trace": self.source_trace,
            "retirement_reason": self.retirement_reason,
            "labels": self.labels,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaseMetadata:
        return cls(
            trust_tier=TrustTier.parse(data.get("trust_tier")),
            set_role=SetRole.parse(data.get("set_role")),
            confirmed_by=data.get("confirmed_by"),
            confirmed_at=data.get("confirmed_at"),
            last_reviewed_at=data.get("last_reviewed_at"),
            source_trace=data.get("source_trace"),
            retirement_reason=data.get("retirement_reason"),
            labels=data.get("labels") or {},
        )


@dataclass
class GoldenCase:
    """An input plus a (to-be-)confirmed expected outcome (spec §III.2, §III.7).

    A case carries a **contract**: a list of :class:`Assertion` (the default) and/or an
    ``expected_output`` for deterministic exact-match tasks. ``suggested_output`` preserves the
    logged model output *as a suggestion* for the human reviewer — it is displayed during labeling
    but is never itself the contract.

    ``is_golden`` — the spine predicate — is True only when the case has been confirmed
    (``metadata.trust_tier.is_confirmed``) **and** carries a non-empty contract. An unconfirmed
    case is a *candidate*, never golden (spec §III.6 / §III.8 fail-closed gate).
    """

    id: str
    input: str
    assertions: list[Assertion] = field(default_factory=list)
    expected_output: str | None = None
    suggested_output: str | None = None
    metadata: CaseMetadata = field(default_factory=CaseMetadata)

    @classmethod
    def from_log_entry(cls, entry: LogEntry) -> GoldenCase:
        """Seed an *unconfirmed* candidate case from a mined log entry.

        The logged output becomes the ``suggested_output`` only. No assertions, no
        ``expected_output``, ``trust_tier=UNCONFIRMED`` — nothing here is golden until a human
        confirms it in the labeling phase.
        """
        return cls(
            id=stable_id(entry.input, prefix="c_"),
            input=entry.input,
            suggested_output=entry.output,
            metadata=CaseMetadata(source_trace=entry.id),
        )

    @property
    def has_contract(self) -> bool:
        """True when the case carries something checkable (assertions or an exact output)."""
        return bool(self.assertions) or self.expected_output is not None

    @property
    def is_golden(self) -> bool:
        """The spine: confirmed *and* contract-bearing. See class docstring."""
        return self.metadata.trust_tier.is_confirmed and self.has_contract

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "assertions": [a.to_dict() for a in self.assertions],
            "expected_output": self.expected_output,
            "suggested_output": self.suggested_output,
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenCase:
        if "input" not in data or "id" not in data:
            raise ValueError("GoldenCase requires 'id' and 'input'")
        return cls(
            id=data["id"],
            input=data["input"],
            assertions=[Assertion.from_dict(a) for a in (data.get("assertions") or [])],
            expected_output=data.get("expected_output"),
            suggested_output=data.get("suggested_output"),
            metadata=CaseMetadata.from_dict(data.get("metadata") or {}),
        )
