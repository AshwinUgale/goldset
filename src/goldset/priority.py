"""Priority preservation (spec §III.5 Priority preservation, deep-design Tool 3 Trap 4).

A good golden set over-weights **failures and edge cases**, not just frequent happy-path queries.
So *before* any frequency-based selection or min-cluster-size filtering, entries that carry a
high-value signal are **force-preserved** — negative feedback, escalations, tool errors, safety
incidents, high-cost failures, and rare/novel intents. Without this, a one-off but critical case
(the escalation, the safety miss) is discarded as noise.

The honest dependency (Trap 4): mining failures needs failure **signals** in the logs. If the logs
are bare prompt/response with no outcome signal, only *frequency* mining is possible — and the tool
says so rather than pretending it found the hard cases. :func:`signals_present` reports whether any
usable signal exists at all, so the caller can disclose the degraded mode.

Signal detection is deliberately tolerant of key/value spelling (``thumbs_down`` / ``feedback:
negative`` / ``rating: 1``) because log schemas vary; each hit records *why* it was preserved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .clustering import NOISE_ID, Clustering
from .models import LogEntry

if TYPE_CHECKING:
    from .workspace import Workspace

# Reason codes (also used as selection labels downstream).
NEGATIVE_FEEDBACK = "signal:negative_feedback"
ESCALATION = "signal:escalation"
TOOL_ERROR = "signal:tool_error"
SAFETY_INCIDENT = "signal:safety_incident"
HIGH_COST = "signal:high_cost"
RARE_INTENT = "signal:rare_intent"

_TRUTHY = {True, "1", "true", "yes", "y", "negative", "down", "bad"}


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return value in _TRUTHY


def _get(signals: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in signals and signals[k] is not None:
            return signals[k]
    return None


@dataclass
class Preservation:
    """Which entries were preserved and why (entry_id -> list of reason codes)."""

    reasons: dict[str, list[str]] = field(default_factory=dict)
    signals_present: bool = False
    cost_threshold: float | None = None

    @property
    def preserved_ids(self) -> set[str]:
        return set(self.reasons)

    def add(self, entry_id: str, reason: str) -> None:
        self.reasons.setdefault(entry_id, [])
        if reason not in self.reasons[entry_id]:
            self.reasons[entry_id].append(reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signals_present": self.signals_present,
            "cost_threshold": self.cost_threshold,
            "n_preserved": len(self.reasons),
            "by_reason": self._by_reason(),
            "reasons": self.reasons,
        }

    def _by_reason(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for rs in self.reasons.values():
            for r in rs:
                counts[r] = counts.get(r, 0) + 1
        return dict(sorted(counts.items()))


def signals_present(entries: list[LogEntry]) -> bool:
    """True if any entry carries a non-empty ``signals`` mapping (else frequency-only mining)."""
    return any(e.signals for e in entries)


def _entry_signal_reasons(entry: LogEntry, cost_threshold: float | None) -> list[str]:
    s = entry.signals or {}
    reasons: list[str] = []
    if _is_truthy(_get(s, "thumbs_down", "negative_feedback", "disliked")) or (
        str(_get(s, "feedback", "sentiment") or "").lower() == "negative"
    ):
        reasons.append(NEGATIVE_FEEDBACK)
    rating = _get(s, "rating", "score", "stars")
    if isinstance(rating, (int, float)) and rating <= 2:
        if NEGATIVE_FEEDBACK not in reasons:
            reasons.append(NEGATIVE_FEEDBACK)
    if _is_truthy(_get(s, "escalated", "escalation", "handoff", "transferred_to_human")):
        reasons.append(ESCALATION)
    if _is_truthy(_get(s, "tool_error", "error")) or (
        str(_get(s, "status") or "").lower() == "error"
    ):
        reasons.append(TOOL_ERROR)
    if _is_truthy(_get(s, "safety_flag", "policy_violation", "flagged", "unsafe")):
        reasons.append(SAFETY_INCIDENT)
    cost = _get(s, "cost_usd", "cost", "spend")
    if cost_threshold is not None and isinstance(cost, (int, float)) and cost >= cost_threshold:
        reasons.append(HIGH_COST)
    return reasons


def preserve(
    entries: list[LogEntry],
    clustering: Clustering | None = None,
    *,
    cost_threshold: float | None = None,
) -> Preservation:
    """Return the :class:`Preservation` set: every entry with a high-value signal or rare intent.

    ``clustering`` (optional) enables the *rare intent* rule — an entry in the noise bucket is a
    novel/one-off intent and is preserved even though frequency filtering would drop it.
    """
    result = Preservation(
        signals_present=signals_present(entries), cost_threshold=cost_threshold
    )
    for entry in entries:
        for reason in _entry_signal_reasons(entry, cost_threshold):
            result.add(entry.id, reason)
        if clustering is not None and clustering.cluster_for(entry.id) == NOISE_ID:
            result.add(entry.id, RARE_INTENT)
    return result


@dataclass
class MiningReport:
    """The failure-mining backlog: signal-bearing entries and whether each is yet confirmed."""

    signals_present: bool
    by_reason: dict[str, int]
    unconfirmed: list[dict[str, Any]] = field(default_factory=list)  # entries not yet golden

    def to_dict(self) -> dict[str, Any]:
        return {
            "signals_present": self.signals_present,
            "by_reason": self.by_reason,
            "n_unconfirmed_backlog": len(self.unconfirmed),
            "unconfirmed": self.unconfirmed,
        }


def mine_failures(workspace: Workspace, *, cost_threshold: float | None = None) -> MiningReport:
    """Surface the signal-bearing entries and flag those **not yet** covered by a confirmed case.

    Failure mining (spec §III.5) is only as good as the logs' outcome signals (Trap 4); when none
    are present the report says so and the backlog is empty. An entry counts as covered when a
    confirmed golden case was sourced from it.
    """
    preservation = preserve(workspace.entries, workspace.clustering, cost_threshold=cost_threshold)
    confirmed_sources = {
        c.metadata.source_trace for c in workspace.suite.golden_cases if c.metadata.source_trace
    }
    entry_input = {e.id: e.input for e in workspace.entries}
    unconfirmed = [
        {"entry_id": eid, "input": entry_input.get(eid, ""), "reasons": reasons}
        for eid, reasons in preservation.reasons.items()
        if eid not in confirmed_sources
    ]
    return MiningReport(
        signals_present=preservation.signals_present,
        by_reason=preservation._by_reason(),
        unconfirmed=unconfirmed,
    )
