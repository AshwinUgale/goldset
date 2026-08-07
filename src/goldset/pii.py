"""PII detection + redaction.

Real traffic contains PII; a tool that ingests logs must scrub it **before** anything is stored or
displayed, or it is a liability. This module is the built-in, dependency-free redactor: a set of
deterministic regex detectors for the common high-confidence patterns (email, phone, SSN, credit
card, IPv4, and a few token shapes). It is honest about its ceiling — regex catches *common
patterns*, not names or addresses in free text; the optional ``[pii]`` extra (Presidio NER) is the
upgrade, and this module exposes a hook for it without depending on it.

Two design rules make this safe to trust:

1. **Never persist the raw PII.** :meth:`Redactor.redact` returns the redacted text plus a report of
   *what types were found and how many* — counts and offsets, **not** the matched values. The
   original strings exist only transiently inside this call. A :class:`RedactionReport` is safe to
   log and store.
2. **Reduce false positives where a cheap check exists.** Credit-card candidates are Luhn-validated;
   overlapping matches are resolved deterministically (earliest start, then longest) so replacement
   is stable and order-independent.

The redactor is best-effort and says so: it is a risk-reducing pass, not a guarantee of anonymity.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Detector:
    """One named PII pattern: a compiled regex plus an optional validator.

    ``validator`` receives the matched text and returns False to reject a candidate (used to Luhn-
    check credit cards), keeping the false-positive rate down without a model.
    """

    type: str
    pattern: re.Pattern[str]
    validator: Callable[[str], bool] | None = None


def _luhn_ok(text: str) -> bool:
    """Luhn checksum over the digits of ``text`` — rejects random digit runs as card numbers."""
    digits = [int(c) for c in text if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Order matters: earlier, more-specific detectors win ties on overlap resolution below.
DEFAULT_DETECTORS: tuple[Detector, ...] = (
    Detector("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    Detector("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    Detector(
        # 13-19 digits with single space/dash separators *between* digits only, so a trailing
        # separator (and the word after it) is never swallowed into the match.
        "CREDIT_CARD",
        re.compile(r"\b\d(?:[ -]?\d){12,18}\b"),
        validator=_luhn_ok,
    ),
    Detector(
        "PHONE",
        # Conservative: an optional +country / area code with separators; needs >=10 digits.
        re.compile(r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])\d{3,4}[ .-]?\d{3,4}(?!\d)"),  # noqa: E501
    ),
    Detector("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    # Common secret shapes — high confidence, low FP.
    Detector("API_KEY", re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")),
    Detector("BEARER_TOKEN", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b")),
)


# --------------------------------------------------------------------------------------------
# Matches and report
# --------------------------------------------------------------------------------------------


@dataclass
class PIIMatch:
    """A located PII span. ``text`` is the raw match — used only in-process, never persisted."""

    type: str
    start: int
    end: int
    text: str


@dataclass
class RedactionReport:
    """A storable, PII-free summary of a redaction pass.

    Holds only counts by type (and a running total), never the matched values — safe to print,
    log, and keep alongside the redacted entries as provenance.
    """

    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def found_any(self) -> bool:
        return self.total > 0

    def add(self, pii_type: str, n: int = 1) -> None:
        self.counts[pii_type] = self.counts.get(pii_type, 0) + n

    def merge(self, other: RedactionReport) -> None:
        for k, v in other.counts.items():
            self.add(k, v)

    def to_dict(self) -> dict[str, object]:
        return {"total": self.total, "counts": dict(sorted(self.counts.items()))}


# --------------------------------------------------------------------------------------------
# The redactor
# --------------------------------------------------------------------------------------------


def _resolve_overlaps(matches: list[PIIMatch]) -> list[PIIMatch]:
    """Keep non-overlapping matches deterministically: earliest start, then longest span.

    Sorting by ``(start, -length)`` and greedily accepting a match only when it starts at or after
    the last accepted end yields a stable, order-independent set — so redaction never depends on
    detector iteration order for overlapping hits.
    """
    chosen: list[PIIMatch] = []
    last_end = -1
    for m in sorted(matches, key=lambda x: (x.start, -(x.end - x.start))):
        if m.start >= last_end:
            chosen.append(m)
            last_end = m.end
    return chosen


class Redactor:
    """Find and replace PII in text with typed placeholders like ``[EMAIL]``.

    ``placeholder`` maps a PII type to its replacement token; the default wraps the type in
    brackets. Pass a custom ``detectors`` tuple to extend or restrict coverage. To layer in NER,
    supply an ``extra_finder`` callable (e.g. a Presidio wrapper from the ``[pii]`` extra) that
    returns additional :class:`PIIMatch` objects; it is merged with the regex hits before redaction.
    """

    def __init__(
        self,
        detectors: tuple[Detector, ...] = DEFAULT_DETECTORS,
        placeholder: Callable[[str], str] = lambda t: f"[{t}]",
        extra_finder: Callable[[str], list[PIIMatch]] | None = None,
    ):
        self.detectors = detectors
        self.placeholder = placeholder
        self.extra_finder = extra_finder

    def find(self, text: str) -> list[PIIMatch]:
        """Return the resolved, non-overlapping PII matches in ``text``."""
        if not text:
            return []
        matches: list[PIIMatch] = []
        for det in self.detectors:
            for m in det.pattern.finditer(text):
                span = m.group(0)
                if det.validator is not None and not det.validator(span):
                    continue
                matches.append(PIIMatch(det.type, m.start(), m.end(), span))
        if self.extra_finder is not None:
            matches.extend(self.extra_finder(text))
        return _resolve_overlaps(matches)

    def redact(self, text: str | None) -> tuple[str | None, RedactionReport]:
        """Return ``(redacted_text, report)``. ``None`` in → ``None`` out (no output logged)."""
        report = RedactionReport()
        if not text:
            return text, report
        matches = self.find(text)
        if not matches:
            return text, report
        # Rebuild the string, replacing each match span left-to-right.
        out: list[str] = []
        cursor = 0
        for m in matches:
            out.append(text[cursor:m.start])
            out.append(self.placeholder(m.type))
            report.add(m.type)
            cursor = m.end
        out.append(text[cursor:])
        return "".join(out), report
