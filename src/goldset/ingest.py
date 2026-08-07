"""Log ingestion (spec §III.5 Ingest).

Reads a JSONL (or JSON-array) file of production records into the canonical :class:`LogEntry`
shape, then runs the PII redaction pass so that **nothing is stored or displayed before redaction**
(deep-design Trap 5). The reader is faithful, not clever: it maps a small set of common field
aliases onto ``input`` / ``output`` / ``timestamp`` / ``signals`` / ``meta`` and otherwise carries
values through untouched. A record with no recognizable input is a hard input error, not a silent
skip — the caller decides (the CLI reports the offending line).

The output of this stage is a :class:`Workspace` with its ``entries`` populated (redacted) and a
``meta`` provenance block recording the source, the record count, and the PII redaction summary
(counts by type only — never the raw values).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .models import LogEntry
from .pii import RedactionReport, Redactor
from .workspace import Workspace

# Field aliases accepted on input records, in priority order. First present, non-null wins.
INPUT_ALIASES = ("input", "prompt", "query", "question", "user_input", "text")
OUTPUT_ALIASES = ("output", "response", "completion", "answer", "assistant", "reply")
TIMESTAMP_ALIASES = ("timestamp", "ts", "time", "created_at")
SIGNALS_ALIASES = ("signals", "outcome_signals", "feedback")
META_ALIASES = ("meta", "metadata")


class IngestError(ValueError):
    """A record could not be parsed into a LogEntry. Message names the line/record for the CLI."""


def _first_present(record: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for key in aliases:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _read_records(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line_number, record)`` from a ``.jsonl`` file or a ``.json`` array/object.

    Blank lines in JSONL are skipped. A JSON file may hold a single array or a single object; a
    malformed line/document raises :class:`IngestError` naming the location (fail closed, §III.8).
    """
    p = Path(path)
    if not p.exists():
        raise IngestError(f"no such file: {path}")
    raw = p.read_text(encoding="utf-8")

    # A .json file: parse whole, accept an array or a single object.
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise IngestError(f"{path}: invalid JSON: {exc}") from exc
        records = data if isinstance(data, list) else [data]
        for i, rec in enumerate(records, 1):
            if not isinstance(rec, dict):
                raise IngestError(f"{path}: record {i} is not an object")
            yield i, rec
        return

    # Otherwise treat as JSONL (one object per non-blank line).
    for lineno, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise IngestError(f"{path}:{lineno}: invalid JSON line: {exc}") from exc
        if not isinstance(rec, dict):
            raise IngestError(f"{path}:{lineno}: line is not a JSON object")
        yield lineno, rec


def record_to_entry(record: dict[str, Any], *, where: str = "record") -> LogEntry:
    """Map one raw record (with field aliases) onto a :class:`LogEntry`. Redaction happens later."""
    input_text = _first_present(record, INPUT_ALIASES)
    if input_text is None or not str(input_text).strip():
        raise IngestError(f"{where}: no input field found (looked for {INPUT_ALIASES})")
    output = _first_present(record, OUTPUT_ALIASES)
    timestamp = _first_present(record, TIMESTAMP_ALIASES)
    signals = _first_present(record, SIGNALS_ALIASES) or {}
    meta = _first_present(record, META_ALIASES) or {}
    if not isinstance(signals, dict):
        signals = {"value": signals}
    if not isinstance(meta, dict):
        meta = {"value": meta}
    try:
        ts = float(timestamp) if timestamp is not None else None
    except (TypeError, ValueError):
        ts = None
        meta = {**meta, "raw_timestamp": timestamp}
    return LogEntry.create(
        input=str(input_text),
        output=None if output is None else str(output),
        meta=meta,
        timestamp=ts,
        signals=signals,
    )


def redact_entry(entry: LogEntry, redactor: Redactor) -> tuple[LogEntry, RedactionReport]:
    """Return a redacted copy of ``entry`` (input + output scrubbed) and the combined report.

    Only the free-text ``input`` and ``output`` are redacted; structured ``meta`` / ``signals`` are
    left as-is (they are keys/flags/costs, not prose — a later phase can opt them in). The returned
    entry has ``redacted=True`` so downstream stages can assert the pass ran.
    """
    report = RedactionReport()
    red_input, r1 = redactor.redact(entry.input)
    red_output, r2 = redactor.redact(entry.output)
    report.merge(r1)
    report.merge(r2)
    redacted = LogEntry(
        id=entry.id,
        input=red_input or "",
        output=red_output,
        meta=entry.meta,
        timestamp=entry.timestamp,
        signals=entry.signals,
        redacted=True,
    )
    return redacted, report


def ingest_file(
    path: str | Path,
    *,
    redact: bool = True,
    redactor: Redactor | None = None,
) -> Workspace:
    """Read ``path`` into a :class:`Workspace`, redacting PII before anything is retained.

    With ``redact=False`` the entries are stored verbatim and ``meta`` flags the workspace as
    **unredacted** so the caller can warn loudly — the default is always to redact (Trap 5).
    """
    redactor = redactor or Redactor()
    entries: list[LogEntry] = []
    total_report = RedactionReport()

    for lineno, rec in _read_records(path):
        entry = record_to_entry(rec, where=f"{path}:{lineno}")
        if redact:
            entry, rep = redact_entry(entry, redactor)
            total_report.merge(rep)
        entries.append(entry)

    meta = {
        "source": str(path),
        "n_entries": len(entries),
        "redacted": redact,
        "redaction": total_report.to_dict() if redact else None,
        "n_with_output": sum(1 for e in entries if e.output),
        "n_with_signals": sum(1 for e in entries if e.signals),
    }
    return Workspace(entries=entries, meta={"ingest": meta})
