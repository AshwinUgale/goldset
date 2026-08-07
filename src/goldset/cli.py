"""Command-line entry point (spec §III.9).

The CI-friendly exit-code contract is stable from day one so downstream automation can rely on it:

- ``0`` — success.
- ``1`` — a fail-closed *gate* tripped (e.g. holdout inspection over threshold) — not an error,
  a deliberate refusal to emit something untrustworthy.
- ``2`` — an export-as-golden was **blocked** because the suite is not fully confirmed
  (spec §III.8 gate 1). Distinct from a gate warning: the user asked for gold and there is none.
- ``3`` — input error (bad path, malformed JSON, unknown option).

Subcommands land phase by phase; unimplemented ones advertise their landing phase.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__
from .ingest import IngestError, ingest_file
from .workspace import DEFAULT_WORKSPACE

EXIT_OK = 0
EXIT_GATE = 1
EXIT_BLOCKED = 2
EXIT_INPUT_ERROR = 3

# Subcommands not yet implemented, with the phase that will land each.
_PLANNED: dict[str, str] = {
    "cluster": "Phase 2 (embed + cluster + relative coverage)",
    "coverage": "Phase 2 (embed + cluster + relative coverage)",
    "dedup": "Phase 3 (dedup + priority preservation + selection)",
    "label": "Phase 4 (human-in-the-loop labeling)",
    "export": "Phase 4 (export gate + promptfoo)",
    "roles": "Phase 5 (dev/regression/holdout split)",
    "drift": "Phase 6 (drift detection)",
    "demo": "Phase 7 (keyless planted-defect demo)",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="goldset",
        description=(
            "Curate production traffic into a versioned, coverage-tracked regression suite. "
            "A curation accelerator, not a gold factory: nothing is golden until confirmed."
        ),
    )
    parser.add_argument("--version", action="version", version=f"goldset {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # -- ingest (Phase 1) --------------------------------------------------------------------
    p_ingest = sub.add_parser(
        "ingest",
        help="read a JSONL/JSON log into a workspace, redacting PII before anything is stored",
    )
    p_ingest.add_argument("logs", help="path to a .jsonl (one record/line) or .json (array) file")
    p_ingest.add_argument(
        "--out",
        default=DEFAULT_WORKSPACE,
        help=f"workspace file to write (default {DEFAULT_WORKSPACE})",
    )
    p_ingest.add_argument(
        "--no-redact",
        action="store_true",
        help="DANGEROUS: skip PII redaction; entries are stored verbatim (warns loudly)",
    )

    # -- planned (later phases) --------------------------------------------------------------
    for name, phase in _PLANNED.items():
        sub.add_parser(name, help=f"[not yet implemented — {phase}]")
    return parser


def _cmd_ingest(args: argparse.Namespace) -> int:
    try:
        ws = ingest_file(args.logs, redact=not args.no_redact)
    except IngestError as exc:
        print(f"ingest error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    ws.save(args.out)
    info = ws.meta["ingest"]
    print(f"ingested {info['n_entries']} record(s) from {info['source']} -> {args.out}")
    print(f"  with output: {info['n_with_output']}   with signals: {info['n_with_signals']}")
    if args.no_redact:
        print(
            "  WARNING: --no-redact set; PII was NOT scrubbed. Do not share this workspace.",
            file=sys.stderr,
        )
    else:
        red = info["redaction"]
        if red["total"]:
            by_type = ", ".join(f"{k}={v}" for k, v in red["counts"].items())
            print(f"  redacted {red['total']} PII span(s): {by_type}")
        else:
            print("  redacted 0 PII spans (none detected by the built-in patterns)")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return EXIT_OK

    if args.command == "ingest":
        return _cmd_ingest(args)

    if args.command in _PLANNED:
        print(
            f"`goldset {args.command}` is not implemented yet — arriving in "
            f"{_PLANNED[args.command]}.",
            file=sys.stderr,
        )
        return EXIT_INPUT_ERROR

    parser.error(f"unknown command {args.command!r}")  # pragma: no cover - argparse guards this
    return EXIT_INPUT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
