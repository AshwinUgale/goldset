"""Command-line entry point (spec §III.9).

Phase 0 wires the surface and the CI-friendly exit-code contract; each subcommand is filled in
by its phase. The exit codes are stable from day one so downstream automation can rely on them:

- ``0`` — success.
- ``1`` — a fail-closed *gate* tripped (e.g. holdout inspection over threshold) — not an error,
  a deliberate refusal to emit something untrustworthy.
- ``2`` — an export-as-golden was **blocked** because the suite is not fully confirmed
  (spec §III.8 gate 1). Distinct from a gate warning: the user asked for gold and there is none.
- ``3`` — input error (bad path, malformed JSON, unknown option).

Subcommands and their landing phases: ``ingest`` (P1), ``cluster`` / ``coverage`` (P2),
``dedup`` (P3), ``label`` / ``export`` (P4), ``roles`` (P5), ``drift`` (P6), ``demo`` (P7).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__

EXIT_OK = 0
EXIT_GATE = 1
EXIT_BLOCKED = 2
EXIT_INPUT_ERROR = 3

# Subcommands not yet implemented, with the phase that will land each (for a helpful message).
_PLANNED: dict[str, str] = {
    "ingest": "Phase 1 (ingest + PII redaction)",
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
    for name, phase in _PLANNED.items():
        sub.add_parser(name, help=f"[not yet implemented — {phase}]")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return EXIT_OK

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
