"""Command-line entry point.

The CI-friendly exit-code contract is stable from day one so downstream automation can rely on it:

- ``0`` — success.
- ``1`` — a fail-closed *gate* tripped (e.g. holdout inspection over threshold) — not an error,
  a deliberate refusal to emit something untrustworthy.
- ``2`` — an export-as-golden was **blocked** because the suite is not fully confirmed. Distinct
  from a gate warning: the user asked for gold and there is none.
- ``3`` — input error (bad path, malformed JSON, unknown option).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .clustering import cluster_entries
from .coverage import absolute_coverage, relative_coverage
from .drift import detect_drift
from .export import NothingGoldenError, export_promptfoo_yaml
from .ingest import IngestError, ingest_file
from .labeling import now_iso, run_labeling
from .models import SetRole
from .priority import mine_failures
from .report import render_html, write_html
from .roles import RoleLockError, assign_roles, inspect_holdout, lock_roles
from .scenarios import coverage
from .scenarios.check import check_suite
from .scenarios.export import export_scenarios_yaml, load_scenarios
from .scenarios.nli import load_nli
from .scenarios.validation import run_memory_validation, starter_scenarios
from .selection import select_candidates
from .taxonomy import load_taxonomy
from .validation import run_validation
from .versioning import apply_bump, get_version
from .workspace import DEFAULT_WORKSPACE, Workspace

EXIT_OK = 0
EXIT_GATE = 1
EXIT_BLOCKED = 2
EXIT_INPUT_ERROR = 3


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

    # -- ingest --------------------------------------------------------------------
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

    # -- cluster -------------------------------------------------------------------
    p_cluster = sub.add_parser(
        "cluster",
        help="embed inputs and cluster them into candidate intents",
    )
    p_cluster.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_cluster.add_argument(
        "--min-cluster-size", type=int, default=1,
        help="clusters smaller than this are marked noise (default 1)",
    )
    p_cluster.add_argument(
        "--threshold", type=float, default=0.5,
        help="cosine cutoff to join a cluster (default 0.5)",
    )
    p_cluster.add_argument("--out", default=None, help="write to this file (default: in place)")

    # -- coverage ------------------------------------------------------------------
    p_cov = sub.add_parser(
        "coverage",
        help="report relative coverage of the derived intent taxonomy",
    )
    p_cov.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_cov.add_argument("--include-noise", action="store_true", help="count the noise bucket too")
    p_cov.add_argument(
        "--taxonomy", default=None,
        help="external taxonomy YAML -> ABSOLUTE coverage vs spec (else relative)",
    )

    # -- select --------------------------------------------------------------------
    p_sel = sub.add_parser(
        "select",
        help="build the candidate case pool (medoid + boundary + MMR + preserved), deduped",
    )
    p_sel.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_sel.add_argument(
        "--per-cluster", type=int, default=3, help="max cases per intent cluster (default 3)"
    )
    p_sel.add_argument(
        "--dedup-threshold", type=float, default=0.92,
        help="cosine at/above which candidates merge as duplicates (default 0.92)",
    )
    p_sel.add_argument(
        "--review-band", type=float, default=0.05,
        help="width of the borderline band just below the dedup threshold (default 0.05)",
    )
    p_sel.add_argument(
        "--no-preserve-signals", action="store_true",
        help="do NOT force-preserve signal-bearing / rare cases (frequency-only)",
    )
    p_sel.add_argument(
        "--cost-threshold", type=float, default=None,
        help="preserve entries whose signalled cost is at or above this",
    )
    p_sel.add_argument("--out", default=None, help="write to this file (default: in place)")

    # -- label ---------------------------------------------------------------------
    p_label = sub.add_parser(
        "label",
        help="interactively confirm expected outcomes (REQUIRED before golden export)",
    )
    p_label.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_label.add_argument(
        "--confirmed-by", default=None, help="reviewer name recorded on each confirmation"
    )
    p_label.add_argument("--out", default=None, help="write to this file (default: in place)")

    # -- export --------------------------------------------------------------------
    p_export = sub.add_parser(
        "export",
        help="export the golden (confirmed) suite; blocks fabricating gold from candidates",
    )
    p_export.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_export.add_argument("--format", default="promptfoo", choices=["promptfoo"], help="target")
    p_export.add_argument("--out", default=None, help="output file (default: stdout)")
    p_export.add_argument(
        "--include-candidates",
        action="store_true",
        help="also emit unconfirmed cases, marking the whole artifact CANDIDATE (not golden)",
    )

    # -- roles ---------------------------------------------------------------------
    p_roles = sub.add_parser(
        "roles",
        help="assign/lock dev/regression/holdout roles; track holdout inspections",
    )
    p_roles.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_roles.add_argument("--holdout-frac", type=float, default=0.2, help="holdout fraction")
    p_roles.add_argument("--regression-frac", type=float, default=0.4, help="regression fraction")
    p_roles.add_argument("--lock", action="store_true", help="lock the assignment against change")
    p_roles.add_argument("--force", action="store_true", help="re-assign even if locked")
    p_roles.add_argument(
        "--inspect-holdout", action="store_true",
        help="record a holdout inspection and list holdout ids (warns if compromised)",
    )
    p_roles.add_argument("--out", default=None, help="write to this file (default: in place)")

    # -- version -------------------------------------------------------------------
    p_ver = sub.add_parser("version", help="show or bump the suite version (patch/minor/major)")
    p_ver.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_ver.add_argument("--bump", choices=["patch", "minor", "major"], default=None)
    p_ver.add_argument("--reason", default="", help="reason recorded in the version history")
    p_ver.add_argument("--out", default=None, help="write to this file (default: in place)")

    # -- drift ---------------------------------------------------------------------
    p_drift = sub.add_parser(
        "drift",
        help="detect new traffic whose intent is unrepresented in the current clusters",
    )
    p_drift.add_argument("new_logs", help="a .jsonl/.json of new traffic to check for drift")
    p_drift.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_drift.add_argument(
        "--threshold", type=float, default=0.5, help="below this nearest-cluster cosine = novel"
    )
    p_drift.add_argument("--no-redact", action="store_true", help="skip PII redaction (dangerous)")

    # -- mine ----------------------------------------------------------------------
    p_mine = sub.add_parser(
        "mine",
        help="failure-mining backlog: signal-bearing entries not yet confirmed",
    )
    p_mine.add_argument("--workspace", default=DEFAULT_WORKSPACE, help="workspace file")
    p_mine.add_argument(
        "--cost-threshold", type=float, default=None, help="high-cost signal cutoff"
    )

    # -- demo ----------------------------------------------------------------------
    p_demo = sub.add_parser(
        "demo",
        help="run the keyless planted-defect validation suite (self-checks; no inputs)",
    )
    p_demo.add_argument("--html", default=None, help="also write a self-contained HTML report here")
    p_demo.add_argument(
        "--nli", action="store_true",
        help="also run the NLI paraphrase-recall check (needs the [nli] extra + a model download)",
    )

    # -- scenarios (experimental memory module) ------------------------------------
    p_scen = sub.add_parser(
        "scenarios",
        help="build/check stateful memory scenarios (experimental)",
    )
    scen_sub = p_scen.add_subparsers(dest="scenarios_command", metavar="<subcommand>")
    p_sb = scen_sub.add_parser("build", help="write a starter scenario suite (all four classes)")
    p_sb.add_argument("--out", default="scenarios.yaml", help="output bundle (.yaml/.json)")
    p_sc = scen_sub.add_parser("check", help="check a runner transcript against a scenario suite")
    p_sc.add_argument("scenarios", help="scenario bundle (.yaml/.json)")
    p_sc.add_argument(
        "--transcript", required=True,
        help="a {scenario_id: {step: answer}} file (.json/.yaml) produced by your runner",
    )
    p_sc.add_argument(
        "--nli", action="store_true",
        help="enable the NLI recall tier for paraphrase rescue (needs the [nli] extra)",
    )

    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    results = run_validation()
    entailer = _maybe_load_nli(args.nli)
    memory = run_memory_validation(entailer)
    print("goldset validation (planted-defect known-answer suite):")
    for r in results:
        print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.name} - {r.detail}")
    print("memory module (stateful scenarios):")
    for r in memory:
        print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.name} - {r.detail}")
    combined = results + memory
    ok = all(r.passed for r in combined)
    print(f"\n{'all checks passed' if ok else 'SOME CHECKS FAILED'} "
          f"({sum(r.passed for r in combined)}/{len(combined)})")
    if args.html:
        write_html(args.html)
        print(f"wrote HTML report to {args.html}")
    else:
        # ensure the renderer stays exercised even without --html
        render_html()
    return EXIT_OK if ok else EXIT_GATE


def _maybe_load_nli(requested: bool):
    """Load the NLI entailer only when requested; warn (don't fail) if the extra is absent."""
    if not requested:
        return None
    entailer = load_nli()
    if entailer is None:
        print("  NLI requested but the [nli] extra is not installed; using the lexical tier only.",
              file=sys.stderr)
    return entailer


def _cmd_scenarios(args: argparse.Namespace) -> int:
    if args.scenarios_command == "build":
        scenarios = starter_scenarios()
        Path(args.out).write_text(export_scenarios_yaml(scenarios), encoding="utf-8")
        cov = coverage(scenarios)
        print(f"wrote {len(scenarios)} scenario(s) to {args.out}; "
              f"fault classes covered {cov['classes_covered']}/{cov['classes_total']}")
        print("  replay each turn's input against your system, record probe-step answers into a "
              "transcript, then `goldset scenarios check`.")
        return EXIT_OK

    if args.scenarios_command == "check":
        try:
            scenarios = load_scenarios(args.scenarios)
            transcripts = _load_transcripts(args.transcript)
        except (FileNotFoundError, ValueError) as exc:
            print(f"scenarios check input error: {exc}", file=sys.stderr)
            return EXIT_INPUT_ERROR
        entailer = _maybe_load_nli(args.nli)
        results = check_suite(scenarios, transcripts, entailer=entailer)
        n_pass = sum(r.passed for r in results)
        for r in results:
            status = "PASS" if r.passed else ("UNRESOLVED" if r.unresolved else "FAIL")
            tier = " (nli)" if r.uses_nli else ""
            print(f"  [{status}] {r.scenario_id} ({r.fault_class}){tier}")
            for a in r.failed:
                print(f"      - {a.detail}")
        print(f"\n{n_pass}/{len(results)} scenario(s) passed")
        return EXIT_OK if n_pass == len(results) and results else EXIT_BLOCKED

    print("usage: goldset scenarios {build|check} ...", file=sys.stderr)
    return EXIT_INPUT_ERROR


def _load_transcripts(path: str) -> dict[str, dict[int, str]]:
    """Load a {scenario_id: {step: answer}} file, coercing JSON's string step keys to int."""
    import json as _json

    import yaml

    text = Path(path).read_text(encoding="utf-8")
    raw = _json.loads(text) if path.lower().endswith(".json") else yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError("transcript must be a mapping of scenario_id -> {step: answer}")
    return {
        sid: {int(step): ans for step, ans in (steps or {}).items()}
        for sid, steps in raw.items()
    }


def _cmd_drift(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR
    if ws.clustering is None:
        print("no clustering found; run `goldset cluster` first.", file=sys.stderr)
        return EXIT_INPUT_ERROR
    try:
        new_ws = ingest_file(args.new_logs, redact=not args.no_redact)
    except IngestError as exc:
        print(f"drift input error: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    report = detect_drift(ws, new_ws.entries, threshold=args.threshold)
    print(
        f"checked {report.to_dict()['n_new']} new entr(ies): "
        f"{len(report.novel)} novel ({report.novel_fraction:.0%} drift)"
    )
    for e in report.novel[:10]:
        preview = e.input[:70] + ("..." if len(e.input) > 70 else "")
        print(f"  NOVEL (best sim {e.similarity:.2f}): {preview!r}")
    return EXIT_OK


def _cmd_mine(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR
    report = mine_failures(ws, cost_threshold=args.cost_threshold)
    if not report.signals_present:
        print(
            "no outcome signals in the logs - failure mining is unavailable (frequency-only).",
            file=sys.stderr,
        )
        return EXIT_OK
    print(
        f"failure-mining backlog: {len(report.unconfirmed)} signal-bearing "
        f"entr(ies) not yet confirmed"
    )
    print(f"  by reason: {report.by_reason}")
    for item in report.unconfirmed[:10]:
        preview = item["input"][:60] + ("..." if len(item["input"]) > 60 else "")
        print(f"  {','.join(item['reasons'])}: {preview!r}")
    return EXIT_OK


def _cmd_roles(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR

    if args.inspect_holdout:
        holdout_ids, verdict = inspect_holdout(ws, now=now_iso())
        ws.save(args.out or args.workspace)
        print(f"holdout: {len(holdout_ids)} case(s); inspection #{verdict.inspections}")
        if verdict.compromised:
            print(
                f"  WARNING: holdout inspected {verdict.inspections} times (limit {verdict.limit}) "
                f"- its honesty is compromised; treat evaluations on it with suspicion.",
                file=sys.stderr,
            )
            return EXIT_GATE
        return EXIT_OK

    try:
        assignment = assign_roles(
            ws,
            holdout_frac=args.holdout_frac,
            regression_frac=args.regression_frac,
            force=args.force,
        )
    except (RoleLockError, ValueError) as exc:
        print(f"roles error: {exc}", file=sys.stderr)
        return EXIT_GATE if isinstance(exc, RoleLockError) else EXIT_INPUT_ERROR

    if args.lock:
        lock_roles(ws)
    ws.save(args.out or args.workspace)
    counts = assignment.counts()
    print(
        f"assigned {len(assignment.roles)} golden case(s): "
        f"{counts[SetRole.DEVELOPMENT.value]} dev / "
        f"{counts[SetRole.REGRESSION.value]} regression / "
        f"{counts[SetRole.HOLDOUT.value]} holdout"
        + ("  [locked]" if args.lock else "")
    )
    return EXIT_OK


def _cmd_version(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR
    if args.bump:
        state = apply_bump(ws, args.bump, reason=args.reason or f"{args.bump} bump", now=now_iso())
        ws.save(args.out or args.workspace)
        print(f"version bumped to {state.current} ({args.bump})")
    else:
        state = get_version(ws)
        print(f"version: {state.current}  ({len(state.history)} change(s) in history)")
    return EXIT_OK


def _cmd_label(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR
    confirmed_by = (
        args.confirmed_by or os.environ.get("USER") or os.environ.get("USERNAME") or "unknown"
    )
    try:
        summary = run_labeling(ws, confirmed_by=confirmed_by)
    except EOFError:
        print("no input available for interactive labeling.", file=sys.stderr)
        return EXIT_INPUT_ERROR
    ws.save(args.out or args.workspace)
    print(
        f"\nlabeled: {summary.confirmed} confirmed, {summary.skipped} skipped, "
        f"{summary.retired} retired"
        + (" (quit early)" if summary.quit_early else "")
    )
    counts = ws.suite.counts()
    print(f"suite now: {counts['golden']} golden / {counts['candidate']} candidate")
    return EXIT_OK


def _cmd_export(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR
    try:
        text = export_promptfoo_yaml(ws.suite, include_candidates=args.include_candidates)
    except NothingGoldenError as exc:
        print(f"export blocked: {exc}", file=sys.stderr)
        return EXIT_BLOCKED

    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        n_excluded = len(ws.suite.candidate_cases) if not args.include_candidates else 0
        print(f"exported to {args.out}")
        if n_excluded:
            print(
                f"  {n_excluded} candidate case(s) excluded - confirm them via `goldset label` "
                f"to include.",
                file=sys.stderr,
            )
    else:
        print(text)
    return EXIT_OK


def _cmd_select(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR
    if ws.clustering is None:
        print("no clustering found; run `goldset cluster` first.", file=sys.stderr)
        return EXIT_INPUT_ERROR

    result = select_candidates(
        ws,
        per_cluster=args.per_cluster,
        dedup_threshold=args.dedup_threshold,
        review_band=args.review_band,
        preserve_signals=not args.no_preserve_signals,
        cost_threshold=args.cost_threshold,
    )

    # Merge into the suite without clobbering any already-confirmed cases (same id = same input).
    existing = {c.id for c in ws.suite.cases}
    added = [c for c in result.cases if c.id not in existing]
    ws.suite.extend(added)
    ws.meta["selection"] = result.to_dict()
    ws.save(args.out or args.workspace)

    st = result.stats
    print(f"selected {len(result.cases)} candidate case(s) ({len(added)} new)")
    print(f"  by reason: {st['by_reason']}")
    print(f"  deduped {st['n_deduped']} near-duplicate(s); {st['n_borderline']} borderline pair(s)")
    if not st["signals_present"]:
        print(
            "  NOTE: no outcome signals found in the logs - failure mining is frequency-only "
            "(edge-case quality is capped; see limitations).",
            file=sys.stderr,
        )
    if result.dedup and result.dedup.borderline:
        print("  borderline merges to review (not auto-merged):")
        for b in result.dedup.borderline[:5]:
            print(f"    {b[0]} ~ {b[1]}  (sim {b[2]:.3f})")
    return EXIT_OK


def _load_ws(path: str) -> Workspace | None:
    try:
        return Workspace.load(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"cannot load workspace {path!r}: {exc}", file=sys.stderr)
        return None


def _cmd_cluster(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR
    if not ws.entries:
        print("no entries to cluster; run `goldset ingest` first.", file=sys.stderr)
        return EXIT_INPUT_ERROR

    ws.clustering = cluster_entries(
        ws.entries, threshold=args.threshold, min_cluster_size=args.min_cluster_size
    )
    ws.save(args.out or args.workspace)

    real = ws.clustering.non_noise
    noise = [c for c in ws.clustering.clusters if c.noise]
    print(f"clustered {len(ws.entries)} entries into {len(real)} intent(s)", end="")
    print(f" (+{sum(c.size for c in noise)} noise)" if noise else "")
    for c in sorted(real, key=lambda c: c.size, reverse=True):
        exemplar = ws.entry_by_id(c.medoid_id)
        preview = (exemplar.input[:60] + "...") if exemplar and len(exemplar.input) > 60 else (
            exemplar.input if exemplar else ""
        )
        print(f"  [{c.size:>3}] {c.label:<32} e.g. {preview!r}")
    return EXIT_OK


def _cmd_coverage(args: argparse.Namespace) -> int:
    ws = _load_ws(args.workspace)
    if ws is None:
        return EXIT_INPUT_ERROR

    if args.taxonomy:
        try:
            taxonomy = load_taxonomy(args.taxonomy)
        except (FileNotFoundError, ValueError) as exc:
            print(f"taxonomy error: {exc}", file=sys.stderr)
            return EXIT_INPUT_ERROR
        report = absolute_coverage(ws, taxonomy)
    else:
        if ws.clustering is None:
            print("no clustering found; run `goldset cluster` first (or pass --taxonomy).",
                  file=sys.stderr)
            return EXIT_INPUT_ERROR
        report = relative_coverage(ws, include_noise=args.include_noise)
    print(f"{report.to_dict()['label']}")
    print(
        f"  {report.covered_nodes}/{report.total_nodes} intents covered "
        f"({report.coverage_fraction:.0%})"
    )
    gaps = report.gaps
    if gaps:
        print(f"  {len(gaps)} gap(s) (largest first):")
        for n in gaps[:10]:
            print(f"    [{n.size:>3}] {n.label}  - 0 confirmed cases")
    return EXIT_OK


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
    if args.command == "cluster":
        return _cmd_cluster(args)
    if args.command == "coverage":
        return _cmd_coverage(args)
    if args.command == "select":
        return _cmd_select(args)
    if args.command == "label":
        return _cmd_label(args)
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "roles":
        return _cmd_roles(args)
    if args.command == "version":
        return _cmd_version(args)
    if args.command == "drift":
        return _cmd_drift(args)
    if args.command == "mine":
        return _cmd_mine(args)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "scenarios":
        return _cmd_scenarios(args)

    parser.error(f"unknown command {args.command!r}")  # pragma: no cover - argparse guards this
    return EXIT_INPUT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
