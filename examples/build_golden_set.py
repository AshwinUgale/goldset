"""End-to-end example: raw support-bot logs -> a curated candidate suite.

Runs the goldset pipeline programmatically on ``support_bot_logs.jsonl`` and prints what happens at
each stage — PII redaction, intent clustering, relative coverage, candidate selection with failure
mining, and the export gate refusing to emit gold until a human confirms.

This is offline and keyless (the deterministic hashing embedder stands in for a real model), so it
runs anywhere the package is installed:

    python examples/build_golden_set.py

It deliberately stops short of confirming outcomes — that is the human step. It confirms one case
in code only to demonstrate that the export gate then opens.
"""

from __future__ import annotations

from pathlib import Path

from goldset import (
    Assertion,
    AssertionKind,
    TrustTier,
    cluster_entries,
    export_promptfoo_yaml,
    ingest_file,
    mine_failures,
    relative_coverage,
    select_candidates,
)
from goldset.export import NothingGoldenError

LOGS = Path(__file__).with_name("support_bot_logs.jsonl")


def main() -> None:
    # 1. Ingest — PII is redacted before anything is stored.
    ws = ingest_file(LOGS)
    red = ws.meta["ingest"]["redaction"]
    print(f"1. ingested {len(ws.entries)} entries; redacted {red['total']} PII span(s): "
          f"{red['counts']}")
    print(f"   e.g. -> {ws.entries[8].input!r}")

    # 2. Cluster inputs into candidate intents.
    ws.clustering = cluster_entries(ws.entries, threshold=0.35, min_cluster_size=1)
    print(f"\n2. clustered into {len(ws.clustering.non_noise)} intent(s):")
    for c in sorted(ws.clustering.non_noise, key=lambda c: c.size, reverse=True):
        print(f"     [{c.size}] {c.label}")

    # 3. Relative coverage (nothing confirmed yet -> every intent is a gap).
    cov = relative_coverage(ws)
    print(f"\n3. {cov.to_dict()['label']}: {cov.covered_nodes}/{cov.total_nodes} covered")

    # 4. Failure mining — signal-bearing entries worth prioritising.
    mining = mine_failures(ws)
    print(f"\n4. failure-mining backlog ({len(mining.unconfirmed)} entries): {mining.by_reason}")

    # 5. Select a diverse, deduped candidate pool.
    result = select_candidates(ws)
    ws.suite.extend(result.cases)
    print(f"\n5. selected {len(result.cases)} candidate case(s); "
          f"deduped {result.stats['n_deduped']}")

    # 6. Export is BLOCKED until outcomes are confirmed by a human.
    print("\n6. export before confirmation:")
    try:
        export_promptfoo_yaml(ws.suite)
    except NothingGoldenError as exc:
        print(f"     blocked (as designed): {exc}")

    # 7. A human confirms one case (here, in code) -> the gate opens for it.
    case = ws.suite.cases[0]
    case.assertions = [
        Assertion(AssertionKind.MUST_MENTION, "billing"),
        Assertion(AssertionKind.MUST_NOT_CLAIM, "refund_completed"),
    ]
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    case.metadata.confirmed_by = "example"
    yaml_text = export_promptfoo_yaml(ws.suite)
    print("\n7. after confirming one case, the golden export succeeds:\n")
    print("\n".join("     " + line for line in yaml_text.splitlines()[:12]))


if __name__ == "__main__":
    main()
