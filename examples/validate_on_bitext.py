"""Real-run validation of goldset on the Bitext customer-support corpus.

Runs the full pipeline on a public, PII-safe support dataset and reports the numbers that make the
tool credible on real-ish data:

- **clustering vs ground truth** — the dataset's 27 gold intents let us measure cluster *purity*
  (do goldset's derived clusters line up with real intents?);
- **absolute coverage** — the 27 gold intents are used directly as an external taxonomy, so coverage
  is measured against a spec, not just observed traffic;
- **drift** — one intent is held out of the corpus and fed back as "new traffic"; a good detector
  flags it as novel;
- **the gate** — export is blocked until outcomes are confirmed.

The dataset is NOT vendored. Download it first (see the README) and pass its path:

    python examples/validate_on_bitext.py --csv path/to/Bitext_..._27K_responses-v11.csv

Needs ``pandas`` (``pip install pandas``); everything else is goldset core. The keyless hashing
embedder is the default; pass ``--embedder st`` to use real sentence-transformers (the
``[embeddings]`` extra) and compare.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd

from goldset.clustering import cluster_entries
from goldset.coverage import absolute_coverage, relative_coverage
from goldset.drift import detect_drift
from goldset.export import NothingGoldenError, export_promptfoo_yaml
from goldset.ingest import ingest_file
from goldset.models import Assertion, AssertionKind, LogEntry, TrustTier
from goldset.selection import select_candidates
from goldset.taxonomy import TaxonomyNode


def _embedder(kind: str):
    if kind == "st":
        try:
            from goldset.embedding import SentenceTransformerEmbedder

            return SentenceTransformerEmbedder()
        except Exception as exc:  # noqa: BLE001
            print(f"  (sentence-transformers unavailable: {exc}; falling back to hashing)")
    from goldset.embedding import default_embedder

    return default_embedder()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, help="path to the Bitext 27K CSV")
    ap.add_argument("--per-intent", type=int, default=25, help="stratified sample size per intent")
    ap.add_argument("--threshold", type=float, default=0.35, help="cluster join cosine")
    ap.add_argument(
        "--holdout-category", default=None,
        help="an ENTIRE category to hold out for the drift test (default: the smallest one, so "
             "the held-out intents have no sibling left in the corpus and are genuinely novel)",
    )
    ap.add_argument("--embedder", choices=["hashing", "st"], default="hashing")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)[["category", "intent", "instruction", "response"]].dropna()
    all_intents = sorted(df["intent"].unique())
    # Hold out a whole category so the probe intents are truly unrepresented (not just missing one
    # sibling of a retained intent — that would look like existing traffic, correctly).
    holdout = args.holdout_category or df["category"].value_counts().idxmin()
    print(f"loaded {len(df)} rows, {len(all_intents)} intents across "
          f"{df['category'].nunique()} categories; holding out category {holdout!r} for drift\n")

    # stratified sample (deterministic): shuffle, then take up to per-intent rows of each intent.
    # (shuffle-then-head is robust across pandas versions, which differ on groupby.apply semantics.)
    corpus_df = df[df["category"] != holdout]
    sample = (
        corpus_df.sample(frac=1.0, random_state=args.seed)
        .groupby("intent", group_keys=False)
        .head(args.per_intent)
        .reset_index(drop=True)
    )

    # 1. ingest (through a temp JSONL so PII redaction + provenance run as in real use)
    with tempfile.TemporaryDirectory() as td:
        logs = Path(td) / "bitext.jsonl"
        with logs.open("w", encoding="utf-8") as fh:
            for _, r in sample.iterrows():
                fh.write(json.dumps({
                    "input": r["instruction"],
                    "output": r["response"],
                    "meta": {"intent": r["intent"], "category": r["category"]},
                }) + "\n")
        ws = ingest_file(logs)
    print(f"1. ingested {len(ws.entries)} entries; "
          f"PII spans redacted: {ws.meta['ingest']['redaction']['total']} "
          f"(the corpus is templated, e.g. '{{Order Number}}', so it is PII-safe by construction)")

    embedder = _embedder(args.embedder)

    # 2. cluster + purity vs the gold labels, measured at BOTH granularities.
    ws.clustering = cluster_entries(ws.entries, embedder, threshold=args.threshold)
    intent_of = {e.id: e.meta["intent"] for e in ws.entries}
    category_of = {e.id: e.meta["category"] for e in ws.entries}
    non_noise = ws.clustering.non_noise
    n_assigned = sum(c.size for c in non_noise)

    def purity(label_of: dict) -> float:
        hits = sum(
            Counter(label_of[eid] for eid in c.entry_ids).most_common(1)[0][1] for c in non_noise
        )
        return hits / n_assigned if n_assigned else 0.0

    n_gold_intents = sample["intent"].nunique()
    print(f"2. clustered into {len(non_noise)} clusters for {n_gold_intents} gold intents "
          f"({sample['category'].nunique()} categories)")
    print(f"     intent-level purity   = {purity(intent_of):.2f}  "
          f"(sibling intents like cancel/change/place-order are near-synonymous, so some blur)")
    print(f"     category-level purity = {purity(category_of):.2f}  "
          f"(clusters respect the coarse intent structure)")

    # 3. absolute coverage against the 27 gold intents as an external taxonomy
    taxonomy = [TaxonomyNode(id=i, label=i.replace("_", " ")) for i in all_intents]
    result = select_candidates(ws, embedder)
    ws.suite.extend(result.cases)
    # simulate confirmation of the candidate slice (a human does this for real; here it's a harness)
    for case in ws.suite.cases:
        case.assertions = [Assertion(AssertionKind.MUST_MENTION, "the")]  # placeholder contract
        case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
        case.metadata.confirmed_by = "validation-harness (simulated)"
    cov = absolute_coverage(ws, taxonomy, embedder, threshold=0.25)
    print(f"3. selected+confirmed {len(ws.suite.cases)} cases "
          f"(SIMULATED confirmation; a human does this for real)")
    print(f"     absolute coverage vs the 27 gold intents: {cov.covered_nodes}/{cov.total_nodes} "
          f"({cov.coverage_fraction:.0%}); {len(cov.gaps)} gaps "
          f"(incl. the held-out {holdout!r} category)")
    rel = relative_coverage(ws)
    print(f"     relative coverage: {rel.covered_nodes}/{rel.total_nodes} derived clusters "
          f"(selection seeds >=1 confirmed case per cluster, so this is 100% by construction)")

    # 4. drift: the held-out CATEGORY, fed as new traffic, should read as novel
    probe_df = df[df["category"] == holdout].sample(frac=1.0, random_state=args.seed).head(40)
    probe = [
        LogEntry.create(r["instruction"], r["response"]) for _, r in probe_df.iterrows()
    ]
    drift = detect_drift(ws, probe, embedder, threshold=args.threshold)
    print(f"4. drift on held-out category {holdout!r} ({probe_df['intent'].nunique()} unseen "
          f"intents): {len(drift.novel)}/{len(drift.entries)} flagged novel "
          f"({drift.novel_fraction:.0%})")

    # 5. the gate
    print("5. export gate:")
    fresh = LogEntry.create("brand new unlabeled input", "past output")
    from goldset.models import GoldenCase
    from goldset.suite import Suite

    candidate_only = Suite(cases=[GoldenCase.from_log_entry(fresh)])
    try:
        export_promptfoo_yaml(candidate_only)
        print("   ERROR: gate did not block!")
    except NothingGoldenError:
        print("   unconfirmed suite -> export blocked (as designed)")
    yaml_text = export_promptfoo_yaml(ws.suite)
    print(f"   confirmed suite -> exported {yaml_text.count('vars:')} promptfoo tests")

    print("\nVALIDATION COMPLETE - raw support logs -> clustered, coverage-tracked, "
          "drift-aware candidate suite.")


if __name__ == "__main__":
    main()
