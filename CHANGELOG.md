# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Experimental — memory-testing module (`goldset.scenarios`).** Grows the case model from a row to
  a **Scenario** (ordered turns tagged with `session_id` / `user_id`, assertions referencing earlier
  turns) so stateful memory regressions can be tested. The four fault types are four assertion
  classes — `recall`, `freshness`, `attribution`, `isolation` (a negative golden) — with a
  deterministic, word-boundary-aware checker that fails closed on a missing answer. goldset builds,
  versions, and checks scenarios; an external runner executes them. A **scenario builder** constructs
  plant-then-probe scenarios for each fault class (so the expected outcome is trustworthy by
  construction), plus a `coverage` report over the four-class taxonomy. A runner-agnostic export /
  load format (`export_scenarios` / `load_scenarios` / `transcript_template`), a `goldset scenarios
  build|check` CLI (exit 2 when a memory check fails), and a memory section in `goldset demo` (its
  self-check now covers the four fault classes, 10/10). An **optional NLI entailment tier** (the
  `[nli]` extra) rescues paraphrased recalls the lexical tier misses — a pinned, local NLI
  cross-encoder computing entailment (not cosine similarity, not an LLM judge), used only on the
  positive/recall side and reported as a distinct model-graded tier; leakage/negative assertions
  stay deterministic. Enable with `--nli` on `scenarios check` / `demo`; the default path is
  unchanged and keyless.
- Ingestion of JSONL / JSON logs with common field aliases, and a dependency-free PII
  detect-and-redact pass that runs before anything is stored (email, phone, SSN, Luhn-validated
  credit card, IPv4, API-key/bearer-token shapes), with an `extra_finder` hook for NER.
- Deterministic, keyless intent clustering (greedy leader) and a hashing embedder, with optional
  sentence-transformers / HDBSCAN behind extras.
- Candidate selection (medoid + boundary + MMR) with priority preservation of signal-bearing and
  rare cases, and dedup with an exposed threshold that surfaces borderline merges for review.
- The candidate-vs-golden gate: cases become golden only when human/oracle-confirmed *and*
  contract-bearing; export refuses to fabricate gold from unconfirmed candidates.
- Interactive labeling, a promptfoo exporter, relative and external-taxonomy (absolute) coverage,
  drift detection, a failure-mining backlog, a deterministic dev/regression/holdout split with
  role-change locking and holdout-inspection tracking, and patch/minor/major versioning.
- A planted-defect validation suite, a self-contained HTML report, a keyless `goldset demo`, and CI.

[Unreleased]: https://github.com/AshwinUgale/goldset/commits/main
