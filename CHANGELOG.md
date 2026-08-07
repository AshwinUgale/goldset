# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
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
