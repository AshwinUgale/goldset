# Contributing

Thanks for your interest in goldset. It is a small, dependency-light tool with a strong design
stance, so a few guidelines keep it coherent.

## Development setup

```bash
git clone https://github.com/AshwinUgale/goldset.git
cd goldset
pip install -e ".[dev]"
pytest
ruff check .
```

The core depends only on `numpy` + `pyyaml` + the standard library, and the whole test suite is
**deterministic and offline** — a keyless hashing embedder and a greedy clusterer stand in for the
heavy ML stack. Please keep it that way: anything that needs a model download, a network call, or a
large dependency belongs behind an optional extra (`[embeddings]`, `[cluster]`, `[pii]`), never in
the core path or the tests.

## The design stance (please preserve it)

goldset is a **curation accelerator, not a gold factory**. The rules that make it trustworthy are
not negotiable:

- **Never manufacture ground truth.** A logged output is only ever a *suggestion*; a human or a
  genuinely trusted oracle confirms every expected outcome. There must be no "auto-confirm" path.
- **Fail closed.** When a prerequisite is missing (no clustering, no confirmation, no outcome
  signals), emit no confident result — degrade to evidence and say why.
- **Candidate, not verdict** for anything heuristic (dedup merges, drift, mined failures): surface
  it with its evidence for review, don't assert it.
- **Disclose, don't hide.** Coverage is labeled relative-vs-absolute; the no-signals mode is
  disclosed; borderline dedup merges are surfaced; holdout inspections are counted and warned.

## Pull requests

- Keep changes focused; add or update tests for anything you change.
- Run `pytest` and `ruff check .` before opening a PR — CI runs both on Python 3.10 and 3.12, plus
  the `goldset demo` self-check.
- New user-facing behaviour should update the `README` and `CHANGELOG` (`Unreleased` section).
- Determinism matters: avoid unseeded randomness and wall-clock dependence in library code.

## Reporting issues

Please include the command or code you ran, what you expected, and what happened. For anything
touching redaction or logs, **do not paste real PII** — reduce it to a minimal synthetic example.
