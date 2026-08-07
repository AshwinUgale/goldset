# goldset — Golden-Set Builder

Turn production traffic into a **versioned, deduplicated, coverage-tracked** regression suite —
with a mandatory human/oracle confirmation step and an enforced dev/regression/holdout split, so
trust is never fabricated and the benchmark never quietly degrades into a tuning set.

## What this can't do (read this first)

1. **It accelerates curation; it does not manufacture ground truth.** Mined logs give you inputs
   and the model's *past* outputs — which may be wrong. goldset proposes candidates and shows the
   logged output *as a suggestion*; a human (or a genuinely trusted grader) sets each expected
   outcome. It is a **curation accelerator, not a gold factory**.
2. **Coverage is relative to your observed traffic, not absolute.** A taxonomy derived from your
   traffic can only "cover" intents that already appeared; behaviours users never tried are
   invisible. Supply an external taxonomy to measure coverage against a spec.
3. **Edge-case mining quality is capped by the outcome signals in your logs.** No thumbs-down /
   escalation / error signals → only frequency-based mining is possible (common, not hard, cases).
4. **A holdout only stays honest if it stays uninspected.** The tool locks role changes, controls
   holdout access, and warns when the holdout may be compromised — but it cannot enforce discipline
   once data leaves it.

## Why it's built this way

A golden set is only golden if each case has a *trusted* expected output. The tempting shortcut —
trusting the logged model output as "correct" — silently encodes the model's own mistakes as
ground truth, so every future regression test enshrines those errors. goldset's spine is therefore
a **candidate-vs-golden gate**: a case is golden only once it is *confirmed* (a human/oracle set the
outcome) **and** carries a checkable *contract* (assertions or, for deterministic tasks, an exact
output). Export-as-golden is blocked until every case passes that gate.

## Status

Under construction, phased build (one logical commit per phase). See
[`golden-set-builder/progress/`](../aie/roadmap/golden-set-builder/progress/) in the roadmap repo
for the milestone checklist and log.

All phases complete — **spec Full scope (§III.11) reached.**

- **Phase 0** — scaffold + data model + candidate-vs-golden gate ✅
- **Phase 1** — ingest (JSONL) + PII detect/redact before store ✅
- **Phase 2** — embed + cluster by intent + relative coverage ✅
- **Phase 3** — dedup + priority preservation + candidate selection ✅
- **Phase 4** — human-in-the-loop labeling + export gate + promptfoo exporter ✅ **(MVP)**
- **Phase 5** — dev/regression/holdout split + versioned store ✅
- **Phase 6** — drift detection + failure mining + external-taxonomy coverage ✅
- **Phase 7** — planted-defect validation suite + HTML report + `demo` + CI ✅ **(Full)**

## The pipeline (working today)

```bash
goldset ingest ./logs.jsonl --out ws.json      # read + redact PII before anything is stored
goldset cluster --workspace ws.json            # embed + cluster inputs into candidate intents
goldset coverage --workspace ws.json           # relative coverage of the derived taxonomy
goldset select --workspace ws.json             # medoid + boundary + MMR + preserved, deduped
goldset select --workspace ws.json             # medoid + boundary + MMR + preserved, deduped
goldset label --workspace ws.json              # REQUIRED: confirm each expected outcome
goldset roles --workspace ws.json --lock       # deterministic dev/regression/holdout split, locked
goldset export --workspace ws.json --out suite.yaml   # golden promptfoo suite (blocked until confirmed)

# ongoing
goldset drift ./new_traffic.jsonl --workspace ws.json     # new intents not yet represented
goldset coverage --workspace ws.json --taxonomy intents.yaml   # absolute coverage vs a spec
goldset mine --workspace ws.json               # failure-mining backlog (signal-bearing, unconfirmed)
goldset version --workspace ws.json --bump minor --reason "added cases"
```

## Try it with no inputs

```bash
goldset demo               # runs the planted-defect validation suite; self-checks (exit 1 on failure)
goldset demo --html report.html   # + a self-contained HTML report
```

`demo` plants known problems (duplicates, a rare escalation, a coverage gap, an unconfirmed case, a
locked holdout) and proves the tool recovers each — the known-answer test every diagnostic here
ships (spec §III.10).

## Install (dev)

```bash
pip install -e ".[dev]"
pytest -q
```

Core is dependency-light (`numpy` + `pyyaml` + stdlib). Heavy integrations — real sentence
embeddings, HDBSCAN clustering, Presidio NER PII — live behind extras (`embeddings`, `cluster`,
`pii`) so the core and its tests run offline and keyless.

## License

MIT — see [LICENSE](LICENSE).
