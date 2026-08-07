# Examples

- **`support_bot_logs.jsonl`** — a small, synthetic support-bot log (15 records) with a mix of
  intents, outcome signals (thumbs-down, escalations, tool errors), and some planted PII
  (a card number, an email, a phone number) so redaction and failure mining have something to do.
- **`build_golden_set.py`** — runs the full pipeline on that log programmatically and narrates each
  stage: PII redaction, intent clustering, relative coverage, failure mining, candidate selection,
  and the export gate refusing to emit gold until a case is confirmed.

Run it (offline, keyless):

```bash
python examples/build_golden_set.py
```

The same flow from the command line:

```bash
goldset ingest examples/support_bot_logs.jsonl --out ws.json
goldset cluster --workspace ws.json --threshold 0.35
goldset coverage --workspace ws.json
goldset select --workspace ws.json
goldset label --workspace ws.json      # interactive — confirm the expected outcomes
goldset export --workspace ws.json --out suite.yaml
```

## Real-run validation (`validate_on_bitext.py`)

Validates goldset on the public, PII-safe [Bitext customer-support corpus](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
(27 intents / 11 categories, templated so it carries no real PII). It measures clustering *purity*
against the gold intents, *absolute coverage* against those intents as an external taxonomy, and
*drift* on a held-out category — the numbers that show the tool works on real-ish data.

Fetch the dataset (PowerShell), then run:

```powershell
$u = "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
Invoke-WebRequest -Uri $u -OutFile bitext.csv
pip install pandas
python examples/validate_on_bitext.py --csv bitext.csv                 # keyless hashing embedder
python examples/validate_on_bitext.py --csv bitext.csv --embedder st --threshold 0.5   # + [embeddings]
```

Needs `pandas`; the dataset is not vendored (license + size). `--embedder st` uses real
sentence-transformers (the `[embeddings]` extra) and markedly improves cluster consolidation.
