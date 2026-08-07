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
