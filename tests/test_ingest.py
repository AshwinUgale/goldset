"""Phase 1 — ingest: field mapping, redaction-before-store, fail-closed parsing."""

from __future__ import annotations

import json

import pytest

from goldset.ingest import IngestError, ingest_file, record_to_entry
from goldset.workspace import Workspace


def _write_jsonl(tmp_path, rows) -> str:
    p = tmp_path / "logs.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(p)


def test_field_aliases_map_onto_canonical_entry():
    e = record_to_entry({"prompt": "hi", "response": "hello", "ts": 100})
    assert e.input == "hi"
    assert e.output == "hello"
    assert e.timestamp == 100.0


def test_missing_input_is_hard_error():
    with pytest.raises(IngestError):
        record_to_entry({"response": "no input"}, where="rec 1")


def test_ingest_redacts_before_store(tmp_path):
    path = _write_jsonl(
        tmp_path,
        [
            {
                "input": "email me jane@x.com",
                "output": "sure, at bob@y.com",
                "signals": {"thumbs_down": True},
            },
            {"prompt": "call 415-555-0132", "response": "ok"},
        ],
    )
    ws = ingest_file(path)
    assert len(ws.entries) == 2
    # every entry is flagged redacted, and no raw PII survives in the stored corpus
    blob = json.dumps(ws.to_dict())
    assert all(e.redacted for e in ws.entries)
    assert "jane@x.com" not in blob
    assert "bob@y.com" not in blob
    assert "415-555-0132" not in blob
    # provenance discloses counts by type, not values
    red = ws.meta["ingest"]["redaction"]
    assert red["counts"].get("EMAIL") == 2
    assert red["counts"].get("PHONE") == 1
    assert ws.meta["ingest"]["n_with_signals"] == 1


def test_no_redact_flags_workspace_and_keeps_values(tmp_path):
    path = _write_jsonl(tmp_path, [{"input": "email jane@x.com"}])
    ws = ingest_file(path, redact=False)
    assert ws.meta["ingest"]["redacted"] is False
    assert ws.meta["ingest"]["redaction"] is None
    assert not ws.entries[0].redacted
    assert "jane@x.com" in ws.entries[0].input  # verbatim, as warned


def test_json_array_and_malformed_line(tmp_path):
    # a .json array
    arr = tmp_path / "logs.json"
    arr.write_text(json.dumps([{"input": "a"}, {"input": "b"}]), encoding="utf-8")
    ws = ingest_file(str(arr))
    assert len(ws.entries) == 2

    # a malformed jsonl line fails closed, naming the line
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"input": "ok"}\nnot json\n', encoding="utf-8")
    with pytest.raises(IngestError) as ei:
        ingest_file(str(bad))
    assert ":2:" in str(ei.value)


def test_workspace_round_trips(tmp_path):
    path = _write_jsonl(tmp_path, [{"input": "hi", "output": "yo"}])
    ws = ingest_file(path)
    out = tmp_path / "ws.json"
    ws.save(out)
    back = Workspace.load(out)
    assert [e.to_dict() for e in back.entries] == [e.to_dict() for e in ws.entries]
    assert back.meta == ws.meta
