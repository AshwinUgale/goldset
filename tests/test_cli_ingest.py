"""Phase 1 — the `goldset ingest` command."""

from __future__ import annotations

import json

from goldset.cli import EXIT_INPUT_ERROR, EXIT_OK, main
from goldset.workspace import Workspace


def _logs(tmp_path):
    p = tmp_path / "logs.jsonl"
    p.write_text(
        json.dumps({"input": "reach me at a@b.com", "output": "ok"}) + "\n",
        encoding="utf-8",
    )
    return str(p)


def test_ingest_command_writes_redacted_workspace(tmp_path, capsys):
    out = tmp_path / "ws.json"
    code = main(["ingest", _logs(tmp_path), "--out", str(out)])
    assert code == EXIT_OK
    printed = capsys.readouterr().out
    assert "ingested 1 record" in printed
    assert "EMAIL=1" in printed

    ws = Workspace.load(out)
    assert ws.entries[0].redacted
    assert "a@b.com" not in ws.entries[0].input


def test_ingest_missing_file_is_input_error(capsys):
    assert main(["ingest", "does_not_exist.jsonl"]) == EXIT_INPUT_ERROR
    assert "ingest error" in capsys.readouterr().err


def test_ingest_no_redact_warns(tmp_path, capsys):
    out = tmp_path / "ws.json"
    code = main(["ingest", _logs(tmp_path), "--out", str(out), "--no-redact"])
    assert code == EXIT_OK
    err = capsys.readouterr().err
    assert "PII was NOT scrubbed" in err
    ws = Workspace.load(out)
    assert "a@b.com" in ws.entries[0].input
