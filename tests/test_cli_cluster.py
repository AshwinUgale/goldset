"""Phase 2 — the `cluster` and `coverage` commands."""

from __future__ import annotations

import json

from goldset.cli import EXIT_INPUT_ERROR, EXIT_OK, main
from goldset.workspace import Workspace


def _ingested_ws(tmp_path) -> str:
    logs = tmp_path / "logs.jsonl"
    rows = [
        {"input": "cancel my subscription"},
        {"input": "please cancel subscription"},
        {"input": "weather in Paris"},
        {"input": "Paris weather tomorrow"},
    ]
    logs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ws_path = tmp_path / "ws.json"
    assert main(["ingest", str(logs), "--out", str(ws_path)]) == EXIT_OK
    return str(ws_path)


def test_cluster_then_coverage(tmp_path, capsys):
    ws_path = _ingested_ws(tmp_path)
    capsys.readouterr()  # clear ingest output

    assert main(["cluster", "--workspace", ws_path, "--threshold", "0.35"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "clustered 4 entries into 2 intent" in out

    ws = Workspace.load(ws_path)
    assert ws.clustering is not None
    assert len(ws.clustering.non_noise) == 2

    assert main(["coverage", "--workspace", ws_path]) == EXIT_OK
    cov = capsys.readouterr().out
    assert "relative coverage (observed traffic only)" in cov
    assert "0/2 intents covered" in cov


def test_coverage_without_clustering_is_input_error(tmp_path, capsys):
    ws_path = _ingested_ws(tmp_path)
    assert main(["coverage", "--workspace", ws_path]) == EXIT_INPUT_ERROR
    assert "run `goldset cluster` first" in capsys.readouterr().err


def test_cluster_missing_workspace_is_input_error(capsys):
    assert main(["cluster", "--workspace", "nope.json"]) == EXIT_INPUT_ERROR
    assert "cannot load workspace" in capsys.readouterr().err
