"""Phase 3 — the `select` command."""

from __future__ import annotations

import json

from goldset.cli import EXIT_INPUT_ERROR, EXIT_OK, main
from goldset.models import Assertion, AssertionKind, TrustTier
from goldset.workspace import Workspace


def _clustered_workspace(tmp_path) -> str:
    logs = tmp_path / "logs.jsonl"
    rows = [
        {"input": "cancel my subscription"},
        {"input": "please cancel subscription now"},
        {"input": "weather in Paris", "signals": {"thumbs_down": True}},
        {"input": "Paris weather tomorrow"},
    ]
    logs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ws_path = str(tmp_path / "ws.json")
    assert main(["ingest", str(logs), "--out", ws_path]) == EXIT_OK
    assert main(["cluster", "--workspace", ws_path, "--threshold", "0.4"]) == EXIT_OK
    return ws_path


def test_select_populates_candidate_pool(tmp_path, capsys):
    ws_path = _clustered_workspace(tmp_path)
    capsys.readouterr()
    assert main(["select", "--workspace", ws_path, "--per-cluster", "2"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "selected" in out and "candidate case" in out

    ws = Workspace.load(ws_path)
    assert len(ws.suite.cases) >= 2
    assert all(c.metadata.trust_tier is TrustTier.UNCONFIRMED for c in ws.suite.cases)
    assert "selection" in ws.meta


def test_select_requires_clustering(tmp_path, capsys):
    logs = tmp_path / "logs.jsonl"
    logs.write_text(json.dumps({"input": "hi"}) + "\n", encoding="utf-8")
    ws_path = str(tmp_path / "ws.json")
    main(["ingest", str(logs), "--out", ws_path])
    assert main(["select", "--workspace", ws_path]) == EXIT_INPUT_ERROR
    assert "run `goldset cluster` first" in capsys.readouterr().err


def test_select_does_not_clobber_confirmed_cases(tmp_path, capsys):
    ws_path = _clustered_workspace(tmp_path)
    # first selection, then confirm one case
    main(["select", "--workspace", ws_path])
    ws = Workspace.load(ws_path)
    ws.suite.cases[0].assertions = [Assertion(AssertionKind.MUST_MENTION, "x")]
    ws.suite.cases[0].metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    confirmed_id = ws.suite.cases[0].id
    ws.save(ws_path)

    # re-running select must keep the confirmed case intact
    capsys.readouterr()
    assert main(["select", "--workspace", ws_path]) == EXIT_OK
    ws2 = Workspace.load(ws_path)
    kept = ws2.suite.by_id(confirmed_id)
    assert kept is not None
    assert kept.metadata.trust_tier is TrustTier.HUMAN_CONFIRMED
    assert kept.is_golden
