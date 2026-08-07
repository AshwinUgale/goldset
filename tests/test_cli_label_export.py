"""Phase 4 — `label` and `export` commands end-to-end (the MVP flow)."""

from __future__ import annotations

import json

from goldset.cli import EXIT_BLOCKED, EXIT_OK, main
from goldset.models import Assertion, AssertionKind, TrustTier
from goldset.workspace import Workspace


def _selected_workspace(tmp_path) -> str:
    logs = tmp_path / "logs.jsonl"
    rows = [
        {"input": "how do I cancel my subscription"},
        {"input": "please cancel my plan"},
        {"input": "reset my password please"},
    ]
    logs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ws_path = str(tmp_path / "ws.json")
    assert main(["ingest", str(logs), "--out", ws_path]) == EXIT_OK
    assert main(["cluster", "--workspace", ws_path, "--threshold", "0.4"]) == EXIT_OK
    assert main(["select", "--workspace", ws_path]) == EXIT_OK
    return ws_path


def _confirm_one(ws_path: str) -> None:
    ws = Workspace.load(ws_path)
    ws.suite.cases[0].assertions = [Assertion(AssertionKind.MUST_MENTION, "settings")]
    ws.suite.cases[0].metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    ws.save(ws_path)


def test_export_blocked_before_any_confirmation(tmp_path, capsys):
    ws_path = _selected_workspace(tmp_path)
    assert main(["export", "--workspace", ws_path]) == EXIT_BLOCKED
    assert "export blocked" in capsys.readouterr().err


def test_export_golden_subset_after_confirmation(tmp_path, capsys):
    ws_path = _selected_workspace(tmp_path)
    _confirm_one(ws_path)
    out = tmp_path / "suite.yaml"
    assert main(["export", "--workspace", ws_path, "--out", str(out)]) == EXIT_OK
    text = out.read_text(encoding="utf-8")
    assert "golden=True" in text
    assert "icontains" in text  # the must_mention assertion mapped through
    # candidates were excluded and disclosed on stderr
    assert "candidate case(s) excluded" in capsys.readouterr().err


def test_export_include_candidates_is_marked_not_golden(tmp_path):
    ws_path = _selected_workspace(tmp_path)
    _confirm_one(ws_path)
    out = tmp_path / "candidate.yaml"
    code = main(["export", "--workspace", ws_path, "--out", str(out), "--include-candidates"])
    assert code == EXIT_OK
    text = out.read_text(encoding="utf-8")
    assert "CANDIDATE set" in text
    assert "golden=False" in text


def test_label_with_no_candidates_is_ok(tmp_path, capsys):
    # a workspace with no cases: labeling has nothing to do, exits cleanly
    ws_path = str(tmp_path / "empty.json")
    Workspace().save(ws_path)
    assert main(["label", "--workspace", ws_path, "--confirmed-by", "tester"]) == EXIT_OK
    assert "no unconfirmed candidates" in capsys.readouterr().out
