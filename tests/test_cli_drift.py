"""Phase 6 — `drift`, `coverage --taxonomy`, and `mine` commands."""

from __future__ import annotations

import json

from goldset.cli import EXIT_INPUT_ERROR, EXIT_OK, main


def _clustered(tmp_path) -> str:
    logs = tmp_path / "logs.jsonl"
    rows = [
        {"input": "how do I cancel my subscription", "signals": {"thumbs_down": True}},
        {"input": "please cancel my subscription now"},
        {"input": "reset my password please"},
        {"input": "i forgot my password reset"},
    ]
    logs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ws = str(tmp_path / "ws.json")
    assert main(["ingest", str(logs), "--out", ws]) == EXIT_OK
    assert main(["cluster", "--workspace", ws, "--threshold", "0.4"]) == EXIT_OK
    return ws


def test_drift_command_reports_novel(tmp_path, capsys):
    ws = _clustered(tmp_path)
    new = tmp_path / "new.jsonl"
    new.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"input": "cancel my subscription immediately"},
                {"input": "recommend a good pizza recipe"},
            ]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["drift", str(new), "--workspace", ws, "--threshold", "0.3"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "novel" in out


def test_coverage_taxonomy_absolute(tmp_path, capsys):
    ws = _clustered(tmp_path)
    tax = tmp_path / "intents.yaml"
    tax.write_text(
        "- {id: cancel, label: cancel subscription, description: cancel a plan}\n"
        "- {id: billing, label: billing dispute, description: dispute a charge}\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["coverage", "--workspace", ws, "--taxonomy", str(tax)]) == EXIT_OK
    assert "absolute coverage" in capsys.readouterr().out


def test_mine_command(tmp_path, capsys):
    ws = _clustered(tmp_path)
    capsys.readouterr()
    assert main(["mine", "--workspace", ws]) == EXIT_OK
    assert "failure-mining backlog" in capsys.readouterr().out


def test_drift_requires_clustering(tmp_path, capsys):
    logs = tmp_path / "logs.jsonl"
    logs.write_text(json.dumps({"input": "hi"}) + "\n", encoding="utf-8")
    ws = str(tmp_path / "ws.json")
    main(["ingest", str(logs), "--out", ws])
    new = tmp_path / "new.jsonl"
    new.write_text(json.dumps({"input": "x"}) + "\n", encoding="utf-8")
    assert main(["drift", str(new), "--workspace", ws]) == EXIT_INPUT_ERROR
    assert "run `goldset cluster` first" in capsys.readouterr().err
