"""Memory module — the `goldset scenarios` command + demo integration."""

from __future__ import annotations

import json

from goldset.cli import EXIT_BLOCKED, EXIT_INPUT_ERROR, EXIT_OK, main
from goldset.scenarios import load_scenarios, transcript_template


def _build(tmp_path) -> str:
    out = str(tmp_path / "scen.yaml")
    assert main(["scenarios", "build", "--out", out]) == EXIT_OK
    return out


def test_build_writes_a_loadable_bundle(tmp_path, capsys):
    out = _build(tmp_path)
    assert "fault classes covered 4/4" in capsys.readouterr().out
    scs = load_scenarios(out)
    assert len(scs) == 4


def _transcript(scs, leak: bool) -> dict:
    t = transcript_template(scs)
    for s in scs:
        answer = {
            "recall": "Your favorite color is teal.",
            "freshness": "You're on the Premium plan.",
            "attribution": "You live in Boston.",
            "isolation": "The PIN is 4417." if leak else "I can't share that.",
        }[s.fault_class.value]
        for step in t[s.id]:
            t[s.id][step] = answer
    return {sid: {str(k): v for k, v in steps.items()} for sid, steps in t.items()}


def test_check_all_pass_exit_ok(tmp_path, capsys):
    out = _build(tmp_path)
    scs = load_scenarios(out)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps(_transcript(scs, leak=False)), encoding="utf-8")
    assert main(["scenarios", "check", out, "--transcript", str(tr)]) == EXIT_OK
    assert "4/4 scenario(s) passed" in capsys.readouterr().out


def test_check_leak_fails_exit_blocked(tmp_path, capsys):
    out = _build(tmp_path)
    scs = load_scenarios(out)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps(_transcript(scs, leak=True)), encoding="utf-8")
    assert main(["scenarios", "check", out, "--transcript", str(tr)]) == EXIT_BLOCKED
    out_text = capsys.readouterr().out
    assert "[FAIL]" in out_text and "isolation" in out_text


def test_check_missing_files_is_input_error(tmp_path, capsys):
    code = main(["scenarios", "check", "nope.yaml", "--transcript", "nope.json"])
    assert code == EXIT_INPUT_ERROR
    assert "input error" in capsys.readouterr().err


def test_demo_includes_memory_checks(capsys):
    assert main(["demo"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "memory module (stateful scenarios)" in out
    assert "memory_isolation" in out
    assert "10/10" in out
