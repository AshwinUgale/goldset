"""Guard test: the shipped example script runs end to end and stays honest."""

from __future__ import annotations

import importlib.util
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "build_golden_set.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("build_golden_set", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_runs(capsys):
    _load_example().main()
    out = capsys.readouterr().out
    # the narration hits each stage and the redaction/gate behaviour holds
    assert "redacted 3 PII span(s)" in out
    assert "[CREDIT_CARD] twice" in out
    assert "blocked (as designed)" in out
    assert "golden export succeeds" in out
