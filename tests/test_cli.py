"""Phase 0 — CLI surface and exit-code contract (spec §III.9)."""

from __future__ import annotations

import pytest

from goldset import __version__
from goldset.cli import EXIT_INPUT_ERROR, EXIT_OK, main


def test_version(capsys):
    with pytest.raises(SystemExit) as ei:
        main(["--version"])
    assert ei.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help_and_exits_ok(capsys):
    assert main([]) == EXIT_OK
    assert "goldset" in capsys.readouterr().out


def test_planned_command_reports_landing_phase(capsys):
    assert main(["cluster"]) == EXIT_INPUT_ERROR
    err = capsys.readouterr().err
    assert "not implemented yet" in err
    assert "Phase 2" in err
