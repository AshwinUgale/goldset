"""Phase 0 — CLI surface and exit-code contract (spec §III.9)."""

from __future__ import annotations

import pytest

from goldset import __version__
from goldset.cli import EXIT_OK, main


def test_version(capsys):
    with pytest.raises(SystemExit) as ei:
        main(["--version"])
    assert ei.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help_and_exits_ok(capsys):
    assert main([]) == EXIT_OK
    assert "goldset" in capsys.readouterr().out


def test_all_documented_commands_are_registered():
    # every pipeline stage has a real subcommand (nothing left as a placeholder)
    from goldset.cli import build_parser

    sub = next(a for a in build_parser()._actions if hasattr(a, "choices") and a.choices)
    for cmd in ("ingest", "cluster", "coverage", "select", "label", "export", "roles",
                "version", "drift", "mine", "demo"):
        assert cmd in sub.choices
