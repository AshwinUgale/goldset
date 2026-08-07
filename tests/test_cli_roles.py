"""Phase 5 — the `roles` and `version` commands."""

from __future__ import annotations

from goldset.cli import EXIT_GATE, EXIT_OK, main
from goldset.models import Assertion, AssertionKind, GoldenCase, LogEntry, SetRole, TrustTier
from goldset.suite import Suite
from goldset.workspace import Workspace


def _confirmed_ws(tmp_path, n: int = 20) -> str:
    cases = []
    for i in range(n):
        c = GoldenCase.from_log_entry(LogEntry.create(f"confirmed case {i}", "out"))
        c.assertions = [Assertion(AssertionKind.MUST_MENTION, "x")]
        c.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
        cases.append(c)
    ws = Workspace(suite=Suite(cases=cases))
    path = str(tmp_path / "ws.json")
    ws.save(path)
    return path


def test_roles_assign_then_lock_then_blocked(tmp_path, capsys):
    path = _confirmed_ws(tmp_path)
    assert main(["roles", "--workspace", path, "--holdout-frac", "0.2", "--lock"]) == EXIT_OK
    assert "assigned 20 golden case(s)" in capsys.readouterr().out
    # locked -> re-assign blocked with a gate exit
    assert main(["roles", "--workspace", path]) == EXIT_GATE
    assert "locked" in capsys.readouterr().err
    # force overrides
    assert main(["roles", "--workspace", path, "--force"]) == EXIT_OK


def test_inspect_holdout_warns_after_limit(tmp_path, capsys):
    path = _confirmed_ws(tmp_path, 40)
    main(["roles", "--workspace", path, "--holdout-frac", "0.3"])
    capsys.readouterr()
    # DEFAULT_HOLDOUT_INSPECTION_LIMIT = 3; the 4th inspection compromises
    codes = [main(["roles", "--workspace", path, "--inspect-holdout"]) for _ in range(4)]
    assert codes[:3] == [EXIT_OK, EXIT_OK, EXIT_OK]
    assert codes[3] == EXIT_GATE
    assert "compromised" in capsys.readouterr().err


def test_version_show_and_bump(tmp_path, capsys):
    path = _confirmed_ws(tmp_path, 3)
    assert main(["version", "--workspace", path]) == EXIT_OK
    assert "0.1.0" in capsys.readouterr().out
    code = main(["version", "--workspace", path, "--bump", "minor", "--reason", "new cases"])
    assert code == EXIT_OK
    assert "0.2.0" in capsys.readouterr().out
    ws = Workspace.load(path)
    assert ws.meta["version"]["current"] == "0.2.0"
    assert ws.meta["version"]["history"][0]["reason"] == "new cases"


def test_roles_persisted_on_cases(tmp_path):
    path = _confirmed_ws(tmp_path, 30)
    main(["roles", "--workspace", path, "--holdout-frac", "0.2", "--regression-frac", "0.4"])
    ws = Workspace.load(path)
    roles = {c.metadata.set_role for c in ws.suite.cases}
    # at least development and one of regression/holdout should appear across 30 cases
    assert SetRole.DEVELOPMENT in roles
    assert roles & {SetRole.REGRESSION, SetRole.HOLDOUT}
