"""Phase 7 — HTML report + the keyless `demo` command."""

from __future__ import annotations

from goldset.cli import EXIT_OK, main
from goldset.models import Assertion, AssertionKind, GoldenCase, LogEntry, TrustTier
from goldset.report import render_html
from goldset.suite import Suite
from goldset.workspace import Workspace


def test_html_is_self_contained_and_escaped():
    # a case whose input contains HTML must be escaped, not injected
    case = GoldenCase.from_log_entry(LogEntry.create("<script>alert(1)</script>", "out"))
    case.assertions = [Assertion(AssertionKind.MUST_MENTION, "x")]
    case.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    ws = Workspace(entries=[LogEntry.create("hello", "out")], suite=Suite(cases=[case]))

    html = render_html(ws)
    assert html.startswith("<!doctype html>")
    assert "<style>" in html  # inline CSS
    assert "http://" not in html and "https://" not in html  # no external resources
    assert "<script>alert(1)</script>" not in html  # the raw tag must be escaped
    assert "all checks passed" in html  # validation matrix rendered


def test_demo_command_self_checks(capsys):
    code = main(["demo"])
    assert code == EXIT_OK  # all planted checks pass -> exit 0
    out = capsys.readouterr().out
    assert "all checks passed" in out
    assert "dedup_merges_duplicates_not_distinct" in out


def test_demo_writes_html(tmp_path, capsys):
    out = tmp_path / "report.html"
    assert main(["demo", "--html", str(out)]) == EXIT_OK
    assert out.exists()
    assert out.read_text(encoding="utf-8").startswith("<!doctype html>")
