"""Self-contained HTML report (spec §III.11 Full).

Renders a single theme-aware HTML page — inline CSS, no scripts, no external resources, every
dynamic value HTML-escaped — so it can be opened offline or attached to a PR. It shows the
planted-defect validation matrix (does the tool recover known problems?) and, when a workspace is
supplied, a curation snapshot: suite counts (golden vs candidate), the redaction summary, and
relative coverage. The page never invents a green cell; a failed validation check renders red.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from .coverage import relative_coverage
from .validation import ValidationCase, all_passed, run_validation
from .workspace import Workspace

_CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  margin: 0; padding: 2rem; line-height: 1.5;
  background: #fff; color: #1a1a1a; }
@media (prefers-color-scheme: dark) { body { background: #14161a; color: #e6e6e6; } }
h1 { font-size: 1.5rem; margin: 0 0 .25rem; }
h2 { font-size: 1.1rem; margin: 2rem 0 .5rem; }
.sub { opacity: .7; margin: 0 0 1.5rem; font-size: .9rem; }
table { border-collapse: collapse; width: 100%; margin: .5rem 0; font-size: .9rem; }
th, td { text-align: left; padding: .5rem .6rem; border-bottom: 1px solid rgba(128,128,128,.25);
  vertical-align: top; }
th { font-weight: 600; opacity: .8; }
.pass { color: #157f3b; font-weight: 600; }
.fail { color: #c0392b; font-weight: 600; }
.badge { display: inline-block; padding: .15rem .5rem; border-radius: 999px; font-size: .8rem;
  background: rgba(128,128,128,.15); }
.ok { background: rgba(21,127,59,.15); color: #157f3b; }
.warn { background: rgba(192,57,43,.15); color: #c0392b; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .85em; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
"""


def _validation_table(results: list[ValidationCase]) -> str:
    rows = []
    for r in results:
        status = '<span class="pass">PASS</span>' if r.passed else '<span class="fail">FAIL</span>'
        rows.append(
            f"<tr><td>{status}</td><td><code>{escape(r.name)}</code><br>"
            f"<span class='sub'>{escape(r.description)}</span></td>"
            f"<td class='mono'>{escape(r.detail)}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Result</th><th>Check</th><th>Evidence</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def _workspace_section(ws: Workspace) -> str:
    counts = ws.suite.counts()
    parts = [
        "<h2>Suite</h2>",
        f"<p><span class='badge ok'>{counts['golden']} golden</span> "
        f"<span class='badge'>{counts['candidate']} candidate</span> "
        f"<span class='badge'>{counts['total']} total</span></p>",
    ]
    ingest = ws.meta.get("ingest") or {}
    redaction = ingest.get("redaction")
    if redaction:
        by = ", ".join(f"{escape(str(k))}={v}" for k, v in (redaction.get("counts") or {}).items())
        parts.append(
            f"<p class='sub'>PII redacted: {redaction.get('total', 0)} span(s)"
            + (f" ({escape(by)})" if by else "")
            + "</p>"
        )
    if ws.clustering is not None:
        cov = relative_coverage(ws)
        parts.append("<h2>Relative coverage (observed traffic only)</h2>")
        rows = [
            f"<tr><td>{'covered' if n.covered else 'GAP'}</td>"
            f"<td>{escape(n.label)}</td><td>{n.size}</td><td>{n.confirmed_cases}</td></tr>"
            for n in cov.nodes
        ]
        parts.append(
            "<table><thead><tr><th></th><th>Intent</th><th>Entries</th>"
            "<th>Confirmed</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
    return "".join(parts)


def render_html(workspace: Workspace | None = None, *, title: str = "goldset report") -> str:
    """Render the full report page. Runs the validation suite; adds a workspace section if given."""
    results = run_validation()
    overall = "ok" if all_passed(results) else "warn"
    overall_text = "all checks passed" if all_passed(results) else "SOME CHECKS FAILED"
    body = [
        f"<h1>{escape(title)}</h1>",
        "<p class='sub'>goldset — a curation accelerator, not a gold factory. "
        "Nothing is golden until a human confirms it.</p>",
        f"<h2>Validation (planted-defect known-answer suite) "
        f"<span class='badge {overall}'>{escape(overall_text)}</span></h2>",
        _validation_table(results),
    ]
    if workspace is not None:
        body.append(_workspace_section(workspace))
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{escape(title)}</title><style>{_CSS}</style></head>"
        f"<body>{''.join(body)}</body></html>"
    )


def write_html(path: str | Path, workspace: Workspace | None = None, **kwargs) -> None:
    Path(path).write_text(render_html(workspace, **kwargs), encoding="utf-8")
