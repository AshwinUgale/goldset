"""Export / load stateful scenarios (a goldset-native format).

A memory scenario is multi-turn and stateful, so the single-row promptfoo model cannot hold it.
Scenarios are therefore exported to a small goldset-native bundle (JSON or YAML) that an external
runner consumes: it replays each turn's ``input`` against the system under test, collects the answer
at each probe step into a *transcript*, and calls :func:`goldset.scenarios.check_scenario`.

:func:`transcript_template` emits the empty ``{scenario_id: {probe_step: ""}}`` skeleton the runner
fills in, so which steps need an answer is explicit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .builder import coverage
from .models import Scenario

BUNDLE_VERSION = 1


def export_scenarios(scenarios: list[Scenario]) -> dict[str, Any]:
    """Build the goldset-native scenario bundle (version + coverage + the scenarios)."""
    return {
        "goldset_scenarios": {"version": BUNDLE_VERSION, "coverage": coverage(scenarios)},
        "scenarios": [s.to_dict() for s in scenarios],
    }


def export_scenarios_yaml(scenarios: list[Scenario]) -> str:
    bundle = export_scenarios(scenarios)
    cov = bundle["goldset_scenarios"]["coverage"]
    header = (
        "# goldset stateful-scenario suite (memory testing).\n"
        f"# {len(scenarios)} scenario(s); fault classes covered "
        f"{cov['classes_covered']}/{cov['classes_total']}"
        + (f"; gaps: {', '.join(cov['gaps'])}" if cov["gaps"] else "")
        + "\n# Replay each turn's input against your system; record probe-step answers into a\n"
        "# transcript ({scenario_id: {step: answer}}) and check with scenarios.check_suite.\n"
    )
    return header + yaml.safe_dump(bundle, sort_keys=False, allow_unicode=True, width=100)


def load_scenarios(source: str | Path | dict[str, Any]) -> list[Scenario]:
    """Load scenarios from a bundle dict, or a ``.json`` / ``.yaml`` file."""
    if isinstance(source, dict):
        data = source
    else:
        text = Path(source).read_text(encoding="utf-8")
        data = json.loads(text) if str(source).lower().endswith(".json") else yaml.safe_load(text)
    if not isinstance(data, dict) or "scenarios" not in data:
        raise ValueError("not a goldset scenario bundle (missing 'scenarios')")
    return [Scenario.from_dict(s) for s in data["scenarios"]]


def transcript_template(scenarios: list[Scenario]) -> dict[str, dict[int, str]]:
    """The empty ``{scenario_id: {probe_step: ""}}`` skeleton for a runner to fill in."""
    return {s.id: {t.step: "" for t in s.turns if t.is_probe} for s in scenarios}
