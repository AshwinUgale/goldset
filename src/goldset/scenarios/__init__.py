"""Stateful scenarios — the memory-testing module (experimental, v2).

Memory regressions — a forgotten fact, a stale preference, a wrong-user association, cross-session
leakage — are **stateful**: they exist only across turns / sessions / users and cannot be expressed
as a single ``(input -> expected)`` row. This module grows the case model from a row to a
**Scenario**: an ordered list of turns, each tagged with ``session_id`` and ``user_id``, carrying
assertions that reference facts planted in earlier turns.

The load-bearing reason this fits goldset's "never manufacture ground truth" stance: in a
**constructed** scenario you *planted* the fact, so the expected recall / isolation outcome is
trustworthy **by construction** — it never depends on the model's past output. So the strong form is
a scenario *builder* (deliberately plant a fact, then probe), not a trace miner.

Boundary: goldset **builds, versions, and checks** scenarios; an external **runner** executes the
turns against a stateful system to produce the answers. goldset stays a builder, not a runtime — it
provides the scenarios and a deterministic assertion checker the runner calls with the transcript it
produced.
"""

from __future__ import annotations

from .builder import (
    MEMORY_FAULT_CLASSES,
    Fact,
    build_attribution,
    build_freshness,
    build_isolation,
    build_recall,
    coverage,
)
from .check import AssertionResult, ScenarioResult, check_scenario, check_suite
from .export import (
    export_scenarios,
    export_scenarios_yaml,
    load_scenarios,
    transcript_template,
)
from .models import (
    MemoryAssertion,
    MemoryAssertionKind,
    Scenario,
    Turn,
)
from .nli import Entailer, NLIEntailment, load_nli

__all__ = [
    "Turn",
    "Scenario",
    "MemoryAssertion",
    "MemoryAssertionKind",
    "check_scenario",
    "check_suite",
    "ScenarioResult",
    "AssertionResult",
    "Fact",
    "build_recall",
    "build_freshness",
    "build_attribution",
    "build_isolation",
    "coverage",
    "MEMORY_FAULT_CLASSES",
    "export_scenarios",
    "export_scenarios_yaml",
    "load_scenarios",
    "transcript_template",
    "Entailer",
    "NLIEntailment",
    "load_nli",
]
