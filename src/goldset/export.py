"""Export a suite to an eval runner (spec §III.9 export, §III.8 gate 1).

The export path is where the candidate-vs-golden gate is enforced at the boundary (deep-design
Trap 1): a **golden** artifact may contain only *confirmed* cases. The default export emits the
golden subset and refuses to fabricate gold — if nothing is confirmed it fails closed
(:class:`NothingGoldenError`). Unconfirmed candidates can still be exported, but only as an
explicitly labeled **candidate** artifact (``include_candidates=True``), never silently mixed into a
golden one.

The first exporter targets **promptfoo** (a widely-used eval runner). Assertion kinds map onto
promptfoo's native ``assert`` types where one exists (text contains / not-contains / equals /
regex); structural expectations (``tool_called`` / ``final_state``) have no native promptfoo check
without a provider hook, so they are carried in each test's ``metadata`` and disclosed — honest
about what the target runner can and cannot check on its own.
"""

from __future__ import annotations

from typing import Any

import yaml

from .models import Assertion, AssertionKind, GoldenCase
from .suite import Suite

# assertion kind -> promptfoo native assert type (None => carried as metadata, not a native check)
_PROMPTFOO_ASSERT: dict[AssertionKind, str | None] = {
    AssertionKind.MUST_MENTION: "icontains",
    AssertionKind.MUST_NOT_MENTION: "not-icontains",
    AssertionKind.MUST_NOT_CLAIM: "not-icontains",
    AssertionKind.EQUALS: "equals",
    AssertionKind.REGEX: "regex",
    AssertionKind.TOOL_CALLED: None,
    AssertionKind.FINAL_STATE: None,
}


class NothingGoldenError(Exception):
    """Raised when a golden export is requested but no case is confirmed golden."""


def _assertion_to_promptfoo(a: Assertion) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return ``(native_assert, metadata_note)`` — exactly one is non-None."""
    native_type = _PROMPTFOO_ASSERT.get(a.kind)
    if native_type is None:
        return None, {a.kind.value: a.spec}
    return {"type": native_type, "value": a.spec}, None


def case_to_promptfoo_test(case: GoldenCase) -> dict[str, Any]:
    """One :class:`GoldenCase` → one promptfoo ``test`` dict."""
    asserts: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "goldset_id": case.id,
        "trust_tier": case.metadata.trust_tier.value,
        "set_role": case.metadata.set_role.value,
    }
    if case.expected_output is not None:
        asserts.append({"type": "equals", "value": case.expected_output})
    for a in case.assertions:
        native, note = _assertion_to_promptfoo(a)
        if native is not None:
            asserts.append(native)
        if note is not None:
            metadata.setdefault("structural_assertions", []).append(note)

    test: dict[str, Any] = {"vars": {"input": case.input}, "metadata": metadata}
    if asserts:
        test["assert"] = asserts
    return test


def to_promptfoo(
    suite: Suite,
    *,
    include_candidates: bool = False,
    description: str | None = None,
) -> dict[str, Any]:
    """Build the promptfoo config dict for ``suite``.

    Default: only confirmed golden cases (a golden artifact). ``include_candidates=True`` also emits
    unconfirmed cases and marks the **whole artifact** as candidate (``golden: false``) so it can
    never be mistaken for a trusted set. Fails closed if a golden export has nothing confirmed.
    """
    golden = suite.golden_cases
    if not include_candidates:
        if not golden:
            raise NothingGoldenError(
                "no confirmed golden cases to export; run `goldset label` to confirm outcomes, "
                "or pass include_candidates to export a (clearly non-golden) candidate set."
            )
        cases = golden
        is_golden = True
    else:
        cases = list(suite.cases)
        is_golden = suite.is_fully_confirmed

    default_desc = (
        f"goldset {'golden' if is_golden else 'CANDIDATE (not golden)'} suite "
        f"'{suite.name}' - {len(cases)} case(s)"
    )
    return {
        "description": description or default_desc,
        "goldset": {
            "golden": is_golden,
            "n_cases": len(cases),
            "n_confirmed": len(golden),
            "n_candidates": len(cases) - len([c for c in cases if c.is_golden]),
        },
        "tests": [case_to_promptfoo_test(c) for c in cases],
    }


def export_promptfoo_yaml(
    suite: Suite,
    *,
    include_candidates: bool = False,
    description: str | None = None,
) -> str:
    """Render the promptfoo config as YAML, with a leading provenance/honesty header comment."""
    config = to_promptfoo(suite, include_candidates=include_candidates, description=description)
    header = (
        "# Exported by goldset.\n"
        f"# golden={config['goldset']['golden']}  "
        f"cases={config['goldset']['n_cases']}  confirmed={config['goldset']['n_confirmed']}\n"
    )
    if not config["goldset"]["golden"]:
        header += (
            "# WARNING: this is a CANDIDATE set — outcomes are not all human-confirmed. "
            "Do not treat as ground truth.\n"
        )
    body = yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=100)
    return header + body
