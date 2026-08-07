"""Suite versioning policy (spec §III.7).

A golden set is a living artifact; consumers need to know what a version change *means*. The policy
(spec §III.7):

- **Patch** — metadata correction; a typo fix that does not change expected behaviour; added
  provenance.
- **Minor** — new cases; new taxonomy nodes; stronger assertions compatible with current behaviour.
- **Major** — an expected outcome changed; taxonomy meaning changed; cases removed due to an
  intended product-behaviour change.

The rule of thumb encoded in :func:`classify_bump`: anything that could make a previously-passing
system now fail (a changed/strengthened expectation, a removed case) is **major**; purely additive
changes are **minor**; everything non-behavioural is **patch**. The version and its history live in
the workspace so every export can stamp which version it came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .workspace import Workspace

BumpKind = Literal["patch", "minor", "major"]
_ORDER = {"patch": 0, "minor": 1, "major": 2}


def parse_version(version: str) -> tuple[int, int, int]:
    parts = version.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"not a semantic version: {version!r}")
    major, minor, patch = (int(p) for p in parts)
    return major, minor, patch


def bump(version: str, kind: BumpKind) -> str:
    """Return the next version string for a ``kind`` bump (resets lower components)."""
    major, minor, patch = parse_version(version)
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"unknown bump kind {kind!r}")


def classify_bump(
    *,
    expected_outcome_changed: bool = False,
    cases_removed: bool = False,
    taxonomy_meaning_changed: bool = False,
    cases_added: bool = False,
    assertions_strengthened: bool = False,
    taxonomy_nodes_added: bool = False,
) -> BumpKind:
    """Classify the smallest correct bump for a described change (spec §III.7)."""
    if expected_outcome_changed or cases_removed or taxonomy_meaning_changed:
        return "major"
    if cases_added or assertions_strengthened or taxonomy_nodes_added:
        return "minor"
    return "patch"


def max_bump(a: BumpKind, b: BumpKind) -> BumpKind:
    """The stronger of two bump kinds (so a batch of changes takes the highest applicable)."""
    return a if _ORDER[a] >= _ORDER[b] else b


@dataclass
class VersionState:
    current: str = "0.1.0"
    history: list[dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = []

    def to_dict(self) -> dict[str, Any]:
        return {"current": self.current, "history": self.history}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> VersionState:
        if not data:
            return cls()
        return cls(current=data.get("current", "0.1.0"), history=list(data.get("history") or []))


def get_version(workspace: Workspace) -> VersionState:
    return VersionState.from_dict(workspace.meta.get("version"))


def apply_bump(workspace: Workspace, kind: BumpKind, *, reason: str, now: str) -> VersionState:
    """Bump the version, append a dated history entry, and persist it into ``workspace.meta``."""
    state = get_version(workspace)
    new_version = bump(state.current, kind)
    state.history.append(
        {"from": state.current, "to": new_version, "kind": kind, "reason": reason, "at": now}
    )
    state.current = new_version
    workspace.meta["version"] = state.to_dict()
    return state
