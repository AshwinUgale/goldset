"""External intent taxonomy (spec §III.5 coverage, §III.8 gate 2).

Relative coverage (over derived clusters) can only measure intents that already appeared in traffic;
an **external** taxonomy — a spec of the intents the system is *supposed* to handle — converts that
into **absolute** coverage-vs-spec, which can flag intents that never showed up at all. This module
loads such a taxonomy from YAML.

Accepted shapes (kept forgiving):

    - a bare list of intent names:        ["billing_dispute", "cancel_subscription", ...]
    - a list of nodes:                    [{id: billing_dispute, label: "...", description: "..."}]
    - a mapping under an ``intents`` key: {intents: [ ... either shape ... ]}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TaxonomyNode:
    """One intent the system is expected to handle."""

    id: str
    label: str
    description: str = ""

    @property
    def text(self) -> str:
        """The text used to embed this node (label + description)."""
        return f"{self.label}. {self.description}".strip()


def _node_from(obj: Any, index: int) -> TaxonomyNode:
    if isinstance(obj, str):
        return TaxonomyNode(id=obj, label=obj)
    if isinstance(obj, dict):
        node_id = str(obj.get("id") or obj.get("name") or obj.get("label") or f"node_{index}")
        label = str(obj.get("label") or obj.get("name") or node_id)
        return TaxonomyNode(id=node_id, label=label, description=str(obj.get("description") or ""))
    raise ValueError(f"taxonomy node {index} is neither a string nor a mapping: {obj!r}")


def load_taxonomy(path: str | Path) -> list[TaxonomyNode]:
    """Load and normalize an external taxonomy from a YAML file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "intents" in data:
        data = data["intents"]
    if not isinstance(data, list):
        raise ValueError("taxonomy must be a list of intents (or a mapping with an 'intents' list)")
    nodes = [_node_from(o, i) for i, o in enumerate(data)]
    if not nodes:
        raise ValueError("taxonomy is empty")
    # de-duplicate by id, first wins
    seen: set[str] = set()
    unique: list[TaxonomyNode] = []
    for n in nodes:
        if n.id not in seen:
            seen.add(n.id)
            unique.append(n)
    return unique
