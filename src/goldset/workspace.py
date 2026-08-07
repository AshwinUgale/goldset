"""The workspace: the on-disk state the pipeline accumulates (spec §III.4 pipeline).

Each stage of the pipeline (ingest → cluster → select → label → roles → export) reads and writes a
single :class:`Workspace` — the redacted :class:`LogEntry` corpus, the :class:`Suite` of cases
being curated, and a ``meta`` provenance block (when it was ingested, from where, and the PII
redaction summary). This keeps the CLI subcommands stateless: each loads the workspace, does its
job, and saves it back.

Persistence is plain JSON here. The *versioned* store (patch/minor/major, §III.7) is layered on in
Phase 5; this container is what it will version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import LogEntry
from .suite import Suite

DEFAULT_WORKSPACE = "goldset_workspace.json"


@dataclass
class Workspace:
    """The full curation state: redacted entries, the case suite, and provenance metadata."""

    entries: list[LogEntry] = field(default_factory=list)
    suite: Suite = field(default_factory=Suite)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [e.to_dict() for e in self.entries],
            "suite": self.suite.to_dict(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Workspace:
        return cls(
            entries=[LogEntry.from_dict(e) for e in (data.get("entries") or [])],
            suite=Suite.from_dict(data.get("suite") or {}),
            meta=data.get("meta") or {},
        )

    def save(self, path: str | Path = DEFAULT_WORKSPACE) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WORKSPACE) -> Workspace:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
