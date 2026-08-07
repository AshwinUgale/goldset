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

from .clustering import Clustering
from .models import LogEntry
from .suite import Suite

DEFAULT_WORKSPACE = "goldset_workspace.json"


@dataclass
class Workspace:
    """The full curation state: redacted entries, the case suite, and provenance metadata.

    ``clustering`` is populated by the ``cluster`` stage (Phase 2) and read by coverage / selection
    / drift; it is ``None`` until clustering has run, which downstream stages treat as fail-closed.
    """

    entries: list[LogEntry] = field(default_factory=list)
    suite: Suite = field(default_factory=Suite)
    clustering: Clustering | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def entry_by_id(self, entry_id: str) -> LogEntry | None:
        return next((e for e in self.entries if e.id == entry_id), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": [e.to_dict() for e in self.entries],
            "suite": self.suite.to_dict(),
            "clustering": self.clustering.to_dict() if self.clustering else None,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Workspace:
        raw_clustering = data.get("clustering")
        return cls(
            entries=[LogEntry.from_dict(e) for e in (data.get("entries") or [])],
            suite=Suite.from_dict(data.get("suite") or {}),
            clustering=Clustering.from_dict(raw_clustering) if raw_clustering else None,
            meta=data.get("meta") or {},
        )

    def save(self, path: str | Path = DEFAULT_WORKSPACE) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WORKSPACE) -> Workspace:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
