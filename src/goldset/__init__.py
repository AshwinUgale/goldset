"""goldset — turn production traffic into a versioned, coverage-tracked regression suite.

The one load-bearing idea: **you cannot bootstrap gold from ungraded logs.** A logged model output
may be wrong; auto-accepting it as "expected" enshrines the model's own mistakes as ground truth. So
goldset *accelerates* a human/oracle setting each expected outcome — it never manufactures it. It is
a **curation accelerator, not a gold factory**.

The common entry points are re-exported here for convenience::

    from goldset import ingest_file, cluster_entries, select_candidates, export_promptfoo_yaml

    ws = ingest_file("logs.jsonl")
    ws.clustering = cluster_entries(ws.entries)
    ws.suite.extend(select_candidates(ws).cases)
    # ... confirm outcomes via goldset.labeling ...
    yaml_text = export_promptfoo_yaml(ws.suite)   # raises until cases are confirmed golden
"""

from __future__ import annotations

from .clustering import cluster_entries
from .coverage import absolute_coverage, relative_coverage
from .dedup import dedupe_entries
from .drift import detect_drift
from .export import NothingGoldenError, export_promptfoo_yaml, to_promptfoo
from .ingest import IngestError, ingest_file
from .models import (
    Assertion,
    AssertionKind,
    CaseMetadata,
    GoldenCase,
    LogEntry,
    SetRole,
    TrustTier,
)
from .pii import Redactor
from .priority import mine_failures, preserve
from .selection import select_candidates
from .suite import NotGoldenError, Suite
from .workspace import Workspace

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # data model
    "LogEntry",
    "GoldenCase",
    "CaseMetadata",
    "Assertion",
    "AssertionKind",
    "TrustTier",
    "SetRole",
    "Suite",
    "Workspace",
    # pipeline
    "ingest_file",
    "Redactor",
    "cluster_entries",
    "dedupe_entries",
    "select_candidates",
    "preserve",
    "mine_failures",
    "relative_coverage",
    "absolute_coverage",
    "detect_drift",
    "export_promptfoo_yaml",
    "to_promptfoo",
    # errors
    "IngestError",
    "NotGoldenError",
    "NothingGoldenError",
]
