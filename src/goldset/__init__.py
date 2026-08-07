"""goldset — turn production traffic into a versioned, coverage-tracked regression suite.

The one load-bearing idea (spec §III.6, deep-design Tool 3 Trap 1): **you cannot bootstrap
gold from ungraded logs.** A logged model output may be wrong; auto-accepting it as "expected"
enshrines the model's own mistakes as ground truth. So goldset *accelerates* a human/oracle
setting each expected outcome — it never manufactures it. It is a **curation accelerator, not a
gold factory**.

Public surface is intentionally small at this phase; see :mod:`goldset.models` for the data
model and :mod:`goldset.suite` for the candidate-vs-golden gate.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
