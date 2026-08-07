"""Optional NLI entailment tier for semantic recall matching (the ``[nli]`` extra).

The lexical checker's ceiling is that a *paraphrased* correct answer is marked forgotten. The fix is
**entailment**, not similarity: cosine would score "Alexander"/"Alex" or "New York"/"New Jersey"
high and pass a *wrong* answer, so it is the wrong instrument. A small **NLI cross-encoder** instead
computes ``entailment(premise = answer, hypothesis = "the <field> is <fact>")`` — the actual
construct — and runs **local, keyless, and reproducible** (pinned weights + greedy argmax, no
sampling, no network judge).

This is used **only to rescue lexical misses on the positive (recall) side** (see
:mod:`goldset.scenarios.check`). Negative / leakage assertions never touch a model. The model is
pinned to a specific revision so entailment verdicts reproduce across machines; it is lazy-imported
so the core stays ``numpy`` + ``pyyaml``. Any object with an ``entails(premise, hypothesis)`` method
satisfies :class:`Entailer`, so the checker's routing can be tested with a stub, keyless.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

# Pinned for reproducibility — a specific revision, not a moving branch.
_MODEL = "cross-encoder/nli-deberta-v3-small"
_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
_ENTAIL_THRESHOLD = 0.5


@runtime_checkable
class Entailer(Protocol):
    """Anything that can judge whether ``premise`` entails ``hypothesis``.

    Returns ``(entailed, score)`` where ``score`` is the entailment probability in ``[0, 1]``.
    """

    def entails(self, premise: str, hypothesis: str) -> tuple[bool, float]: ...


class NLIEntailment:  # pragma: no cover - needs the [nli] extra + a model download
    """Local NLI entailment via a pinned cross-encoder (the ``[nli]`` extra).

    Loads a fixed model revision and reads the ``entailment`` class index from the model's own label
    map, so it is correct regardless of label ordering. Greedy (argmax) — no sampling — so a given
    (answer, hypothesis) always yields the same verdict.
    """

    def __init__(
        self,
        model_name: str = _MODEL,
        revision: str = _REVISION,
        threshold: float = _ENTAIL_THRESHOLD,
    ):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "NLIEntailment needs the '[nli]' extra: pip install 'goldset[nli]'"
            ) from exc
        self._model = CrossEncoder(model_name, revision=revision)
        id2label = getattr(getattr(self._model, "model", None), "config", None)
        labels = getattr(id2label, "id2label", {}) or {}
        self._entail_idx = next(
            (int(i) for i, name in labels.items() if str(name).lower() == "entailment"), 1
        )
        self.threshold = threshold

    def entails(self, premise: str, hypothesis: str) -> tuple[bool, float]:
        import numpy as np

        logits = np.asarray(self._model.predict([(premise, hypothesis)])).reshape(-1)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        score = float(probs[self._entail_idx])
        entailed = int(np.argmax(probs)) == self._entail_idx and score >= self.threshold
        return entailed, score


def load_nli(**kwargs) -> NLIEntailment | None:
    """Construct an :class:`NLIEntailment`, or return ``None`` if the ``[nli]`` extra is absent.

    Constructing it downloads/loads the pinned model, so call this only when the NLI tier is
    explicitly requested — never on the keyless default path.
    """
    try:
        return NLIEntailment(**kwargs)
    except ImportError:
        return None
