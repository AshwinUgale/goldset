"""Embedding inputs for clustering and dedup (spec §III.5 Embed + cluster).

Clustering and deduplication need a vector per input. The core ships a **deterministic,
dependency-free** embedder (:class:`HashingEmbedder`) so the whole cluster → dedup → coverage path
runs offline and keyless — a real sentence-transformer model is the quality upgrade, behind the
``[embeddings]`` extra (:class:`SentenceTransformerEmbedder`, lazy-imported).

The hashing embedder is a classic **feature-hashing** vectorizer over character n-grams and word
tokens: similar strings share n-grams and therefore land near each other by cosine similarity. It
is not semantic (it cannot see that "cancel" and "terminate" are synonyms), and the module says so
— it is a stand-in that makes the pipeline demonstrable, not a production encoder. Determinism is
guaranteed by hashing with :func:`zlib.crc32` rather than Python's salted ``hash()``.
"""

from __future__ import annotations

import re
import zlib
from typing import Protocol, runtime_checkable

import numpy as np

_WORD = re.compile(r"\w+")


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns texts into an ``(n, dim)`` array of L2-normalized row vectors."""

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _char_ngrams(text: str, nmin: int, nmax: int) -> list[str]:
    words = _WORD.findall(text.lower())
    feats: list[str] = [f"W:{w}" for w in words]  # whole-word features
    joined = " ".join(words)
    for n in range(nmin, nmax + 1):
        if len(joined) < n:
            continue
        feats.extend(joined[i : i + n] for i in range(len(joined) - n + 1))
    return feats


class HashingEmbedder:
    """Deterministic feature-hashing embedder over char n-grams + word tokens.

    ``dim`` is the vector size; ``ngram`` the inclusive char n-gram range. Signed hashing (a sign
    bit per feature) reduces the bias from hash collisions. Rows are L2-normalized so cosine
    similarity is a dot product. Empty/whitespace text yields a zero vector (cosine 0 to all).
    """

    def __init__(self, dim: int = 256, ngram: tuple[int, int] = (3, 5)):
        self.dim = dim
        self.nmin, self.nmax = ngram

    def _hash(self, feature: str) -> tuple[int, float]:
        h = zlib.crc32(feature.encode("utf-8"))
        idx = h % self.dim
        sign = 1.0 if (h >> 31) & 1 else -1.0
        return idx, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float64)
        for r, text in enumerate(texts):
            for feat in _char_ngrams(text or "", self.nmin, self.nmax):
                idx, sign = self._hash(feat)
                mat[r, idx] += sign
            norm = np.linalg.norm(mat[r])
            if norm > 0:
                mat[r] /= norm
        return mat


class SentenceTransformerEmbedder:  # pragma: no cover - needs the [embeddings] extra
    """A real semantic embedder (optional ``[embeddings]`` extra), lazy-imported to keep core light.

    Produces L2-normalized vectors from a sentence-transformers model (default MiniLM). Use this for
    real corpora where synonymy matters; the deterministic hashing embedder cannot see it.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerEmbedder needs the '[embeddings]' extra: "
                "pip install 'goldset[embeddings]'"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float64)


def default_embedder() -> Embedder:
    """The keyless default used across the pipeline and tests."""
    return HashingEmbedder()
