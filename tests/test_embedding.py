"""Phase 2 — the deterministic hashing embedder."""

from __future__ import annotations

import numpy as np

from goldset.embedding import Embedder, HashingEmbedder, default_embedder


def test_embeddings_are_normalized_and_deterministic():
    emb = HashingEmbedder(dim=128)
    a = emb.embed(["how do I cancel my subscription"])
    b = emb.embed(["how do I cancel my subscription"])
    assert a.shape == (1, 128)
    assert np.allclose(a, b)  # deterministic across calls (crc32, not salted hash())
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_similar_text_closer_than_unrelated():
    emb = HashingEmbedder()
    vecs = emb.embed(
        [
            "how do I cancel my subscription",
            "i want to cancel my subscription please",
            "what is the capital of France",
        ]
    )
    sim_related = float(np.dot(vecs[0], vecs[1]))
    sim_unrelated = float(np.dot(vecs[0], vecs[2]))
    assert sim_related > sim_unrelated


def test_empty_text_is_zero_vector():
    emb = HashingEmbedder()
    v = emb.embed([""])
    assert np.linalg.norm(v[0]) == 0.0


def test_default_embedder_satisfies_protocol():
    assert isinstance(default_embedder(), Embedder)
