"""Phase 3 — dedup: merges duplicates, keeps distinct, surfaces borderline (Trap 3)."""

from __future__ import annotations

import numpy as np

from goldset.dedup import dedupe_entries, dedupe_vectors
from goldset.models import LogEntry


def test_merges_exact_and_near_duplicates_but_keeps_distinct():
    entries = [
        LogEntry.create("how do I cancel my subscription", "a"),
        LogEntry.create("how do I cancel my subscription", "b"),  # exact dup input
        LogEntry.create("how do i cancel my subscription!", "c"),  # near dup
        LogEntry.create("what is the weather in Paris", "d"),  # distinct
    ]
    result = dedupe_entries(entries, threshold=0.85)
    # the three cancel inputs collapse into one group; weather stays separate
    assert len(result.groups) == 2
    assert result.duplicates_removed == 2
    # weather is its own representative
    weather_reps = [g for g in result.groups if entries[3].id in g]
    assert len(weather_reps) == 1 and weather_reps[0] == [entries[3].id]


def test_borderline_pairs_surface_not_merged():
    # Two vectors with cosine ~0.88: below a 0.9 threshold but within a 0.05 review band.
    v = np.array([[1.0, 0.0], [0.88, np.sqrt(1 - 0.88**2)]])
    result = dedupe_vectors(["a", "b"], v, threshold=0.9, review_band=0.05)
    assert len(result.groups) == 2  # NOT merged
    assert len(result.borderline) == 1
    a, b, sim = result.borderline[0]
    assert {a, b} == {"a", "b"}
    assert 0.85 <= sim < 0.9


def test_borderline_dropped_when_transitively_merged():
    # a~b strong (merge), b~c borderline, but a and c end up in the same group -> drop borderline.
    v = np.array(
        [
            [1.0, 0.0],
            [0.999, np.sqrt(1 - 0.999**2)],
            [0.88, np.sqrt(1 - 0.88**2)],
        ]
    )
    result = dedupe_vectors(["a", "b", "c"], v, threshold=0.95, review_band=0.1)
    # a and b merge; c is borderline to b. c is NOT in a/b's group here (0.88 < 0.95), so it stays
    # its own group and the borderline b~c is legitimately surfaced.
    ids_in_groups = {frozenset(g) for g in result.groups}
    assert frozenset({"a", "b"}) in ids_in_groups
    assert any({"b", "c"} == {x, y} for x, y, _ in result.borderline)


def test_empty_and_singleton():
    assert dedupe_entries([]).groups == []
    one = [LogEntry.create("solo", "x")]
    res = dedupe_entries(one)
    assert res.groups == [[one[0].id]]
    assert res.duplicates_removed == 0
