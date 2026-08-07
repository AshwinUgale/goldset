"""Phase 2 — greedy intent clustering."""

from __future__ import annotations

from goldset.clustering import NOISE_ID, Clustering, cluster_entries
from goldset.models import LogEntry


def _entries(texts: list[str]) -> list[LogEntry]:
    return [LogEntry.create(t, "out") for t in texts]


def test_similar_inputs_group_together():
    entries = _entries(
        [
            "how do I cancel my subscription",
            "please cancel my subscription now",
            "cancel subscription help",
            "what is the weather in Paris today",
            "weather forecast for Paris tomorrow",
        ]
    )
    clustering = cluster_entries(entries, threshold=0.35)
    # the three cancel inputs land in one cluster, the two weather inputs in another
    cancel_cluster = clustering.cluster_for(entries[0].id)
    assert clustering.cluster_for(entries[1].id) == cancel_cluster
    assert clustering.cluster_for(entries[2].id) == cancel_cluster
    weather_cluster = clustering.cluster_for(entries[3].id)
    assert clustering.cluster_for(entries[4].id) == weather_cluster
    assert cancel_cluster != weather_cluster
    assert len(clustering.non_noise) == 2


def test_labels_surface_salient_tokens():
    entries = _entries(
        ["cancel my subscription", "cancel the subscription please", "cancel subscription"]
    )
    clustering = cluster_entries(entries, threshold=0.3)
    label = clustering.non_noise[0].label
    assert "cancel" in label or "subscription" in label


def test_min_cluster_size_marks_noise_bucket():
    entries = _entries(
        [
            "reset my password",
            "reset password help",
            "reset the password",
            "totally unique one-off unrelated request about giraffes",
        ]
    )
    clustering = cluster_entries(entries, threshold=0.4, min_cluster_size=2)
    # the singleton giraffe request is below min size -> noise
    assert clustering.cluster_for(entries[3].id) == NOISE_ID
    noise = [c for c in clustering.clusters if c.noise]
    assert len(noise) == 1
    assert noise[0].size == 1


def test_determinism_same_input_same_clusters():
    entries = _entries(["a a a cancel", "cancel a a a", "b b b weather", "weather b b b"])
    c1 = cluster_entries(entries, threshold=0.4)
    c2 = cluster_entries(entries, threshold=0.4)
    assert c1.assignments == c2.assignments


def test_clustering_round_trips():
    entries = _entries(["cancel please", "cancel now", "weather report"])
    clustering = cluster_entries(entries, threshold=0.4)
    back = Clustering.from_dict(clustering.to_dict())
    assert back.assignments == clustering.assignments
    assert [c.id for c in back.clusters] == [c.id for c in clustering.clusters]


def test_empty_entries_yield_empty_clustering():
    clustering = cluster_entries([])
    assert clustering.clusters == []
    assert clustering.assignments == {}
