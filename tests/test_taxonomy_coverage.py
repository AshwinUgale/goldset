"""Phase 6 — external taxonomy loading + absolute coverage."""

from __future__ import annotations

import pytest

from goldset.coverage import absolute_coverage
from goldset.models import Assertion, AssertionKind, GoldenCase, LogEntry, TrustTier
from goldset.suite import Suite
from goldset.taxonomy import load_taxonomy
from goldset.workspace import Workspace


def _confirmed(text: str) -> GoldenCase:
    c = GoldenCase.from_log_entry(LogEntry.create(text, "out"))
    c.assertions = [Assertion(AssertionKind.MUST_MENTION, "x")]
    c.metadata.trust_tier = TrustTier.HUMAN_CONFIRMED
    return c


def test_load_taxonomy_shapes(tmp_path):
    # bare list
    p1 = tmp_path / "a.yaml"
    p1.write_text("- cancel_subscription\n- billing_dispute\n", encoding="utf-8")
    nodes = load_taxonomy(p1)
    assert [n.id for n in nodes] == ["cancel_subscription", "billing_dispute"]

    # node list under 'intents'
    p2 = tmp_path / "b.yaml"
    p2.write_text(
        "intents:\n  - {id: cancel, label: Cancel, description: cancel a plan}\n", encoding="utf-8"
    )
    nodes2 = load_taxonomy(p2)
    assert nodes2[0].id == "cancel" and "cancel a plan" in nodes2[0].text


def test_empty_taxonomy_rejected(tmp_path):
    p = tmp_path / "empty.yaml"
    p.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_taxonomy(p)


def test_absolute_coverage_flags_unseen_intent(tmp_path):
    tax = tmp_path / "intents.yaml"
    tax.write_text(
        "- {id: cancel, label: cancel subscription, description: cancel a subscription plan}\n"
        "- {id: password, label: reset password, description: reset an account password}\n"
        "- {id: billing, label: billing dispute, description: dispute a charge on the bill}\n",
        encoding="utf-8",
    )
    nodes = load_taxonomy(tax)
    # only a cancel case is confirmed -> billing + password are gaps (incl. never-seen billing)
    ws = Workspace(suite=Suite(cases=[_confirmed("cancel my subscription plan now")]))
    report = absolute_coverage(ws, nodes, threshold=0.25)
    assert report.relative is False
    assert "absolute" in report.to_dict()["label"]
    covered_ids = {n.id for n in report.nodes if n.covered}
    assert "cancel" in covered_ids
    assert "billing" not in covered_ids  # never appeared in traffic, correctly a gap
    assert report.total_nodes == 3
