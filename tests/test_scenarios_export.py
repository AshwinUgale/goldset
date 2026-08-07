"""Memory module — export / load round-trip, transcript template, suite check."""

from __future__ import annotations

import pytest

from goldset.scenarios import (
    Fact,
    build_isolation,
    build_recall,
    check_suite,
    export_scenarios,
    export_scenarios_yaml,
    load_scenarios,
    transcript_template,
)


def _scenarios():
    return [
        build_recall(Fact("u1", "color", "teal"), probe_session="s2"),
        build_isolation(Fact("u2", "pin", "4417", session_id="s2"), asker_user="u1"),
    ]


def test_export_bundle_has_version_and_coverage():
    bundle = export_scenarios(_scenarios())
    assert bundle["goldset_scenarios"]["version"] == 1
    assert bundle["goldset_scenarios"]["coverage"]["classes_covered"] == 2
    assert len(bundle["scenarios"]) == 2


def test_yaml_round_trip(tmp_path):
    scs = _scenarios()
    path = tmp_path / "s.yaml"
    path.write_text(export_scenarios_yaml(scs), encoding="utf-8")
    loaded = load_scenarios(path)
    assert [s.id for s in loaded] == [s.id for s in scs]
    assert [s.fault_class for s in loaded] == [s.fault_class for s in scs]


def test_load_rejects_non_bundle(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("just: a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenarios(p)


def test_transcript_template_lists_probe_steps_only():
    scs = _scenarios()
    tmpl = transcript_template(scs)
    # recall probe is step 2; isolation probe is step 2
    assert tmpl[scs[0].id] == {2: ""}
    assert tmpl[scs[1].id] == {2: ""}


def test_check_suite_missing_transcript_is_unresolved():
    scs = _scenarios()
    # only answer the recall scenario correctly; the isolation one has no transcript
    transcripts = {scs[0].id: {2: "Your color is teal."}}
    results = check_suite(scs, transcripts)
    by_id = {r.scenario_id: r for r in results}
    assert by_id[scs[0].id].passed
    assert not by_id[scs[1].id].passed          # fail closed
    assert by_id[scs[1].id].unresolved == 1
