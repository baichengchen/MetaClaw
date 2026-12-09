from __future__ import annotations

import copy
from metaclaw_core import yaml_io
from pathlib import Path

import pytest

from validation.spec_completeness import (
    audit_spec_completeness,
    verify_spec_completeness_audit,
    write_spec_completeness_audit,
)


HERE = Path(__file__).resolve().parent


def _base() -> dict:
    return yaml_io.loads(
        (HERE / "fixtures" / "hfss_near_field_explicit_grid.simir.json").read_text(
            encoding="utf-8"
        )
    )


def _mutate(name: str) -> dict:
    document = copy.deepcopy(_base())
    if name == "no_excitations":
        document["excitations"] = []
    elif name == "no_boundaries":
        document["boundaries"] = []
    elif name == "no_frequency":
        document["studies"][0].pop("frequency", None)
    elif name == "no_mesh":
        document["studies"][0].pop("mesh", None)
    elif name == "empty_targets":
        document["studies"][0]["target_nodes"] = []
    elif name == "empty_nodes":
        document["nodes"] = []
        document["studies"][0]["target_nodes"] = []
    elif name == "no_material_slots":
        document["nodes"][0]["material_slots"] = []
    elif name == "empty_em_properties":
        document["materials"][0]["domains"]["em"] = {}
    elif name == "unknown_output_quantity":
        document["studies"][0]["outputs"][0]["properties"]["quantity"] = "TBD"
    elif name == "ordinal_face_selection":
        document["boundaries"][0]["properties"] = {"face_index": 3}
    elif name == "placeholder_intent":
        document["metadata"]["intent"]["summary"] = "TODO choose a physical model"
    elif name == "no_source_refs":
        document["metadata"]["source_refs"] = []
    elif name == "no_adapter_policy":
        document.pop("adapter_policy", None)
    elif name == "coupled_without_multiphysics":
        document["studies"][0]["kind"] = "coupled_multiphysics"
    elif name == "unknown_material":
        document["nodes"][0]["material_slots"][0]["material_id"] = "missing"
    else:
        raise AssertionError(name)
    return document


def test_valid_fixture_is_complete_for_planning_but_does_not_authorize_execution() -> None:
    report = audit_spec_completeness(_base())
    assert report["terminal"] == "ready_for_planning"
    assert report["solver_execution_authorized"] is False
    assert report["scientific_result_verified"] is False


def test_spec_audit_is_exposed_by_validation_package() -> None:
    from validation import audit_spec_completeness as exported

    assert exported(_base())["terminal"] == "ready_for_planning"


@pytest.mark.parametrize(
    ("name", "terminal", "code"),
    [
        ("no_excitations", "insufficient_spec", "em_excitation_missing"),
        ("no_boundaries", "insufficient_spec", "em_boundary_conditions_missing"),
        ("no_frequency", "insufficient_spec", "study_frequency_missing"),
        ("no_mesh", "insufficient_spec", "mesh_policy_missing"),
        ("empty_targets", "insufficient_spec", "study_target_missing"),
        ("empty_nodes", "insufficient_spec", "scene_geometry_missing"),
        ("no_material_slots", "insufficient_spec", "target_material_assignment_missing"),
        ("empty_em_properties", "insufficient_spec", "em_constitutive_properties_missing"),
        ("unknown_output_quantity", "insufficient_spec", "placeholder_value_unresolved"),
        ("ordinal_face_selection", "insufficient_spec", "ordinal_entity_selection_ambiguous"),
        ("placeholder_intent", "insufficient_spec", "placeholder_value_unresolved"),
        ("no_source_refs", "insufficient_spec", "source_provenance_missing"),
        ("no_adapter_policy", "ready_for_planning", "solver_target_not_pinned"),
        ("coupled_without_multiphysics", "insufficient_spec", "multiphysics_coupling_graph_missing"),
        ("unknown_material", "invalid_ir", None),
    ],
)
def test_l5_gold_mutations(name: str, terminal: str, code: str | None) -> None:
    report = audit_spec_completeness(_mutate(name))
    assert report["terminal"] == terminal, (name, report)
    if code:
        assert code in {item["code"] for item in report["findings"]}, (name, report)


def test_insufficient_spec_is_a_successful_abstention() -> None:
    report = audit_spec_completeness(_mutate("no_excitations"))
    assert report["success"] is True
    assert report["abstained"] is True
    assert report["claims"] == ["specification_incomplete"]


def test_audit_hash_is_deterministic() -> None:
    assert audit_spec_completeness(_base())["source_sha256"] == audit_spec_completeness(_base())["source_sha256"]


def test_retained_audit_replays_and_detects_source_change(tmp_path) -> None:
    retained = write_spec_completeness_audit(tmp_path / "audit.yaml", _base())
    audit = yaml_io.loads((tmp_path / "audit.yaml").read_text(encoding="utf-8"))
    assert retained["artifact"]["size_bytes"] > 0
    assert verify_spec_completeness_audit(audit, _base())["success"] is True

    changed = _base()
    changed["metadata"]["intent"]["summary"] = "A different, still complete intent"
    verification = verify_spec_completeness_audit(audit, changed)
    assert verification["success"] is False
    assert "audit_replay_mismatch" in verification["errors"]
