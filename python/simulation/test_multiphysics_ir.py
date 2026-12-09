from __future__ import annotations

import copy
import json
from metaclaw_core import yaml_io
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from canonical_validator import validate_canonical  # noqa: E402
from modules.comsol_integration import resolve_field_exports  # noqa: E402
from multiphysics_ir import (  # noqa: E402
    COUPLING_TEMPLATES,
    CouplingTemplateUnavailable,
    build_multiphysics_problem,
    migrate_multiphysics_problem,
    select_coupling_template,
    validate_multiphysics_problem,
)
from simir.validate import validate_simir  # noqa: E402


def _problem(template_id: str = "joule_heat_thermal_expansion") -> dict:
    return build_multiphysics_problem(
        problem_id="thermal_actuator",
        template_id=template_id,
        geometry={
            "dimension": 3,
            "objects": [
                {
                    "id": "actuator",
                    "kind": "block",
                    "size": {"value": [1.0, 0.2, 0.05], "unit": "mm"},
                }
            ],
        },
        materials=[
            {
                "id": "polysilicon",
                "properties": {
                    "electrical_conductivity": {"value": 1.0e5, "unit": "S/m"},
                    "thermal_conductivity": {"value": 34.0, "unit": "W/(m*K)"},
                    "youngs_modulus": {"value": 160.0e9, "unit": "Pa"},
                },
            }
        ],
        parameters={"source_voltage": {"value": 2.0, "unit": "V"}},
    )


def _minimal_canonical() -> dict:
    return {
        "schema_version": "1.0.0",
        "physics_domain": "rf",
        "unit_cell": {"width_mm": 1.0, "height_mm": 1.0},
        "layers": [
            {
                "name": "substrate",
                "role": "dielectric",
                "material": "FR4",
                "thickness_mm": 0.1,
                "eps_r": 4.4,
            }
        ],
        "frequency": {"center_ghz": 1.0},
        "outputs": ["S11"],
    }


def test_template_selection_prefers_rf_and_uses_joule_fallback() -> None:
    primary = select_coupling_template(["RF", "HEATTRANSFER", "STRUCTURALMECHANICS"])
    assert primary["id"] == "rf_heat_thermal_expansion"
    assert primary["selection"]["fallback_used"] is False

    fallback = select_coupling_template(["ACDC", "HEATTRANSFER", "STRUCTURALMECHANICS"])
    assert fallback["id"] == "joule_heat_thermal_expansion"
    assert fallback["selection"]["fallback_used"] is True

    nearfield = select_coupling_template(["RF"], preferred="rf_nearfield_probe")
    assert nearfield["id"] == "rf_nearfield_probe"
    assert nearfield["selection"]["fallback_used"] is False


def test_template_selection_rejects_unlicensed_coupling() -> None:
    with pytest.raises(CouplingTemplateUnavailable, match="missing"):
        select_coupling_template(["HEATTRANSFER"])


def test_problem_builder_and_cross_reference_validation() -> None:
    problem = _problem()
    assert validate_multiphysics_problem(problem) == []

    broken = copy.deepcopy(problem)
    broken["coupling_edges"][0]["source"] = "unknown_physics"
    errors = validate_multiphysics_problem(broken)
    assert any("unknown node" in error for error in errors)


def test_single_physics_nearfield_problem_requires_no_fake_coupling_edge() -> None:
    nearfield = build_multiphysics_problem(
        problem_id="nearfield_probe",
        template_id="rf_nearfield_probe",
        geometry={"dimension": 3, "objects": [{"id": "probe", "kind": "selection"}]},
        materials=[{"id": "template_materials", "properties": {}}],
    )

    assert nearfield["coupling_edges"] == []
    assert validate_multiphysics_problem(nearfield) == []
    canonical = _minimal_canonical()
    canonical["multiphysics"] = nearfield
    assert validate_canonical(canonical) == []


def test_comsol_nearfield_skill_embeds_a_valid_portable_problem() -> None:
    profile_path = HERE / "skills" / "comsol_nearfield.yaml"
    profile = yaml_io.loads(profile_path.read_text(encoding="utf-8"))
    problem = profile["defaults"]["multiphysics_problem"]

    assert profile["engine"] == "comsol"
    assert profile["defaults"]["export_fields"] is True
    assert validate_multiphysics_problem(problem) == []
    assert {item["name"] for item in problem["requested_fields"]} == {
        "electric_field",
        "magnetic_field",
    }
    assert {
        item["comsol_interface_tag"] for item in problem["requested_fields"]
    } == {"emw"}
    assert "template_path" not in profile["defaults"]
    assert profile["observable_contract"]["spatial_sampling"] == (
        "all_vertices_of_configured_component_mesh"
    )
    assert profile["observable_contract"]["continuous_domain_maximum_claimed"] is False
    assert profile["observable_contract"]["coordinate_unit_binding_verified"] is False
    assert profile["observable_contract"]["field_unit_binding_verified"] is False
    assert profile["observable_contract"]["scientific_semantics_verified"] is False


def test_single_physics_nearfield_problem_is_valid_in_full_simir_schema() -> None:
    profile_path = HERE / "skills" / "comsol_nearfield.yaml"
    problem = yaml_io.loads(profile_path.read_text(encoding="utf-8"))["defaults"][
        "multiphysics_problem"
    ]
    fixture_path = (
        REPO_ROOT / "src" / "agents" / "ir" / "fixtures" / "object_patch.simir.json"
    )
    simir = json.loads(fixture_path.read_text(encoding="utf-8"))
    simir["multiphysics"] = problem

    assert problem["coupling_edges"] == []
    assert validate_simir(simir) == []

    invalid_multinode = copy.deepcopy(simir)
    second_node = copy.deepcopy(problem["physics_nodes"][0])
    second_node["id"] = "rf_secondary"
    invalid_multinode["multiphysics"]["physics_nodes"].append(second_node)
    errors = validate_simir(invalid_multinode)
    assert any("multiphysics.coupling_edges" in error for error in errors)


def test_nearfield_field_exports_accept_a_reviewed_rf_interface_tag() -> None:
    fields = resolve_field_exports(
        {
            "requested_fields": [
                {
                    "name": "electric_field",
                    "unit": "V/m",
                    "comsol_interface_tag": "emw2",
                },
                {
                    "name": "magnetic_field",
                    "unit": "A/m",
                    "comsol_interface_tag": "emw2",
                },
            ]
        }
    )

    assert [field["expression"] for field in fields] == [
        "emw2.Ex",
        "emw2.Ey",
        "emw2.Ez",
        "emw2.Hx",
        "emw2.Hy",
        "emw2.Hz",
    ]
    with pytest.raises(ValueError, match="invalid comsol_interface_tag"):
        resolve_field_exports(
            {
                "requested_fields": [
                    {
                        "name": "electric_field",
                        "unit": "V/m",
                        "comsol_interface_tag": "emw;System.exit(1)",
                    }
                ]
            }
        )


def test_legacy_problem_migration_is_non_mutating() -> None:
    current = _problem()
    legacy = copy.deepcopy(current)
    legacy.pop("schema_name")
    legacy["schema_version"] = "0.1"
    legacy["template_id"] = legacy.pop("template")["id"]
    legacy["physics"] = legacy.pop("physics_nodes")
    legacy["couplings"] = legacy.pop("coupling_edges")
    original = copy.deepcopy(legacy)

    migrated = migrate_multiphysics_problem(legacy)

    assert legacy == original
    assert migrated["schema_version"] == "1.0"
    assert migrated["template"]["id"] == "joule_heat_thermal_expansion"
    assert validate_multiphysics_problem(migrated) == []


def test_canonical_multiphysics_extension_is_optional_and_validated() -> None:
    legacy = _minimal_canonical()
    assert validate_canonical(legacy) == []

    extended = copy.deepcopy(legacy)
    extended["multiphysics"] = _problem()
    assert validate_canonical(extended) == []

    extended["multiphysics"]["schema_version"] = "9.9"
    assert any("schema_version" in error for error in validate_canonical(extended))


def test_every_registry_requested_field_has_a_comsol_export_expression() -> None:
    for template_id, template in COUPLING_TEMPLATES.items():
        fields = resolve_field_exports({"requested_fields": template["requested_fields"]})
        assert fields, template_id
        assert all(item["expression"] and item["unit"] for item in fields), template_id
