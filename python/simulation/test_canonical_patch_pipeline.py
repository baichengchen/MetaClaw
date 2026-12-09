"""Patch projection/export contracts; only inert injected preparation stubs."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from metaclaw_core.canonical_patch import DEFAULTS, build_rectangular_patch
from simulation.canonical_project_pipeline import preview_tool, recompile, compile_canonical, export_package, read_json
from simulation.canonical_hfss_patch import default_options, project_patch_canonical, CONDUCTOR_MODEL
from simulation.canonical_hfss_projection import validate_canonical_v1
from simulation.adapters.hfss_adapter import _lumped_port_spec, _node_bounds, _hfss_mesh_policy_recommendations
from simulation.adapters.hfss_construction.boundaries import plan_boundaries


def package(**changes):
    return preview_tool({"tool": "patch.create_design", "parameters": {**DEFAULTS, **changes}})


def test_closed_patch_tool_and_schema_do_not_fall_back_to_hex_or_frozen_patch():
    result = package()
    validate_canonical_v1(result["canonical"], capability_checks=False)
    assert result["generation"]["parameters"] == DEFAULTS
    assert result["generation"]["tool"] == "patch.create_design"
    assert result["generation"]["geometry_nodes"] == 6
    assert result["native_launches"] == 0 and result["analyze_calls"] == 0
    assert result["assessment"]["compatible"] is True
    simir = result["simir"]
    assert simir["metadata"]["procedural_generation"]["family"] == "printed_patch"
    assert "canonical_design" not in simir["metadata"]
    assert "canonical_periodic_projection" not in simir["metadata"]
    assert not any(x["kind"] == "floquet_port" for x in simir["excitations"])
    assert not any(x["kind"] == "periodic" for x in simir["boundaries"])
    assert compile_canonical(result["canonical"], result["adapter_options"])["simir"] == simir
    for bad in ({"tool": "arbitrary", "parameters": DEFAULTS}, {"tool": "patch.create_design", "parameters": {}},
                {"tool": "patch.create_design", "parameters": {**DEFAULTS, "shell": "anything"}}):
        with pytest.raises(ValueError):
            preview_tool(bad)


@pytest.mark.parametrize("literal", ["1e-999", "-1e-999", "1e999", "-1e999", "NaN", "Infinity", "-Infinity"])
def test_raw_numeric_read_boundary_refuses_nonfinite_and_nonzero_underflow(tmp_path, literal):
    text = json.dumps({"tool": "patch.create_design", "parameters": DEFAULTS}).replace('"substrate_loss_tangent": 0.005', '"substrate_loss_tangent": '+literal)
    path = tmp_path / "request.json"; path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


def test_raw_zero_is_valid_but_unknown_quantity_strings_and_duplicates_are_not(tmp_path):
    text = json.dumps({"tool": "patch.create_design", "parameters": DEFAULTS})
    path = tmp_path / "request.json"
    path.write_text(text.replace('"substrate_loss_tangent": 0.005', '"substrate_loss_tangent": 0e-999'), encoding="utf-8")
    request = read_json(path)
    assert request["parameters"]["substrate_loss_tangent"] == 0
    assert request["parameters"]["frequency_ghz"] == 60
    assert preview_tool(request)["facts"]["materials"]["substrate"]["additional_loss_tangent"] == 0
    path.write_text(text.replace('"substrate_loss_tangent": 0.005', '"substrate_loss_tangent": "0furlong"'), encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        preview_tool(read_json(path))
    path.write_text('{"tool":"patch.create_design","tool":"other","parameters":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        read_json(path)


def test_projected_boxes_port_and_single_radiation_region_equal_the_actual_canonical_facts():
    result = package()
    simir, geometry = result["simir"], result["facts"]["geometry"]
    nodes = {n["id"]: n for n in simir["nodes"]}
    frames = {f["id"]: f for f in simir["frames"]}
    assert {n["id"] for n in simir["nodes"] if n["kind"] == "object"} == {"substrate", "ground", "patch", "feed"}
    assert "AirDomain" not in nodes  # Created once by the existing padded-region helper.
    for solid in geometry["solids"]:
        bounds = _node_bounds(nodes[solid["name"]], frames, simir)
        assert bounds[0] + bounds[1] == pytest.approx(solid["bounds_mm"], abs=1e-12)
    port = _lumped_port_spec(simir["excitations"][0], simir)
    assert port["signal_node"] == geometry["port"]["signal"] == "feed"
    assert port["reference_node"] == geometry["port"]["reference"] == "ground"
    assert port["integration_line"][0] == geometry["port"]["integration_line_mm"][0]
    assert port["integration_line"][1] == geometry["port"]["integration_line_mm"][1]
    assert nodes["P1Sheet"]["geometry"]["parameters"]["size"] == [.1, .2]  # Native ZX=(Z,X).
    native_port_bounds = _node_bounds(nodes["P1Sheet"], frames, simir)
    points = geometry["port"]["vertices_mm"]
    assert native_port_bounds[0] + native_port_bounds[1] == pytest.approx(
        [min(p[i] for p in points) for i in range(3)] + [max(p[i] for p in points) for i in range(3)], abs=1e-12)
    observed = {"model_units": "mm", "objects": [{"name": s["name"], "node_id": s["name"], "bounds": s["bounds_mm"]} for s in geometry["solids"]]}
    boundary = plan_boundaries(simir, observed)["boundaries"][0]
    assert boundary["route"] == "surrounding_radiation_region"
    assert boundary["required_bounds"] == pytest.approx(geometry["air_region"]["bounds_mm"], abs=1e-12)
    projection = simir["metadata"]["canonical_patch_projection"]
    assert projection["canonical_domain_bounds_mm"] == geometry["air_region"]["bounds_mm"]
    assert projection["native_domain_material"]["canonical_properties"] == result["facts"]["materials"]["air"]
    assert projection["native_domain_material"]["material_id"] == "Air"
    assert projection["native_domain_material"]["native_name"] == "air"
    assert projection["native_domain_material"]["binding"] == "source_bound_project_material_definition"
    assert projection["native_domain_material"]["independent_native_constitutive_readback_required"] is True
    assert projection["material_policy"]["representation"] == CONDUCTOR_MODEL
    assert projection["material_policy"]["metal_solve_inside"] is False
    assert projection["material_policy"]["perfect_electric_conductor"] is False
    assert _hfss_mesh_policy_recommendations(simir) == []
    assert all(op["max_cell_size"]["value"] <= .009 for op in simir["studies"][0]["mesh"]["local_refinements"] if op["target"] != "substrate")


def test_materials_and_sweep_are_bound_to_canonical_values_not_labels():
    result = package(substrate_eps_r=3.4, substrate_loss_tangent=.008, metal_conductivity_s_m=4.8e7, frequency_ghz=61.)
    assert result["facts"]["materials"]["substrate"]["eps_r_real"] == 3.4
    assert result["facts"]["materials"]["metal"]["conductivity_s_m"] == 4.8e7
    assert result["facts"]["study"]["adaptive_frequency_ghz"] == 61
    assert result["simir"]["studies"][0]["sweeps"][0]["points"] == 21
    assert result["simir"]["studies"][0]["sweeps"][0]["save_fields"] is False
    assert result["simir"]["studies"][0]["solver_hints"]["hfss_solution_type"] == "Modal"


def test_exterior_material_survives_projection_with_the_boundary_native_identity():
    result = package()
    materials = {m["id"]: m for m in result["simir"]["materials"]}
    assert set(materials) == {"SubstrateMaterial", "MetalMaterial", "Air"}
    exterior = materials["Air"]
    assert exterior["backend_names"] == {"hfss": "air"}
    assert {key: value["value"] for key, value in exterior["domains"]["em"].items()} == {
        "relative_permittivity": 1., "relative_permeability": 1., "conductivity": 0., "loss_tangent": 0.}
    assert not any(slot.get("material_id") == "Air" for node in result["simir"]["nodes"] for slot in node["material_slots"])
    changed = deepcopy(result)
    changed["simir"]["materials"] = [m for m in changed["simir"]["materials"] if m["id"] != "Air"]
    with pytest.raises(ValueError):
        recompile(changed)


def test_modular_material_owner_constructs_and_reads_unused_project_air_definition():
    from simulation.adapters.hfss_construction import materials
    from simulation.test_hfss_construction_materials_setups import FakeHfss, FakeMaterial, backend as make_backend
    # Exercise the actual modular phase used by project_preparation, with the
    # existing inert HFSS/material manager double. No Desktop is instantiated.
    backend = make_backend.__wrapped__()
    simir = package()["simir"]
    simir["materials"] = [m for m in simir["materials"] if m["id"] == "Air"]
    simir["nodes"], simir["parameters"] = [], []
    hfss = FakeHfss()
    hfss.materials.entries["air"] = FakeMaterial(name="air")
    report = materials.apply(hfss, simir, backend, {})
    assert report["material_plan"]["unused_material_ids"] == ["Air"]
    assert report["native_definition_count"] == 1
    assert hfss.materials.entries["air"].update_count == 1
    record = report["material_definitions"]["Air"]
    assert record["native_name"] == "air"
    assert record["properties"] == {"permittivity": 1., "permeability": 1., "conductivity": 0., "dielectric_loss_tangent": 0.}
    assert record["native_constitutive_readback"]["verified"] is True
    assert record["native_constitutive_readback"]["cached_material_properties_used_as_evidence"] is False
    native_data = hfss.omaterial_manager.GetData
    def changed_native_definition(name):
        definition = native_data(name)
        definition[definition.index("permittivity:=") + 1] = 1.5
        return definition
    hfss.omaterial_manager.GetData = changed_native_definition
    with pytest.raises(RuntimeError, match="permittivity"):
        materials.apply(hfss, simir, backend, {})


@pytest.mark.parametrize("field", ["canonical", "simir", "facts", "adapter_options", "generation"])
def test_complete_bound_package_recompiles_before_any_export(field):
    result = package()
    result[field] = {}
    with pytest.raises(ValueError):
        recompile(result)


def test_all_copied_arguments_and_unsupported_native_options_refuse_drift():
    result = package()
    for name in DEFAULTS:
        changed = deepcopy(result)
        changed["generation"]["parameters"][name] += .001
        with pytest.raises(ValueError):
            recompile(changed)
    for name, value in (("renormalize", False), ("deembed", True), ("conductor_model", "PEC"), ("arbitrary", "executor")):
        options = default_options(); options[name] = value
        with pytest.raises(ValueError):
            project_patch_canonical(build_rectangular_patch(), options)


def test_explicit_export_reuses_shared_preparation_without_new_controller_or_analysis(tmp_path):
    root = tmp_path.resolve()
    target, native = root / "RectangularPatch.aedt", root / "native"
    accepted = package()
    calls = []
    def stage(simir_path, run_root, **kwargs):
        calls.append(("stage", json.loads(Path(simir_path).read_text(encoding="utf-8"))))
        Path(run_root).mkdir()
    def run(run_root, **kwargs):
        calls.append(("run", kwargs))
        path = Path(run_root) / "prepared.aedt"
        path.write_text("$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n", encoding="utf-8")
        return {"accepted": True, "status": "prepared_saved_reopened", "analyze_calls": 0,
                "native_reopened": True, "owned_desktop_released": True, "project_path": str(path)}
    # Explicit authority must reject before staging, file creation or injected runner use.
    with pytest.raises(ValueError, match="explicit"):
        export_package(accepted, target, native, stage_function=stage, run_function=run)
    assert calls == [] and not target.exists() and not native.exists()
    output = export_package(accepted, target, native, allow_native_prepare=True, stage_function=stage, run_function=run)
    assert calls[0] == ("stage", accepted["simir"])
    assert [c[0] for c in calls] == ["stage", "run"]
    assert output["analyze_calls"] == 0 and output["mesh_generation_calls"] == 0
    assert output["solve_requested"] is False and output["scientifically_qualified"] is False
    assert output["generation"]["parameters"] == DEFAULTS
    assert output["canonical_model_id"] == "RectangularMicrostripPatch"
    assert target.is_file()
    with pytest.raises(ValueError, match="New absolute"):
        export_package(accepted, target, native, allow_native_prepare=True, stage_function=stage, run_function=run)
