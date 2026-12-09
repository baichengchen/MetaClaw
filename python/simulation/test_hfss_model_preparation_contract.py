"""No-launch failure regressions for the model-only HFSS boundary."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest


_PATH = Path(__file__).parent / "adapters" / "hfss_construction" / "model_preparation_contract.py"
_SPEC = importlib.util.spec_from_file_location("model_preparation_contract", _PATH)
contract = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(contract)


def _materials():
    return {"conductive_pla": {"eps_r_real": 3.0, "mu_r": 1.0, "conductivity_s_m": 10.0,
                               "additional_dielectric_loss_tangent": 0.0, "solve_inside": True},
            "tpu": {"eps_r_real": None, "mu_r": None, "conductivity_s_m": None,
                    "additional_dielectric_loss_tangent": None, "solve_inside": True}}


def _base(kind, model_id):
    return {"schema": contract.SOURCE_SCHEMA, "model_id": model_id, "condition_id": "TEST",
            "model_kind": kind, "prototype_only": True, "qualified": False,
            "authorizations": copy.deepcopy(contract.AUTHORIZATIONS),
            "native_project_created": False, "native_solve_executed": False, "solver_dispatch_allowed": False,
            "materials": _materials(), "required_material_roles": ["conductive_pla"], "unresolved_material_roles": [],
            "background_material": {"name": "air", "eps_r_real": 1, "mu_r": 1, "conductivity_s_m": 0, "loss_tangent": 0},
            "units": {"length": "mm", "frequency": "GHz", "angle": "deg"},
            "time_convention": "exp(+j*omega*t)",
            "target": {"solver": "Ansys HFSS", "version": "2024.2", "operation": "prepare_save_reopen_only", "analyze_calls_required": 0}}


def periodic():
    spec = _base(contract.PERIODIC_KIND, "UC_TEST")
    lx, ly = 2.8, 2.8*3**.5
    modes = contract.expected_mode_roster(lx, ly)
    spec.update({"geometry": {"lx_mm": lx, "ly_mm": ly, "thickness_mm": 1,
                              "rectangular_vectors_mm": [[lx, 0, 0], [0, ly, 0]],
                              "expected_native_solid_count": 3, "volume_mm3": 5,
                              "bounds_mm": [[-lx/2, -ly/2, -.5], [lx/2, ly/2, .5]]},
                 "material_role": "conductive_pla", "asset_path": "C:/models/screen.step",
                 "boundaries": {"x": "paired translation, zero phase", "y": "paired translation, zero phase",
                                "z": "top and bottom Floquet ports; no ground backing"},
                 "ports": {"P1_z_mm": .5+contract.AIR_OFFSET_MM, "P2_z_mm": -.5-contract.AIR_OFFSET_MM,
                           "reference_planes_z_mm": {"P1": .5, "P2": -.5}, "deembed_distance_mm": contract.AIR_OFFSET_MM,
                           "renormalize_to_50ohm": False, "fundamental_basis": "fixed global X/Y E on both sides"},
                 "incident_columns": ["P1_X00", "P1_Y00", "P2_X00", "P2_Y00"],
                 "modes_per_port": modes, "retained_mode_count_per_port": len(modes),
                 "frequency": {"pilot_ghz": 81, "band_ghz": [77, 85], "step_ghz": .1, "extra_samples_ghz": [80.995]},
                 "mesh": {"local_screen_edge_maxima_mm": [1/12, 1/16, 1/24]}, "study": {"max_delta_s": .01},
                 "outputs": copy.deepcopy(contract.PERIODIC_OUTPUTS),
                 "required_controls": ["empty cell", "solid PEC", "exact lossy slab"]})
    return spec


def finite(*, tpu=False):
    spec = _base(contract.FINITE_KIND, "FINITE_TEST")
    guards = [{"instance_id": f"{location}_{level}", "component_id": f"{component}_{level}",
               "asset_path": f"C:/models/{component}_{level}.stl", "length_unit": "mm",
               "material_role": "conductive_pla", "expected_solid_count": 1,
               "source_print_bounds_mm": [[0, 0, 0], [1, 2, 3]],
               "transform_matrix4x4": copy.deepcopy(contract.IDENTITY)}
              for location, component in (("NE", "A"), ("SW", "A"), ("NW", "B"), ("SE", "B"))
              for level in ("LOWER", "UPPER")]
    dampers = []
    if tpu:
        spec["required_material_roles"].append("tpu")
        spec["unresolved_material_roles"].append("tpu")
        dampers.append({"component_id": "INSTALLED_TPU", "asset_path": "C:/models/tpu.stl", "length_unit": "mm",
                        "material_role": "tpu", "expected_solid_count": 4, "bounds_mm": [[0, 0, 0], [1, 1, 1]],
                        "volume_mm3": .4, "transform_matrix4x4": copy.deepcopy(contract.IDENTITY)})
    spec.update({"guard_instances": guards, "installed_damper_assets": dampers,
                 "print_bed_arrays_used_as_installed_geometry": False,
                 "excitations": contract.expected_finite_sources(),
                 "boundaries": {"periodic": False, "exterior": "PML preferred; converged Radiation alternative explicit",
                                "initial_air_padding_mm": contract.AIR_OFFSET_MM, "padding_sensitivity_multiplier": 1.5},
                 "frequency": {"pilot_ghz": 81, "optional_band_ghz": [77, 85], "optional_step_ghz": .1},
                 "study": {"adaptive_criterion": "MaxDeltaE", "target": .005, "minimum_passes": 2,
                           "minimum_converged_passes": 2, "maximum_passes": 12,
                           "native_resource_estimate_required_before_any_solve": True},
                 "numerical_requirements": {"screen_local_max_edge_ladder_mm": [.3, .2, .1],
                                            "silent_coarsening_or_formulation_substitution_allowed": False,
                                            "mesh_and_memory_preflight_before_solve": True,
                                            "stl_faceting_sensitivity_required": True},
                 "electromagnetic_interfaces": {"status": "unresolved_for_solve", "geometry_preparation_allowed": True,
                                                "selected_model": None, "implicit_fastener_rf_short_allowed": False,
                                                "automatic_unite_or_contact_choice_allowed": False},
                 "outputs": copy.deepcopy(contract.FINITE_OUTPUTS),
                 "interior_field_sampling": {"diagnostic_z_planes_mm": [20, 30, 40], "not_a_measured_propeller_plane": True,
                                             "regions": [{"id": f"rotor{i}", "cartesian_bounds_mm": [[0, 0, 20], [1, 1, 40]],
                                                          "grid_step_mm": [1, 1, 10], "post_export_xy_mask": {"kind": "disk"}}
                                                         for i in range(4)]}})
    return spec


def compile_spec(spec):
    return contract.compile_model_spec(spec, source_path="C:/models/MODEL_SPEC.json")


@pytest.mark.parametrize("factory", [periodic, finite])
def test_deterministic_compilation_retains_complete_original_without_native_claims(factory):
    source = factory()
    before = copy.deepcopy(source)
    canonical = compile_spec(source)
    assert source == before
    assert canonical == compile_spec(source)
    contract.validate_preparation_contract(canonical)
    assert canonical["original_spec"] == source
    assert canonical["analyze_calls_allowed"] == 0
    assert canonical["readiness"]["geometry_preparation_allowed"]
    assert not any(canonical["readiness"][field] for field in ("setup_ready", "native_created", "solve_ready", "solved", "converged"))
    assert canonical["qualified"] is False


def test_pending_unused_tpu_does_not_block_periodic_conductive_pla():
    canonical = compile_spec(periodic())
    assert "tpu" not in canonical["materials"]
    assert canonical["readiness"]["material_ready"]


def test_pending_tpu_is_nonmodel_role_and_finite_interfaces_remain_pending():
    canonical = compile_spec(finite(tpu=True))
    tpu = canonical["geometry_assets"][-1]
    assert tpu["material_role"] == "tpu"
    assert tpu["model"] is False
    assert tpu["draft_material_role"] == "tpu"
    assert not canonical["readiness"]["material_ready"]
    assert canonical["finite"]["electromagnetic_interfaces"]["selected_model"] is None
    assert canonical["finite"]["open_exterior"]["native_boundary_type"] == "Radiation"
    assert canonical["finite"]["open_exterior"]["pml_equivalence_claimed"] is False


@pytest.mark.parametrize("unit", [None, "m", "cm", "inch"])
def test_missing_or_wrong_stl_units_reject(unit):
    spec = finite()
    spec["guard_instances"][0]["length_unit"] = unit
    with pytest.raises(contract.PreparationContractError, match="length_unit=mm"):
        compile_spec(spec)


@pytest.mark.parametrize("mutation", ["shape", "scale", "reflection", "nan", "homogeneous"])
def test_bad_rigid_transform_rejects(mutation):
    spec = finite()
    matrix = spec["guard_instances"][0]["transform_matrix4x4"]
    if mutation == "shape":
        matrix.pop()
    elif mutation == "scale":
        matrix[0][0] = 2
    elif mutation == "reflection":
        matrix[0][0] = -1
    elif mutation == "nan":
        matrix[1][3] = float("nan")
    else:
        matrix[3][0] = 1
    with pytest.raises(contract.PreparationContractError, match="transform"):
        compile_spec(spec)


def test_upper_rx180_and_placement_applied_once_for_expected_bounds():
    matrix = [[1, 0, 0, 100], [0, -1, 0, 200], [0, 0, -1, 50], [0, 0, 0, 1]]
    assert contract.transformed_bounds([[0, 1, 2], [3, 4, 5]], matrix) == [[100, 196, 45], [103, 199, 48]]


def test_general_rotation_does_not_invent_exact_solid_bounds_from_bbox():
    c = 2**-.5
    matrix = [[c, -c, 0, 0], [c, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert contract.transformed_bounds([[0, 0, 0], [1, 1, 1]], matrix) is None


def test_installed_damper_transform_cannot_add_print_bed_spacing():
    spec = finite(tpu=True)
    spec["installed_damper_assets"][0]["transform_matrix4x4"][0][3] = 100
    with pytest.raises(contract.PreparationContractError, match="identity transform"):
        compile_spec(spec)


@pytest.mark.parametrize("mutation", ["truncate", "duplicate", "wrong_order", "wrong_index", "wrong_polarization", "wrong_forbidden"])
def test_truncated_duplicate_or_wrong_floquet_mode_roster_rejects(mutation):
    spec = periodic()
    modes = spec["modes_per_port"]
    if mutation == "truncate":
        modes.pop()
        spec["retained_mode_count_per_port"] -= 1
    elif mutation == "duplicate":
        modes[-1] = copy.deepcopy(modes[0])
    elif mutation == "wrong_order":
        modes[0], modes[1] = modes[1], modes[0]
    elif mutation == "wrong_index":
        modes[0]["m"] = 3
    elif mutation == "wrong_polarization":
        modes[0]["polarization"] = "X"
    else:
        modes[-1]["forbidden_for_ideal_00_input"] = not modes[-1]["forbidden_for_ideal_00_input"]
    with pytest.raises(contract.PreparationContractError, match="Floquet"):
        compile_spec(spec)


@pytest.mark.parametrize("mutation", ["ground", "basis", "reference", "50ohm", "source_order"])
def test_ground_backing_basis_reference_and_column_drift_reject(mutation):
    spec = periodic()
    if mutation == "ground":
        spec["boundaries"]["z"] = "PEC backing"
    elif mutation == "basis":
        spec["ports"]["fundamental_basis"] = "TE/TM arbitrary degenerate basis"
    elif mutation == "reference":
        spec["ports"]["reference_planes_z_mm"]["P2"] = .5
    elif mutation == "50ohm":
        spec["ports"]["renormalize_to_50ohm"] = True
    else:
        spec["incident_columns"].reverse()
    with pytest.raises(contract.PreparationContractError):
        compile_spec(spec)


@pytest.mark.parametrize("mutation", ["phase", "polarization", "amplitude", "independent", "count"])
def test_wrong_plane_wave_source_context_rejects(mutation):
    spec = finite()
    source = spec["excitations"][0]
    if mutation == "phase":
        source["phase_origin_mm"][0] = 1
    elif mutation == "polarization":
        source["electric_polarization"] = source["propagation_vector"]
    elif mutation == "amplitude":
        source["peak_electric_field_v_m"] = 2
    elif mutation == "independent":
        source["excite_independently"] = False
    else:
        spec["excitations"].pop()
    with pytest.raises(contract.PreparationContractError, match="source context"):
        compile_spec(spec)


@pytest.mark.parametrize("replacement", ["air", "conductive_pla", "pec"])
def test_tpu_role_substitution_rejects(replacement):
    spec = finite(tpu=True)
    spec["installed_damper_assets"][0]["material_role"] = replacement
    with pytest.raises(contract.PreparationContractError, match="material role"):
        compile_spec(spec)


def test_assigning_tpu_constants_without_explicit_new_contract_rejects():
    spec = finite(tpu=True)
    spec["materials"]["tpu"]["eps_r_real"] = 1
    with pytest.raises(contract.PreparationContractError, match="TPU"):
        compile_spec(spec)


@pytest.mark.parametrize("quantity", ["GainTotal", "RealizedGainTotal", "S21", "Mag_E", "Ez only"])
def test_gain_s21_or_scalar_substituted_for_scattering_output_rejects(quantity):
    spec = finite()
    spec["outputs"][1] = quantity
    with pytest.raises(contract.PreparationContractError, match="RCS"):
        compile_spec(spec)


def test_compound_object_may_have_multiple_connected_solids():
    asset = compile_spec(periodic())["geometry_assets"][0]
    observation = {"objects": [{"name": "screen_compound", "type": "Solid", "connected_solid_count": 3,
                                "material_role": "conductive_pla", "model": True, "solve_inside": True}],
                   "inventory_delta": ["screen_compound"], "length_unit": "mm", "transform_application_count": 1,
                   "transform_matrix4x4": copy.deepcopy(contract.IDENTITY), "bounds_mm": asset["expected_bounds_mm"], "volume_mm3": 5}
    contract.validate_import_observation(asset, observation)


@pytest.mark.parametrize("mutation", ["sheet", "missing_solid", "extra_solid", "extra_object", "duplicate_mapping", "twice", "bounds", "volume"])
def test_invalid_import_readback_rejects(mutation):
    asset = compile_spec(periodic())["geometry_assets"][0]
    observation = {"objects": [{"name": "screen_compound", "type": "Solid", "connected_solid_count": 3,
                                "material_role": "conductive_pla", "model": True, "solve_inside": True}],
                   "inventory_delta": ["screen_compound"], "length_unit": "mm", "transform_application_count": 1,
                   "transform_matrix4x4": copy.deepcopy(contract.IDENTITY), "bounds_mm": copy.deepcopy(asset["expected_bounds_mm"]), "volume_mm3": 5}
    if mutation == "sheet":
        observation["objects"][0]["type"] = "Sheet"
    elif mutation == "missing_solid":
        observation["objects"][0]["connected_solid_count"] = 2
    elif mutation == "extra_solid":
        observation["objects"][0]["connected_solid_count"] = 4
    elif mutation == "extra_object":
        observation["inventory_delta"].append("unmapped")
    elif mutation == "duplicate_mapping":
        observation["objects"].append(copy.deepcopy(observation["objects"][0]))
    elif mutation == "twice":
        observation["transform_application_count"] = 2
    elif mutation == "bounds":
        observation["bounds_mm"][0][0] += .1
    else:
        observation["volume_mm3"] = 6
    with pytest.raises(contract.PreparationContractError):
        contract.validate_import_observation(asset, observation)


@pytest.mark.parametrize("name", ["Analyze", "oDesign.AnalyzeAll", "hfss.analyze_setup", "hfss.analyze_setup()",
                                  "hfss.analyze_from_zero", "Solve", "GenerateMesh"])
def test_accidental_analysis_on_prepare_only_request_is_refused(name):
    with pytest.raises(contract.PreparationContractError, match="forbidden"):
        contract.require_prepare_only_trace(["Import", {"method": name}])


def test_normal_model_trace_is_admitted_without_calling_native_api():
    contract.require_prepare_only_trace(["Import", "Move", "Rotate", "AssignMaterial", "AssignFloquetPort",
                                        "EditFloquetPort", "InsertSetup", "SaveAs", "CloseProject", "OpenProject"])


def test_canonical_mutation_cannot_hide_behind_retained_valid_source():
    canonical = compile_spec(finite(tpu=True))
    canonical["geometry_assets"][-1]["model"] = True
    with pytest.raises(contract.PreparationContractError, match="lowering differs"):
        contract.validate_preparation_contract(canonical)


def test_four_incident_columns_are_not_advertised_as_all_mode_matrix():
    canonical = compile_spec(periodic())
    periodic_model = canonical["periodic"]
    assert periodic_model["requested_incident_columns"] == 4
    assert periodic_model["entire_all_mode_incident_matrix"] is False
    assert periodic_model["native_rhs_reduction_proven"] is False
    assert periodic_model["outgoing_channels"] == 2*len(periodic_model["modes_per_port"])
    assert canonical["output_definitions"]["touchstone_full_network"] is False
    assert 80.995 in canonical["frequency"]["samples_ghz"]


def test_six_controls_have_explicit_geometry_and_no_native_execution_claims():
    controls = contract.compile_control_contracts(compile_spec(periodic()), compile_spec(finite()))
    assert len(controls) == 6
    assert len({control["model_id"] for control in controls}) == 6
    assert [control["control"]["kind"] for control in controls] == list(contract.CONTROL_KINDS)
    for control in controls:
        contract.validate_preparation_contract(control)
        assert control["geometry_assets"] == []
        assert control["analyze_calls_allowed"] == 0
        assert control["control"]["results_available"] is False
        assert control["qualified"] is False
        assert not control["readiness"]["solve_ready"]
    by_kind = {control["control"]["kind"]: control for control in controls}
    assert by_kind["periodic_empty"]["control_geometry"] == []
    assert by_kind["finite_empty"]["control_geometry"] == []
    assert by_kind["periodic_solid_pec"]["control_geometry"][0]["solve_inside"] is False
    assert by_kind["periodic_lossy_slab"]["control_geometry"][0]["material_role"] == "conductive_pla"
    assert by_kind["finite_pec_plate"]["control_geometry"][0]["size_mm"] == [10, 10, .1]
    assert by_kind["finite_pec_sphere"]["control_geometry"][0]["radius_mm"] == 1
    assert "control_exterior_bounds_mm" in by_kind["finite_empty"]["finite"]


def test_control_dimensions_and_reference_thresholds_cannot_change_silently():
    baseline = compile_spec(periodic())
    controls = contract.compile_control_contracts(baseline, compile_spec(finite()))
    assert controls[0]["validation_plan"]["empty_raw_s21_s12_reference"] == "exp(-j*k0*1mm)"
    assert controls[0]["validation_plan"]["forbidden_channel_power_max"] == 1e-4
    assert controls[0]["validation_plan"]["four_incident_column_passivity_max_eigenvalue"] == 1.02
    plate = controls[-2]
    plate["control_geometry"][0]["size_mm"][0] = 1
    with pytest.raises(contract.PreparationContractError, match="lowering differs"):
        contract.validate_preparation_contract(plate)


def test_control_same_compile_api_and_structural_handoff_are_explicit():
    control = contract.compile_model_spec(finite(), source_path="C:/models/MODEL_SPEC.json", control_kind="finite_pec_sphere")
    contract.validate_preparation_contract(control)
    assert "printed anisotropic stiffness tensor" in control["structural_handoff"]["required_inputs"]
    assert "Poisson ratio" in control["structural_handoff"]["required_inputs"]
    assert control["structural_handoff"]["results_available"] is False


def test_tpu_native_draft_cannot_be_model_air():
    asset = compile_spec(finite(tpu=True))["geometry_assets"][-1]
    observation = {"objects": [{"name": "tpu_draft", "type": "Solid", "connected_solid_count": 4,
                                "material_role": "air", "model": True, "solve_inside": False}],
                   "inventory_delta": ["tpu_draft"], "length_unit": "mm", "transform_application_count": 1,
                   "transform_matrix4x4": copy.deepcopy(contract.IDENTITY), "bounds_mm": asset["expected_bounds_mm"], "volume_mm3": .4}
    with pytest.raises(contract.PreparationContractError, match="material role"):
        contract.validate_import_observation(asset, observation)


def test_shared_dmp00_dmp01_geometry_does_not_collapse_distinct_em_roles():
    dmp01 = finite(tpu=True)
    dmp01["condition_id"] = "DMP01"
    compile_spec(dmp01)
    dmp01["installed_damper_assets"][0]["material_role"] = "conductive_pla"
    dmp01["required_material_roles"] = ["conductive_pla"]
    dmp01["unresolved_material_roles"] = []
    with pytest.raises(contract.PreparationContractError, match="declared TPU role"):
        compile_spec(dmp01)


def test_rigid_cpla_control_cannot_be_relabelled_tpu():
    spec = finite(tpu=True)
    spec["condition_id"] = "DMP00"
    with pytest.raises(contract.PreparationContractError, match="rigid control"):
        compile_spec(spec)
