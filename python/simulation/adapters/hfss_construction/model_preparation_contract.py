"""Deterministic admission for explicitly model-only HFSS preparation.

This module imports no native API and never launches or solves a model. The
MetaHawk documents are geometry/study sources, not executable SimIR. Their
complete original content is retained beside a typed, versioned preparation
contract consumed by the active HFSS adapter. Native creation and independent
reopening remain separate evidence gates.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping


SOURCE_SCHEMA = "metahawk.hfss_model_preparation/1"
SCHEMA = "metaclaw.hfss_model_preparation/1"
CAMPAIGN_SCHEMA = "metaclaw.hfss_model_preparation_campaign/1"
PERIODIC_KIND = "two_sided_unbacked_periodic_screen"
FINITE_KIND = "finite_four_rotor_guard_static_scattering"
AUTHORIZATIONS = {"fabricate": False, "mount": False, "powered_spin": False,
                  "fly": False, "rf_effectiveness_claim": False}
C_MM_GHZ = 299.792458
AIR_OFFSET_MM = C_MM_GHZ / 81 / 2
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
MATERIAL_FIELDS = ("eps_r_real", "mu_r", "conductivity_s_m",
                   "additional_dielectric_loss_tangent")
PERIODIC_OUTPUTS = ["complex fundamental 4x4", "all outgoing mode conversion columns",
                    "total propagating R/T", "volume and residual absorption", "independent E/H flux"]
FINITE_OUTPUTS = ["complex scattered E/H", "co/cross monostatic RCS per incident direction",
                  "optional bistatic RCS grid", "material absorption", "normalized interior total E/H"]
CONTROL_KINDS = ("periodic_empty", "periodic_solid_pec", "periodic_lossy_slab",
                 "finite_empty", "finite_pec_plate", "finite_pec_sphere")
PERIODIC_VALIDATION = {
    "controls_prepared_only": True, "thresholds_frozen_before_execution": True,
    "empty_reflection_amplitude_max": .01, "empty_cross_polarization_amplitude_max": .01,
    "empty_raw_s21_s12_reference": "exp(-j*k0*1mm)", "empty_complex_error_max": .01,
    "solid_pec_transmission_power_max": 1e-6, "solid_pec_reflection_power_error_max": .01,
    "exact_lossy_slab_complex_error_max": .01, "aggregate_unexpected_incoming_amplitude_max": .01,
    "modal_independent_flux_closure_max": .01, "consecutive_mesh_refinement_comparisons": 2,
    "complex_s_refinement_change_max": .01, "power_rt_refinement_change_max": .01,
    "air_offset_sensitivity_multiplier": 1.5, "mode_radial_cutoff_sensitivity_multiplier": 1.25,
    "reciprocity_error_max": .01, "z_symmetry_error_max": .01, "forbidden_channel_power_max": 1e-4,
    "four_incident_column_passivity_max_eigenvalue": 1.02,
    "physical_or_fabrication_qualification": False,
}


class PreparationContractError(ValueError):
    """A source or observation does not satisfy the preparation contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PreparationContractError(message)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    _require(not isinstance(value, bool) and isinstance(value, (int, float))
             and math.isfinite(value), f"{name} must be finite numeric data")
    _require(not positive or value > 0, f"{name} must be positive")
    return float(value)


def _close(a: Any, b: Any, *, tolerance: float = 1e-9) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
                and len(a) == len(b) and all(_close(x, y, tolerance=tolerance) for x, y in zip(a, b)))
    return (not isinstance(a, bool) and not isinstance(b, bool) and
            isinstance(a, (int, float)) and isinstance(b, (int, float)) and
            math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tolerance)


def _identifier(value: Any, name: str) -> str:
    _require(isinstance(value, str) and value and value == value.strip()
             and all(c.isalnum() or c in "_-" for c in value), f"{name} must be a safe identifier")
    return value


def _absolute_asset(value: Any) -> str:
    _require(isinstance(value, str) and bool(value), "asset path must be explicit")
    _require((Path(value).is_absolute() or PureWindowsPath(value).is_absolute())
             and ".." not in PureWindowsPath(value).parts, "asset path must be absolute without traversal")
    return value


def validate_rigid_transform(value: Any) -> list[list[float]]:
    """Require a finite proper rigid 4x4 transform; reflections/scaling reject."""
    _require(isinstance(value, list) and len(value) == 4 and
             all(isinstance(row, list) and len(row) == 4 for row in value),
             "transform must be an explicit 4x4 matrix")
    matrix = [[_number(v, "transform") for v in row] for row in value]
    _require(_close(matrix[3], [0, 0, 0, 1], tolerance=1e-10), "transform last row must be homogeneous")
    r = [row[:3] for row in matrix[:3]]
    for i, j in itertools.product(range(3), repeat=2):
        _require(abs(sum(r[k][i]*r[k][j] for k in range(3)) - (1 if i == j else 0)) <= 1e-8,
                 "transform rotation must be orthogonal without scaling")
    det = (r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])
           - r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])
           + r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0]))
    _require(abs(det-1) <= 1e-8, "transform must be a proper rotation, not a reflection")
    return matrix


def _bounds(value: Any) -> list[list[float]]:
    _require(isinstance(value, list) and len(value) == 2 and
             all(isinstance(row, list) and len(row) == 3 for row in value),
             "bounds must have explicit lower and upper XYZ corners")
    result = [[_number(v, "bounds") for v in row] for row in value]
    _require(all(result[0][i] < result[1][i] for i in range(3)), "solid bounds must have positive extent")
    return result


def transformed_bounds(bounds: Any, matrix: Any) -> list[list[float]] | None:
    """Exact bbox translation for signed axis permutations, otherwise unknown.

    Transforming only source bounding-box corners is not an exact solid bbox
    for general rotations. Such a rotation retains its matrix but requires
    source-vertex native verification instead of invented expected bounds.
    """
    b, t = _bounds(bounds), validate_rigid_transform(matrix)
    if not all(sum(abs(abs(v)-1) <= 1e-8 for v in row[:3]) == 1 and
               sum(abs(v) > 1e-8 for v in row[:3]) == 1 for row in t[:3]):
        return None
    points = [[sum(t[i][j]*point[j] for j in range(3))+t[i][3] for i in range(3)]
              for point in itertools.product(*zip(*b))]
    return [[min(point[i] for point in points) for i in range(3)],
            [max(point[i] for point in points) for i in range(3)]]


def expected_mode_roster(lx_mm: float, ly_mm: float) -> list[dict[str, Any]]:
    """Independent rectangular-order rule: through 85 GHz plus <40 dB decay."""
    lx, ly = _number(lx_mm, "Lx", positive=True), _number(ly_mm, "Ly", positive=True)
    kmax = math.tau * 85 / C_MM_GHZ
    alpha_max = 40 * math.log(10) / (20 * AIR_OFFSET_MM)
    limit = math.hypot(kmax, alpha_max)
    mx, ny = (math.ceil(limit * length / math.tau) for length in (lx, ly))
    _require((2*mx+1)*(2*ny+1)*2 <= 20000, "modal roster exceeds bounded preparation policy")
    modes = []
    for m in range(-mx, mx+1):
        for n in range(-ny, ny+1):
            g = math.hypot(math.tau*m/lx, math.tau*n/ly)
            if g > limit + 1e-12:
                continue
            cutoff = C_MM_GHZ*g/math.tau
            for polarization in ("TE", "TM"):
                modes.append({"m": m, "n": n, "polarization": polarization,
                              "cutoff_ghz": cutoff, "propagating_at_81ghz": cutoff < 81,
                              "propagating_at_85ghz": cutoff < 85,
                              "forbidden_for_ideal_00_input": bool((m+n) % 2)})
    return sorted(modes, key=lambda mode: (mode["cutoff_ghz"], mode["m"], mode["n"], mode["polarization"]))


def _validate_modes(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    geometry = spec["geometry"]
    expected = expected_mode_roster(geometry["lx_mm"], geometry["ly_mm"])
    modes = spec.get("modes_per_port")
    _require(isinstance(modes, list) and len(modes) == len(expected)
             and spec.get("retained_mode_count_per_port") == len(expected),
             "truncated or extra Floquet orders in explicit modal roster")
    seen = set()
    for supplied, required in zip(modes, expected):
        _require(isinstance(supplied, dict), "Floquet mode must be a typed record")
        for index in ("m", "n"):
            _require(isinstance(supplied.get(index), int) and not isinstance(supplied[index], bool),
                     "Floquet m,n orders must be integers")
        key = (supplied["m"], supplied["n"], supplied.get("polarization"))
        _require(key not in seen, "duplicate Floquet order/polarization")
        seen.add(key)
        _require(key == (required["m"], required["n"], required["polarization"]),
                 "wrong Floquet order, polarization, or mode ordering")
        _require(_close(supplied.get("cutoff_ghz"), required["cutoff_ghz"], tolerance=1e-8),
                 "Floquet order cutoff does not match rectangular lattice")
        for field in ("propagating_at_81ghz", "propagating_at_85ghz", "forbidden_for_ideal_00_input"):
            _require(supplied.get(field) is required[field], f"Floquet {field} classification drifted")
    return copy.deepcopy(modes)


def expected_finite_sources() -> list[dict[str, Any]]:
    result = []
    for axis, label in enumerate("XYZ"):
        for sign, direction in ((-1, "MINUS"), (1, "PLUS")):
            for polarization in range(3):
                if polarization == axis:
                    continue
                k, e = [0, 0, 0], [0, 0, 0]
                k[axis], e[polarization] = sign, 1
                result.append({"id": f"K_{direction}_{label}_E_{'XYZ'[polarization]}",
                               "propagation_vector": k, "electric_polarization": e,
                               "peak_electric_field_v_m": 1, "phase_origin_mm": [0, 0, 0],
                               "excite_independently": True})
    return result


def _qualification(spec: Mapping[str, Any]) -> None:
    _require(spec.get("prototype_only") is True and spec.get("qualified") is False
             and spec.get("authorizations") == AUTHORIZATIONS,
             "prototype qualification and all false physical authorizations must be retained")


def _validate_materials(spec: Mapping[str, Any], catalog: Mapping[str, Any] | None) -> tuple[dict, list]:
    definitions = spec.get("materials", {})
    if catalog is not None:
        _require(definitions == catalog, "model material declarations differ from campaign requirements")
    roles = spec.get("required_material_roles")
    _require(isinstance(roles, list) and roles and len(roles) == len(set(roles))
             and all(role in {"conductive_pla", "tpu"} for role in roles), "required material roles are invalid")
    cpla = definitions.get("conductive_pla", {})
    _require([cpla.get(key) for key in MATERIAL_FIELDS] == [3.0, 1.0, 10.0, 0.0]
             and cpla.get("solve_inside") is True, "conductive PLA volumetric assumptions must be preserved")
    tpu = definitions.get("tpu", {})
    if "tpu" in roles:
        _require(all(tpu.get(key) is None for key in MATERIAL_FIELDS)
                 and tpu.get("solve_inside") is True, "unresolved TPU must not be substituted or silently assigned RF constants")
    air = spec.get("background_material", {})
    _require(air == {"name": "air", "eps_r_real": 1, "mu_r": 1,
                     "conductivity_s_m": 0, "loss_tangent": 0}, "air background properties must be explicit")
    pending = [role for role in roles if any(definitions[role].get(key) is None for key in MATERIAL_FIELDS)]
    _require(spec.get("unresolved_material_roles") == pending, "pending material role declaration drifted")
    materials = {role: {**copy.deepcopy(definitions[role]),
                        "readiness": "pending_rf_properties" if role in pending else "declared_assumptions",
                        "native_model_objects_allowed": role not in pending} for role in roles}
    materials["air"] = {**copy.deepcopy(air), "readiness": "specified"}
    return materials, pending


def _asset(record: Mapping[str, Any], *, asset_id: str, pending: list[str], installed: bool = False) -> dict:
    path = _absolute_asset(record.get("asset_path"))
    suffix = PureWindowsPath(path).suffix.lower()
    _require(suffix in {".step", ".stp", ".iges", ".igs", ".sat", ".stl"}, "unsupported geometry asset format")
    _require(record.get("length_unit") == "mm", "imported geometry requires explicit length_unit=mm")
    count = record.get("expected_solid_count")
    _require(isinstance(count, int) and not isinstance(count, bool) and count > 0,
             "expected connected-solid count must be a positive integer")
    transform = validate_rigid_transform(record.get("transform_matrix4x4"))
    if installed:
        _require(_close(transform, IDENTITY), "installed damper coordinates require identity transform")
    source_bounds = _bounds(record.get("source_print_bounds_mm", record.get("bounds_mm")))
    role = record.get("material_role")
    _require(role in {"conductive_pla", "tpu"}, "asset material role is unsupported")
    result = {"asset_id": _identifier(asset_id, "asset id"), "path": path,
              "format": suffix[1:], "length_unit": "mm", "material_role": role,
              "expected_connected_solids": count, "expected_native_object_count": None,
              "source_bounds_mm": source_bounds, "expected_bounds_mm": transformed_bounds(source_bounds, transform),
              "transform_matrix4x4": transform, "transform_application_count": 1,
              "coordinates_already_installed": installed, "native_type_required": "Solid",
              "bounds_tolerance_mm": 1e-4, "volume_relative_tolerance": 1e-4,
              "model": role not in pending, "solve_inside": True,
              "draft_material_role": role if role in pending else None,
              "repair_merge_decimate_seal_allowed": False}
    volume = record.get("volume_mm3")
    result["expected_volume_mm3"] = _number(volume, "solid volume", positive=True) if volume is not None else None
    result["source_triangle_count"] = record.get("source_triangle_count", record.get("triangle_count"))
    return result


def _frequency(spec: Mapping[str, Any]) -> dict:
    frequency = spec.get("frequency", {})
    _require(frequency.get("pilot_ghz") == 81, "pilot frequency must be 81 GHz")
    band = frequency.get("band_ghz", frequency.get("optional_band_ghz"))
    step = frequency.get("step_ghz", frequency.get("optional_step_ghz"))
    _require(band == [77, 85] and step == 0.1, "exploratory band must be 77-85 GHz at 0.1 GHz")
    extras = frequency.get("extra_samples_ghz", [])
    _require(isinstance(extras, list) and all(77 <= _number(v, "extra frequency") <= 85 for v in extras),
             "extra frequency samples must lie in the declared band")
    samples = sorted(set([round(77+i/10, 10) for i in range(81)] + extras))
    return {**copy.deepcopy(frequency), "samples_ghz": samples,
            "sweep_kind": "Discrete", "optional": "optional_band_ghz" in frequency,
            "avoid_exact_grazing_power_normalization": True}


def _mesh_ladder(value: Any) -> list[float]:
    _require(isinstance(value, list) and len(value) == 3, "three genuine local mesh levels are required")
    ladder = [_number(v, "local mesh edge", positive=True) for v in value]
    _require(ladder[2] < ladder[1] < ladder[0], "local mesh ladder must strictly refine")
    return ladder


def _periodic(spec: Mapping[str, Any], pending: list[str]) -> tuple[list, dict, dict]:
    geometry = spec.get("geometry", {})
    lx, ly = _number(geometry.get("lx_mm"), "Lx", positive=True), _number(geometry.get("ly_mm"), "Ly", positive=True)
    _require(_close(geometry.get("thickness_mm"), 1), "periodic screen must be 1 mm thick")
    _require(_close(geometry.get("rectangular_vectors_mm"), [[lx, 0, 0], [0, ly, 0]]),
             "lattice vectors must match the exact supplied rectangular cell")
    _require(spec.get("material_role") == "conductive_pla" and spec.get("required_material_roles") == ["conductive_pla"],
             "periodic screen must preserve its conductive-PLA role")
    _require(spec.get("boundaries") == {"x": "paired translation, zero phase",
                                        "y": "paired translation, zero phase",
                                        "z": "top and bottom Floquet ports; no ground backing"},
             "periodic screen must be unbacked with opposite-face zero-phase translations")
    ports = spec.get("ports", {})
    _require(ports.get("renormalize_to_50ohm") is False and
             ports.get("fundamental_basis") == "fixed global X/Y E on both sides", "Floquet normalization or basis mismatch")
    _require(_close(ports.get("P1_z_mm"), .5+AIR_OFFSET_MM)
             and _close(ports.get("P2_z_mm"), -.5-AIR_OFFSET_MM)
             and _close(ports.get("deembed_distance_mm"), AIR_OFFSET_MM)
             and ports.get("reference_planes_z_mm") == {"P1": .5, "P2": -.5},
             "Floquet deembedding/reference-plane mismatch")
    columns = ["P1_X00", "P1_Y00", "P2_X00", "P2_Y00"]
    _require(spec.get("incident_columns") == columns, "four exact fundamental input columns are required")
    modes = _validate_modes(spec)
    _require(spec.get("outputs") == PERIODIC_OUTPUTS, "periodic conversion/flux output contract drifted")
    _require(spec.get("required_controls") == ["empty cell", "solid PEC", "exact lossy slab"], "periodic controls are incomplete")
    ladder = _mesh_ladder(spec.get("mesh", {}).get("local_screen_edge_maxima_mm"))
    record = {"asset_path": spec.get("asset_path"), "length_unit": "mm", "material_role": "conductive_pla",
              "expected_solid_count": geometry.get("expected_native_solid_count"),
              "transform_matrix4x4": IDENTITY, "bounds_mm": geometry.get("bounds_mm"),
              "volume_mm3": geometry.get("volume_mm3")}
    assets = [_asset(record, asset_id="SCREEN", pending=pending)]
    periodic = {"lattice_vectors_mm": [[lx, 0, 0], [0, ly, 0]], "phase_degrees": [0, 0],
                "normal_incidence_representation": "UseScanAngle", "scan_theta_deg": 0, "scan_phi_deg": 0,
                "reverse_v": False, "unbacked": True, "ports": copy.deepcopy(ports),
                "port_propagation_vectors": {"P1": [0, 0, -1], "P2": [0, 0, 1]},
                "fundamental_basis": ports["fundamental_basis"], "basis_mapping_requires_native_readback": True,
                "incident_columns": columns, "modes_per_port": modes, "retained_mode_count_per_port": len(modes),
                "normalization": "power-wave/modal-impedance", "evanescent_amplitudes_convention": "separate field-amplitude coefficients; excluded from real-power sums",
                "power_sum_channels": "propagating real-power channels only", "local_mesh_ladder_mm": ladder,
                "requested_incident_columns": 4, "outgoing_channels": 2*len(modes),
                "complex_conversion_coefficient_count_per_frequency": 8*len(modes),
                "entire_all_mode_incident_matrix": False, "native_rhs_reduction_proven": False,
                "native_rhs_cost_upper_bound_per_frequency": 2*len(modes)}
    outputs = {"kind": "bounded_multimode_conversion", "incident_columns": columns,
               "complex_fundamental_shape": [4, 4], "outgoing_modes_each_port": copy.deepcopy(modes),
               "all_mode_incident_matrix": False, "touchstone_full_network": False,
               "include_cross_polarization": True, "include_forbidden_channel_diagnostics": True,
               "derived": ["total_propagating_R", "total_propagating_T", "volume_absorption", "residual_absorption",
                           "unexpected_incoming_amplitude", "independent_EH_power_flux"],
               "time_convention": "exp(+j*omega*t)"}
    return assets, periodic, outputs


def _finite(spec: Mapping[str, Any], pending: list[str]) -> tuple[list, dict, dict]:
    guards, dampers = spec.get("guard_instances"), spec.get("installed_damper_assets")
    _require(isinstance(guards, list) and len(guards) == 8 and isinstance(dampers, list),
             "finite model must retain all eight guard instances and installed damper assets")
    ids = [g.get("instance_id") for g in guards]
    _require(len(set(ids)) == 8 and set(ids) == {f"{location}_{level}" for location in ("NE", "NW", "SE", "SW")
                                               for level in ("LOWER", "UPPER")}, "finite guard placement roster drifted")
    _require(all(sum(g.get("component_id") == name for g in guards) == 2
                 for name in ("A_LOWER", "A_UPPER", "B_LOWER", "B_UPPER")), "finite guard component count drifted")
    _require(all(g.get("material_role") == "conductive_pla" for g in guards), "guard material role must remain conductive PLA")
    condition = spec.get("condition_id")
    tpu_conditions = {f"DMP{index:02d}" for index in range(1, 7)} | {f"CLD{index:02d}" for index in range(1, 7)} | {f"STB{index:02d}" for index in range(1, 6)}
    rigid_conditions = {"DMP00", "STB00", "STB06"}
    if condition in tpu_conditions:
        _require("tpu" in spec["required_material_roles"] and any(d.get("material_role") == "tpu" for d in dampers),
                 "this condition's declared TPU role must not be replaced by the rigid control")
    elif condition in rigid_conditions:
        _require(spec["required_material_roles"] == ["conductive_pla"] and
                 all(d.get("material_role") == "conductive_pla" for d in dampers),
                 "rigid control's conductive-PLA role must be preserved")
    _require(spec.get("print_bed_arrays_used_as_installed_geometry") is False, "print arrays cannot replace installed assemblies")
    assets = [_asset(g, asset_id=g["instance_id"], pending=pending) for g in guards]
    assets += [_asset(g, asset_id=g["component_id"], pending=pending, installed=True) for g in dampers]
    _require(len({a["asset_id"] for a in assets}) == len(assets), "duplicate geometry asset identity")
    _require(sorted({a["material_role"] for a in assets}) == sorted(spec["required_material_roles"]),
             "declared material roles do not match every assembly asset")
    sources = expected_finite_sources()
    _require(spec.get("excitations") == sources, "plane-wave source context, phase, polarization, or independent roster mismatch")
    boundary = spec.get("boundaries", {})
    _require(boundary.get("periodic") is False and
             boundary.get("exterior") == "PML preferred; converged Radiation alternative explicit"
             and _close(boundary.get("initial_air_padding_mm"), AIR_OFFSET_MM)
             and boundary.get("padding_sensitivity_multiplier") == 1.5, "finite open-exterior policy drifted")
    interfaces = spec.get("electromagnetic_interfaces", {})
    _require(interfaces.get("status") == "unresolved_for_solve" and
             interfaces.get("geometry_preparation_allowed") is True and interfaces.get("selected_model") is None
             and interfaces.get("implicit_fastener_rf_short_allowed") is False
             and interfaces.get("automatic_unite_or_contact_choice_allowed") is False,
             "electrical contact assumptions must remain explicitly pending")
    study = spec.get("study", {})
    _require(study.get("adaptive_criterion") == "MaxDeltaE" and study.get("target") == .005
             and [study.get(v) for v in ("minimum_passes", "minimum_converged_passes", "maximum_passes")] == [2, 2, 12]
             and study.get("native_resource_estimate_required_before_any_solve") is True,
             "zero-feed-port scattering requires native field convergence, 2/2/12 passes, and resource admission")
    numerics = spec.get("numerical_requirements", {})
    ladder = _mesh_ladder(numerics.get("screen_local_max_edge_ladder_mm"))
    _require(numerics.get("silent_coarsening_or_formulation_substitution_allowed") is False
             and numerics.get("mesh_and_memory_preflight_before_solve") is True
             and numerics.get("stl_faceting_sensitivity_required") is True,
             "finite faceting/resource/formulation requirements cannot be relaxed")
    _require(spec.get("outputs") == FINITE_OUTPUTS, "finite scattering outputs require RCS, not antenna gain or S21")
    sampling = spec.get("interior_field_sampling", {})
    _require(sampling.get("diagnostic_z_planes_mm") == [20, 30, 40]
             and sampling.get("not_a_measured_propeller_plane") is True, "diagnostic planes must retain their limited meaning")
    regions = sampling.get("regions", [])
    _require(len(regions) == 4 and len({r.get("id") for r in regions}) == 4, "four rotor sampling regions are required")
    for region in regions:
        _bounds(region.get("cartesian_bounds_mm"))
        _require(region.get("grid_step_mm") == [1, 1, 10]
                 and region.get("post_export_xy_mask", {}).get("kind") == "disk", "Cartesian field grid and post-export disk mask must be preserved")
    finite = {"sources": sources, "feed_ports": [], "open_exterior": {
                  "native_boundary_type": "Radiation", "alternative_to_preferred_pml": True,
                  "pml_equivalence_claimed": False, "initial_air_padding_mm": AIR_OFFSET_MM,
                  "padding_sensitivity_multiplier": 1.5, "required_before_rf_acceptance": True},
              "electromagnetic_interfaces": copy.deepcopy(interfaces), "local_mesh_ladder_mm": ladder,
              "numerical_requirements": copy.deepcopy(numerics), "interior_field_sampling": copy.deepcopy(sampling),
              "exclusions": copy.deepcopy(spec.get("exclusions", [])),
              "structural_followup": copy.deepcopy(spec.get("structural_followup", {}))}
    outputs = {"kind": "source_bound_finite_scattering", "sources": copy.deepcopy(sources),
               "scattered_components": [f"{part}({component})" for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
                                         for part in ("Re", "Im")],
               "total_interior_components": ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
               "phasor_e_magnitude": "ComplexMag_E", "rcs_linear_unit": "m^2",
               "rcs_dbsm_definition": "10*log10(sigma/(1m^2))", "rcs_wavelength_normalized_distinct": True,
               "monostatic": [{"source_id": source["id"], "observation_direction": [-v for v in source["propagation_vector"]],
                               "co_polarization_global": source["electric_polarization"]} for source in sources],
               "bistatic_optional": True, "sampling": copy.deepcopy(sampling),
               "derived": ["material_absorption", "normalized_total_interior_EH"],
               "finite_field_transfer_is_s21": False, "antenna_gain_fulfills_rcs": False,
               "time_convention": "exp(+j*omega*t)"}
    return assets, finite, outputs


def compile_model_spec(spec: Mapping[str, Any], *, source_path: str | Path,
                       material_requirements: Mapping[str, Any] | None = None,
                       control_kind: str | None = None) -> dict[str, Any]:
    """Compile one exact source into a model-only canonical input without I/O."""
    _require(isinstance(spec, Mapping) and spec.get("schema") == SOURCE_SCHEMA, "unsupported model specification schema")
    _qualification(spec)
    _require(spec.get("native_project_created") is False and spec.get("native_solve_executed") is False
             and spec.get("solver_dispatch_allowed") is False, "source must not claim native execution or enable solve dispatch")
    _require(spec.get("units") == {"length": "mm", "frequency": "GHz", "angle": "deg"}, "model units must explicitly be mm/GHz/deg")
    _require(spec.get("time_convention") == "exp(+j*omega*t)", "output phase convention mismatch")
    _require(spec.get("target") == {"solver": "Ansys HFSS", "version": "2024.2", "operation": "prepare_save_reopen_only",
                                   "analyze_calls_required": 0}, "only v242 prepare/save/reopen with zero Analyze is admitted")
    model_id = _identifier(spec.get("model_id"), "model_id")
    condition = _identifier(spec.get("condition_id"), "condition_id")
    materials, pending = _validate_materials(spec, material_requirements)
    kind = spec.get("model_kind")
    _require(kind in {PERIODIC_KIND, FINITE_KIND}, "unsupported HFSS preparation model kind")
    frequency = _frequency(spec)
    assets, model, outputs = _periodic(spec, pending) if kind == PERIODIC_KIND else _finite(spec, pending)
    blockers = [{"kind": "material_rf_properties", "role": role, "status": "pending"} for role in pending]
    if kind == FINITE_KIND:
        blockers += [{"kind": "electromagnetic_interfaces", "status": "pending", "selected_model": None},
                     {"kind": "native_mesh_memory_formulation_preflight", "status": "required_before_solve"}]
    canonical = {"schema": SCHEMA, "source_schema": SOURCE_SCHEMA, "source_path": str(source_path),
            "model_id": model_id, "condition_id": condition, "model_kind": kind,
            "operation": "prepare_save_reopen_only", "analyze_calls_allowed": 0,
            "units": copy.deepcopy(spec["units"]), "time_convention": spec["time_convention"],
            "runtime": {"python": "3.11.7", "pyaedt": "1.0.1", "aedt": "2024.2", "installation": "v242",
                        "transport": "gRPC", "new_owned_desktop_required": True},
            "materials": materials, "geometry_assets": assets,
            "periodic" if kind == PERIODIC_KIND else "finite": model,
            "frequency": frequency, "study": copy.deepcopy(spec["study"]), "output_definitions": outputs,
            "required_native_readbacks": ["every_imported_object_and_connected_solid", "volume_bounds_transform_and_material",
                                          "native_boundaries_sources_modes_reference_planes", "setup_sweep_mesh_outputs",
                                          "save_close_reopen_independent_readback", "owned_session_release", "zero_analyze_trace"],
            "readiness": {"canonical_input_validated": True, "geometry_preparation_allowed": True,
                          "material_ready": not pending, "unresolved_material_roles": pending,
                          "setup_ready": False, "native_created": False, "native_reopen_verified": False,
                          "solve_ready": False, "solve_blockers": blockers, "solved": False,
                          "converged": False, "scientifically_validated": False},
            "prototype_only": True, "qualified": False, "authorizations": copy.deepcopy(AUTHORIZATIONS),
            "artifact_intent": ["DO_NOT_FABRICATE", "DO_NOT_MOUNT", "DO_NOT_SPIN", "DO_NOT_FLY"],
            "original_spec": copy.deepcopy(dict(spec))}
    if kind == PERIODIC_KIND:
        canonical["validation_plan"] = copy.deepcopy(PERIODIC_VALIDATION)
    else:
        canonical["validation_plan"] = {
            "controls_prepared_only": True, "thresholds_frozen_before_execution": True,
            "consecutive_mesh_refinement_comparisons": 2,
            "complex_interior_field_relative_l2_change_max": .01,
            "complex_scattering_amplitude_relative_change_max": .01,
            "rcs_db_change_max_away_from_nulls": .1,
            "padding_sensitivity_multiplier": 1.5, "stl_faceting_sensitivity_required": True,
            "source_normalization_convergence_required": True,
            "empty_space_total_field_reference": "declared 1V/m peak Cartesian incident plane wave",
            "empty_space_rcs_reference_m2": 0, "independent_pec_reference_required": True,
            "physical_or_fabrication_qualification": False,
        }
        canonical["structural_handoff"] = {
            "results_available": False, "hfss_validates_damping": False,
            "required_inputs": ["printed density", "printed anisotropic stiffness tensor", "Poisson ratio",
                                "loss and viscoelastic parameters", "contacts and clamp preload", "mechanical forcing"],
            "required_comparisons": ["structural modal", "forced response", "ring down", "bench evidence"],
            "microdoppler_requires": "separate moving/deformed blade and screen electromagnetic calculation",
        }
    return _derive_control(canonical, control_kind) if control_kind is not None else canonical


def _primitive(asset_id: str, kind: str, role: str, *, origin=None, size=None, center=None, radius=None) -> dict:
    result = {"asset_id": asset_id, "kind": kind, "material_role": role, "model": True,
              "solve_inside": role != "pec", "expected_connected_solids": 1,
              "transform_matrix4x4": copy.deepcopy(IDENTITY), "transform_application_count": 1,
              "length_unit": "mm", "bounds_tolerance_mm": 1e-4, "volume_relative_tolerance": 1e-4}
    if kind == "box":
        result.update({"origin_mm": origin, "size_mm": size,
                       "expected_bounds_mm": [origin, [origin[i]+size[i] for i in range(3)]],
                       "expected_volume_mm3": math.prod(size)})
    else:
        result.update({"center_mm": center, "radius_mm": radius,
                       "expected_bounds_mm": [[v-radius for v in center], [v+radius for v in center]],
                       "expected_volume_mm3": 4/3*math.pi*radius**3})
    return result


def _derive_control(baseline: Mapping[str, Any], control_kind: str) -> dict:
    _require(control_kind in CONTROL_KINDS, "unsupported preparation control kind")
    periodic = control_kind.startswith("periodic_")
    _require(baseline["model_kind"] == (PERIODIC_KIND if periodic else FINITE_KIND), "control source has the wrong model family")
    canonical = copy.deepcopy(dict(baseline))
    canonical["model_id"] = "CTRL_" + control_kind.upper()
    canonical["condition_id"] = "CONTROL_" + control_kind.upper()
    canonical["control"] = {"kind": control_kind, "derived_from_model_id": baseline["model_id"],
                            "prepared_only": True, "independent_reference": True,
                            "results_available": False, "thresholds_frozen_before_execution": True}
    canonical["geometry_assets"] = []
    canonical["control_geometry"] = []
    air = copy.deepcopy(canonical["materials"]["air"])
    canonical["materials"] = {"air": air}
    if control_kind.endswith("solid_pec") or control_kind in {"finite_pec_plate", "finite_pec_sphere"}:
        canonical["materials"]["pec"] = {"native_builtin": "pec", "readiness": "perfect_electric_conductor",
                                          "solve_inside": False, "native_model_objects_allowed": True}
    if periodic:
        geometry = baseline["original_spec"]["geometry"]
        lx, ly = geometry["lx_mm"], geometry["ly_mm"]
        if control_kind != "periodic_empty":
            role = "pec" if control_kind == "periodic_solid_pec" else "conductive_pla"
            if role == "conductive_pla":
                canonical["materials"][role] = copy.deepcopy(baseline["materials"][role])
            canonical["control_geometry"] = [_primitive("CONTROL_SLAB", "box", role,
                                                        origin=[-lx/2, -ly/2, -.5], size=[lx, ly, 1])]
        canonical["control"]["reference"] = {
            "periodic_empty": "unbacked empty cell; raw transmission exp(-j*k0*1mm)",
            "periodic_solid_pec": "unperforated one-millimetre PEC slab; T<=1e-6, abs(R-1)<=0.01",
            "periodic_lossy_slab": "exact normal-incidence 1mm isotropic lossy slab using eps_r=3,mu_r=1,sigma=10S/m,extra_loss=0",
        }[control_kind]
    else:
        original_bounds = [asset["expected_bounds_mm"] for asset in baseline["geometry_assets"]]
        _require(all(bound is not None for bound in original_bounds), "finite control envelope requires explicit original transformed bounds")
        canonical["finite"]["control_exterior_bounds_mm"] = [
            [min(bound[0][i] for bound in original_bounds) for i in range(3)],
            [max(bound[1][i] for bound in original_bounds) for i in range(3)]]
        canonical["finite"]["control_envelope_policy"] = "retain baseline finite assembly envelope and diagnostic sampling; apply the same explicit air padding"
        canonical["finite"]["electromagnetic_interfaces"] = {
            "status": "not_applicable_independent_control", "selected_model": "empty space or isolated single PEC solid",
            "geometry_preparation_allowed": True, "automatic_unite_or_contact_choice_allowed": False,
            "implicit_fastener_rf_short_allowed": False}
        if control_kind == "finite_pec_plate":
            canonical["control_geometry"] = [_primitive("CONTROL_PEC_PLATE", "box", "pec",
                                                        origin=[-5, -5, -.05], size=[10, 10, .1])]
        elif control_kind == "finite_pec_sphere":
            canonical["control_geometry"] = [_primitive("CONTROL_PEC_SPHERE", "sphere", "pec", center=[0, 0, 0], radius=1)]
        canonical["control"]["reference"] = {
            "finite_empty": "exact declared 1V/m Cartesian incident fields, zero scattered field and zero RCS",
            "finite_pec_plate": "independent PEC plate: 10x10x0.1mm, centered at global origin; canonical scattering benchmark with finite-thickness and mesh sensitivity retained",
            "finite_pec_sphere": "independent PEC sphere: radius1mm, centered at global origin; compare complex scattering and RCS with exact PEC Mie series before any RF acceptance",
        }[control_kind]
    canonical["readiness"].update({"material_ready": True, "unresolved_material_roles": [],
                                   "solve_blockers": [{"kind": "native_mesh_memory_formulation_preflight", "status": "required_before_solve"},
                                                      {"kind": "prepare_only_operation", "status": "analysis_not_admitted"}]})
    return canonical


def compile_control_contracts(periodic_baseline: Mapping[str, Any], finite_baseline: Mapping[str, Any]) -> list[dict]:
    """Six independent controls, with explicit geometry and frozen thresholds."""
    validate_preparation_contract(periodic_baseline)
    validate_preparation_contract(finite_baseline)
    return [_derive_control(periodic_baseline if kind.startswith("periodic_") else finite_baseline, kind)
            for kind in CONTROL_KINDS]


def validate_preparation_contract(canonical: Mapping[str, Any]) -> None:
    """Recompile from the retained source; reject any typed lowering drift."""
    _require(canonical.get("schema") == SCHEMA, "unsupported canonical preparation schema")
    expected = compile_model_spec(canonical.get("original_spec", {}), source_path=canonical.get("source_path", ""),
                                  control_kind=canonical.get("control", {}).get("kind"))
    _require(dict(canonical) == expected, "canonical lowering differs from the retained source specification")


def compile_campaign(campaign_path: str | Path, *, verify_assets: bool = True) -> dict[str, Any]:
    """Read every declared specification, preserving all 53 requested rows."""
    path = Path(campaign_path)
    campaign = json.loads(path.read_text(encoding="utf-8"))
    _require(campaign.get("schema") == SOURCE_SCHEMA, "unsupported preparation campaign schema")
    _qualification(campaign)
    _require(campaign.get("analyze_calls") == 0 and campaign.get("native_aedt_projects") == 0,
             "source campaign must remain model-preparation input only")
    material_path = path.parent / "MATERIAL_REQUIREMENTS.json"
    materials = json.loads(material_path.read_text(encoding="utf-8"))
    cases, seen = [], set()
    for key, expected_kind, expected_count in (("finite_conditions", FINITE_KIND, 46), ("periodic_cells", PERIODIC_KIND, 13)):
        rows = campaign.get(key, [])
        _require(len(rows) == expected_count, f"campaign requires {expected_count} {key}")
        for row in rows:
            spec_path = Path(row["folder"]) / "MODEL_SPEC.json"
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            canonical = compile_model_spec(spec, source_path=spec_path, material_requirements=materials)
            _require(canonical["model_id"] == row["id"] and canonical["condition_id"] == row["condition_id"]
                     and canonical["model_kind"] == expected_kind, "campaign row identity differs from its model specification")
            _require(canonical["model_id"] not in seen, "duplicate campaign model identity")
            seen.add(canonical["model_id"])
            if verify_assets:
                for asset in canonical["geometry_assets"]:
                    native_path = Path(asset["path"])
                    _require(native_path.is_file() and native_path.stat().st_size > 0,
                             f"missing/empty referenced geometry asset: {native_path}")
            cases.append(canonical)
    checklist = campaign.get("requested_checklist_rows", [])
    _require(len(checklist) == 53 and len({row.get("checklist_row_id") for row in checklist}) == 53,
             "all 53 unique requested checklist rows must be retained")
    finite_ids = {case["condition_id"] for case in cases if case["model_kind"] == FINITE_KIND}
    _require(all(row.get("unique_condition_id") in finite_ids for row in checklist), "checklist references an absent finite condition")
    _require(campaign.get("aliases") == {"CLD00": "DMP01", "SEAM00_ORIGINAL_DIRECT_CLAMP": "BASELINE"},
             "retained baseline/CLD00 aliases drifted")
    return {"schema": CAMPAIGN_SCHEMA, "source_campaign_path": str(path),
            "source_created_at": campaign.get("created_at"), "cases": cases,
            "finite_condition_count": 46, "periodic_cell_count": 13,
            "requested_checklist_rows": copy.deepcopy(checklist), "aliases": copy.deepcopy(campaign["aliases"]),
            "analyze_calls_allowed": 0, "native_project_count": 0, "native_reopen_verified_count": 0,
            "qualified": False, "authorizations": copy.deepcopy(AUTHORIZATIONS),
            "original_campaign": campaign}


def require_prepare_only_trace(trace: Any) -> None:
    """Reject any analysis/mesh solve call, including one hidden in a trace."""
    _require(isinstance(trace, list), "native preparation call trace must be a list")
    forbidden = {"analyze", "analyzeall", "analyzesetup", "analyze_setup", "solve",
                 "solvesetup", "analyzenominal", "analyze_from_zero", "generatemesh", "generate_mesh"}
    for call in trace:
        name = call.get("method", call.get("call", "")) if isinstance(call, dict) else call
        _require(isinstance(name, str) and bool(name), "native trace call must name its method")
        terminal = name.split("(", 1)[0].split(".")[-1].casefold()
        _require(terminal not in forbidden and not terminal.startswith("analyze"),
                 "Analyze/solve/mesh generation is forbidden on a prepare-only request")


def validate_import_observation(asset: Mapping[str, Any], observation: Mapping[str, Any]) -> None:
    """Validate complete native mapping; objects and connected solids differ."""
    objects = observation.get("objects", [])
    _require(isinstance(objects, list) and objects, "native import observation requires every imported object")
    names = [item.get("name") for item in objects]
    _require(all(isinstance(name, str) and name for name in names) and len(set(names)) == len(names),
             "native import object names must be complete and distinct")
    _require(set(names) == set(observation.get("inventory_delta", [])), "native import inventory delta is incomplete or has extra objects")
    _require(all(item.get("type") == "Solid" for item in objects), "native sheet/mesh import is unsupported; native solids are required")
    counts = [item.get("connected_solid_count") for item in objects]
    _require(all(isinstance(count, int) and not isinstance(count, bool) and count > 0 for count in counts)
             and sum(counts) == asset["expected_connected_solids"], "missing/extra native connected solids")
    _require(observation.get("transform_application_count") == 1
             and _close(observation.get("transform_matrix4x4"), asset["transform_matrix4x4"]), "native placement matrix must be applied exactly once")
    _require(observation.get("length_unit") == "mm", "native imported geometry units must be mm")
    if asset.get("expected_bounds_mm") is not None:
        _require(_close(observation.get("bounds_mm"), asset["expected_bounds_mm"], tolerance=asset["bounds_tolerance_mm"]), "native transformed bounds mismatch")
    if asset.get("expected_volume_mm3") is not None:
        volume = _number(observation.get("volume_mm3"), "native volume", positive=True)
        _require(math.isclose(volume, asset["expected_volume_mm3"], abs_tol=1e-5,
                             rel_tol=asset["volume_relative_tolerance"]), "native imported volume mismatch")
    for item in objects:
        _require(item.get("material_role") == asset["material_role"], "native material role was substituted")
        _require(item.get("model") is asset["model"], "pending TPU must remain explicitly non-model draft geometry")
        if asset["model"]:
            _require(item.get("solve_inside") is True, "modeled conductive PLA must use volumetric solve_inside")


__all__ = ["SCHEMA", "CAMPAIGN_SCHEMA", "SOURCE_SCHEMA", "PERIODIC_KIND", "FINITE_KIND", "AUTHORIZATIONS",
           "PreparationContractError", "compile_model_spec", "compile_campaign", "compile_control_contracts", "validate_preparation_contract",
           "validate_rigid_transform", "transformed_bounds", "expected_mode_roster", "expected_finite_sources",
           "require_prepare_only_trace", "validate_import_observation"]
