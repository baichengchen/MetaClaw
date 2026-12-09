"""Versioned, dependency-free SI scene contract for the MetaHz Lens Designer.

The coordinate frame is right handed. Euler angles apply Rx, then Ry, then Rz;
the phasor convention is exp(+j omega t), hence outgoing exp(-j k r).
An assumption is retained as an assumption, never upgraded into measured data.
"""
from __future__ import annotations

import copy
import math
from typing import Any

C0 = 299792458.0
SCENE_SCHEMA = "metahz.lens-scene/v1"
CANDIDATE_SCHEMA = "metahz.lens-candidate/v1"
RESULT_SCHEMA = "metahz.lens-result/v1"
DISTANT_FOCUS_SCHEMA = "metahz.lens-distant-focus-request/v1"
UNIT_CELL_TABLE_SCHEMA = "metahz.lens-unit-cell-table/v1"
# Version 2 (docs/unit-cell/CONTRACTS.md section 3): v1 plus kind, swept_variable,
# project, reference_planes_m and provenance.solver/engine. Lens Studio consumes
# transmissive tables only; reflective profiles belong to the Metasurface page.
UNIT_CELL_TABLE_SCHEMA_V2 = "metahz.lens-unit-cell-table/v2"
UNIT_CELL_TABLE_SCHEMAS = (UNIT_CELL_TABLE_SCHEMA, UNIT_CELL_TABLE_SCHEMA_V2)
UNIT_CELL_TABLE_KINDS = ("transmissive", "reflective")
UNIT_CELL_TABLE_SOLVERS = ("harp", "hfss_touchstone", "analytical_tlm")
REFLECTIVE_UNIT_CELL_TABLE_REASON = "A reflective unit-cell profile is for the Metasurface Designer; Lens Studio accepts transmissive profiles only."
# Upper bound of the scene-declared full-wave cell allowance `solver.max_voxels`.
# Raised from 2,000 on 2026-09-22 so a uniform-lattice working-size case
# (672,760 cells) is expressible; each solver path still applies its own cap
# (dense discrete-dipole catalogue: pngf.MAX_VOXELS) and the declared
# optimization.max_memory_mb before any allocation.
MAX_SCENE_VOXELS = 1_000_000

FAMILIES = ("dielectric_thickness", "ideal_phase_sheet", "dielectric_grin", "transmitarray", "metal_zone_plate")
INTERACTIONS = ("transmissive", "reflective")
# Family × interaction combinations without an implemented model keep a precise
# reason; the evaluator never substitutes another family for them.
UNSUPPORTED_COMBINATIONS = {
    ("dielectric_grin", "reflective"): "A reflective GRIN/infill lens (graded slab over a ground plane) is not implemented; use dielectric_thickness with the reflective interaction.",
    ("transmitarray", "reflective"): "A reflectarray needs reflection-characterized cell states over a metal-backed stackup and a reflection state-selection model; not implemented.",
    ("metal_zone_plate", "reflective"): "Reflective metal zone plates (metal rings over a ground plane) are not modeled; only dielectric_thickness and ideal_phase_sheet support the reflective interaction.",
}
MIXING_MODELS = ("linear_volume_average", "maxwell_garnett", "table")
UNIT_CELL_STATUSES = ("development_fixture_not_qualified", "characterized_unqualified", "qualified")
OBJECTIVE_METRICS = ("target_intensity", "two_way_sensitivity", "receive_sensitivity", "target_enhancement_dB",
                     "two_way_enhancement_dB", "focus_position_error_m", "spot_size_m", "focal_region_fraction",
                     "sidelobe_ratio", "local_slab_transmission_fraction", "local_slab_reflection_fraction")
MINIMIZED_METRICS = ("focus_position_error_m", "spot_size_m", "sidelobe_ratio")
# Per-cell realization arrays that a search may edit, by family.
FAMILY_CELL_VARIABLE = {"dielectric_thickness": "thickness_m", "ideal_phase_sheet": "phase_rad",
                        "metal_zone_plate": "mask", "dielectric_grin": "infill_fraction", "transmitarray": "state_index"}


def family_model(family: str, interaction: str) -> dict[str, Any]:
    """Approximation class, realization class and fabrication scope of one supported combination.

    These strings travel into candidates, results and exports so that a
    displayed number always carries the model that produced it.
    """
    reason = UNSUPPORTED_COMBINATIONS.get((family, interaction))
    if reason:
        return {"supported": False, "reason": reason}
    if family == "dielectric_thickness" and interaction == "transmissive":
        return {"supported": True, "fabrication": "stepped dielectric solid (STL/indexed mesh)",
                "approximation_class": "local normal-incidence coherent lossy air/slab/air transmission; scalar Rayleigh-Sommerfeld propagation of (t-1)E_inc plus the bare field",
                "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation"}
    if family == "dielectric_thickness":
        return {"supported": True, "fabrication": "stepped dielectric solid facing the source plus a flat PEC backing record",
                "approximation_class": "local normal-incidence reflection from a lossy dielectric slab on a PEC backing (Z_in = j eta_d tan(k_d h), Gamma = (Z_in-eta0)/(Z_in+eta0), referenced to the PEC plane through the same air path); tangential E only; scalar Rayleigh-Sommerfeld propagation back to the source side plus the direct bare field",
                "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation",
                "omitted": "oblique/polarization-dependent reflection, edge diffraction of the finite backing, multiple interaction with the source, finite metal conductivity"}
    if family == "ideal_phase_sheet":
        return {"supported": True, "fabrication": None,
                "approximation_class": ("ideal lossless transmission phase specification t = exp(j phase)" if interaction == "transmissive"
                                        else "ideal lossless reflection phase specification Gamma = exp(j phase) (|Gamma| = 1) on the source side"),
                "realization_class": "ideal_phase_prescription", "qualification": "optical_specification_not_fabricable"}
    if family == "dielectric_grin":
        return {"supported": True, "fabrication": "uniform-thickness slab solid plus per-cell infill/effective-permittivity map",
                "approximation_class": "user-declared effective permittivity per cell (table or named mixing law) at fixed declared slab thickness through the local lossy air/slab/air transmission; scalar Rayleigh-Sommerfeld propagation",
                "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation_with_user_assumed_mixing_model",
                "omitted": "lateral coupling between infill cells, anisotropy of printed infill, frequency dispersion of the mixing law, measured infill permittivity"}
    if family == "transmitarray":
        return {"supported": True, "fabrication": "per-cell unit-cell state map (no solid export)",
                "approximation_class": "characterized unit-cell complex transmission per state, linearly interpolated inside the declared frequency grid only; local (cell-by-cell) response; scalar Rayleigh-Sommerfeld propagation",
                "realization_class": "characterized_cell_table", "qualification": "declared_by_table_status_not_verified_here",
                "omitted": "mutual coupling between dissimilar neighbouring cells, incidence beyond the declared validity, cross-polar conversion, reflection toward the source"}
    if family == "metal_zone_plate":
        return {"supported": True, "fabrication": "binary opaque-ring pixel pattern (polylines/mask; no solid export)",
                "approximation_class": "thin-screen binary amplitude mask (Kirchhoff approximation): zero-thickness PEC pixels opaque (t=0), open pixels t=1; scalar Rayleigh-Sommerfeld propagation of (t-1)E_inc plus the bare field",
                "realization_class": "physical_passive_geometry", "qualification": "analytical_approximation",
                "omitted": "edge/induced currents on the rings, finite ring thickness and conductivity, polarization dependence, reflection toward the source, ring-to-ring coupling"}
    return {"supported": False, "reason": "Unknown lens family"}


def default_scene() -> dict[str, Any]:
    excitation = {"kind": "broadside", "direction": [0, 0, 1], "focus_m": [0, 0, 0.23],
                  "weights": [], "phase_model": "fixed_phase", "phase_bits": 0,
                  "taper": "uniform", "coherence": "coherent"}
    aperture = {"kind": "planar", "counts": [8, 8], "pitch_m": [C0/63e9/2]*2,
                "transform": {"position_m": [0, 0, 0], "rotation_deg": [0, 0, 0]},
                "polarization": [1, 0, 0], "element_model": "cosine",
                "elements": [], "response": [1, 0], "frequency_response": [],
                "power_normalization": "sum_abs_weights_squared_one"}
    return {"schema": SCENE_SCHEMA, "id": "lens-design", "revision": 1, "initial_candidate": None,
            "mode": "colocated", "shared_aperture": True,
            "frequencies_Hz": [62.5e9, 63e9, 63.5e9], "reference_frequency_Hz": 63e9,
            "environment": {"kind": "air", "epsilon_r": 1.0},
            "tx": copy.deepcopy(aperture), "rx": copy.deepcopy(aperture),
            "lenses": [{"id": "lens-1", "applies_to": "both", "family": "dielectric_thickness",
                        "interaction": "transmissive", "shape": "rectangle",
                        "transform": {"position_m": [0, 0, 0.03], "rotation_deg": [0, 0, 0]},
                        "size_m": [0.04, 0.04], "grid_shape": [16, 16],
                        "material": {"name": "Bambu PLA (user assumption)", "epsilon_r": 2.57,
                                     "loss_tangent": 0.015, "reference_frequency_Hz": 60e9,
                                     "status": "user_assumed"},
                        "min_thickness_m": 0.0004, "max_thickness_m": 0.2,
                        "min_feature_m": C0/63e9/2, "thickness_step_m": 0.0002,
                        "printer": "Bambu H2C", "nozzle_m": 0.0004,
                        "phase_offset_rad": 0.0}],
            "beams": [{"id": "beam-1", "weight": 1.0, "tx": copy.deepcopy(excitation),
                       "rx": copy.deepcopy(excitation),
                       "goal": {"kind": "finite_focus", "reference": "world",
                                "points_m": [[0, 0, 0.23]], "weights": [1],
                                "direction": [0, 0, 1], "radius_m": 0.01}}],
            "observation": {"origin_m": [0, 0, 0.03], "range_m": [0.02, 0.5],
                            "lateral_m": [-0.08, 0.08], "plane": "xz", "offset_m": 0.0,
                            "grid_shape": [41, 61], "points_m": []},
            "solver": {"fidelity": "analytical", "quadrature_order": 2,
                       "domain_min_m": [-0.025, -0.025, 0.025],
                       "domain_max_m": [0.025, 0.025, 0.045], "voxel_size_m": 0.001,
                       "max_voxels": 512},
            "optimization": {"mode": "ga", "seed": 19, "max_evaluations": 24,
                             "max_seconds": 60.0, "max_memory_mb": 512,
                             "aggregation": "weighted", "variables": [
                                 {"path": "candidate.lenses.0.thickness_m.0", "lower": 0.0004,
                                  "upper": 0.01, "step": 0.0002, "locked": False},
                                 {"path": "candidate.lenses.0.transform.position_m.2", "lower": 0.02,
                                  "upper": 0.06, "step": 0.001, "locked": False}],
                             "objectives": [{"metric": "target_intensity", "weight": 1.0}],
                             "tolerances": []}}


def distant_focus_scene() -> dict[str, Any]:
    """Additive benchmark; never used to overwrite an existing saved scene.

    These are declared inputs, not reference answers or qualification evidence.
    The user explicitly authorized this separate demonstration allowance:
    48 configurations, 1,200 s, 512 MiB. Existing scene limits are unchanged.
    """
    scene = default_scene()
    scene.update(id="distant-focus-63ghz-3m", name="Distant focus — 63 GHz — 3 m — analytical benchmark",
                 frequencies_Hz=[63e9], reference_frequency_Hz=63e9)
    amplitudes = [math.exp(-.5*(((i-3.5)/1.25)**2+((j-3.5)/1.25)**2))
                  for j in range(8) for i in range(8)]
    norm = math.sqrt(sum(a*a for a in amplitudes))
    for side in ("tx", "rx"):
        scene[side]["transform"]["position_m"] = [0, 0, -.8]
        scene[side]["element_model"] = "isotropic_scalar"
        scene["beams"][0][side].update(kind="explicit", weights=[[a/norm, 0.] for a in amplitudes],
                                      phase_model="fixed_phase", phase_bits=0)
    scene["beams"][0]["goal"]["points_m"] = [[0, 0, 3.]]
    lens = scene["lenses"][0]
    lens.update(id="distant-focus-lens", size_m=[.4, .4], grid_shape=[64, 64],
                max_thickness_m=.01)
    lens["transform"]["position_m"] = [0, 0, 0]
    scene["observation"].update(origin_m=[0, 0, 0], range_m=[.1, 10.],
                                  lateral_m=[-.15, .15], grid_shape=[61, 101])
    # Observation range never expands this existing explicit native domain.
    scene["optimization"].update(max_evaluations=48, max_seconds=1200., max_memory_mb=512,
                                  variables=[])
    scene["distant_focus"] = {
        "schema": DISTANT_FOCUS_SCHEMA, "operation": "qualification",
        "requested_target_m": [0., 0., 3.], "phase_design_target_m": [0., 0., 3.263628704],
        "surface_samples": 160, "reference_surface_samples": 320,
        "xy_extent_m": .15, "xy_step_m": .002, "axial_step_m": .01,
        "observation_plane_z_m": 3., "array_control": "reset",
        "robustness_cases": 20, "seed": 63003,
    }
    return scene


def distant_collimation_scene() -> dict[str, Any]:
    """Separate plane-wave synthesis; requested range is an observation plane."""
    scene = distant_focus_scene()
    scene.update(id="distant-collimation-63ghz-250m", name="Far-field collimation — 63 GHz — 250 m observation")
    scene["lenses"][0]["id"] = "distant-collimation-lens"
    scene["beams"][0]["goal"].update(kind="collimation", points_m=[[0., 0., 250.]])
    scene["observation"].update(range_m=[150., 500.], lateral_m=[-6.25, 6.25])
    scene["distant_focus"].update(operation="collimation", requested_target_m=[0., 0., 250.],
        phase_design_target_m=[0., 0., 250.], observation_plane_z_m=250., robustness_cases=0)
    scene["optimization"].update(max_evaluations=2, max_seconds=120.)
    return scene


def development_unit_cell_fixture() -> dict[str, Any]:
    """Synthetic unit-cell table for interchange and software checks only.

    The complex values are written by this function, not by any solver or
    measurement. Its status is fixed to development_fixture_not_qualified and
    every consumer must carry that label; it can never be relabelled qualified.
    """
    grid = [62.5e9, 63e9, 63.5e9]
    states = []
    for index in range(8):
        amplitude = 0.92 - 0.02*(index % 3)
        transmission, reflection = [], []
        for frequency in grid:
            phase = -index*math.pi/4 - 0.35*(frequency-63e9)/1e9
            transmission.append([round(amplitude*math.cos(phase), 12), round(amplitude*math.sin(phase), 12)])
            reflection.append([round(0.18*math.cos(phase+math.pi/2), 12), round(0.18*math.sin(phase+math.pi/2), 12)])
        states.append({"id": f"s{index}", "geometry": {"patch_width_m": round(0.0008+0.00012*index, 12), "description": "synthetic placeholder geometry"},
                       "transmission": transmission, "reflection": reflection})
    return {"schema": UNIT_CELL_TABLE_SCHEMA, "id": "development-fixture-63ghz-synthetic",
            "status": "development_fixture_not_qualified",
            "provenance": {"source": "metaclaw_core.lens_contract.development_unit_cell_fixture: synthetic values for interchange/software checks",
                           "synthetic": True, "solver": None, "measurement": None, "campaign_id": None},
            "qualification": None,
            "cell_pitch_m": 0.0025,
            "stackup": {"total_thickness_m": 0.0006, "reference_planes": {"input": "top conductor plane", "output": "bottom conductor plane",
                        "convention": "S21 phase between the two outer conductor planes, exp(+j omega t); synthetic"},
                        "layers": [{"name": "top patch", "material": "copper (placeholder)", "thickness_m": 1.8e-5},
                                   {"name": "substrate", "material": "unspecified laminate (placeholder)", "thickness_m": 5.64e-4, "epsilon_r": None, "loss_tangent": None},
                                   {"name": "bottom patch", "material": "copper (placeholder)", "thickness_m": 1.8e-5}]},
            "materials": [{"name": "copper (placeholder)", "status": "placeholder"}, {"name": "unspecified laminate (placeholder)", "status": "placeholder"}],
            "frequency_grid_Hz": grid,
            "validity": {"frequency_Hz": [grid[0], grid[-1]], "incidence_theta_deg": [0.0, 20.0],
                         "polarization": {"basis": "linear", "axis_local": [1, 0, 0], "minimum_copolar_fraction": 0.9}},
            "states": states}


def reflective_metal_backed_scene() -> dict[str, Any]:
    """Downward-facing PEC-backed dielectric at z = 0.1 m over the default upward array; source-side focus."""
    scene = default_scene()
    scene.update(id="reflective-metal-backed-63ghz", name="Reflective metal-backed dielectric — 63 GHz — source-side focus")
    lens = scene["lenses"][0]
    lens.update(interaction="reflective", backing={"kind": "pec", "status": "assumed_lossless"})
    lens["transform"]["position_m"] = [0, 0, 0.1]
    scene["beams"][0]["goal"]["points_m"] = [[0.05, 0, 0.05]]
    scene["observation"].update(origin_m=[0, 0, 0], range_m=[0.01, 0.095], lateral_m=[-0.08, 0.1], grid_shape=[37, 35])
    scene["solver"].update(domain_min_m=[-0.025, -0.025, 0.095], domain_max_m=[0.025, 0.025, 0.1005])
    scene["optimization"]["variables"][1] = {"path": "candidate.lenses.0.transform.position_m.2", "lower": 0.08,
                                             "upper": 0.12, "step": 0.001, "locked": False}
    return scene


def metal_zone_plate_scene() -> dict[str, Any]:
    scene = default_scene()
    scene.update(id="metal-zone-plate-63ghz", name="Metal zone plate — 63 GHz — thin-screen binary mask")
    lens = scene["lenses"][0]
    lens.update(family="metal_zone_plate", size_m=[0.08, 0.08], grid_shape=[32, 32], min_thickness_m=0.0, max_thickness_m=0.0)
    lens["transform"]["position_m"] = [0, 0, 0.04]
    scene["beams"][0]["goal"]["points_m"] = [[0, 0, 0.24]]
    scene["observation"].update(origin_m=[0, 0, 0.04], range_m=[0.01, 0.46], lateral_m=[-0.1, 0.1], grid_shape=[41, 61])
    scene["solver"].update(domain_min_m=[-0.045, -0.045, 0.035], domain_max_m=[0.045, 0.045, 0.045])
    scene["optimization"]["variables"] = [
        {"path": "candidate.lenses.0.mask.0", "lower": 0, "upper": 1, "step": 1, "locked": False},
        {"path": "candidate.lenses.0.transform.position_m.2", "lower": 0.03, "upper": 0.06, "step": 0.001, "locked": False}]
    return scene


def dielectric_grin_scene() -> dict[str, Any]:
    scene = default_scene()
    scene.update(id="dielectric-grin-63ghz", name="Dielectric GRIN / infill — 63 GHz — user-assumed linear volume average")
    lens = scene["lenses"][0]
    lens.update(family="dielectric_grin", slab_thickness_m=0.008)
    lens["material"]["effective_permittivity"] = {
        "model": "linear_volume_average", "status": "user_assumed", "infill_fraction_range": [0.1, 1.0], "infill_step": 0.05,
        "note": "eps_eff = 1 + f (eps_bulk - 1) with the bulk PLA assumption; not a measured infill characterization"}
    scene["optimization"]["variables"] = [
        {"path": "candidate.lenses.0.infill_fraction.0", "lower": 0.1, "upper": 1.0, "step": 0.05, "locked": False},
        {"path": "candidate.lenses.0.transform.position_m.2", "lower": 0.02, "upper": 0.06, "step": 0.001, "locked": False}]
    return scene


def transmitarray_fixture_scene() -> dict[str, Any]:
    scene = default_scene()
    scene.update(id="transmitarray-development-fixture-63ghz", name="Transmitarray — 63 GHz — development fixture table (not qualified)")
    lens = scene["lenses"][0]
    lens.update(family="transmitarray", cell_table=development_unit_cell_fixture(), min_thickness_m=0.0006, max_thickness_m=0.0006)
    lens["transform"]["position_m"] = [0, 0, 0.1]
    scene["beams"][0]["goal"]["points_m"] = [[0, 0, 0.3]]
    scene["observation"].update(origin_m=[0, 0, 0.1], range_m=[0.01, 0.4], lateral_m=[-0.08, 0.08], grid_shape=[41, 61])
    scene["solver"].update(domain_min_m=[-0.025, -0.025, 0.095], domain_max_m=[0.025, 0.025, 0.105])
    scene["optimization"]["variables"] = [
        {"path": "candidate.lenses.0.state_index.0", "lower": 0, "upper": 7, "step": 1, "locked": False},
        {"path": "candidate.lenses.0.transform.position_m.2", "lower": 0.09, "upper": 0.12, "step": 0.001, "locked": False}]
    return scene


def family_example_scenes() -> dict[str, dict[str, Any]]:
    """Complete editable inputs for the additional families; never numerical results."""
    return {"reflective_metal_backed": reflective_metal_backed_scene(), "metal_zone_plate": metal_zone_plate_scene(),
            "dielectric_grin": dielectric_grin_scene(), "transmitarray_development_fixture": transmitarray_fixture_scene()}


def capabilities() -> dict[str, Any]:
    return {"schema": SCENE_SCHEMA, "phasor": "exp(+j omega t)", "units": "SI",
            "apertures": ["single", "ula", "planar", "custom"],
            "families": [
                {"id": "dielectric_thickness", "supported": True, "fabrication": True,
                 "model": "normal-incidence lossy dielectric slab transmission (transmissive) or PEC-backed lossy slab reflection (reflective); local phase approximation",
                 "interactions": {i: family_model("dielectric_thickness", i) for i in INTERACTIONS}},
                {"id": "ideal_phase_sheet", "supported": True, "fabrication": False,
                 "model": "ideal passive phase specification, frequency independent phase; transmissive or reflective",
                 "interactions": {i: family_model("ideal_phase_sheet", i) for i in INTERACTIONS}},
                {"id": "dielectric_grin", "supported": True, "fabrication": True,
                 "model": "fixed declared slab thickness with per-cell effective permittivity from a user-declared table or named mixing law (linear_volume_average, maxwell_garnett); local lossy slab transmission",
                 "requires": "material.effective_permittivity with status user_assumed/measured/literature and slab_thickness_m; rejected without it",
                 "interactions": {i: family_model("dielectric_grin", i) for i in INTERACTIONS}},
                {"id": "transmitarray", "supported": True, "fabrication": False,
                 "model": "characterized unit-cell table (metahz.lens-unit-cell-table/v1) embedded as lens.cell_table; per-cell state selection nearest the required phase; interpolation only inside the declared frequency/incidence/polarization validity",
                 "requires": "lens.cell_table; no qualified library exists yet (UC-002 undelivered) - only a labelled development fixture is available",
                 "qualified_library_available": False,
                 "interactions": {i: family_model("transmitarray", i) for i in INTERACTIONS}},
                {"id": "metal_zone_plate", "supported": True, "fabrication": True,
                 "model": "thin-screen binary amplitude mask (Kirchhoff approximation); zones from the actual incident phase and target at the reference frequency; pattern export only",
                 "interactions": {i: family_model("metal_zone_plate", i) for i in INTERACTIONS}}],
            "interactions": [{"id": "transmissive", "supported": True},
                             {"id": "reflective", "supported": True, "families": ["dielectric_thickness", "ideal_phase_sheet"],
                              "model": "PEC-backed lossy dielectric slab (or ideal reflection phase sheet); reflected field propagated back to the source side; observation/target points must lie on the source side"}],
            "control_classes": {"ideal_phase_prescription": "ideal_phase_sheet candidates: optical specification only",
                                "physical_passive_geometry": "dielectric_thickness, dielectric_grin, metal_zone_plate candidates: fixed passive geometry shared by every beam/frequency state",
                                "characterized_cell_table": "transmitarray candidates: passive cell states from a declared table; qualification is the table's declared status, not verified by this evaluator",
                                "mechanical_feed_changes": "lens/aperture pose variables and array excitation weights are mechanical or feed (excitation) changes evaluated against one fixed passive lens",
                                "electronic_tuning": {"supported": False, "reason": "No electronically tunable cell model (varactor, PIN, liquid-crystal or MEMS states) is characterized; beam states differ only by array excitation and share one passive lens."}},
            "solver_limits": {"max_voxels": {"maximum": MAX_SCENE_VOXELS,
                                             "semantics": "scene-declared full-wave cell allowance; the dense discrete-dipole catalogue caps itself independently (pngf.MAX_VOXELS) and every path is bounded by optimization.max_memory_mb before allocation; raising this value admits no dense solve"}},
            "objective_targets": {"fields": ["metric", "weight", "target", "sense", "scale"],
                                  "target_status": ["met", "not_met", "unspecified"],
                                  "rule": "A metric without a declared numeric target reports target_status unspecified; a completed run or search is never a pass by itself."},
            "goals": ["finite_focus", "collimation", "region", "multi_focus", "scan_coverage"],
            "source_models": ["isotropic_scalar", "cosine", "dipole_radiative"],
            "unsupported": {"magnitude_only_near_field": "Magnitude alone does not determine complex incident fields.",
                            "reactive_near_field": "Radiative element approximation omits mutual coupling and reactive fields.",
                            "absolute_radar": "Source power, receiver noise and target scattering calibration are absent.",
                            "independent_mimo": "Independent channels require per-channel scheduling and scattering matrices; coherent summation is prohibited.",
                            "water": "Only an air homogeneous propagation background is implemented.",
                            "tolerance_cases": "Automatic manufacturing/alignment tolerance evaluation is not implemented."}}


def _number(value: Any, name: str, low: float = -1e6, high: float = 1e6) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number between {low:g} and {high:g}")
    return float(value)


def _vector(value: Any, name: str, length: int = 3) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must have {length} numbers")
    return [_number(v, name) for v in value]


def _unit(value: Any, name: str) -> None:
    vec = _vector(value, name)
    if abs(sum(v*v for v in vec)-1) > 1e-6:
        raise ValueError(f"{name} must be a unit vector")


def _pose(pose: dict, name: str) -> None:
    if not isinstance(pose, dict):
        raise ValueError(f"{name} must contain an explicit transform")
    _vector(pose.get("position_m"), name + ".position_m")
    _vector(pose.get("rotation_deg"), name + ".rotation_deg")


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def _finite_tree(value: Any, depth: int = 0) -> None:
    if depth > 30:
        raise ValueError("scene nesting exceeds limit")
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item, depth+1)
    elif isinstance(value, list):
        if len(value) > 100000:
            raise ValueError("scene array exceeds limit")
        for item in value:
            _finite_tree(item, depth+1)
    elif type(value) in (int, float) and not math.isfinite(value):
        raise ValueError("scene numbers must be finite")
    elif value is not None and type(value) not in (str, int, float, bool):
        raise ValueError("scene contains unsupported data")


def validate_candidate(scene: dict, candidate: Any) -> dict:
    """Validate exact physical arrays against an already admitted scene.

    This dependency-free function never compiles/synthesizes geometry and never
    calls validate_scene. Candidate pose may differ for a numerical search;
    compile_candidate makes scene pose authoritative when adopting a seed.
    """
    if (not isinstance(candidate, dict) or candidate.get("schema") != CANDIDATE_SCHEMA
            or not isinstance(candidate.get("id"), str) or not candidate["id"]):
        raise ValueError("Candidate schema/id are required")
    _finite_tree(candidate)
    lenses = candidate.get("lenses")
    if not isinstance(lenses, list) or len(lenses) != len(scene["lenses"]):
        raise ValueError("Candidate must preserve every declared physical lens; clear the retained seed explicitly to resynthesize")
    for declared, realized in zip(scene["lenses"], lenses):
        if not isinstance(realized, dict):
            raise ValueError("Candidate lenses must contain explicit physical records")
        family = declared["family"]
        keys = ["id", "family", "interaction", "material", "grid_shape", "size_m", "shape", "applies_to"]
        if family == "dielectric_grin":
            keys.append("slab_thickness_m")
        if family == "transmitarray":
            keys.append("cell_table")
        for key in keys:
            if realized.get(key) != declared[key]:
                raise ValueError(f"Candidate {key} does not match the scene; clear the retained seed explicitly before incompatible resynthesis")
        _pose(realized.get("transform"), "Candidate transform")
        count = math.prod(declared["grid_shape"])
        for key in ("phase_rad", "thickness_m"):
            values = realized.get(key)
            if not isinstance(values, list) or len(values) != count:
                raise ValueError(f"Candidate {key} must contain {count} finite values")
            for value in values:
                _number(value, f"Candidate {key}")
        if family == "ideal_phase_sheet":
            if any(h != 0 for h in realized["thickness_m"]):
                raise ValueError("An ideal phase sheet cannot contain physical thickness")
            continue
        if family == "metal_zone_plate":
            if any(h != 0 for h in realized["thickness_m"]):
                raise ValueError("A metal zone plate is a zero-thickness screen; it cannot contain dielectric thickness")
            mask = realized.get("mask")
            if not isinstance(mask, list) or len(mask) != count or any(type(m) is not int or m not in (0, 1) for m in mask):
                raise ValueError(f"Candidate mask must contain {count} binary integers (1 open, 0 opaque PEC)")
            continue
        if family == "dielectric_grin":
            slab = declared["slab_thickness_m"]
            if any(abs(h-slab) > 1e-12 for h in realized["thickness_m"]):
                raise ValueError("A GRIN/infill lens keeps the declared uniform slab_thickness_m in every cell")
            model = declared["material"]["effective_permittivity"]
            lo_f, hi_f = model["infill_fraction_range"]
            step_f = model["infill_step"]
            infill = realized.get("infill_fraction")
            if not isinstance(infill, list) or len(infill) != count:
                raise ValueError(f"Candidate infill_fraction must contain {count} values")
            for value in infill:
                value = _number(value, "Candidate infill_fraction", 0, 1)
                if value < lo_f-1e-12 or value > hi_f+1e-12:
                    raise ValueError("Candidate infill_fraction violates the declared printable infill range")
                if abs((value-lo_f)/step_f-round((value-lo_f)/step_f)) >= 1e-7 and abs(value-hi_f) > 1e-12:
                    raise ValueError("Candidate infill_fraction violates the declared infill step")
            continue
        if family == "transmitarray":
            table = declared["cell_table"]
            total = table["stackup"]["total_thickness_m"]
            if any(abs(h-total) > 1e-12 for h in realized["thickness_m"]):
                raise ValueError("A transmitarray candidate carries the characterized stackup thickness in every cell")
            states = realized.get("state_index")
            if (not isinstance(states, list) or len(states) != count
                    or any(type(s) is not int or not 0 <= s < len(table["states"]) for s in states)):
                raise ValueError(f"Candidate state_index must contain {count} integers indexing the {len(table['states'])} characterized states")
            continue
        lo, hi, step = declared["min_thickness_m"], declared["max_thickness_m"], declared["thickness_step_m"]
        for h in realized["thickness_m"]:
            if h < lo-1e-12 or h > hi+1e-12:
                raise ValueError("Candidate thickness violates fabrication bounds")
            if (abs(h/step-round(h/step)) >= 1e-7
                    and abs(h-lo) > 1e-12 and abs(h-hi) > 1e-12):
                raise ValueError("Candidate thickness violates the fabrication layer step")
    return copy.deepcopy(candidate)


def validate_scene(scene: Any) -> dict[str, Any]:
    """Validate without silently changing requested geometry, frequency or sampling."""
    if not isinstance(scene, dict) or scene.get("schema") != SCENE_SCHEMA:
        raise ValueError(f"schema must be {SCENE_SCHEMA}")
    _finite_tree(scene)
    value = copy.deepcopy(scene)
    _integer(value.get("revision"), "revision", 1, 2**31-1)
    if value.get("mode") not in ("colocated", "bistatic"):
        raise ValueError("mode must be colocated or bistatic")
    if type(value.get("shared_aperture")) is not bool:
        raise ValueError("shared_aperture must be boolean")
    if value["mode"] == "bistatic" and value["shared_aperture"]:
        raise ValueError("A bistatic scene requires independent physical apertures")
    if value.get("environment", {}).get("kind") != "air" or value["environment"].get("epsilon_r") != 1:
        raise ValueError("Only homogeneous air is implemented")
    fs = value.get("frequencies_Hz")
    if not isinstance(fs, list) or not 1 <= len(fs) <= 21 or len(set(fs)) != len(fs):
        raise ValueError("frequencies_Hz must contain 1–21 distinct frequencies")
    for f in fs:
        _number(f, "frequency_Hz", 1e6, 1e12)
    _number(value.get("reference_frequency_Hz"), "reference_frequency_Hz", min(fs), max(fs))
    for key in ("tx", "rx"):
        a = value.get(key, {})
        if a.get("kind") not in capabilities()["apertures"]:
            raise ValueError(f"{key}.kind is unsupported")
        _pose(a.get("transform", {}), key)
        _unit(a.get("polarization"), key + ".polarization")
        if a.get("element_model") not in capabilities()["source_models"]:
            raise ValueError("Imported near fields require an implemented calibrated complex field adapter")
        if a.get("power_normalization") != "sum_abs_weights_squared_one":
            raise ValueError("Only relative unit excitation power normalization is implemented")
        _vector(a.get("response", [1, 0]), "response", 2)
        for row in a.get("frequency_response", []):
            _number(row.get("frequency_Hz"), "response frequency", 1e6, 1e12)
            _vector(row.get("response"), "frequency response", 2)
        if a["kind"] == "custom":
            elements = a.get("elements")
            if not isinstance(elements, list) or not 1 <= len(elements) <= 256:
                raise ValueError("custom aperture requires 1–256 elements")
            for e in elements:
                _vector(e.get("position_m"), "element.position_m")
                _vector(e.get("rotation_deg", [0, 0, 0]), "element.rotation_deg")
                _unit(e.get("polarization", a["polarization"]), "element.polarization")
                _vector(e.get("response", [1, 0]), "element.response", 2)
        else:
            counts = a.get("counts")
            if not isinstance(counts, list) or len(counts) != 2:
                raise ValueError("counts must have two integers")
            for n in counts:
                _integer(n, "array count", 1, 64)
            if counts[0]*counts[1] > 256:
                raise ValueError("Aperture exceeds the 256-element execution limit")
            for pitch in _vector(a.get("pitch_m"), "pitch_m", 2):
                _number(pitch, "pitch_m", 1e-8, 10)
    if value["shared_aperture"] and value["tx"] != value["rx"]:
        raise ValueError("A shared physical aperture requires identical Tx and Rx geometry; combining remains independent")
    lenses = value.get("lenses")
    if not isinstance(lenses, list) or not 0 <= len(lenses) <= 2:
        raise ValueError("lenses must contain at most two physical lenses")
    ids = set()
    for lens in lenses:
        if not isinstance(lens.get("id"), str) or lens["id"] in ids:
            raise ValueError("Lens IDs must be unique strings")
        ids.add(lens["id"])
        family, interaction = lens.get("family"), lens.get("interaction")
        if family not in FAMILIES:
            raise ValueError("Lens family lacks a characterized physical transmission model")
        if interaction not in INTERACTIONS:
            raise ValueError("interaction must be transmissive or reflective")
        if (family, interaction) in UNSUPPORTED_COMBINATIONS:
            raise ValueError(UNSUPPORTED_COMBINATIONS[(family, interaction)])
        if lens.get("shape") not in ("rectangle", "circle"):
            raise ValueError("shape must be rectangle or circle")
        if lens.get("applies_to") not in ("tx", "rx", "both"):
            raise ValueError("applies_to must be tx, rx or both")
        _pose(lens.get("transform", {}), "lens transform")
        shape = lens.get("grid_shape")
        if not isinstance(shape, list) or len(shape) != 2:
            raise ValueError("lens.grid_shape must contain nx and ny")
        for n in shape:
            _integer(n, "lens grid", 1, 64)
        size = _vector(lens.get("size_m"), "lens.size_m", 2)
        feature = _number(lens.get("min_feature_m"), "min_feature_m", 1e-7, 1)
        if any(s <= 0 or s/n < feature-1e-12 for s, n in zip(size, shape)):
            raise ValueError("Lens cell pitch is smaller than the declared minimum feature")
        lo = _number(lens.get("min_thickness_m"), "min_thickness_m", 0, 1)
        _number(lens.get("max_thickness_m"), "max_thickness_m", lo, 1)
        _number(lens.get("thickness_step_m"), "thickness_step_m", 1e-7, 0.1)
        nozzle = _number(lens.get("nozzle_m"), "nozzle_m", 1e-6, 0.02)
        if nozzle > feature:
            raise ValueError("Printer nozzle exceeds the declared minimum feature")
        mat = lens.get("material", {})
        _number(mat.get("epsilon_r"), "epsilon_r", 1, 100)
        _number(mat.get("loss_tangent"), "loss_tangent", 0, 2)
        if mat.get("status") not in ("user_assumed", "measured", "literature"):
            raise ValueError("Material data status must be explicit")
        if interaction == "reflective":
            backing = lens.get("backing", {"kind": "pec"})
            if not isinstance(backing, dict) or backing.get("kind") != "pec":
                raise ValueError("Reflective lenses model a perfect-electric-conductor (PEC) backing only; finite-conductivity, resistive or patterned backings are not implemented")
        if family == "dielectric_grin":
            _validate_grin_lens(lens, lo, lens["max_thickness_m"])
        elif family == "transmitarray":
            _validate_transmitarray_lens(lens, size, shape, fs)
    for side in ("tx", "rx"):
        if sum(l["applies_to"] in (side, "both") for l in lenses) > 1:
            raise ValueError("Cascaded interacting lenses on one propagation leg are not implemented")
    beams = value.get("beams")
    if not isinstance(beams, list) or not 1 <= len(beams) <= 16:
        raise ValueError("beams must contain 1–16 states")
    for b in beams:
        _number(b.get("weight", 1), "beam.weight", 0, 1e6)
        for side in ("tx", "rx"):
            w = b.get(side, {})
            if w.get("kind") not in ("broadside", "steer", "focus", "explicit"):
                raise ValueError("Excitation kind is unsupported")
            if w.get("coherence", "coherent") != "coherent":
                raise ValueError("Independent MIMO channels cannot be coherently summed")
            if w.get("phase_model") not in ("fixed_phase", "true_time_delay"):
                raise ValueError("phase_model must be fixed_phase or true_time_delay")
            _integer(w.get("phase_bits"), "phase_bits", 0, 16)
            if w.get("taper") not in ("uniform", "hann"):
                raise ValueError("taper must be uniform or hann")
            _unit(w.get("direction"), "excitation.direction")
            _vector(w.get("focus_m"), "excitation.focus_m")
            for pair in w.get("weights", []):
                _vector(pair, "complex weight", 2)
        g = b.get("goal", {})
        if g.get("kind") not in capabilities()["goals"]:
            raise ValueError("Goal kind is unsupported")
        if g.get("reference", "world") not in ("world", *ids):
            raise ValueError("Goal reference must be world or a named lens")
        pts = g.get("points_m")
        if not isinstance(pts, list) or not 1 <= len(pts) <= 32:
            raise ValueError("A goal requires 1–32 focus/region samples")
        for pt in pts:
            _vector(pt, "goal point")
        if len(g.get("weights", [])) != len(pts) or sum(g["weights"]) <= 0:
            raise ValueError("Each goal point requires a nonnegative power weight")
        for w in g["weights"]:
            _number(w, "focus weight", 0, 1e6)
        _unit(g.get("direction"), "goal.direction")
        _number(g.get("radius_m"), "radius_m", 1e-6, 100)
    obs = value.get("observation", {})
    _vector(obs.get("origin_m"), "observation.origin_m")
    if obs.get("plane") not in ("xy", "xz", "yz"):
        raise ValueError("observation.plane must be xy, xz or yz")
    ranges = _vector(obs.get("range_m"), "range_m", 2)
    lateral = _vector(obs.get("lateral_m"), "lateral_m", 2)
    if not 0 < ranges[0] < ranges[1] or lateral[0] >= lateral[1]:
        raise ValueError("Observation bounds must be increasing; range must be positive")
    shape = obs.get("grid_shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError("observation.grid_shape must have two integers")
    for n in shape:
        _integer(n, "observation grid", 2, 401)
    if shape[0]*shape[1] > 50000:
        raise ValueError("Observation exceeds 50,000 points; use explicit smaller range slices")
    for point in obs.get("points_m", []):
        _vector(point, "observation point")
    if len(obs.get("points_m", [])) > 50000:
        raise ValueError("Observation exceeds 50,000 explicit points")
    solver = value.get("solver", {})
    _integer(solver.get("quadrature_order"), "quadrature_order", 1, 8)
    _vector(solver.get("domain_min_m"), "domain_min_m")
    _vector(solver.get("domain_max_m"), "domain_max_m")
    if any(a >= b for a, b in zip(solver["domain_min_m"], solver["domain_max_m"])):
        raise ValueError("Full-wave domain bounds must increase")
    _number(solver.get("voxel_size_m"), "voxel_size_m", 1e-7, 1)
    # Scene-declared full-wave cell allowance. It is not the dense discrete-dipole
    # cap: that catalogue limits itself (pngf.MAX_VOXELS) independently, and a
    # uniform-lattice path is additionally bounded by optimization.max_memory_mb.
    _integer(solver.get("max_voxels"), "max_voxels", 1, MAX_SCENE_VOXELS)
    opt = value.get("optimization", {})
    _integer(opt.get("max_evaluations"), "max_evaluations", 1, 10000)
    _number(opt.get("max_seconds"), "max_seconds", 0.1, 86400)
    _number(opt.get("max_memory_mb"), "max_memory_mb", 16, 32768)
    if opt.get("aggregation") not in ("weighted", "worst_case"):
        raise ValueError("aggregation must be weighted or worst_case")
    objectives = opt.get("objectives", [])
    if not isinstance(objectives, list):
        raise ValueError("optimization.objectives must be a list")
    for objective in objectives:
        if not isinstance(objective, dict) or set(objective) - {"metric", "weight", "target", "sense", "scale"}:
            raise ValueError("Objectives use metric, weight and optional target, sense and scale")
        if objective.get("metric") not in OBJECTIVE_METRICS:
            raise ValueError("Objective is unsupported: use target_intensity, two_way_sensitivity, receive_sensitivity or their enhancement metrics; absolute gain/efficiency require calibrated power")
        _number(objective.get("weight"), "objective weight", 0, 1e6)
        if objective.get("target") is not None:
            _number(objective["target"], "objective target", -1e300, 1e300)
        if "sense" in objective and objective["sense"] not in ("maximize", "minimize"):
            raise ValueError("Objective sense must be maximize or minimize")
        if "scale" in objective:
            _number(objective["scale"], "objective scale", 1e-300, 1e300)
            if objective["scale"] <= 0:
                raise ValueError("Objective scale must be positive")
    if opt.get("tolerances"):
        raise ValueError(capabilities()["unsupported"]["tolerance_cases"])
    if value.get("initial_candidate") is not None:
        validate_candidate(value, value["initial_candidate"])
    if "distant_focus" in value:
        validate_distant_focus(value)
    return value


def validate_distant_focus(scene: dict) -> None:
    """Admit explicit bounded demonstration inputs, never inferred sampling."""
    value = scene.get("distant_focus")
    allowed = {"schema", "operation", "requested_target_m", "phase_design_target_m",
               "surface_samples", "reference_surface_samples", "xy_extent_m", "xy_step_m",
               "axial_step_m", "observation_plane_z_m", "array_control", "robustness_cases", "seed"}
    if not isinstance(value, dict) or value.get("schema") != DISTANT_FOCUS_SCHEMA or set(value) != allowed:
        raise ValueError("distant_focus must contain the complete supported demonstration request")
    if value["operation"] not in {"qualification", "observe", "array_control", "collimation"}:
        raise ValueError("Unsupported distant-focus operation")
    if value["array_control"] not in {"reset", "phase_perturbation", "matched_target", "uniform"}:
        raise ValueError("Unsupported fixed-lens array control")
    for key in ("requested_target_m", "phase_design_target_m"):
        point = _vector(value[key], "distant_focus."+key)
        if point[2] < .1:
            raise ValueError("Distant-focus target must be beyond the lens reference plane")
    for key in ("surface_samples", "reference_surface_samples"):
        _integer(value[key], "distant_focus."+key, 32, 640)
    if value["reference_surface_samples"] < value["surface_samples"]:
        raise ValueError("Reference integration cannot be coarser than the production surface")
    extent = _number(value["xy_extent_m"], "xy_extent_m", .01, 1.)
    step = _number(value["xy_step_m"], "xy_step_m", .00025, .01)
    if (math.ceil(2*extent/step)+1)**2 > 100000:
        raise ValueError("Requested dense XY plane exceeds the explicit 100,000-sample bound")
    _number(value["axial_step_m"], "axial_step_m", .001, .05)
    _number(value["observation_plane_z_m"], "observation_plane_z_m", .1, scene["observation"]["range_m"][1])
    _integer(value["robustness_cases"], "robustness_cases", 0, 20)
    _integer(value["seed"], "distant_focus.seed", 0, 2**31-1)
    budget = scene["optimization"]
    if budget["max_evaluations"] > 48 or budget["max_seconds"] > 1200 or budget["max_memory_mb"] > 512:
        raise ValueError("Distant-focus demonstration exceeds its authorized 48-configuration / 1200-second / 512-MiB allowance")
    if len(scene["lenses"]) != 1 or scene["lenses"][0]["family"] != "dielectric_thickness":
        raise ValueError("Distant-focus physical realization requires one supported dielectric height lens")
    lens = scene["lenses"][0]
    if lens["shape"] != "rectangle" or lens["transform"]["rotation_deg"] != [0, 0, 0]:
        raise ValueError("Distant-focus integration currently requires an axis-aligned rectangular lens")
    if len(scene["beams"]) != 1 or scene["solver"]["fidelity"] != "analytical":
        raise ValueError("Distant-focus demonstration requires one beam and explicit analytical fidelity")
    if value["operation"] in {"observe", "array_control"} and scene.get("initial_candidate") is None:
        raise ValueError("Observation and array control require an explicitly retained physical candidate")


def _validate_grin_lens(lens: dict, lo: float, hi: float) -> None:
    """A GRIN/infill lens is admitted only with an explicit user-declared effective-permittivity model."""
    model = lens.get("material", {}).get("effective_permittivity")
    if not isinstance(model, dict):
        raise ValueError("dielectric_grin requires an explicit user-declared effective-permittivity model in material.effective_permittivity "
                         "(a table of infill_fraction -> epsilon_r/loss_tangent, or a named mixing law linear_volume_average / maxwell_garnett "
                         "marked status user_assumed); no characterized infill/permittivity model is supplied.")
    if model.get("model") not in MIXING_MODELS:
        raise ValueError("effective_permittivity.model must be linear_volume_average, maxwell_garnett or table")
    if model.get("status") not in ("user_assumed", "measured", "literature"):
        raise ValueError("effective_permittivity.status must be explicit: user_assumed, measured or literature")
    low, high = _vector(model.get("infill_fraction_range"), "infill_fraction_range", 2)
    if not 0 <= low < high <= 1:
        raise ValueError("infill_fraction_range must satisfy 0 <= low < high <= 1")
    step = _number(model.get("infill_step"), "infill_step", 1e-6, 1)
    if step > high-low+1e-12:
        raise ValueError("infill_step must not exceed the declared infill range")
    if model["model"] == "table":
        rows = model.get("table")
        if not isinstance(rows, list) or len(rows) < 2:
            raise ValueError("A tabulated effective-permittivity model needs at least two infill_fraction rows")
        previous = -1.0
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Effective-permittivity table rows must be mappings")
            fraction = _number(row.get("infill_fraction"), "table.infill_fraction", 0, 1)
            if fraction <= previous:
                raise ValueError("table.infill_fraction must be strictly increasing")
            previous = fraction
            _number(row.get("epsilon_r"), "table.epsilon_r", 1, 100)
            _number(row.get("loss_tangent"), "table.loss_tangent", 0, 2)
        if low < rows[0]["infill_fraction"]-1e-12 or high > rows[-1]["infill_fraction"]+1e-12:
            raise ValueError("infill_fraction_range extends outside the tabulated infill domain; no extrapolation of the effective permittivity")
    slab = _number(lens.get("slab_thickness_m"), "slab_thickness_m", lo, hi)
    if slab <= 0:
        raise ValueError("slab_thickness_m must be positive for a GRIN/infill lens")


def _validate_transmitarray_lens(lens: dict, size: list[float], shape: list[int], frequencies: list[float]) -> None:
    table = lens.get("cell_table")
    if table is None:
        raise ValueError("transmitarray requires a characterized unit-cell table embedded as lens.cell_table (schema metahz.lens-unit-cell-table/v1) "
                         "with complex transmission/reflection per state, a frequency grid, incidence/polarization validity, stackup, reference planes "
                         "and provenance/qualification status; no qualified library exists yet (UC-002 undelivered), only a labelled development fixture.")
    table = validate_unit_cell_table(table)
    grid = table["frequency_grid_Hz"]
    for frequency in frequencies:
        if frequency < grid[0]-1e-6 or frequency > grid[-1]+1e-6:
            raise ValueError(f"Requested frequency {frequency:g} Hz lies outside the unit-cell table frequency domain {grid[0]:g}-{grid[-1]:g} Hz; no extrapolation")
    for extent, count in zip(size, shape):
        if abs(extent/count-table["cell_pitch_m"]) > 1e-9:
            raise ValueError(f"Lens cell pitch {extent/count:.6g} m differs from the characterized unit-cell pitch {table['cell_pitch_m']:.6g} m; "
                             "the table is valid only at its characterized pitch")


def validate_unit_cell_table(table: Any) -> dict[str, Any]:
    """Structural admission of a characterized unit-cell table.

    Qualification status is carried as declared; this function checks the
    declaration's structure and passivity and never verifies a campaign.
    A synthetic fixture can never be labelled characterized or qualified.
    """
    if not isinstance(table, dict) or table.get("schema") not in UNIT_CELL_TABLE_SCHEMAS:
        raise ValueError(f"Unit-cell table schema must be {' or '.join(UNIT_CELL_TABLE_SCHEMAS)}")
    if table["schema"] == UNIT_CELL_TABLE_SCHEMA_V2:
        if table.get("kind") not in UNIT_CELL_TABLE_KINDS:
            raise ValueError("Unit-cell table v2 kind must be transmissive or reflective")
        if table["kind"] == "reflective":
            raise ValueError(REFLECTIVE_UNIT_CELL_TABLE_REASON)
    _finite_tree(table)
    value = copy.deepcopy(table)
    if not isinstance(value.get("id"), str) or not value["id"]:
        raise ValueError("Unit-cell table requires an id")
    status = value.get("status")
    if status not in UNIT_CELL_STATUSES:
        raise ValueError(f"Unit-cell table status must be one of {', '.join(UNIT_CELL_STATUSES)}")
    provenance = value.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("source"), str) or not provenance["source"] or type(provenance.get("synthetic")) is not bool:
        raise ValueError("Unit-cell table provenance requires a source string and an explicit synthetic flag")
    if provenance["synthetic"] and status != "development_fixture_not_qualified":
        raise ValueError("A synthetic unit-cell fixture can never be labelled characterized or qualified")
    if status == "qualified":
        qualification = value.get("qualification")
        if (not isinstance(qualification, dict)
                or any(not isinstance(qualification.get(key), str) or not qualification[key] for key in ("campaign_id", "solver", "evidence"))):
            raise ValueError("A qualified unit-cell table must declare qualification.campaign_id, solver and evidence; this evaluator records but does not verify them")
    _number(value.get("cell_pitch_m"), "cell_pitch_m", 1e-6, 0.1)
    stackup = value.get("stackup")
    if not isinstance(stackup, dict):
        raise ValueError("Unit-cell table requires a stackup")
    _number(stackup.get("total_thickness_m"), "stackup.total_thickness_m", 0, 0.1)
    layers = stackup.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= 64:
        raise ValueError("stackup.layers must list 1-64 layers")
    for layer in layers:
        if not isinstance(layer, dict) or not isinstance(layer.get("name"), str) or not isinstance(layer.get("material"), str):
            raise ValueError("Each stackup layer needs a name and material")
        _number(layer.get("thickness_m"), "layer thickness_m", 0, 0.1)
    planes = stackup.get("reference_planes")
    if not isinstance(planes, dict) or any(not isinstance(planes.get(key), str) or not planes[key] for key in ("input", "output")):
        raise ValueError("stackup.reference_planes must name the input and output reference planes")
    if not isinstance(value.get("materials"), list):
        raise ValueError("Unit-cell table requires a materials list")
    grid = value.get("frequency_grid_Hz")
    if not isinstance(grid, list) or not 1 <= len(grid) <= 64:
        raise ValueError("frequency_grid_Hz must contain 1-64 frequencies")
    previous = 0.0
    for frequency in grid:
        frequency = _number(frequency, "frequency_grid_Hz", 1e6, 1e12)
        if frequency <= previous:
            raise ValueError("frequency_grid_Hz must be strictly increasing")
        previous = frequency
    validity = value.get("validity")
    if not isinstance(validity, dict):
        raise ValueError("Unit-cell table requires a validity block")
    span = validity.get("frequency_Hz", [grid[0], grid[-1]])
    if (not isinstance(span, list) or len(span) != 2
            or [_number(v, "validity.frequency_Hz", 1e6, 1e12) for v in span] != [grid[0], grid[-1]]):
        raise ValueError("validity.frequency_Hz must equal the characterized frequency grid span; no extrapolation")
    validity["frequency_Hz"] = [grid[0], grid[-1]]
    theta = _vector(validity.get("incidence_theta_deg"), "validity.incidence_theta_deg", 2)
    if theta[0] != 0 or not 0 < theta[1] <= 89:
        raise ValueError("validity.incidence_theta_deg must be [0, maximum] with 0 < maximum <= 89 degrees")
    polarization = validity.get("polarization")
    if not isinstance(polarization, dict) or polarization.get("basis") != "linear":
        raise ValueError("validity.polarization must declare a linear basis with axis_local and minimum_copolar_fraction")
    _unit(polarization.get("axis_local"), "validity.polarization.axis_local")
    if abs(polarization["axis_local"][2]) > 1e-9:
        raise ValueError("validity.polarization.axis_local must lie in the lens plane")
    _number(polarization.get("minimum_copolar_fraction"), "minimum_copolar_fraction", 1e-6, 1)
    states = value.get("states")
    if not isinstance(states, list) or not 2 <= len(states) <= 256:
        raise ValueError("Unit-cell table requires 2-256 characterized states")
    ids = set()
    for state in states:
        if not isinstance(state, dict) or not isinstance(state.get("id"), str) or not state["id"] or state["id"] in ids:
            raise ValueError("Each unit-cell state needs a unique id")
        ids.add(state["id"])
        for key in ("transmission", "reflection"):
            rows = state.get(key)
            if not isinstance(rows, list) or len(rows) != len(grid):
                raise ValueError(f"State {state['id']} {key} must give one complex [real, imaginary] pair per grid frequency")
            for pair in rows:
                _vector(pair, f"state {key}", 2)
        for t, r in zip(state["transmission"], state["reflection"]):
            if t[0]**2+t[1]**2+r[0]**2+r[1]**2 > 1+1e-9:
                raise ValueError(f"State {state['id']} violates passivity: |t|^2 + |r|^2 exceeds 1")
    if value["schema"] == UNIT_CELL_TABLE_SCHEMA_V2:
        _validate_unit_cell_table_v2(value)
    return value


def _validate_unit_cell_table_v2(value: dict[str, Any]) -> None:
    """The v2 blocks of a transmissive table; they never change how the table is consumed."""
    provenance, states = value["provenance"], value["states"]
    if provenance.get("solver") not in UNIT_CELL_TABLE_SOLVERS and not (provenance["synthetic"] and provenance.get("solver") is None):
        raise ValueError("Unit-cell table v2 provenance.solver must be harp, hfss_touchstone or analytical_tlm")
    if "engine" in provenance and provenance["engine"] is not None and (not isinstance(provenance["engine"], str) or len(provenance["engine"]) > 200):
        raise ValueError("Unit-cell table v2 provenance.engine must be a short string")
    if provenance["source"] == "Unit Cell Designer" and value["status"] == "qualified":
        raise ValueError("A table computed by the Unit Cell Designer is never qualified")
    swept = value.get("swept_variable")
    if (not isinstance(swept, dict) or not isinstance(swept.get("name"), str) or not swept["name"] or len(swept["name"]) > 64
            or not isinstance(swept.get("unit"), str) or len(swept["unit"]) > 32):
        raise ValueError("Unit-cell table v2 swept_variable needs a name and a unit")
    values = swept.get("values")
    if not isinstance(values, list) or len(values) != len(states):
        raise ValueError("Unit-cell table v2 swept_variable.values must give one value per state")
    for item in values:
        _number(item, "swept_variable.values", -1e12, 1e12)
    project = value.get("project")
    if not isinstance(project, dict):
        raise ValueError("Unit-cell table v2 requires the project block it was computed from")
    if "template" in project and project["template"] is not None and (not isinstance(project["template"], str) or len(project["template"]) > 64):
        raise ValueError("Unit-cell table v2 project.template must be a short string")
    for key in ("variables", "materials", "parts"):
        rows = project.get(key)
        if not isinstance(rows, list) or len(rows) > 256 or any(not isinstance(row, dict) or len(row) > 64 for row in rows):
            raise ValueError(f"Unit-cell table v2 project.{key} must be a list of at most 256 mappings")
    planes = value.get("reference_planes_m")
    if not isinstance(planes, dict):
        raise ValueError("Unit-cell table v2 requires reference_planes_m")
    for key in ("reflection", "transmission"):
        _number(planes.get(key), f"reference_planes_m.{key}", -1, 1)


def physics_equal(left: dict, right: dict) -> bool:
    """Exact structured identity, excluding UI revision; no agent hash workflow."""
    a, b = copy.deepcopy(left), copy.deepcopy(right)
    for x in (a, b):
        x.pop("revision", None)
        x.pop("id", None)
    return a == b
