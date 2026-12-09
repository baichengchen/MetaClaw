"""Requested families (reflective PEC-backed dielectric, metal zone plate, GRIN/infill,
transmitarray tables) and Gate C target handling around the real evaluator.

Numerical tolerances here are declared test tolerances of the implemented
scalar models; they are not RF acceptance thresholds.
"""
import copy
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_core.lens_contract import (C0, capabilities, default_scene, development_unit_cell_fixture, dielectric_grin_scene,
                                         family_example_scenes, metal_zone_plate_scene, reflective_metal_backed_scene,
                                         transmitarray_fixture_scene, validate_scene, validate_unit_cell_table)
from metaclaw_solvers.lens.analytical import (analytical_fields, compile_candidate, effective_permittivity, evaluate,
                                              grounded_slab_reflection, lens_grid, realize_reflective_thickness, surface_response,
                                              uniform_control, unit_cell_transmission)
from metaclaw_solvers.lens.geometry import export_geometry, indexed_mesh, pixel_outlines
from metaclaw_solvers.lens.search import _candidate, optimize, variables
from metaclaw_solvers.lens.worker import export_result

MATERIAL = {"epsilon_r": 2.57, "loss_tangent": 0.015}
LOSSLESS = {"epsilon_r": 2.57, "loss_tangent": 0.0}
EXAMPLES = Path(__file__).resolve().parents[3]/"docs"/"lens-designer"/"examples"


def small(scene, grid=(9, 11)):
    scene["frequencies_Hz"] = [63e9]
    scene["observation"]["grid_shape"] = list(grid)
    return scene


def signed_volume(points, faces):
    shifted = points[faces]-points.mean(axis=0)
    return float(np.einsum("ij,ij->i", shifted[:, 0], np.cross(shifted[:, 1], shifted[:, 2])).sum()/6)


# --- reflective PEC-backed dielectric -------------------------------------------------------

def test_grounded_slab_reflection_known_answers():
    f = 63e9
    assert grounded_slab_reflection(0.0, f, MATERIAL) == pytest.approx(-1)
    assert grounded_slab_reflection(0.0, f, MATERIAL, reference="face") == pytest.approx(-1)
    quarter = C0/f/math.sqrt(2.57)/4
    assert grounded_slab_reflection(quarter, f, LOSSLESS, reference="face") == pytest.approx(1, abs=1e-12)
    heights = np.linspace(0, 0.01, 400)
    np.testing.assert_allclose(np.abs(grounded_slab_reflection(heights, f, LOSSLESS)), 1, atol=1e-12)
    assert np.all(np.abs(grounded_slab_reflection(heights[1:], f, MATERIAL)) < 1)
    # Transmission-line form Z_in = j eta_d tan(k_d h) agrees with the closed form.
    n = np.sqrt(complex(2.57, -2.57*0.015))
    k = 2*np.pi*f/C0
    for h in (0.0003, 0.0011, 0.0024):
        z_in = 1j*(1/n)*np.tan(k*n*h)
        assert grounded_slab_reflection(h, f, MATERIAL, reference="face") == pytest.approx((z_in-1)/(z_in+1), rel=1e-12)
        assert grounded_slab_reflection(h, f, MATERIAL) == pytest.approx(grounded_slab_reflection(h, f, MATERIAL, reference="face")*np.exp(2j*k*h), rel=1e-12)


def test_reflective_thickness_inversion_is_quantized_bounded_and_improves_with_finer_steps():
    scene = reflective_metal_backed_scene()
    lens = scene["lenses"][0]
    rng = np.random.default_rng(3)
    phase = rng.uniform(-np.pi, np.pi, 256)
    active = np.ones(256, dtype=bool)
    coarse, info = realize_reflective_thickness(phase, lens, 63e9, active)
    assert info["method"].startswith("arg Gamma(h) inverted on the first monotone branch")
    assert np.all(coarse >= lens["min_thickness_m"]-1e-12) and np.all(coarse <= info["branch_end_thickness_m"]+1e-12)
    np.testing.assert_allclose((coarse-lens["min_thickness_m"])/lens["thickness_step_m"], np.round((coarse-lens["min_thickness_m"])/lens["thickness_step_m"]), atol=1e-7)
    assert 0 < info["phase_span_rad"] <= 2*np.pi+1e-9
    assert info["rms_error_rad"] <= info["max_error_rad"] <= np.pi
    fine_lens = dict(lens, thickness_step_m=0.00005)
    fine, fine_info = realize_reflective_thickness(phase, fine_lens, 63e9, active)
    assert fine_info["realizable_levels"] > info["realizable_levels"]
    assert fine_info["rms_error_rad"] < info["rms_error_rad"]
    # Realized coefficients follow the seed after the reported piston.
    realized = np.angle(grounded_slab_reflection(fine, 63e9, MATERIAL))
    residual = np.angle(np.exp(1j*(realized-phase-fine_info["piston_rad"])))
    assert float(np.sqrt(np.mean(residual**2))) == pytest.approx(fine_info["rms_error_rad"], rel=1e-9)


def test_flat_pec_reflection_converges_to_image_theory():
    """h -> 0 gives Gamma = -1; the source-side reflected field must approach the image field as the plate grows."""
    f = 63e9
    k = 2*np.pi*f/C0
    pitch = C0/f/2
    errors = []
    for cells in (16, 32, 64):
        scene = default_scene()
        scene["frequencies_Hz"] = [f]
        for side in ("tx", "rx"):
            scene[side].update(kind="single", element_model="isotropic_scalar")
        lens = scene["lenses"][0]
        lens.update(interaction="reflective", min_thickness_m=0.0, max_thickness_m=0.0, size_m=[cells*pitch]*2, grid_shape=[cells, cells])
        lens["transform"]["position_m"] = [0, 0, 0.05]
        scene["beams"][0]["goal"]["points_m"] = [[0.004, 0, 0.02]]
        candidate = compile_candidate(scene)
        assert set(candidate["lenses"][0]["thickness_m"]) == {0.0}
        point = np.array([[0.004, 0, 0.02]])
        fields = analytical_fields(scene, candidate, point, f, scene["beams"][0])
        reflected = (fields["tx"]-fields["bare_tx"])[0]
        image_distance = np.linalg.norm(point[0]-np.array([0, 0, 0.1]))
        image = -np.exp(-1j*k*image_distance)/image_distance*np.array([1, 0, 0])
        errors.append(float(np.linalg.norm(reflected-image)/np.linalg.norm(image)))
    assert errors[0] > errors[1] > errors[2], errors
    assert errors[2] < 0.1, errors


@pytest.mark.parametrize("edit,match", [
    (lambda s: s["observation"].update(origin_m=[0, 0, 0.1], range_m=[0.01, 0.2], grid_shape=[5, 5]), "shadowed/undefined"),
    (lambda s: s["beams"][0]["goal"].update(points_m=[[0, 0, 0.3]]), "source side of the lens plane"),
    (lambda s: s["beams"][0]["goal"].update(kind="collimation", direction=[0, 0, 1]), "collimate back toward the source side"),
    (lambda s: s["tx"]["transform"].update(position_m=[0, 0, 0.12]) or s["rx"]["transform"].update(position_m=[0, 0, 0.12]), "in front of reflective lens"),
])
def test_reflective_wrong_side_geometry_is_rejected_precisely(edit, match):
    scene = small(reflective_metal_backed_scene())
    edit(scene)
    with pytest.raises(ValueError, match=match):
        evaluate(scene)


@pytest.mark.parametrize("family", ["metal_zone_plate", "dielectric_grin", "transmitarray"])
def test_reflective_interaction_stays_precisely_unsupported_for_other_families(family):
    scene = {"metal_zone_plate": metal_zone_plate_scene, "dielectric_grin": dielectric_grin_scene,
             "transmitarray": transmitarray_fixture_scene}[family]()
    scene["lenses"][0]["interaction"] = "reflective"
    with pytest.raises(ValueError, match="not (implemented|modeled)"):
        validate_scene(scene)


def test_reflective_example_evaluates_exports_solid_and_backing(tmp_path):
    scene = small(reflective_metal_backed_scene())
    result = evaluate(scene)
    result["run_id"] = "0123456789ab"
    metrics = result["metrics"]
    assert metrics["target_intensity"] > 0 and metrics["bare_target_intensity"] > 0
    assert 0 < metrics["local_slab_reflection_fraction"] <= 1
    surface = result["surfaces"][0]
    assert surface["response_kind"] == "reflection" and "reflection" in surface and "transmission" not in surface
    assert surface["realization_class"] == "physical_passive_geometry"
    assert result["provenance"]["control_classes"]["lenses"]["lens-1"] == "physical_passive_geometry"
    assert result["provenance"]["control_classes"]["electronic_tuning"]["supported"] is False
    lens = result["candidate"]["lenses"][0]
    assert lens["synthesis"]["family"] == "dielectric_thickness" and lens["synthesis"]["interaction"] == "reflective"
    export_result(tmp_path, result)
    assert "lens.stl" in result["artifacts"] and "geometry.npz" in result["artifacts"]
    points, faces = indexed_mesh(lens)
    assert signed_volume(points, faces) == pytest.approx((0.04/16)**2*sum(lens["thickness_m"]), rel=2e-12)
    assert points[:, 2].max() == pytest.approx(0.1) and points[:, 2].min() < 0.1  # dielectric faces the source below the PEC plane
    backing = result["geometry_export"]["pec_backing"][0]
    assert backing["thickness_m"] == 0.0 and backing["lens_id"] == "lens-1"
    np.testing.assert_allclose(backing["footprint_world_m"], [[-.02, -.02, .1], [.02, -.02, .1], [.02, .02, .1], [-.02, .02, .1]], atol=1e-12)
    with np.load(tmp_path/"geometry.npz", allow_pickle=False) as mesh:
        assert mesh["pec_backing_thickness_m"].tolist() == [0.0]
        assert mesh["pec_backing_lens_index"].tolist() == [0]
    rows = list(csv.DictReader((tmp_path/"geometry.csv").open()))
    assert rows[0]["interaction"] == "reflective" and rows[0]["mask"] == ""
    from metaclaw_solvers.lens.pngf import PngfAdmissionError
    with pytest.raises(PngfAdmissionError, match="transmissive thickness lens"):
        evaluate(scene, fidelity="pngf")


def test_ideal_reflective_sheet_is_lossless_specification():
    scene = small(reflective_metal_backed_scene())
    scene["lenses"][0]["family"] = "ideal_phase_sheet"
    result = evaluate(scene)
    lens = result["candidate"]["lenses"][0]
    np.testing.assert_allclose(np.abs(surface_response(lens, 63e9)), 1)
    assert set(lens["thickness_m"]) == {0.0}
    assert result["provenance"]["control_classes"]["lenses"]["lens-1"] == "ideal_phase_prescription"
    assert "fabrication_export" not in result


# --- metal zone plate ------------------------------------------------------------------------

def test_zone_plate_zones_follow_classic_fresnel_radii_for_on_axis_source():
    f = 63e9
    wavelength = C0/f
    scene = metal_zone_plate_scene()
    scene["frequencies_Hz"] = [f]
    for side in ("tx", "rx"):
        scene[side].update(kind="single", element_model="isotropic_scalar")
    lens = scene["lenses"][0]
    lens.update(size_m=[31*0.0025, 31*0.0025], grid_shape=[31, 31])
    lens["transform"]["position_m"] = [0, 0, 0.05]
    scene["beams"][0]["goal"]["points_m"] = [[0, 0, 0.25]]
    candidate = compile_candidate(scene)
    mask = np.asarray(candidate["lenses"][0]["mask"])
    points, cells, _, _ = lens_grid(lens)
    radius = np.linalg.norm(points[:, :2], axis=1)
    extra_path = (np.sqrt(radius**2+0.05**2)-0.05)+(np.sqrt(radius**2+0.2**2)-0.2)
    classic_open = (np.floor(extra_path/(wavelength/2)).astype(int) % 2) == 0
    assert np.array_equal(mask[cells] == 1, classic_open)
    assert mask[cells].min() == 0 and mask[cells].max() == 1
    assert candidate["lenses"][0]["synthesis"]["opaque_cells"] > 0


def test_zone_plate_concentrates_more_than_bare_and_exports_pattern(tmp_path):
    scene = small(metal_zone_plate_scene())
    result = evaluate(scene)
    result["run_id"] = "0123456789ab"
    metrics = result["metrics"]
    assert metrics["target_intensity"] > metrics["bare_target_intensity"], (metrics["target_intensity"], metrics["bare_target_intensity"])
    lens = result["candidate"]["lenses"][0]
    assert set(lens["mask"]) == {0, 1} and set(lens["thickness_m"]) == {0.0}
    surface = result["surfaces"][0]
    assert surface["phase_realization_rms_rad"] is None and surface["realization_note"].startswith("binary amplitude mask")
    # A fully open control screen recovers the bare field exactly.
    control = evaluate(scene, uniform_control(result["candidate"]))
    assert control["metrics"]["target_intensity"] == pytest.approx(control["metrics"]["bare_target_intensity"], rel=1e-12)
    export_result(tmp_path, result)
    assert "pattern.yaml" in result["artifacts"] and "pattern.csv" in result["artifacts"]
    assert not (tmp_path/"lens.stl").exists() and not (tmp_path/"geometry.npz").exists()
    pattern = yaml_io.read_yaml(tmp_path/"pattern.yaml")["patterns"][0]
    assert pattern["candidate_id"] == result["candidate"]["id"] and pattern["mask_row_major"] == lens["mask"]
    assert pattern["polylines"] and all(p["closed"] and p["vertex_count"] >= 4 for p in pattern["polylines"])
    assert {p["orientation"] for p in pattern["polylines"]} <= {"ccw_outer_opaque_boundary", "cw_hole_open_inside_opaque"}
    rows = list(csv.DictReader((tmp_path/"geometry.csv").open()))
    assert {row["mask"] for row in rows} == {"0", "1"}
    from metaclaw_solvers.lens.pngf import PngfAdmissionError
    with pytest.raises(PngfAdmissionError, match="transmissive thickness lens"):
        evaluate(scene, fidelity="pngf")


def test_pixel_outlines_known_answers():
    single = np.zeros((3, 3), dtype=bool)
    single[1, 1] = True
    loops = pixel_outlines(single)
    assert loops == [[(1, 1), (2, 1), (2, 2), (1, 2)]]
    diagonal = np.zeros((2, 2), dtype=bool)
    diagonal[0, 0] = diagonal[1, 1] = True
    assert len(pixel_outlines(diagonal)) == 2
    ring = np.ones((3, 3), dtype=bool)
    ring[1, 1] = False
    loops = pixel_outlines(ring)
    areas = [0.5*sum(x0*y1-x1*y0 for (x0, y0), (x1, y1) in zip(loop, loop[1:]+loop[:1])) for loop in loops]
    assert sorted(areas) == [-1.0, 9.0]


def test_zone_plate_search_variables_are_binary_masks_not_thickness():
    scene = metal_zone_plate_scene()
    initial = compile_candidate(scene)
    definitions = variables(scene, initial)
    assert [entry["path"] for entry in definitions] == ["candidate.lenses.0.mask.0", "candidate.lenses.0.transform.position_m.2"]
    _, candidate = _candidate(scene, initial, definitions, [1.0, 0.04], 3)
    assert candidate["lenses"][0]["mask"][0] == 1 and type(candidate["lenses"][0]["mask"][0]) is int
    scene["optimization"]["variables"] = [{"path": "candidate.lenses.0.thickness_m.0", "lower": 0, "upper": 0.001, "step": 0.0002}]
    with pytest.raises(ValueError, match="zone plates edit mask"):
        variables(scene, initial)


# --- GRIN / infill --------------------------------------------------------------------------

def test_effective_permittivity_models_and_domain():
    material = dict(MATERIAL, effective_permittivity={"model": "linear_volume_average", "status": "user_assumed",
                                                      "infill_fraction_range": [0.1, 1.0], "infill_step": 0.05})
    bulk = complex(2.57, -2.57*0.015)
    assert effective_permittivity(material, 0.0) == pytest.approx(1)
    assert effective_permittivity(material, 1.0) == pytest.approx(bulk)
    assert effective_permittivity(material, 0.5) == pytest.approx(1+0.5*(bulk-1))
    material["effective_permittivity"]["model"] = "maxwell_garnett"
    assert effective_permittivity(material, 0.0) == pytest.approx(1)
    assert effective_permittivity(material, 1.0) == pytest.approx(bulk)
    assert effective_permittivity(material, 0.5) == pytest.approx(1+3*0.5*(bulk-1)/(bulk+2-0.5*(bulk-1)))
    material["effective_permittivity"] = {"model": "table", "status": "measured", "infill_fraction_range": [0.2, 0.8], "infill_step": 0.1,
                                          "table": [{"infill_fraction": 0.2, "epsilon_r": 1.3, "loss_tangent": 0.003},
                                                    {"infill_fraction": 0.8, "epsilon_r": 2.1, "loss_tangent": 0.011}]}
    assert effective_permittivity(material, 0.5) == pytest.approx(1.7*(1-0.007j))
    with pytest.raises(ValueError, match="no extrapolation"):
        effective_permittivity(material, 0.9)
    scene = dielectric_grin_scene()
    del scene["lenses"][0]["material"]["effective_permittivity"]
    with pytest.raises(ValueError, match="characterized"):
        validate_scene(scene)
    scene = dielectric_grin_scene()
    scene["lenses"][0]["material"]["effective_permittivity"] = dict(material["effective_permittivity"], infill_fraction_range=[0.1, 0.8])
    with pytest.raises(ValueError, match="outside the tabulated infill domain"):
        validate_scene(scene)


def test_grin_example_realizes_quantized_infill_and_exports_map(tmp_path):
    scene = small(dielectric_grin_scene())
    result = evaluate(scene)
    result["run_id"] = "0123456789ab"
    lens = result["candidate"]["lenses"][0]
    infill = np.asarray(lens["infill_fraction"])
    assert np.all(infill >= 0.1-1e-12) and np.all(infill <= 1+1e-12)
    np.testing.assert_allclose((infill-0.1)/0.05, np.round((infill-0.1)/0.05), atol=1e-7)
    assert set(lens["thickness_m"]) == {0.008}
    assert lens["synthesis"]["mixing_model"] == "linear_volume_average" and lens["synthesis"]["realizable_levels"] == 19
    metrics = result["metrics"]
    assert metrics["target_intensity"] > 0 and 0 < metrics["local_slab_transmission_fraction"] <= 1
    assert result["surfaces"][0]["phase_realization_rms_rad"] < 1
    assert result["provenance"]["control_classes"]["qualification_labels"]["lens-1"].startswith("analytical_approximation_with_user_assumed")
    export_result(tmp_path, result)
    assert {"infill.csv", "lens.stl", "geometry.npz"} <= set(result["artifacts"])
    assert "infill is in infill.csv" in result["fabrication_export"]["scope"]
    rows = list(csv.DictReader((tmp_path/"infill.csv").open()))
    assert len(rows) == 256 and rows[0]["mixing_model"] == "linear_volume_average"
    assert float(rows[3]["epsilon_r_eff"]) == pytest.approx(1+float(rows[3]["infill_fraction"])*(2.57-1))
    from metaclaw_solvers.lens.pngf import PngfAdmissionError
    with pytest.raises(PngfAdmissionError, match="transmissive thickness lens"):
        evaluate(scene, fidelity="pngf")
    initial = compile_candidate(scene)
    assert [entry["path"] for entry in variables(scene, initial)][0] == "candidate.lenses.0.infill_fraction.0"
    scene["optimization"]["variables"] = [{"path": "candidate.lenses.0.thickness_m.0", "lower": 0.001, "upper": 0.01, "step": 0.0002}]
    with pytest.raises(ValueError, match="GRIN edits infill_fraction"):
        variables(scene, initial)


# --- transmitarray table contract ------------------------------------------------------------

def test_unit_cell_table_contract_rules():
    fixture = validate_unit_cell_table(development_unit_cell_fixture())
    assert fixture["status"] == "development_fixture_not_qualified" and len(fixture["states"]) == 8
    relabelled = development_unit_cell_fixture()
    relabelled["status"] = "qualified"
    with pytest.raises(ValueError, match="never be labelled"):
        validate_unit_cell_table(relabelled)
    unqualified = development_unit_cell_fixture()
    unqualified["provenance"]["synthetic"] = False
    unqualified["status"] = "qualified"
    with pytest.raises(ValueError, match="campaign_id"):
        validate_unit_cell_table(unqualified)
    active = development_unit_cell_fixture()
    active["states"][0]["transmission"][0] = [1.0, 0.3]
    with pytest.raises(ValueError, match="passivity"):
        validate_unit_cell_table(active)
    for key, match in (("validity", "validity block"), ("stackup", "requires a stackup"), ("frequency_grid_Hz", "frequency_grid_Hz")):
        broken = development_unit_cell_fixture()
        del broken[key]
        with pytest.raises(ValueError, match=match):
            validate_unit_cell_table(broken)


@pytest.mark.parametrize("edit,match", [
    (lambda s: s.update(frequencies_Hz=[62e9, 63e9], reference_frequency_Hz=63e9), "outside the unit-cell table frequency domain"),
    (lambda s: s["lenses"][0].update(size_m=[0.048, 0.048]), "characterized unit-cell pitch"),
    (lambda s: s["lenses"][0]["transform"].update(position_m=[0, 0, 0.03]), "exceeds the characterized validity"),
    (lambda s: (s["tx"].update(polarization=[0, 1, 0]), s["rx"].update(polarization=[0, 1, 0])), "polarization validity is not met"),
])
def test_transmitarray_domain_is_checked_not_extrapolated(edit, match):
    scene = small(transmitarray_fixture_scene())
    edit(scene)
    with pytest.raises(ValueError, match=match):
        evaluate(scene)


def test_unit_cell_interpolation_inside_grid_only():
    table = development_unit_cell_fixture()
    exact = unit_cell_transmission(table, [0, 3], 63e9)
    assert exact[0] == pytest.approx(complex(*table["states"][0]["transmission"][1]))
    assert exact[1] == pytest.approx(complex(*table["states"][3]["transmission"][1]))
    middle = unit_cell_transmission(table, [2], 62.75e9)[0]
    expected = (complex(*table["states"][2]["transmission"][0])+complex(*table["states"][2]["transmission"][1]))/2
    assert middle == pytest.approx(expected)
    with pytest.raises(ValueError, match="no extrapolation"):
        unit_cell_transmission(table, [0], 64e9)


def test_transmitarray_fixture_evaluates_and_carries_its_label(tmp_path):
    scene = small(transmitarray_fixture_scene())
    result = evaluate(scene)
    result["run_id"] = "0123456789ab"
    lens = result["candidate"]["lenses"][0]
    assert all(type(s) is int and 0 <= s < 8 for s in lens["state_index"])
    assert set(lens["thickness_m"]) == {0.0006}
    assert lens["synthesis"]["table_status"] == "development_fixture_not_qualified"
    assert result["surfaces"][0]["qualification"] == "development_fixture_not_qualified"
    assert result["provenance"]["control_classes"]["lenses"]["lens-1"] == "characterized_cell_table"
    assert "development_fixture_not_qualified" in result["provenance"]["control_classes"]["qualification_labels"]["lens-1"]
    assert any("development_fixture_not_qualified" in item for item in result["limitations"])
    assert result["metrics"]["target_intensity"] > 0
    export_result(tmp_path, result)
    assert {"cell-states.csv", "unit-cell-table.yaml"} <= set(result["artifacts"]) and "lens.stl" not in result["artifacts"]
    assert result["state_map_export"]["qualification"] == {"lens-1": "development_fixture_not_qualified"}
    rows = list(csv.DictReader((tmp_path/"cell-states.csv").open()))
    assert len(rows) == 256 and rows[0]["table_status"] == "development_fixture_not_qualified"
    assert all(abs(float(row["phase_error_rad_after_piston"])) <= math.pi/8+1e-9 for row in rows)
    assert yaml_io.read_yaml(tmp_path/"unit-cell-table.yaml")["tables"]["lens-1"]["id"] == "development-fixture-63ghz-synthetic"
    from metaclaw_solvers.lens.pngf import PngfAdmissionError
    with pytest.raises(PngfAdmissionError, match="transmissive thickness lens"):
        evaluate(scene, fidelity="pngf")
    initial = compile_candidate(scene)
    assert [entry["path"] for entry in variables(scene, initial)][0] == "candidate.lenses.0.state_index.0"
    _, candidate = _candidate(scene, initial, variables(scene, initial), [5.0, 0.1], 2)
    assert candidate["lenses"][0]["state_index"][0] == 5 and type(candidate["lenses"][0]["state_index"][0]) is int


# --- Gate C targets ---------------------------------------------------------------------------

def tiny_scene():
    scene = default_scene()
    scene["frequencies_Hz"] = [63e9]
    for side in ("tx", "rx"):
        scene[side].update(kind="single", element_model="isotropic_scalar")
    scene["lenses"][0].update(size_m=[0.02, 0.02], grid_shape=[8, 8])
    scene["observation"]["grid_shape"] = [9, 11]
    return scene


def test_objective_targets_report_met_not_met_or_unspecified():
    scene = tiny_scene()
    result = evaluate(scene)
    assert result["objectives"][0]["target_status"] == "unspecified"
    assert result["target_summary"] == {**result["target_summary"], "declared_targets": 0, "overall": "unspecified"}
    value = result["metrics"]["target_intensity"]
    scene["optimization"]["objectives"] = [{"metric": "target_intensity", "weight": 1, "target": value*10},
                                           {"metric": "focus_position_error_m", "weight": 1, "target": 5.0},
                                           {"metric": "sidelobe_ratio", "weight": 1}]
    result = evaluate(scene)
    statuses = {row["metric"]: row["target_status"] for row in result["objectives"]}
    assert statuses == {"target_intensity": "not_met", "focus_position_error_m": "met", "sidelobe_ratio": "unspecified"}
    assert result["target_summary"]["overall"] == "not_met" and result["target_summary"]["unspecified"] == 1
    assert result["objectives"][0]["binding"].startswith("beam-weighted relative |E|^2")
    assert result["objectives"][0]["observation"]["plane"] == "xz" and result["objectives"][0]["polarization"]["tx_local"] == [1, 0, 0]
    scene["optimization"]["objectives"] = [{"metric": "target_intensity", "weight": 1, "target": value*0.5, "sense": "maximize"}]
    assert evaluate(scene)["target_summary"]["overall"] == "met"
    scene["optimization"]["objectives"] = [{"metric": "target_intensity", "weight": 1, "target": None}]
    assert evaluate(scene)["target_summary"]["overall"] == "unspecified"
    scene["optimization"]["objectives"] = [{"metric": "target_intensity", "weight": 1, "threshold": 3}]
    with pytest.raises(ValueError, match="optional target, sense and scale"):
        validate_scene(scene)


def test_search_target_status_is_three_valued_and_never_a_pass_without_targets():
    scene = tiny_scene()
    scene["optimization"].update(max_evaluations=5, max_seconds=60., variables=[
        {"path": "candidate.lenses.0.thickness_m.0", "lower": 0.0004, "upper": 0.001, "step": 0.0002}])
    result = optimize(scene, fidelity="analytical", mode="ga")
    assert result["search"]["target_status"] == "unspecified" and result["search"]["targets_met"] is False
    assert result["search"]["target_summary"]["declared_targets"] == 0
    scene["optimization"]["objectives"] = [{"metric": "target_intensity", "weight": 1, "target": 1e30}]
    result = optimize(scene, fidelity="analytical", mode="ga")
    assert result["search"]["target_status"] == "not_met" and result["search"]["targets_met"] is False
    scene["optimization"]["objectives"] = [{"metric": "target_intensity", "weight": 1, "target": 0.0}]
    result = optimize(scene, fidelity="analytical", mode="ga")
    assert result["search"]["target_status"] == "met" and result["search"]["targets_met"] is True


# --- scene cell allowance (Lens-native request 2026-09-22) -------------------------------------

def test_scene_max_voxels_allowance_is_expressible_without_admitting_a_dense_solve():
    from metaclaw_core.lens_contract import MAX_SCENE_VOXELS
    from metaclaw_solvers.lens.pngf import MAX_VOXELS, preflight
    scene = default_scene()
    for value in (672_760, MAX_SCENE_VOXELS):
        scene["solver"]["max_voxels"] = value
        assert validate_scene(scene)["solver"]["max_voxels"] == value
    scene["solver"]["max_voxels"] = MAX_SCENE_VOXELS+1
    with pytest.raises(ValueError, match="max_voxels"):
        validate_scene(scene)
    assert capabilities()["solver_limits"]["max_voxels"]["maximum"] == MAX_SCENE_VOXELS
    # The unchanged 4 cm default stays rejected by the dense catalogue's own cap
    # once its mesh satisfies the material/band cell-phase bound.
    scene["solver"].update(max_voxels=MAX_SCENE_VOXELS, voxel_size_m=0.0002)
    scene["frequencies_Hz"] = [63e9]
    admission = preflight(validate_scene(scene), compile_candidate(scene))
    assert admission["admissible"] is False and f"more than {MAX_VOXELS} volume cells" in admission["reason"]


# --- capability matrix and documented examples ------------------------------------------------

def test_capabilities_expose_family_matrix_and_control_classes():
    caps = capabilities()
    families = {entry["id"]: entry for entry in caps["families"]}
    assert all(families[name]["supported"] for name in ("dielectric_thickness", "ideal_phase_sheet", "dielectric_grin", "transmitarray", "metal_zone_plate"))
    assert families["dielectric_thickness"]["interactions"]["reflective"]["supported"]
    assert families["metal_zone_plate"]["interactions"]["reflective"]["supported"] is False
    assert "not modeled" in families["metal_zone_plate"]["interactions"]["reflective"]["reason"]
    assert families["transmitarray"]["qualified_library_available"] is False
    assert caps["control_classes"]["electronic_tuning"]["supported"] is False
    assert caps["objective_targets"]["target_status"] == ["met", "not_met", "unspecified"]


@pytest.mark.parametrize("key,name", [("reflective_metal_backed", "reflective-metal-backed.yaml"), ("metal_zone_plate", "metal-zone-plate.yaml"),
                                      ("dielectric_grin", "dielectric-grin-infill.yaml"), ("transmitarray_development_fixture", "transmitarray-development-fixture.yaml")])
def test_documented_examples_match_contract_factories(key, name):
    stored = yaml_io.read_yaml(EXAMPLES/name)
    assert stored == yaml_io.loads(yaml_io.dumps(family_example_scenes()[key]))
    validate_scene(stored)


def test_documented_fixture_table_file_is_labelled_not_qualified():
    stored = yaml_io.read_yaml(EXAMPLES/"unit-cell-table-development-fixture.yaml")
    assert stored["status"] == "development_fixture_not_qualified" and stored["provenance"]["synthetic"] is True
    assert validate_unit_cell_table(stored)["id"] == development_unit_cell_fixture()["id"]


# --- unit-cell table v2 (docs/unit-cell/CONTRACTS.md section 3) ------------------------------

V2_EXAMPLE = EXAMPLES/"unit-cell-table-v2-transmissive-example.yaml"
V2_REFLECTIVE = Path(__file__).resolve().parent/"tests"/"fixtures"/"unit-cell-table-v2-reflective.yaml"
REFLECTIVE_REASON = "A reflective unit-cell profile is for the Metasurface Designer; Lens Studio accepts transmissive profiles only."


def test_v2_transmissive_table_is_consumed_exactly_like_the_same_v1_data():
    v2 = yaml_io.read_yaml(V2_EXAMPLE)
    assert v2["status"] == "development_fixture_not_qualified" and v2["provenance"]["synthetic"] is True
    v1 = development_unit_cell_fixture()
    assert v2["frequency_grid_Hz"] == v1["frequency_grid_Hz"] and v2["states"] == v1["states"]
    assert validate_unit_cell_table(v2)["schema"] == "metahz.lens-unit-cell-table/v2"
    assert validate_unit_cell_table(copy.deepcopy(v1)) == v1
    assert np.array_equal(unit_cell_transmission(v2, list(range(8)), 62.8e9), unit_cell_transmission(v1, list(range(8)), 62.8e9))
    first, second = small(transmitarray_fixture_scene()), small(transmitarray_fixture_scene())
    second["lenses"][0]["cell_table"] = v2
    a, b = evaluate(first), evaluate(second)
    assert a["candidate"]["lenses"][0]["state_index"] == b["candidate"]["lenses"][0]["state_index"]
    assert a["candidate"]["lenses"][0]["phase_rad"] == b["candidate"]["lenses"][0]["phase_rad"]
    assert a["metrics"]["target_intensity"] == b["metrics"]["target_intensity"]
    assert b["candidate"]["lenses"][0]["cell_table"]["schema"] == "metahz.lens-unit-cell-table/v2"


def test_v2_reflective_table_is_refused_for_lens_use():
    table = yaml_io.read_yaml(V2_REFLECTIVE)
    assert table["kind"] == "reflective" and all("transmission" not in state for state in table["states"])
    with pytest.raises(ValueError) as refused:
        validate_unit_cell_table(table)
    assert str(refused.value) == REFLECTIVE_REASON
    scene = small(transmitarray_fixture_scene())
    scene["lenses"][0]["cell_table"] = table
    with pytest.raises(ValueError, match="Metasurface Designer"):
        validate_scene(scene)


@pytest.mark.parametrize("edit,match", [
    (lambda t: t.update(kind="mirror"), "kind must be transmissive or reflective"),
    (lambda t: t.pop("kind"), "kind must be transmissive or reflective"),
    (lambda t: t["swept_variable"]["values"].pop(), "one value per state"),
    (lambda t: t["swept_variable"].pop("name"), "swept_variable needs a name"),
    (lambda t: t.pop("project"), "project block"),
    (lambda t: t["project"].update(parts=[{"id": "p"}]*257), r"project.parts must be a list"),
    (lambda t: t["project"].update(materials="copper"), r"project.materials must be a list"),
    (lambda t: t.pop("reference_planes_m"), "reference_planes_m"),
    (lambda t: t["reference_planes_m"].update(transmission="z = 0"), "reference_planes_m.transmission"),
    (lambda t: t["provenance"].update(synthetic=False, solver="openems"), "provenance.solver"),
    (lambda t: (t["provenance"].update(synthetic=False, solver="harp", source="Unit Cell Designer"),
                t.update(status="qualified", qualification={"campaign_id": "c", "solver": "harp", "evidence": "e"})), "never qualified"),
    (lambda t: t["states"][0].pop("transmission"), "transmission must give one complex"),
])
def test_malformed_v2_blocks_are_refused(edit, match):
    table = yaml_io.read_yaml(V2_EXAMPLE)
    edit(table)
    with pytest.raises(ValueError, match=match):
        validate_unit_cell_table(table)
