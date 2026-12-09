"""Closed-form mathematical calibration tests; no native evidence is invented."""
from copy import deepcopy
from dataclasses import replace
import math

import numpy as np
import pytest

from simulation.filterlib.designer import harp_calibration as cal
from simulation.filterlib.designer.contracts import Evaluation, FilterPhysicalDesign, Layer, Polygon, Port, pack_s_matrix


F = np.arange(1., 6.1, .5) * 1e9
BETA = 2 * np.pi * F / 299792458. * math.sqrt(2.8)
GAMMA = .01 + 1j * BETA
WIDTH = .001668319188035641


def _line(length, gamma=GAMMA, z=50.):
    t = np.asarray(gamma) * length
    matrix = np.zeros((len(t), 2, 2), complex)
    matrix[:, 0, 0] = matrix[:, 1, 1] = np.cosh(t)
    matrix[:, 0, 1] = z * np.sinh(t)
    matrix[:, 1, 0] = np.sinh(t) / z
    return matrix


def _s(matrix, z=50.):
    """Independent textbook ABCD definition, not the implementation converter."""
    a, b, c, d = matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 1, 0], matrix[:, 1, 1]
    denominator = a + b / z + c * z + d
    out = np.empty_like(matrix)
    out[:, 0, 0] = (a + b / z - c * z - d) / denominator
    out[:, 1, 1] = (-a + b / z - c * z + d) / denominator
    out[:, 1, 0] = 2 / denominator
    out[:, 0, 1] = 2 * (a * d - b * c) / denominator
    return out


def _fixture_boxes():
    omega = 2 * np.pi * F
    left = np.broadcast_to(np.eye(2, dtype=complex), (len(F), 2, 2)).copy()
    left[:, 0, 1] = 1j * omega * .4e-9
    shunt = np.broadcast_to(np.eye(2, dtype=complex), left.shape).copy()
    shunt[:, 1, 0] = 1j * omega * .1e-12
    left = left @ shunt
    right = left.copy()
    right[:, 0, 0], right[:, 1, 1] = left[:, 1, 1], left[:, 0, 0]
    return left, right


def _design(length):
    return FilterPhysicalDesign(topology="stepped_impedance_lowpass", parameters={"length_m": length},
        parameter_bounds={}, board_outline=((0., -.003), (length, -.003), (length, .003), (0., .003)),
        stackup=(Layer("dielectric", 0., .000762, 3.66, 0.),),
        conductors=(Polygon("line", "signal", ((0., -WIDTH / 2), (length, -WIDTH / 2),
                                               (length, WIDTH / 2), (0., WIDTH / 2))),),
        ports=(Port("P1", 50., (0., 0.), (1., 0.), WIDTH), Port("P2", 50., (length, 0.), (-1., 0.), WIDTH)),
        copper_thickness_m=0., conductivity_s_per_m=None, substrate_id="math-only").finalize()


def _signature(design, *, spacing=.0004, extent_m=.002):
    length = design.parameters["length_m"]
    interior = np.linspace(0., length, math.ceil(length / spacing - 1e-10) + 1)
    padding = np.arange(1, 5) * .000375
    axes = {"x": np.r_[-padding[::-1], interior, length + padding],
            "y": np.array([-.0045, -.003, -WIDTH / 2, 0., WIDTH / 2, .003, .0045]),
            "z": np.array([-.001, -.0005, 0., .000254, .000508, .000762, .001262, .001762])}
    settings = {"cell_size_m": [spacing, .0004, .000254], "padding_m": .0015,
                "pml_cells": 4, "precision": "float64", "device": "cpu", "mode": "direct",
                "time_window_s": 4e-9, "center_frequency_hz": 3.5e9, "frequencies_hz": F.tolist(), "courant": .8}
    return cal.launch_signature(design, settings, mesh_axes_m=axes, extent_m=extent_m)


def _evaluation(design, matrix):
    """Synthetic contract fixture only; never retained as a native result."""
    return Evaluation(engine="harp_v1", engine_version="synthetic-math-test/1", fidelity="full_wave_harp",
        design_revision=design.revision, status="unqualified", badge="em_run", frequencies_hz=tuple(F),
        s_matrix=pack_s_matrix(_s(matrix)), artifacts={"scattering": "synthetic-math-only"})


def _calibration(*, mirror=True, z=50.):
    left, right = _fixture_boxes()
    d0, d1 = _design(.004), _design(.0144)
    e0, e1 = _evaluation(d0, left @ _line(.004, z=z) @ right), _evaluation(d1, left @ _line(.0144, z=z) @ right)
    result = cal.two_line_calibration(e0, e1, lengths_m=(.004, .0144),
        launch_signatures=(_signature(d0), _signature(d1)), beta_estimate_rad_per_m=BETA,
        calibration_id="synthetic-closed-form", assumption="mirror_reciprocal" if mirror else None)
    return result, (left, right)


def test_gamma_against_closed_form_with_two_independent_mismatched_boxes():
    left, right = _fixture_boxes()
    # Independent boxes are deliberately not assumed mirror-related here.
    right[:, 0, 1] *= 1.4
    short, long = (_s(left @ _line(length) @ right) for length in (.004, .0144))
    result = cal.extract_propagation(F, short, long, .0104, beta_estimate_rad_per_m=BETA)
    assert all(result["valid"])
    np.testing.assert_allclose(np.array(result["gamma_per_m"])[:, 0], GAMMA.real, atol=2e-11)
    np.testing.assert_allclose(np.array(result["gamma_per_m"])[:, 1], GAMMA.imag, atol=2e-10)
    assert min(result["singularity_distance_deg"]) > 20


def test_singular_phase_samples_are_explicitly_missing_not_interpolated():
    phase = np.array([.1, math.pi / 2, math.pi - .1])
    gamma = .01 + 1j * phase / .01
    result = cal.extract_propagation([1e9, 2e9, 3e9], _s(_line(.004, gamma)), _s(_line(.014, gamma)),
                                    .01, beta_estimate_rad_per_m=gamma.imag)
    assert result["valid"] == [False, True, False]
    assert result["gamma_per_m"][0] is result["gamma_per_m"][2] is None
    assert "singularity" in result["reasons_by_frequency"][0][0]


def test_branch_tracking_through_pi_and_two_pi_with_invalid_samples():
    phase = np.arange(2.3, 7.2, .6)
    gamma = .02 + 1j * phase / .01
    result = cal.extract_propagation(np.arange(1, len(phase) + 1) * 1e9,
        _s(_line(.004, gamma)), _s(_line(.014, gamma)), .01, beta_estimate_rad_per_m=gamma.imag)
    for valid, observed, expected in zip(result["valid"], result["gamma_per_m"], gamma):
        if valid:
            np.testing.assert_allclose(complex(*observed), expected, atol=1e-10)
    assert sum(result["valid"]) >= 5


def test_branch_tracking_resumes_after_multiple_singular_samples():
    phase = np.array([2.3, 2.9, 3.2, 3.5, 4.1])
    gamma = .02 + 1j * phase / .01
    result = cal.extract_propagation(np.arange(1, 6) * 1e9, _s(_line(.004, gamma)),
        _s(_line(.014, gamma)), .01, beta_estimate_rad_per_m=gamma.imag)
    assert result["valid"] == [True, False, False, True, True]
    assert result["valid_sample_intervals_hz"] == [[1e9, 1e9], [4e9, 5e9]]
    np.testing.assert_allclose(complex(*result["gamma_per_m"][3]), gamma[3], atol=1e-10)


def test_weak_transmission_rejected_before_chain_conversion():
    short, long = _s(_line(.004)), _s(_line(.0144))
    short[0, 1, 0] = 0.
    result = cal.extract_propagation(F, short, long, .0104, beta_estimate_rad_per_m=BETA)
    assert not result["valid"][0] and result["gamma_per_m"][0] is None
    assert all(result["valid"][1:])


@pytest.mark.parametrize("changes", [dict(delta_length_m=0), dict(phase_margin_deg=90),
    dict(beta_estimate_rad_per_m=[1]), dict(max_condition=0)])
def test_invalid_propagation_inputs_fail_closed(changes):
    args = {"delta_length_m": .0104, "beta_estimate_rad_per_m": BETA, **changes}
    with pytest.raises(ValueError):
        cal.extract_propagation(F, _s(_line(.004)), _s(_line(.0144)), **args)


def test_sparse_branch_prior_refused():
    with pytest.raises(ValueError, match="too sparse"):
        cal.extract_propagation([1e9, 6e9], _s(_line(.004))[[0, -1]], _s(_line(.0144))[[0, -1]],
                                .0104, beta_estimate_rad_per_m=[BETA[0], BETA[-1] + 400])


def test_actual_mesh_stencils_match_for_integer_cell_lengths_and_reject_other_grid():
    a, b, c = (_signature(_design(length)) for length in (.004, .0144, .0096))
    assert a["mirror_symmetric"] and b["mirror_symmetric"] and c["mirror_symmetric"]
    assert cal._compatible(a, b) and cal._compatible(a, c)
    changed = _signature(_design(.0041))
    assert not cal._compatible(a, changed)


def test_local_feed_change_refuses_signature():
    design = _design(.004)
    stub = Polygon("nearby", "other", ((0., .002), (.001, .002), (.001, .0025), (0., .0025)))
    changed = replace(design, conductors=design.conductors + (stub,)).finalize()
    with pytest.raises(ValueError, match="uniform isolated"):
        _signature(changed)


def test_generic_two_line_error_boxes_remain_underidentified():
    result, _ = _calibration(mirror=False)
    assert result["status"] == "UNSUPPORTED" and result["error_boxes"] is None
    assert result["reasons"] == [cal.TWO_LINE_BLOCKER]
    assert not result["calibrated_microstrip_ports"]


def test_commuting_gauge_preserves_all_line_standards_but_changes_dut_reflection():
    left, right = _fixture_boxes()
    shift = _line(.002, gamma=1j * BETA)
    shifted_left = left @ shift
    shifted_right = np.linalg.inv(shift) @ right
    for length in (.004, .0144, .0096, .02):
        np.testing.assert_allclose(left @ _line(length) @ right,
                                   shifted_left @ _line(length) @ shifted_right, atol=2e-13)
    dut = np.broadcast_to(np.array([[1., 20.], [0., 1.]], complex), left.shape).copy()
    alternative_dut = np.linalg.inv(shift) @ dut @ shift
    np.testing.assert_allclose(left @ dut @ right, shifted_left @ alternative_dut @ shifted_right, atol=2e-13)
    assert abs(_s(dut)[:, 0, 0] - _s(alternative_dut)[:, 0, 0]).max() > .1


def test_explicit_mirror_model_reconstructs_and_validates_independent_third_line():
    result, (left, right) = _calibration()
    assert result["status"] == "UNQUALIFIED" and all(result["valid"])
    assert max(result["reconstruction_complex_s_error"]) < 1e-12
    third = _design(.0096)
    evaluation = _evaluation(third, left @ _line(.0096) @ right)
    check = cal.validate_third_line(result, evaluation, length_m=.0096,
        launch_signature=_signature(third), beta_reference_rad_per_m=BETA)
    assert check["diagnostic_validation_passed"]
    assert max(sample["reflection_max"] for sample in check["samples"]) < 1e-12
    assert max(abs(sample["phase_error_extracted_beta_rad"]) for sample in check["samples"]) < 1e-12
    assert check["reference_impedance_ohm"] is None and not check["calibrated_microstrip_ports"]


def test_unknown_characteristic_impedance_is_not_proved_by_third_uniform_line():
    result, (left, right) = _calibration(z=60.)
    design = _design(.0096)
    check = cal.validate_third_line(result, _evaluation(design, left @ _line(.0096, z=60.) @ right),
        length_m=.0096, launch_signature=_signature(design), beta_reference_rad_per_m=BETA)
    assert check["diagnostic_validation_passed"] and check["reference_impedance_ohm"] is None
    # All line checks pass, but a 20-ohm series DUT in an actual 50-ohm
    # reference differs from its calibration-line (60-ohm) referenced result.
    dut = np.broadcast_to(np.array([[1., 20.], [0., 1.]], complex), left.shape).copy()
    corrected = cal.deembed_diagnostic(_evaluation(design, left @ dut @ right), result,
                                     launch_signature=_signature(design))
    observed = np.array([cal._unpacked(m) for m in corrected["nominal_line_referenced_s"]])
    assert abs(observed[:, 0, 0] - _s(dut)[:, 0, 0]).max() > .02


def test_third_line_reports_independent_reference_disagreement_separately():
    result, (left, right) = _calibration()
    design = _design(.0096)
    check = cal.validate_third_line(result, _evaluation(design, left @ _line(.0096) @ right),
        length_m=.0096, launch_signature=_signature(design), beta_reference_rad_per_m=BETA * 1.2)
    assert check["line_family_consistency_passed"]
    assert not check["reference_phase_check_passed"] and not check["diagnostic_validation_passed"]


def test_arbitrary_boolean_cannot_grant_physical_calibration():
    result, (left, right) = _calibration()
    result["calibrated_microstrip_ports"] = True
    design = _design(.0096)
    rejected = cal.deembed(_evaluation(design, left @ _line(.0096) @ right), result,
                          launch_signature=_signature(design))
    assert rejected.status == "rejected" and not rejected.s_matrix and rejected.badge == "unsupported"
    assert rejected.errors == (cal.IMPEDANCE_BLOCKER,)


def test_eval_revision_implementation_and_launch_mismatches_refused():
    d0, d1 = _design(.004), _design(.0144)
    left, right = _fixture_boxes()
    e0, e1 = _evaluation(d0, left @ _line(.004) @ right), _evaluation(d1, left @ _line(.0144) @ right)
    args = dict(lengths_m=(.004, .0144), launch_signatures=(_signature(d0), _signature(d1)),
                beta_estimate_rad_per_m=BETA, calibration_id="unit-only")
    with pytest.raises(ValueError, match="implementation"):
        cal.two_line_calibration(e0, replace(e1, engine_version="different"), **args)
    bad = deepcopy(args)
    bad["launch_signatures"][1]["design_revision"] = "different"
    with pytest.raises(ValueError, match="not bound"):
        cal.two_line_calibration(e0, e1, **bad)
    bad = deepcopy(args)
    bad["launch_signatures"][1]["settings"]["pml_cells"] = 8
    with pytest.raises(ValueError, match="stencils differ"):
        cal.two_line_calibration(e0, e1, **bad)


def test_third_line_must_be_independent_and_same_launch():
    result, (left, right) = _calibration()
    design = _design(.004)
    with pytest.raises(ValueError, match="distinct third"):
        cal.validate_third_line(result, _evaluation(design, left @ _line(.004) @ right), length_m=.004,
                               launch_signature=_signature(design), beta_reference_rad_per_m=BETA)
    design = _design(.0096)
    signature = _signature(design)
    signature["settings"]["precision"] = "float32"
    with pytest.raises(ValueError, match="differs"):
        cal.deembed_diagnostic(_evaluation(design, left @ _line(.0096) @ right), result, launch_signature=signature)


def test_truncated_boxes_and_measurement_reference_mismatch_refused():
    result, (left, right) = _calibration()
    design = _design(.0096)
    evaluation = _evaluation(design, left @ _line(.0096) @ right)
    with pytest.raises(ValueError, match="differs"):
        cal.deembed_diagnostic(replace(evaluation, reference_impedance_ohm=75.), result,
                              launch_signature=_signature(design))
    result["error_boxes"] = result["error_boxes"][:-1]
    with pytest.raises(ValueError, match="complete aligned"):
        cal.deembed_diagnostic(evaluation, result, launch_signature=_signature(design))


def test_mixed_valid_calibration_is_json_finite():
    import json
    result, _ = _calibration()
    json.dumps(result, allow_nan=False)


def test_mirror_fit_failure_is_a_masked_reason_not_a_fabricated_box(monkeypatch):
    monkeypatch.setattr(cal, "_mirror_fit", lambda *args: (_ for _ in ()).throw(ValueError("controlled singular fixture")))
    result, _ = _calibration()
    assert result["valid"] == [False] * len(F)
    assert result["error_boxes"] == [None] * len(F)
    assert "controlled singular fixture" in result["mirror_reasons_by_frequency"][0]


def _physical_signature(design):
    signature = _signature(design)
    # This mathematical fixture has one outer CPML cell, unlike native meshes.
    signature["settings"]["pml_cells"] = 1
    return signature


def _synthetic_capacitance_reference():
    """Closed-form algebra fixture; this is not electrostatic/native evidence."""
    capacitance = float(BETA[0] / (2 * np.pi * F[0] * 60.))
    impedance = GAMMA / (2j * np.pi * F * capacitance)
    left, right = _fixture_boxes()
    short, long = _design(.004), _design(.0144)
    calibration = cal.two_line_calibration(
        _evaluation(short, left @ _line(.004, z=impedance) @ right),
        _evaluation(long, left @ _line(.0144, z=impedance) @ right), lengths_m=(.004, .0144),
        launch_signatures=(_physical_signature(short), _physical_signature(long)),
        beta_estimate_rad_per_m=BETA, calibration_id="synthetic-capacitance-algebra-only",
        assumption="mirror_reciprocal")
    signature = _physical_signature(short)
    p = signature["ports"][0]
    section = {"trace_width_m": WIDTH, "substrate_height_m": .000762, "eps_r": 3.66,
               "ground_width_m": .006, "copper_thickness_m": 0., "trace_center_y_m": 0.,
               "ground_center_y_m": 0., "air_box_m": [p["y_nodes_relative_m"][1], p["y_nodes_relative_m"][-2],
                                                     signature["z_nodes_m"][1], signature["z_nodes_m"][-2]]}
    def receipt(spacing, boundary="neumann", factor=1.):
        c, c0 = capacitance * factor, capacitance / 2.8 * factor
        return {"schema": cal.ELECTROSTATIC_SCHEMA, "model": "electrostatic_2d_finite_difference",
                "cross_section": deepcopy(section), "max_spacing_m": [spacing, spacing],
                "outer_boundary": boundary, "capacitance_f_per_m": c, "air_capacitance_f_per_m": c0,
                "epsilon_eff_static": c / c0,
                "dielectric_solve": {"relative_residual": 0., "energy_charge_relative_error": 0.},
                "air_solve": {"relative_residual": 0., "energy_charge_relative_error": 0.}}
    convergence = {"runs": [receipt(50e-6, factor=.999), receipt(25e-6)]}
    boundary = {"runs": [receipt(50e-6, "dirichlet", factor=1.0005),
                          receipt(25e-6, "dirichlet", factor=1.001)]}
    return calibration, convergence, boundary, impedance, (left, right)


def test_independent_capacitance_fixes_transformer_gauge_for_complex_impedance():
    calibration, convergence, boundary, impedance, (left, right) = _synthetic_capacitance_reference()
    provisional = cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)
    assert not provisional["calibrated_microstrip_ports"]
    third = _design(.0096)
    evaluation = _evaluation(third, left @ _line(.0096, z=impedance) @ right)
    expected = _s(_line(.0056, z=impedance))
    validated = cal.validate_physical_reference(provisional, evaluation, length_m=.0096,
        launch_signature=_physical_signature(third), reference_s_50ohm=expected,
        reference_source="synthetic closed-form physical ABCD, independent converter")
    assert validated["calibrated_microstrip_ports"]
    assert validated["impedance_reference"]["physical_validation"]["independent_reference_complex_s_error"] < 2e-12
    result = cal.deembed(evaluation, validated, launch_signature=_physical_signature(third))
    assert result.badge == "em_run" and result.status == "unqualified"
    assert result.convergence["calibrated_microstrip_ports"]
    np.testing.assert_allclose(cal.unpack_s_matrix(result.s_matrix), expected, atol=2e-12)
    # A mismatched arbitrary DUT now also has the correct physical 50-ohm S.
    dut = np.broadcast_to(np.array([[1., 20.], [0., 1.]], complex), (len(F), 2, 2)).copy()
    measured = _evaluation(third, left @ _line(.002, z=impedance) @ dut @ _line(.002, z=impedance) @ right)
    result = cal.deembed(measured, validated, launch_signature=_physical_signature(third))
    np.testing.assert_allclose(cal.unpack_s_matrix(result.s_matrix), _s(dut), atol=2e-12)


def test_provisional_mapping_is_not_a_calibrated_evaluation_and_needs_boundary_study():
    calibration, convergence, _, impedance, (left, right) = _synthetic_capacitance_reference()
    provisional = cal.attach_impedance_reference(calibration, convergence)
    third = _design(.0096)
    evaluation = _evaluation(third, left @ _line(.0096, z=impedance) @ right)
    diagnostic = cal.deembed_impedance_diagnostic(evaluation, provisional, launch_signature=_physical_signature(third))
    assert not diagnostic["calibrated_microstrip_ports"] and diagnostic["boundary_relative_delta"] is None
    np.testing.assert_allclose(cal.unpack_s_matrix(diagnostic["provisional_s_50ohm"]), _s(_line(.0056, z=impedance)), atol=2e-12)
    assert cal.deembed(evaluation, provisional, launch_signature=_physical_signature(third)).status == "rejected"
    with pytest.raises(ValueError, match="outer-boundary"):
        cal.validate_physical_reference(provisional, evaluation, length_m=.0096,
            launch_signature=_physical_signature(third), reference_s_50ohm=_s(_line(.0056, z=impedance)),
            reference_source="synthetic independent reference")


@pytest.mark.parametrize("defect", ["grid", "boundary", "geometry", "cpml_box"])
def test_capacitance_attachment_rejects_unconverged_or_unmatched_reference(defect):
    calibration, convergence, boundary, _, _ = _synthetic_capacitance_reference()
    if defect in ("grid", "boundary"):
        run = convergence["runs"][0] if defect == "grid" else boundary["runs"][-1]
        run["capacitance_f_per_m"] *= 1.2
        run["epsilon_eff_static"] = run["capacitance_f_per_m"] / run["air_capacitance_f_per_m"]
    elif defect == "geometry":
        convergence["runs"][-1]["cross_section"]["trace_width_m"] *= 1.1
    else:
        convergence["runs"][-1]["cross_section"]["air_box_m"][0] -= 1e-3
    with pytest.raises(ValueError):
        cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)


def test_boolean_or_inconsistent_impedance_cannot_upgrade_physical_calibration():
    calibration, convergence, boundary, impedance, (left, right) = _synthetic_capacitance_reference()
    third = _design(.0096)
    evaluation = _evaluation(third, left @ _line(.0096, z=impedance) @ right)
    calibration["calibrated_microstrip_ports"] = True
    result = cal.deembed(evaluation, calibration, launch_signature=_physical_signature(third))
    assert result.status == "rejected" and not result.s_matrix
    provisional = cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)
    validated = cal.validate_physical_reference(provisional, evaluation, length_m=.0096,
        launch_signature=_physical_signature(third), reference_s_50ohm=_s(_line(.0056, z=impedance)),
        reference_source="synthetic independent reference")
    validated["impedance_reference"]["zc_ohm"][0][0] *= 1.1
    result = cal.deembed(evaluation, validated, launch_signature=_physical_signature(third))
    assert result.status == "rejected" and not result.s_matrix


def test_physical_reference_independent_model_failure_stays_unqualified():
    calibration, convergence, boundary, impedance, (left, right) = _synthetic_capacitance_reference()
    provisional = cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)
    third = _design(.0096)
    evaluation = _evaluation(third, left @ _line(.0096, z=impedance) @ right)
    expected = _s(_line(.0056, z=impedance))
    expected[:, 1, 0] *= np.exp(.2j)
    validated = cal.validate_physical_reference(provisional, evaluation, length_m=.0096,
        launch_signature=_physical_signature(third), reference_s_50ohm=expected,
        reference_source="deliberately incompatible synthetic reference")
    assert not validated["calibrated_microstrip_ports"]
    assert not validated["impedance_reference"]["physical_validation"]["passed"]


def test_capacitance_uncertainty_accounts_for_unequal_refinement_ratios():
    calibration, convergence, boundary, _, _ = _synthetic_capacitance_reference()
    convergence["runs"][0]["max_spacing_m"] = [25e-6 * 4 / 3] * 2
    boundary["runs"][0]["max_spacing_m"] = [25e-6 * 4 / 3] * 2
    result = cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)
    reference = result["impedance_reference"]
    np.testing.assert_allclose(reference["grid_c_first_order_remaining_estimate"],
                               3 * reference["grid_c_relative_delta"], atol=1e-14)
    np.testing.assert_allclose(reference["boundary_reference_grid_c_first_order_remaining_estimate"],
                               3 * reference["boundary_reference_grid_c_relative_delta"], atol=1e-14)


@pytest.mark.parametrize("reference", [None, [], "invalid"])
def test_malformed_impedance_reference_rejects_without_crashing(reference):
    calibration, (left, right) = _calibration()
    calibration.update(calibrated_microstrip_ports=True, impedance_reference=reference)
    third = _design(.0096)
    rejected = cal.deembed(_evaluation(third, left @ _line(.0096) @ right), calibration,
                          launch_signature=_signature(third))
    assert rejected.status == "rejected" and not rejected.s_matrix


def _validated_physical_fixture():
    calibration, convergence, boundary, impedance, (left, right) = _synthetic_capacitance_reference()
    provisional = cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)
    design = _design(.0096)
    evaluation = _evaluation(design, left @ _line(.0096, z=impedance) @ right)
    validated = cal.validate_physical_reference(provisional, evaluation, length_m=.0096,
        launch_signature=_physical_signature(design), reference_s_50ohm=_s(_line(.0056, z=impedance)),
        reference_source="synthetic closed-form independent reference")
    return validated, evaluation, _physical_signature(design)


@pytest.mark.parametrize("key,value", [
    ("complex_s_tolerance", 1e9), ("complex_s_tolerance", np.nan),
    ("complex_s_tolerance", np.inf), ("complex_s_tolerance", -1.), ("complex_s_tolerance", 0.),
    ("phase_tolerance_rad", 1e9), ("phase_tolerance_rad", np.nan),
    ("independent_reference_complex_s_error", np.nan), ("passed", 1)])
def test_forged_validation_bounds_and_metrics_fail_closed(key, value):
    validated, evaluation, signature = _validated_physical_fixture()
    validated["impedance_reference"]["physical_validation"][key] = value
    result = cal.deembed(evaluation, validated, launch_signature=signature)
    assert result.status == "rejected" and not result.s_matrix


@pytest.mark.parametrize("mutation", ["single_box", "commuting_gauge", "symmetric_box"])
def test_current_error_boxes_are_bound_to_mirror_constraint_and_raw_third_line(mutation):
    validated, evaluation, signature = _validated_physical_fixture()
    item = validated["error_boxes"][0]
    a = cal._unpacked(item["left_normalized_chain"])
    b = cal._unpacked(item["right_normalized_chain"])
    if mutation == "single_box":
        a[0, 1] += .1
    elif mutation == "commuting_gauge":
        theta = .1j
        gauge = np.array([[np.cosh(theta), np.sinh(theta)], [np.sinh(theta), np.cosh(theta)]])
        a, b = a @ gauge, np.linalg.inv(gauge) @ b
    else:
        a = a @ np.array([[1., .1], [0., 1.]])
        b = cal._J @ np.linalg.inv(a) @ cal._J
    item["left_normalized_chain"], item["right_normalized_chain"] = cal._packed(a), cal._packed(b)
    result = cal.deembed(evaluation, validated, launch_signature=signature)
    assert result.status == "rejected" and not result.s_matrix


@pytest.mark.parametrize("mask", [[], [True], [1] * len(F), [True] * (len(F) - 1) + [False]])
def test_incomplete_or_truthy_nonboolean_masks_cannot_attach_reference(mask):
    calibration, convergence, boundary, _, _ = _synthetic_capacitance_reference()
    calibration["valid"] = mask
    with pytest.raises(ValueError, match="Complete valid"):
        cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)


def test_removed_reference_planes_require_uniform_feed_clearance():
    validated, evaluation, signature = _validated_physical_fixture()
    signature["terminal_extent_m"] = .0004
    with pytest.raises(ValueError, match="removed reference-plane shift"):
        cal.deembed_diagnostic(evaluation, validated, launch_signature=signature)
    result = cal.deembed(evaluation, validated, launch_signature=signature)
    assert result.status == "rejected" and not result.s_matrix


def test_real_step_inside_removed_feed_cannot_reuse_a_short_launch_descriptor():
    validated, evaluation, _ = _validated_physical_fixture()
    design = _design(.0096)
    def rectangle(name, start, stop, width):
        return Polygon(name, "signal", ((start, -width / 2), (stop, -width / 2),
                                       (stop, width / 2), (start, width / 2)))
    design = replace(design, conductors=(rectangle("feed1", 0., .0005, WIDTH),
        rectangle("step", .0005, .0066, 2 * WIDTH), rectangle("feed2", .0066, .0096, WIDTH))).finalize()
    # The first two 0.2-mm cells really are uniform; the 2-mm removed feed is not.
    short = _signature(design, extent_m=.0004)
    with pytest.raises(ValueError, match="uniform isolated"):
        _signature(design, extent_m=.002)
    with pytest.raises(ValueError, match="removed reference-plane shift"):
        cal.deembed_diagnostic(replace(evaluation, design_revision=design.revision), validated, launch_signature=short)


@pytest.mark.parametrize("packed", [[], [[1.]], np.full((2, 2, 2), np.nan), np.zeros((2, 2, 2), complex)])
def test_malformed_packed_error_box_fails_closed_with_precise_reason(packed):
    calibration, convergence, boundary, _, _ = _synthetic_capacitance_reference()
    calibration["error_boxes"][0]["left_normalized_chain"] = packed
    with pytest.raises(ValueError, match="Packed complex matrix"):
        cal.attach_impedance_reference(calibration, convergence, boundary_reference=boundary)
    validated, evaluation, signature = _validated_physical_fixture()
    validated["error_boxes"][0]["left_normalized_chain"] = packed
    rejected = cal.deembed(evaluation, validated, launch_signature=signature)
    assert rejected.status == "rejected" and not rejected.s_matrix


def test_failed_physical_reference_reason_does_not_claim_capacitance_is_missing():
    validated, evaluation, signature = _validated_physical_fixture()
    validated["calibrated_microstrip_ports"] = False
    validated["impedance_reference"]["physical_validation"]["passed"] = False
    rejected = cal.deembed(evaluation, validated, launch_signature=signature)
    assert rejected.status == "rejected" and "failed its independent third-line" in rejected.errors[0]


def test_provisional_reference_reason_identifies_incomplete_admission():
    calibration, convergence, _, impedance, (left, right) = _synthetic_capacitance_reference()
    provisional = cal.attach_impedance_reference(calibration, convergence)
    design = _design(.0096)
    rejected = cal.deembed(_evaluation(design, left @ _line(.0096, z=impedance) @ right), provisional,
                          launch_signature=_physical_signature(design))
    assert rejected.status == "rejected" and "Independent capacitance is attached" in rejected.errors[0]


def _electrostatic_cross_section(ratio=2.2):
    h = .000762
    return dict(trace_width_m=ratio * h, substrate_height_m=h, eps_r=3.66,
                ground_width_m=20 * h, air_box_m=(-12 * h, 12 * h, -3 * h, 10 * h))


def _hammerstad_jensen_static(ratio, eps_r):
    """Independent closed form: Hammerstad/Jensen MTT-S 1980, t=0, no dispersion."""
    a = 1 + math.log((ratio ** 4 + (ratio / 52) ** 2) / (ratio ** 4 + .432)) / 49
    a += math.log(1 + (ratio / 18.1) ** 3) / 18.7
    b = .564 * ((eps_r - .9) / (eps_r + 3)) ** .053
    effective = (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 10 / ratio) ** (-a * b)
    factor = 6 + (2 * math.pi - 6) * math.exp(-(30.666 / ratio) ** .7528)
    impedance = 376.730313668 / (2 * math.pi * math.sqrt(effective))
    impedance *= math.log(factor / ratio + math.sqrt(1 + (2 / ratio) ** 2))
    return impedance, effective


@pytest.mark.parametrize("ratio", [.3, 1., 2.2, 3.])
def test_electrostatic_matches_hammerstad_jensen_across_width_range(ratio):
    # Explicit 2% envelope includes the finite 20h ground / finite outer box.
    result = cal.electrostatic_capacitance(**_electrostatic_cross_section(ratio), max_spacing_m=.000762 / 16)
    impedance, effective = _hammerstad_jensen_static(ratio, 3.66)
    assert abs(result["z0_static_ohm"] / impedance - 1) < .02
    assert abs(result["epsilon_eff_static"] / effective - 1) < .02
    assert result["dielectric_solve"]["relative_residual"] < 1e-9
    assert result["dielectric_solve"]["energy_charge_relative_error"] < 1e-7
    charge = result["dielectric_solve"]
    assert abs(charge["trace_charge_c_per_m"] + charge["ground_charge_c_per_m"]) < 1e-8 * charge["trace_charge_c_per_m"]
    assert result["dynamic_cpml_equivalent"] is False
    assert result["calibrated_microstrip_ports"] is False


def test_electrostatic_parallel_plate_limit_and_vacuum_cross_check():
    h, width = .001, .02
    result = cal.electrostatic_capacitance(trace_width_m=width, substrate_height_m=h, eps_r=3.66,
        ground_width_m=width, air_box_m=(-width / 2, width / 2, 0., h), max_spacing_m=h / 4)
    expected = 8.8541878128e-12 * 3.66 * width / h
    assert result["capacitance_f_per_m"] == pytest.approx(expected, rel=2e-12)
    assert result["epsilon_eff_static"] == pytest.approx(3.66, rel=2e-12)


def test_electrostatic_sheet_and_finite_thickness_are_distinct_geometry():
    cross = _electrostatic_cross_section()
    sheet = cal.electrostatic_capacitance(**cross, max_spacing_m=.000762 / 8, far_spacing_m=.000762)
    copper = cal.electrostatic_capacitance(**cross, copper_thickness_m=35e-6,
                                         max_spacing_m=.000762 / 8, far_spacing_m=.000762)
    assert copper["capacitance_f_per_m"] > sheet["capacitance_f_per_m"]
    assert copper["cross_section"]["copper_thickness_m"] == 35e-6
    assert sheet["cross_section"]["copper_thickness_m"] == 0.
    vacuum = cal.electrostatic_capacitance(**{**cross, "eps_r": 1.}, max_spacing_m=.000762 / 8,
                                         far_spacing_m=.000762)
    assert vacuum["capacitance_f_per_m"] == vacuum["air_capacitance_f_per_m"]
    assert vacuum["epsilon_eff_static"] == 1.


def test_electrostatic_grid_convergence_does_not_claim_open_boundary():
    cross = dict(trace_width_m=.001668319188035641, substrate_height_m=.000762, eps_r=3.66,
                 ground_width_m=.006, air_box_m=(-.006, .006, -.003, .003762))
    result = cal.capacitance_convergence(cross, spacings_m=[.000762 / 8, .000762 / 16], relative_tolerance=.01)
    assert result["grid_converged"]
    assert result["relative_deltas"][-1]["capacitance_f_per_m"] < .01
    assert result["open_boundary_converged"] is False
    assert result["calibrated_microstrip_ports"] is False
    assert result["cross_section"] == result["runs"][-1]["cross_section"]


def test_electrostatic_boundary_condition_is_explicit_and_measurable():
    cross = dict(trace_width_m=.001, substrate_height_m=.001, eps_r=3.66,
                 ground_width_m=.006, air_box_m=(-.004, .004, -.001, .003))
    neumann = cal.electrostatic_capacitance(**cross, max_spacing_m=.000125, boundary="neumann")
    grounded = cal.electrostatic_capacitance(**cross, max_spacing_m=.000125, boundary="dirichlet")
    assert grounded["capacitance_f_per_m"] > neumann["capacitance_f_per_m"]
    assert grounded["dielectric_solve"]["outer_boundary_charge_c_per_m"] < 0
    assert neumann["dielectric_solve"]["outer_boundary_charge_c_per_m"] == pytest.approx(0., abs=1e-20)


@pytest.mark.parametrize("change,reason", [
    ({"eps_r": .9}, "eps_r"), ({"trace_width_m": .1}, "Trace"),
    ({"air_box_m": (-.001, .001, 0., .002)}, "Air box"),
    ({"boundary": "CPML"}, "boundary"), ({"max_nodes": 16}, "exceeds max_nodes"),
    ({"far_spacing_m": 1e-9}, "far_spacing_m"), ({"edge_refinements": 9}, "edge_refinements"),
])
def test_electrostatic_unsupported_cross_sections_fail_closed(change, reason):
    with pytest.raises(ValueError, match=reason):
        cal.electrostatic_capacitance(**{**_electrostatic_cross_section(), **change})


def test_marks_williams_impedance_against_telegrapher_closed_form():
    capacitance, inductance, resistance = 100e-12, 250e-9, .5
    omega = 2 * math.pi * F
    gamma = np.sqrt((resistance + 1j * omega * inductance) * 1j * omega * capacitance)
    expected = np.sqrt((resistance + 1j * omega * inductance) / (1j * omega * capacitance))
    result = cal.impedance_from_capacitance(F, gamma, capacitance)
    pairs = np.asarray(result["zc_ohm"])
    np.testing.assert_allclose(pairs[:, 0] + 1j * pairs[:, 1], expected, rtol=2e-15)
    assert result["calibrated_microstrip_ports"] is False
    with pytest.raises(ValueError, match="positive-beta"):
        cal.impedance_from_capacitance(F, -gamma, capacitance)


def test_electrostatic_grid_budget_is_checked_before_axis_allocation():
    with pytest.raises(ValueError, match="max_nodes budget before allocation"):
        cal.electrostatic_capacitance(**_electrostatic_cross_section(), max_spacing_m=1e-15)


def _field_receipt(calibration, impedance, *, gamma=GAMMA, capacitance_factor=1., dirichlet_factor=1.002,
                   tolerance=.01):
    """Hand-built native field-line receipt from closed-form telegrapher planes."""
    capacitance = float(np.mean((gamma / (2j * np.pi * F * impedance)).real)) * capacitance_factor
    xv, xi = np.array([.002, .003, .004]), np.array([.0025, .0035])
    pairs = lambda values: [[float(z.real), float(z.imag)] for z in values]
    planes = []
    for g, z in zip(gamma, impedance):
        amplitudes = ((1., .3 - .1j), (.4j, -.7))
        v = [[a * np.exp(-g * x) + b * np.exp(g * x) for x in xv] for a, b in amplitudes]
        i = [[(a * np.exp(-g * x) - b * np.exp(g * x)) / z for x in xi] for a, b in amplitudes]
        planes.append({"voltage_positions_m": xv.tolist(), "current_positions_m": xi.tolist(),
                       "voltages": [pairs(row) for row in v], "currents": [pairs(row) for row in i]})
    return {"schema": cal.FIELD_RECEIPT_SCHEMA, "passed": True, "reasons": [], "frequencies_hz": F.tolist(),
            "gamma_per_m": pairs(gamma), "zc_field_integral_ohm": pairs(impedance),
            "capacitance_neumann_f_per_m": capacitance, "capacitance_dirichlet_f_per_m": capacitance * dirichlet_factor,
            "consistency_tolerance": tolerance, "residual_tolerance": 1e-3, "planes": planes,
            "identity": {"launch_signature": deepcopy(calibration["launch_signature"]),
                         "design_revision": calibration["source_design_revisions"][1]}}


def test_native_field_line_reference_fixes_gauge_and_keeps_third_line_gate():
    calibration, _, _, impedance, (left, right) = _synthetic_capacitance_reference()
    provisional = cal.attach_field_line_reference(calibration, _field_receipt(calibration, impedance))
    assert not provisional["calibrated_microstrip_ports"]
    assert provisional["reference_scope"] == "provisional_native_field_line_reference"
    reference = provisional["impedance_reference"]
    assert reference["schema"] == cal.FIELD_REFERENCE_SCHEMA and reference["gamma_field_vs_s_max_relative"] < 1e-9
    np.testing.assert_allclose([complex(*z) for z in reference["zc_ohm"]], impedance, rtol=1e-10)
    third = _design(.0096)
    evaluation = _evaluation(third, left @ _line(.0096, z=impedance) @ right)
    assert cal.deembed(evaluation, provisional, launch_signature=_physical_signature(third)).status == "rejected"
    expected = _s(_line(.0056, z=impedance))
    validated = cal.validate_physical_reference(provisional, evaluation, length_m=.0096,
        launch_signature=_physical_signature(third), reference_s_50ohm=expected,
        reference_source="synthetic closed-form physical ABCD, independent converter")
    assert validated["calibrated_microstrip_ports"]
    assert validated["reference_scope"] == "physical_50ohm_native_field_line"
    dut = np.broadcast_to(np.array([[1., 20.], [0., 1.]], complex), (len(F), 2, 2)).copy()
    measured = _evaluation(third, left @ _line(.002, z=impedance) @ dut @ _line(.002, z=impedance) @ right)
    result = cal.deembed(measured, validated, launch_signature=_physical_signature(third))
    assert result.badge == "em_run" and result.status == "unqualified"
    assert result.convergence["reference_model"] == "native_field_integral_line_impedance"
    np.testing.assert_allclose(cal.unpack_s_matrix(result.s_matrix), _s(dut), atol=2e-12)
    # The unchanged independent third-line gate still refuses a disagreeing model.
    shifted = expected.copy()
    shifted[:, 1, 0] *= np.exp(.03j)
    failed = cal.validate_physical_reference(provisional, evaluation, length_m=.0096,
        launch_signature=_physical_signature(third), reference_s_50ohm=shifted, reference_source="shifted model")
    assert not failed["calibrated_microstrip_ports"] and failed["reference_scope"] == "failed_physical_reference_validation"
    # Admission rebuilds from the raw receipt; a tampered Zc is refused.
    validated["impedance_reference"]["zc_ohm"][0][0] *= 1.001
    assert cal.deembed(measured, validated, launch_signature=_physical_signature(third)).status == "rejected"


@pytest.mark.parametrize("defect", ["signature", "revision", "gamma", "claimed_z", "bracket", "capacitance",
                                    "residual", "tolerance", "failed"])
def test_native_field_line_reference_refusals(defect):
    calibration, _, _, impedance, _ = _synthetic_capacitance_reference()
    if defect == "gamma":
        receipt = _field_receipt(calibration, impedance, gamma=GAMMA * 1.05)
    elif defect == "capacitance":
        receipt = _field_receipt(calibration, impedance, capacitance_factor=1.03)
    elif defect == "bracket":
        receipt = _field_receipt(calibration, impedance, dirichlet_factor=1.03)
    elif defect == "tolerance":
        receipt = _field_receipt(calibration, impedance, tolerance=.05)
    else:
        receipt = _field_receipt(calibration, impedance)
    if defect == "signature":
        receipt["identity"]["launch_signature"]["settings"]["pml_cells"] = 8
    elif defect == "revision":
        receipt["identity"]["design_revision"] = "another-line"
    elif defect == "claimed_z":
        receipt["zc_field_integral_ohm"][3][0] *= 1.01
    elif defect == "residual":
        receipt["planes"][2]["voltages"][0][1][0] *= 1.01
    elif defect == "failed":
        receipt["passed"] = False
    match = {"signature": "executed launch", "revision": "executed launch", "gamma": "S-parameter gamma",
             "claimed_z": "Recomputed", "bracket": "bracket 0.03", "capacitance": "agreement 0.03",
             "residual": "uniform-line mode", "tolerance": "envelope", "failed": "passed native"}[defect]
    with pytest.raises(ValueError, match=match):
        cal.attach_field_line_reference(calibration, receipt)
