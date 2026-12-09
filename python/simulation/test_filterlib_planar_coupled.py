"""Independent circuit checks for dimensional parallel-coupled microstrip.

The reference assembles modal transmission-line admittances and solves all
internal node currents simultaneously. It does not reuse the production
S-matrix, section reduction, ABCD conversion, or cascade implementation.
These tests verify the admitted component model and its circuit algebra;
they do not establish PLA material data or full-wave/fabricated accuracy.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterlib import planar_coupled as pcb


FREQUENCIES = np.array([1.95e9, 2.4e9, 2.45e9, 2.5e9, 2.85e9])
C0 = 299792458.0
STACKUP = {"h_m": 1e-3, "er": 2.7, "t_m": 60e-6}
SECTIONS = [
    {"width_mm": 1.5, "gap_mm": 2.0, "length_mm": 17.0},
    {"width_mm": 1.7, "gap_mm": 2.1, "length_mm": 18.0},
    {"width_mm": 1.4, "gap_mm": 2.2, "length_mm": 16.0},
]


def _modal_line_y(impedance, phase):
    """Telegrapher-equation terminal currents, both directed into the line."""
    diagonal = 1.0 / (1j * impedance * np.tan(phase))
    transfer = -1.0 / (1j * impedance * np.sin(phase))
    return np.array([[diagonal, transfer], [transfer, diagonal]], dtype=complex)


def _physical_y(ze, zo, theta_even, theta_odd):
    modal_y = np.zeros((4, 4), dtype=complex)
    modal_y[:2, :2] = _modal_line_y(ze, theta_even)
    modal_y[2:, 2:] = _modal_line_y(zo, theta_odd)
    # Physical ports are 3---4 above 1---2. Rows are even-L/even-R/odd-L/odd-R.
    transform = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                          [1, 0, -1, 0], [0, 1, 0, -1]], dtype=float) / np.sqrt(2)
    return transform.T @ modal_y @ transform


def _admittance_to_s(y, z0=50.0):
    identity = np.eye(len(y))
    return np.linalg.solve((identity + z0 * y).T, (identity - z0 * y).T).T


def _eliminate_open_internal_nodes(y, external):
    internal = [index for index in range(len(y)) if index not in external]
    yee = y[np.ix_(external, external)]
    yei = y[np.ix_(external, internal)]
    yii = y[np.ix_(internal, internal)]
    yie = y[np.ix_(internal, external)]
    return yee - yei @ np.linalg.solve(yii, yie)


def _section_y_reference(section, frequencies=FREQUENCIES, **stackup):
    dimensions = {"width_m": section["width_mm"] * 1e-3,
                  "gap_m": section["gap_mm"] * 1e-3}
    modal = pcb.coupled_line_modal(**dimensions, frequency_hz=frequencies, **stackup)
    length = section["length_mm"] * 1e-3
    result = []
    for index, frequency in enumerate(frequencies):
        theta_e = 2 * np.pi * frequency * length * np.sqrt(modal["eps_even"][index]) / C0
        theta_o = 2 * np.pi * frequency * length * np.sqrt(modal["eps_odd"][index]) / C0
        result.append(_physical_y(modal["ze"][index], modal["zo"][index], theta_e, theta_o))
    return np.asarray(result)


def _full_network_reference(sections, frequencies=FREQUENCIES, **stackup):
    section_y = [_section_y_reference(section, frequencies, **stackup) for section in sections]
    count = len(sections)
    result = []
    for fi in range(len(frequencies)):
        nodal = np.zeros((3 * count + 1, 3 * count + 1), dtype=complex)
        for index, matrices in enumerate(section_y):
            # Join output port 4 to the following input port 1. Ports 2/3
            # remain independent open nodes; never short the two open ends.
            nodes = [index, count + 1 + 2 * index,
                     count + 2 + 2 * index, index + 1]
            nodal[np.ix_(nodes, nodes)] += matrices[fi]
        result.append(_admittance_to_s(_eliminate_open_internal_nodes(nodal, [0, count])))
    return np.asarray(result)


def _network(sections=SECTIONS, **changes):
    options = {**STACKUP, "tan_delta": 0.0, "include_conductor_loss": False,
               "include_open_ends": False, "include_steps": False}
    options.update(changes)
    return pcb.analyze_sections(sections, FREQUENCIES, **options)


@pytest.mark.parametrize("er", [2.3, 2.7, 3.2])
def test_modal_values_are_physical_in_explicit_positive_thickness_domain(er):
    modal = pcb.coupled_line_modal(1.5e-3, 2e-3, FREQUENCIES,
                                   h_m=1e-3, er=er, t_m=60e-6)
    for key in ("ze", "zo", "eps_even", "eps_odd"):
        values = np.asarray(modal[key])
        assert values.shape == FREQUENCIES.shape
        assert np.isfinite(values).all()
        assert np.isrealobj(values)
    assert np.all(modal["ze"] > modal["zo"])
    assert np.all(modal["zo"] > 0)
    for key in ("eps_even", "eps_odd"):
        assert np.all(np.asarray(modal[key]) > 1)
        assert np.all(np.asarray(modal[key]) < er)


@pytest.mark.parametrize("width_ratio,gap_ratio,er,expected", [
    (2.0, 0.5, 2.7, [71.03168559218672, 47.05150610569035, 2.2973283874270263, 1.984194929519675]),
    (1.0, 1.0, 2.7, [100.36755453211217, 73.75393147595827, 2.197746976162752, 1.945157160891168]),
    (3.0, 0.2, 2.7, [55.09583035229177, 33.37985575091083, 2.358785668704661, 2.0121893746478037]),
    (0.5, 2.0, 4.3, [102.77189143922428, 89.9680072396268, 3.1304130915191504, 2.8248942313892313]),
])
def test_zero_thickness_limit_matches_independent_published_equation_values(width_ratio, gap_ratio, er, expected):
    # Independently evaluated scalar equations 11.91–99 and 11.118–129 at
    # https://qucs.sourceforge.net/tech/node77.html, eta0=376.730313668 ohm.
    # This is a thin quasi-static numerical reference, not thick-metal or
    # assembled-filter physical validation. Constants were not copied from
    # the production implementation or upstream MWToolbox output.
    modal = pcb.coupled_line_modal(width_ratio * 1e-3, gap_ratio * 1e-3,
                                   np.array([2.45e9]), h_m=1e-3, er=er, t_m=0.0)
    actual = [np.asarray(modal[key]).item() for key in ("ze", "zo", "eps_even", "eps_odd")]
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("z0", [50.0, 75.0])
def test_coupled_fourport_matches_independent_modal_nodal_construction(z0):
    section = SECTIONS[0]
    expected = np.asarray([_admittance_to_s(y, z0)
                           for y in _section_y_reference(section, **STACKUP)])
    actual = pcb.coupled_line_s4(1.5e-3, 2e-3, 17e-3, FREQUENCIES,
                                 **STACKUP, z0_ohm=z0,
                                 tan_delta=0.0, include_conductor_loss=False)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-12)


def test_lossless_fourport_is_unitary_and_reciprocal():
    actual = np.asarray(pcb.coupled_line_s4(1.5e-3, 2e-3, 17e-3, FREQUENCIES,
                        **STACKUP, tan_delta=0.0, include_conductor_loss=False))
    np.testing.assert_allclose(actual, actual.transpose(0, 2, 1), atol=2e-12)
    np.testing.assert_allclose(actual.conj().transpose(0, 2, 1) @ actual,
                               np.broadcast_to(np.eye(4), actual.shape), atol=2e-11)


def test_open_section_reduction_has_correct_diagonal_ports():
    expected = np.asarray([_admittance_to_s(_eliminate_open_internal_nodes(y, [0, 3]))
                           for y in _section_y_reference(SECTIONS[0], **STACKUP)])
    actual = pcb.coupled_section_s(1.5e-3, 2e-3, 17e-3, FREQUENCIES,
                                   **STACKUP, tan_delta=0.0, include_conductor_loss=False,
                                   include_open_ends=False)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-11)


def test_connected_sections_match_one_global_kirchhoff_solve():
    actual = _network()
    expected = _full_network_reference(SECTIONS, **STACKUP)
    np.testing.assert_allclose(actual["s"], expected, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(actual["s11"], expected[:, 0, 0], atol=2e-10)
    np.testing.assert_allclose(actual["s21"], expected[:, 1, 0], atol=2e-10)


@pytest.mark.parametrize("ends,steps", [(False, False), (True, False), (True, True)])
def test_lossless_connected_network_is_unitary_and_reciprocal(ends, steps):
    actual = np.asarray(_network(include_open_ends=ends, include_steps=steps)["s"])
    np.testing.assert_allclose(actual, actual.transpose(0, 2, 1), atol=2e-10)
    np.testing.assert_allclose(actual.conj().transpose(0, 2, 1) @ actual,
                               np.broadcast_to(np.eye(2), actual.shape), atol=2e-9)


@pytest.mark.parametrize("option", ["include_open_ends", "include_steps"])
def test_declared_discontinuity_options_change_the_network(option):
    sections = [dict(section) for section in SECTIONS]
    # The empirical step capacitance is admitted only at width ratios >= 1.5.
    sections[1]["width_mm"] = 2.5
    corrected = np.asarray(_network(sections, **{option: True})["s"])
    assert np.max(np.abs(corrected - _network(sections)["s"])) > 1e-8


def test_width_step_reverses_direction_and_is_a_passive_reciprocal_network():
    forward = pcb.width_step_abcd(1e-3, 1.75e-3, FREQUENCIES, h_m=1e-3, er=2.7)
    backward = pcb.width_step_abcd(1.75e-3, 1e-3, FREQUENCIES, h_m=1e-3, er=2.7)
    expected = forward.copy()
    expected[:, 0, 0], expected[:, 1, 1] = forward[:, 1, 1], forward[:, 0, 0]
    np.testing.assert_allclose(backward, expected, atol=1e-12)
    assert np.max(np.abs(forward[:, 0, 0] - forward[:, 1, 1])) > 1e-6
    np.testing.assert_allclose(np.linalg.det(forward), 1, atol=2e-12)
    for block in forward:
        # V1=A*V2-B*I2 and I1=C*V2-D*I2 give this independent terminal Y.
        a, b, c, d = block.ravel()
        y = np.array([[d / b, c - d * a / b], [-1 / b, a / b]])
        s = _admittance_to_s(y)
        np.testing.assert_allclose(s, s.T, atol=2e-11)
        np.testing.assert_allclose(s.conj().T @ s, np.eye(2), atol=2e-11)


def test_small_width_step_explicitly_omits_unqualified_parasitics():
    actual = pcb.width_step_abcd(1e-3, 1.2e-3, FREQUENCIES, h_m=1e-3, er=2.7)
    np.testing.assert_array_equal(actual, np.broadcast_to(np.eye(2), actual.shape))


def test_open_end_matches_independently_evaluated_published_hammerstad_value():
    # Qucs technical manual node78 equation 11.191, independently evaluated
    # with scalar math for W=2 mm, h=1 mm, er=2.7. This guards the choice
    # and units of the declared open-end model, not its measured accuracy.
    assert pcb.open_end_extension(2e-3, 1e-3, 2.7) == pytest.approx(
        0.00042249289035800657, rel=2e-12)


def test_conductor_attenuation_rejects_copper_below_three_skin_depths():
    options = {**STACKUP, "t_m": 1e-6}
    with pytest.raises(ValueError, match="skin depth"):
        pcb.coupled_line_s4(1.5e-3, 2e-3, 17e-3, FREQUENCIES,
                             **options, include_conductor_loss=True)
    lossless = pcb.coupled_line_s4(1.5e-3, 2e-3, 17e-3, FREQUENCIES,
                                   **options, include_conductor_loss=False)
    assert np.isfinite(lossless).all()


def test_conductor_attenuation_checks_the_lowest_frequency_in_the_sweep():
    # 5 um copper exceeds 3 skin depths at 2.45 GHz, but not at 0.1 GHz.
    options = {**STACKUP, "t_m": 5e-6}
    accepted = pcb.coupled_line_s4(1.5e-3, 2e-3, 17e-3, [2.45e9],
                                   **options, include_conductor_loss=True)
    assert np.isfinite(accepted).all()
    with pytest.raises(ValueError, match="skin depth"):
        pcb.coupled_line_s4(1.5e-3, 2e-3, 17e-3, [2.45e9, 0.1e9],
                             **options, include_conductor_loss=True)


@pytest.mark.parametrize("tan_delta,conductor", [(0.009, False), (0.0, True), (0.009, True)])
def test_losses_are_passive_and_change_actual_component_response(tan_delta, conductor):
    lossless = np.asarray(_network()["s"])
    lossy = np.asarray(_network(tan_delta=tan_delta, include_conductor_loss=conductor)["s"])
    assert np.max(np.abs(lossy - lossless)) > 1e-6
    assert np.max(np.linalg.svd(lossy, compute_uv=False)) <= 1 + 2e-10
    assert np.min(np.sum(np.abs(lossy) ** 2, axis=1)) < 1 - 1e-6


@pytest.mark.parametrize("dimension", ["width_mm", "gap_mm", "length_mm"])
def test_each_emitted_section_dimension_changes_response(dimension):
    altered = [dict(section) for section in SECTIONS]
    altered[1][dimension] *= 1.08
    assert np.max(np.abs(np.asarray(_network(altered)["s"]) - _network()["s"])) > 1e-6


@pytest.mark.parametrize("changes", [{"er": 2.9}, {"h_m": 0.9e-3}, {"t_m": 80e-6}])
def test_dielectric_height_and_copper_thickness_change_response(changes):
    assert np.max(np.abs(np.asarray(_network(**changes)["s"]) - _network()["s"])) > 1e-6


def test_conductivity_changes_conductor_loss_response():
    copper = np.asarray(_network(include_conductor_loss=True, conductivity_s_m=5.8e7)["s"])
    poor_conductor = np.asarray(_network(include_conductor_loss=True, conductivity_s_m=1e7)["s"])
    assert np.max(np.abs(copper - poor_conductor)) > 1e-6


@pytest.mark.parametrize("order,ripple_db", [(3, 0.1), (3, 0.5), (5, 0.1)])
def test_prototype_ladder_matches_independent_scipy_pole_solution(order, ripple_db):
    from scipy import signal

    g = np.asarray(pcb.chebyshev_g(order, ripple_db), dtype=float)
    assert g.shape == (order + 2,)
    assert np.all(g > 0)
    np.testing.assert_allclose(g[[0, -1]], [1, 1], atol=1e-12)
    omega = np.unique(np.r_[np.geomspace(0.01, 10, 199), 1.0])
    target_b, target_a = signal.cheby1(order, ripple_db, 1.0, analog=True)
    _, target = signal.freqs(target_b, target_a, omega)
    actual = []
    for frequency in omega:
        abcd = np.eye(2, dtype=complex)
        for index, element in enumerate(g[1:-1]):
            value = 1j * frequency * element
            block = np.array([[1, value], [0, 1]]) if index % 2 == 0 else np.array([[1, 0], [value, 1]])
            abcd = abcd @ block
        actual.append(2 / np.sum(abcd))
    np.testing.assert_allclose(np.abs(actual), np.abs(target), rtol=2e-10, atol=1e-12)


def _read_dxf_rectangles_independently(path):
    """Read the documented ASCII LWPOLYLINE subset without demo reader code."""
    text = path.read_text(encoding="ascii").splitlines()
    assert len(text) % 2 == 0
    tags = [(int(text[index].strip()), text[index + 1].strip())
            for index in range(0, len(text), 2)]
    units_index = tags.index((9, "$INSUNITS"))
    assert tags[units_index + 1] == (70, "4")
    starts = [index for index, tag in enumerate(tags) if tag == (0, "LWPOLYLINE")]
    rectangles = {}
    for start in starts:
        end = next(index for index in range(start + 1, len(tags)) if tags[index][0] == 0)
        entity = tags[start + 1:end]
        name = next(value for code, value in entity if code == 8)
        assert next(value for code, value in entity if code == 90) == "4"
        assert int(next(value for code, value in entity if code == 70)) & 1
        vertices = []
        for index, (code, value) in enumerate(entity):
            if code == 10:
                assert entity[index + 1][0] == 20
                vertices.append((float(value), float(entity[index + 1][1])))
        assert len(vertices) == 4
        xs, ys = sorted(set(x for x, _ in vertices)), sorted(set(y for _, y in vertices))
        assert len(xs) == len(ys) == 2
        assert set(vertices) == {(x, y) for x in xs for y in ys}
        assert name not in rectangles
        rectangles[name] = (xs[0], xs[1], ys[0], ys[1])
    return rectangles


def test_dxf_contains_eight_strips_in_five_connected_copper_nets(tmp_path):
    from filterlib import demo_planar_pla as demo

    sections = SECTIONS + [{"width_mm": 1.8, "gap_mm": 2.3, "length_mm": 19.0}]
    layout = demo.layout_from_sections(sections)
    path = tmp_path / "copper.dxf"
    demo.write_layout_dxf(path, layout)
    rectangles = _read_dxf_rectangles_independently(path)
    assert len(rectangles) == 10
    board = rectangles.pop("BOARD")
    ground = rectangles.pop("BOTTOM_GROUND")
    assert ground == board
    assert len(rectangles) == 8
    assert board == pytest.approx((0, layout["board_width_mm"], 0, layout["board_height_mm"]))
    names = list(rectangles)
    groups = [{name} for name in names]
    for index, name in enumerate(names):
        a = rectangles[name]
        for other in names[index + 1:]:
            b = rectangles[other]
            dx = min(a[1], b[1]) - max(a[0], b[0])
            dy = min(a[3], b[3]) - max(a[2], b[2])
            if (dx > 1e-9 and dy >= -1e-9) or (dy > 1e-9 and dx >= -1e-9):
                touching = [group for group in groups if name in group or other in group]
                merged = set().union(*touching)
                groups = [group for group in groups if group not in touching] + [merged]
    assert sorted(len(group) for group in groups) == [1, 1, 2, 2, 2]
    for index in range(1, 4):
        assert {f"S{index}_UPPER", f"S{index + 1}_LOWER"} in groups

    independently_recovered = []
    for index in range(1, 5):
        lower, upper = rectangles[f"S{index}_LOWER"], rectangles[f"S{index}_UPPER"]
        independently_recovered.append({"width_mm": lower[3] - lower[2],
                                         "gap_mm": upper[2] - lower[3],
                                         "length_mm": lower[1] - lower[0]})
    recovered = demo.sections_from_dxf(path)
    for original, independent, actual in zip(sections, independently_recovered, recovered):
        assert independent == pytest.approx(original, abs=1e-9)
        assert actual == pytest.approx(independent, abs=1e-9)
    expected = _full_network_reference(independently_recovered, **STACKUP)
    np.testing.assert_allclose(_network(recovered)["s"], expected, rtol=2e-9, atol=2e-10)


def test_nonrectangular_copper_with_same_bounding_box_is_rejected(tmp_path):
    from filterlib import demo_planar_pla as demo

    sections = SECTIONS + [{"width_mm": 1.8, "gap_mm": 2.3, "length_mm": 19.0}]
    layout = demo.layout_from_sections(sections)
    # This trapezoid preserves all four bounding-box extrema. A bbox-only
    # reconstruction would silently substitute a different copper shape.
    layout["copper_rectangles"][0]["vertices_mm"][2][0] -= 0.25
    path = tmp_path / "trapezoid.dxf"
    demo.write_layout_dxf(path, layout)
    with pytest.raises(ValueError):
        demo.sections_from_dxf(path)


def test_exported_touchstone_preserves_all_ports_frequency_and_reference(tmp_path):
    from filterlib import demo_planar_pla as demo

    actual = np.asarray(_network(z0_ohm=75)["s"])
    path = tmp_path / "network.s2p"
    demo.write_s2p(path, FREQUENCIES, actual, 75)
    text = path.read_text(encoding="ascii").splitlines()
    assert next(line for line in text if line.startswith("#")).upper().split() == ["#", "HZ", "S", "RI", "R", "75"]
    rows = np.array([[float(value) for value in line.split()] for line in text
                     if line and not line.startswith(("!", "#"))])
    assert rows.shape == (len(FREQUENCIES), 9)
    np.testing.assert_array_equal(rows[:, 0], FREQUENCIES)
    for column, (row, col) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        np.testing.assert_allclose(rows[:, 1 + 2 * column] + 1j * rows[:, 2 + 2 * column],
                                   actual[:, row, col], rtol=2e-10, atol=2e-11)


@pytest.fixture(scope="module")
def nominal_pla_design():
    from filterlib.demo_planar_pla import DEFAULT_SPEC

    return pcb.synthesize_planar_bandpass(**DEFAULT_SPEC, max_seconds=30)


def test_nominal_pla_has_positive_dimension_driven_model_acceptance(nominal_pla_design):
    design = nominal_pla_design
    assert design["acceptance"]["accepted"] is True
    assert design["acceptance"]["hardware_validated"] is False
    assert design["model"]["frequency_dispersion"] is False
    assert design["model"]["thickness_correction_applied"] == [True] * 4
    assert len(design["sections"]) == 4
    spec = design["spec"]
    assert (spec["f1_hz"], spec["f2_hz"], spec["h_m"], spec["t_m"]) == (
        2.4e9, 2.5e9, 1e-3, 60e-6)
    options = {name: spec[name] for name in
               ("er", "tan_delta", "h_m", "t_m", "z0_ohm")}
    # Independently choose a denser grid with both requested band edges.
    frequencies = np.unique(np.r_[np.linspace(2.4e9, 2.5e9, 4001), spec["f0_hz"]])
    actual = pcb.analyze_sections(design["sections"], frequencies, **options)
    insertion_loss = -20 * np.log10(np.abs(actual["s21"]))
    return_loss = -20 * np.log10(np.abs(actual["s11"]))
    assert np.max(insertion_loss) <= 6
    assert np.ptp(insertion_loss) <= 1
    assert np.min(return_loss) >= 10
    assert np.max(np.linalg.svd(actual["s"], compute_uv=False)) <= 1 + 1e-9
    # Dimensions printed at 0.1 um resolution must not change the finite-
    # thickness model branch or turn the demonstrated passband into a fail.
    rounded = [{key: round(value, 4) for key, value in section.items()}
               for section in design["sections"]]
    for section in rounded:
        modal = pcb.coupled_line_modal(section["width_mm"] * 1e-3,
            section["gap_mm"] * 1e-3, frequencies,
            er=spec["er"], h_m=spec["h_m"], t_m=spec["t_m"])
        assert modal["thickness_correction_applied"] is True
    rounded_actual = pcb.analyze_sections(rounded, frequencies, **options)
    rounded_il = -20 * np.log10(np.abs(rounded_actual["s21"]))
    assert np.max(rounded_il) <= 6 and np.ptp(rounded_il) <= 1
    assert np.min(-20 * np.log10(np.abs(rounded_actual["s11"]))) >= 10


def test_nominal_pla_dxf_reconstructs_the_same_lossy_response(nominal_pla_design, tmp_path):
    from filterlib import demo_planar_pla as demo

    design = nominal_pla_design
    path = tmp_path / "nominal_pla.dxf"
    demo.write_layout_dxf(path, demo.layout_from_sections(design["sections"]))
    rectangles = _read_dxf_rectangles_independently(path)
    recovered = []
    for index in range(1, 5):
        lower, upper = rectangles[f"S{index}_LOWER"], rectangles[f"S{index}_UPPER"]
        recovered.append({"width_mm": lower[3] - lower[2],
                          "gap_mm": upper[2] - lower[3],
                          "length_mm": lower[1] - lower[0]})
    options = {name: design["spec"][name] for name in
               ("er", "tan_delta", "h_m", "t_m", "z0_ohm")}
    expected = pcb.analyze_sections(design["sections"], FREQUENCIES, **options)
    actual = pcb.analyze_sections(recovered, FREQUENCIES, **options)
    np.testing.assert_allclose(actual["s"], expected["s"], rtol=5e-8, atol=2e-9)
