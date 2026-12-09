"""Circuit-algebra checks for the nodal multiport microstrip network engine.

These tests verify the element stamps, the terminated Kirchhoff solve, the
population axis and the exact output-wave decomposition against independent
closed forms, scikit-rf and the separately validated ``planar_coupled``
cascade.  They establish consistency of the quasi-static component model,
not full-wave or measured accuracy.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterlib import branched_network as bn
from filterlib import planar_coupled as pc

RO4350B = bn.Substrate(er=3.66, h_mm=0.508, tan_d=0.0037, t_um=35.0)
PLA = bn.Substrate(er=2.70, h_mm=1.0, tan_d=0.009, t_um=60.0)
FREQ = np.linspace(2.0e9, 2.9e9, 37)
LOSSLESS = dict(dielectric_loss=False, conductor_loss=False)


def _abcd_line(z, theta):
    return np.array([[np.cos(theta), 1j * z * np.sin(theta)],
                     [1j * np.sin(theta) / z, np.cos(theta)]])


def _abcd_s(m, z0=50.0):
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    den = a + b / z0 + c * z0 + d
    return np.array([[(a + b / z0 - c * z0 - d) / den, 2 * (a * d - b * c) / den],
                     [2 / den, (-a + b / z0 - c * z0 + d) / den]])


def test_array_formulas_reproduce_planar_coupled_scalar_equations():
    rng = np.random.default_rng(7)
    for sub in (RO4350B, PLA):
        for _ in range(60):
            w = rng.uniform(0.11, 9.5) * sub.h_m
            gap = rng.uniform(0.11, 9.5) * sub.h_m
            z_ref, e_ref = pc._single_static(w, sub.h_m, sub.er)
            z, e = bn.microstrip_static(w, sub.h_m, sub.er)
            assert float(z) == pytest.approx(z_ref, rel=1e-13)
            assert float(e) == pytest.approx(e_ref, rel=1e-13)
            assert float(bn.open_end_extension_m(w, sub.h_m, sub.er)) == pytest.approx(
                pc.open_end_extension(w, sub.h_m, sub.er), rel=1e-13)
            ref = pc.coupled_line_modal(w, gap, [2.45e9], h_m=sub.h_m, er=sub.er, t_m=sub.t_m)
            got = bn.coupled_microstrip_modal(w, gap, sub.h_m, sub.er, sub.t_m, thickness_model="planar_coupled")
            for key in ("ze", "zo", "eps_even", "eps_odd"):
                assert float(got[key]) == pytest.approx(float(ref[key][0]), rel=1e-12)
    # The zero-thickness option equals the published equations at t = 0.
    ref = pc.coupled_line_modal(1.0e-3, 0.3e-3, [2.45e9], h_m=RO4350B.h_m, er=RO4350B.er, t_m=0.0)
    got = bn.coupled_microstrip_modal(1.0e-3, 0.3e-3, RO4350B.h_m, RO4350B.er, RO4350B.t_m)
    for key in ("ze", "zo", "eps_even", "eps_odd"):
        assert float(got[key]) == pytest.approx(float(ref[key][0]), rel=1e-12)


def test_width_synthesis_inverts_hammerstad_jensen():
    for z in (35.0, 50.0, 86.6, 120.0):
        w = bn.microstrip_width_for_impedance(z, RO4350B.h_m, RO4350B.er)
        assert float(bn.microstrip_static(w, RO4350B.h_m, RO4350B.er)[0]) == pytest.approx(z, rel=1e-9)
    with pytest.raises(bn.NetworkModelError):
        bn.microstrip_width_for_impedance(400.0, RO4350B.h_m, RO4350B.er)


@pytest.mark.parametrize("z0", [50.0, 75.0])
def test_single_lossless_line_matches_analytic_abcd(z0):
    width, length = 0.9, 23.4
    net = bn.NodalNetwork(FREQ, z0_ohm=z0)
    net.add_line("tl", "P1", "P2", width_mm=width, length_mm=length, substrate=RO4350B, **LOSSLESS)
    net.set_ports("P1", "P2")
    s = net.solve().s
    z, ee = bn.microstrip_static(width * 1e-3, RO4350B.h_m, RO4350B.er)
    for i, f in enumerate(FREQ):
        theta = 2 * np.pi * f / bn.C0 * np.sqrt(float(ee)) * length * 1e-3
        np.testing.assert_allclose(s[i], _abcd_s(_abcd_line(float(z), theta), z0), atol=2e-13)


def test_single_lossy_line_matches_telegrapher_solution():
    width, length = 1.1, 31.0
    net = bn.NodalNetwork(FREQ)
    net.add_line("tl", "P1", "P2", width_mm=width, length_mm=length, substrate=RO4350B)
    net.set_ports("P1", "P2")
    s = net.solve().s
    w = width * 1e-3
    z, ee = (float(v) for v in bn.microstrip_static(w, RO4350B.h_m, RO4350B.er))
    for i, f in enumerate(FREQ):
        alpha = float(pc._attenuation(np.array([f]), w, RO4350B.er, np.array([ee]), np.array([z]),
                                      np.array([z]), RO4350B.tan_d, RO4350B.sigma_s_per_m, True)[0])
        gamma_l = (alpha + 2j * np.pi * f / bn.C0 * np.sqrt(ee)) * length * 1e-3
        m = np.array([[np.cosh(gamma_l), z * np.sinh(gamma_l)], [np.sinh(gamma_l) / z, np.cosh(gamma_l)]])
        np.testing.assert_allclose(s[i], _abcd_s(m), atol=2e-13)
    assert np.all(np.abs(s[:, 1, 0]) < 1.0)


def test_single_line_matches_scikit_rf_media_line():
    import numpy.typing  # noqa: F401  (scikit-rf expects numpy.typing to be importable)
    skrf = pytest.importorskip("skrf")
    width, length = 1.1, 23.4
    z, ee = (float(v) for v in bn.microstrip_static(width * 1e-3, RO4350B.h_m, RO4350B.er))
    frequency = skrf.Frequency.from_f(FREQ, unit="hz")
    media = skrf.media.DefinedGammaZ0(frequency=frequency, z0_port=50.0, z0=z,
                                      gamma=1j * 2 * np.pi * FREQ / bn.C0 * np.sqrt(ee))
    reference = media.line(length * 1e-3, unit="m").s
    net = bn.NodalNetwork(FREQ)
    net.add_line("tl", "P1", "P2", width_mm=width, length_mm=length, substrate=RO4350B, **LOSSLESS)
    net.set_ports("P1", "P2")
    np.testing.assert_allclose(net.solve().s, reference, atol=1e-12)


SECTIONS = [
    {"width_mm": 1.05, "gap_mm": 0.22, "length_mm": 18.4},
    {"width_mm": 1.05, "gap_mm": 0.95, "length_mm": 18.1},   # gap > 20 t exercises thickness branch
    {"width_mm": 1.05, "gap_mm": 1.30, "length_mm": 18.0},
    {"width_mm": 1.05, "gap_mm": 0.22, "length_mm": 18.4},
]


def _reference_cascade(**kwargs):
    return pc.analyze_sections(SECTIONS, FREQ, er=RO4350B.er, tan_delta=RO4350B.tan_d,
                               h_m=RO4350B.h_m, t_m=RO4350B.t_m, **kwargs)["s"]


def test_reduced_coupled_sections_match_planar_coupled_cascade():
    net = bn.NodalNetwork(FREQ)
    nodes = ["P1", "T1", "T2", "T3", "P2"]
    for i, section in enumerate(SECTIONS):
        net.add_coupled_section(f"S{i}", nodes[i], nodes[i + 1], substrate=RO4350B,
                                thickness_model="planar_coupled", **section)
    net.set_ports("P1", "P2")
    # Equal widths make planar_coupled's width steps exact identities.
    np.testing.assert_allclose(net.solve().s, _reference_cascade(), rtol=1e-10, atol=1e-12)


def test_explicit_fourport_with_open_nodes_matches_planar_coupled_cascade():
    net = bn.NodalNetwork(FREQ)
    through = ["P1", "T1", "T2", "T3", "P2"]
    for i, section in enumerate(SECTIONS):
        lower_right, upper_left = f"open{i}_lr", f"open{i}_ul"
        net.add_coupled_lines(f"C{i}", (through[i], lower_right, upper_left, through[i + 1]),
                              substrate=RO4350B, thickness_model="planar_coupled", **section)
        net.add_open_end(f"E{i}a", lower_right, width_mm=section["width_mm"], substrate=RO4350B)
        net.add_open_end(f"E{i}b", upper_left, width_mm=section["width_mm"], substrate=RO4350B)
    net.set_ports("P1", "P2")
    np.testing.assert_allclose(net.solve().s, _reference_cascade(), rtol=1e-10, atol=1e-12)


def test_open_ends_and_losses_can_be_disabled_consistently():
    net = bn.NodalNetwork(FREQ)
    nodes = ["P1", "T1", "T2", "T3", "P2"]
    for i, section in enumerate(SECTIONS):
        net.add_coupled_section(f"S{i}", nodes[i], nodes[i + 1], substrate=RO4350B, open_ends=False,
                                thickness_model="planar_coupled", **LOSSLESS, **section)
    net.set_ports("P1", "P2")
    # planar_coupled carries dielectric loss through tan_delta, so the lossless reference sets it to zero.
    reference = pc.analyze_sections(SECTIONS, FREQ, er=RO4350B.er, tan_delta=0.0, h_m=RO4350B.h_m,
                                    t_m=RO4350B.t_m, include_open_ends=False,
                                    include_conductor_loss=False)["s"]
    np.testing.assert_allclose(net.solve().s, reference, rtol=1e-10, atol=1e-12)


def _branched_lossless_network(batch=None, *, loss=False):
    options = {} if loss else LOSSLESS
    net = bn.NodalNetwork(FREQ, batch_size=batch)
    w50 = float(bn.microstrip_width_for_impedance(50.0, RO4350B.h_m, RO4350B.er)) * 1e3
    net.add_line("feed_in", "P1", "J1", width_mm=w50, length_mm=5.0, substrate=RO4350B, **options)
    net.add_line("feed_out", "J2", "P2", width_mm=w50, length_mm=5.0, substrate=RO4350B, **options)
    groups = {}
    for p, (wt, gap) in enumerate([(0.30, 0.25), (0.40, 0.15), (0.50, 0.12)]):
        net.add_line(f"t_in{p}", "J1", f"A{p}", width_mm=wt, length_mm=18.5, substrate=RO4350B, **options)
        start = f"A{p}"
        if p:  # paths 1 and 2 carry 36 mm and 72 mm phase lines
            net.add_line(f"phase{p}", f"A{p}", f"B{p}", width_mm=w50, length_mm=36.0 * p, substrate=RO4350B,
                         **options)
            start = f"B{p}"
        net.add_coupled_section(f"s0_{p}", start, f"X{p}", width_mm=0.9, gap_mm=gap, length_mm=18.2,
                                substrate=RO4350B, **options)
        net.add_line(f"seg{p}", f"X{p}", f"Y{p}", width_mm=1.0, length_mm=2.0, substrate=RO4350B, **options)
        net.add_coupled_section(f"s1_{p}", f"Y{p}", f"C{p}", width_mm=1.0, gap_mm=0.8, length_mm=18.0,
                                substrate=RO4350B, **options)
        net.add_coupled_section(f"s2_{p}", f"C{p}", f"D{p}", width_mm=0.9, gap_mm=gap, length_mm=18.2,
                                substrate=RO4350B, **options)
        net.add_line(f"t_out{p}", f"D{p}", "J2", width_mm=wt, length_mm=18.5, substrate=RO4350B, **options)
        groups[f"path{p}"] = [f"t_out{p}"]
    net.add_line("cross", "X0", "Y1", width_mm=0.3, length_mm=27.0, substrate=RO4350B, **options)
    net.set_ports("P1", "P2")
    return net, groups


def test_lossless_branched_network_is_unitary_and_reciprocal():
    net, _ = _branched_lossless_network()
    s = net.solve().s
    np.testing.assert_allclose(np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2, 1.0, atol=1e-9)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], atol=1e-12)
    gram = np.conj(np.swapaxes(s, -1, -2)) @ s
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(2), gram.shape), atol=1e-9)


def test_lossy_branched_network_is_passive():
    net, _ = _branched_lossless_network(loss=True)
    s = net.solve().s
    assert np.max(np.linalg.svd(s, compute_uv=False)) < 1.0
    assert np.max(np.abs(s[:, 0, 1] - s[:, 1, 0])) < 1e-12


@pytest.mark.parametrize("loss", [False, True])
def test_output_wave_contributions_sum_exactly_to_s21(loss):
    net, groups = _branched_lossless_network(loss=loss)
    solution = net.solve(excite=(0,))
    decomposition = net.cut_contributions(solution, cut_node="J2", groups=groups, downstream=["feed_out"])
    total = sum(decomposition["contributions"].values())
    np.testing.assert_allclose(total, solution.s[:, 1, 0], rtol=0, atol=1e-9)
    assert decomposition["max_abs_residual"] < 1e-9
    # Interference: the individual path waves are not all in phase and exceed the total somewhere.
    magnitudes = np.array([np.abs(v) for v in decomposition["contributions"].values()])
    assert np.any(magnitudes.max(axis=0) > np.abs(total) * 1.5)
    # Independent check of one contribution from terminal currents and the feed-line transfer.
    feed = net.element("feed_out").y
    current = solution.current_into_node("t_out1", "J2")
    y11, y12, y21, y22 = feed[:, 0, 0], feed[:, 0, 1], feed[:, 1, 0], feed[:, 1, 1]
    v_port_per_amp = 1.0 / (y12 - y11 * (y22 + 1 / net.z0_ohm) / y21)
    np.testing.assert_allclose(decomposition["contributions"]["path1"], 2 * v_port_per_amp * current,
                               rtol=1e-10, atol=1e-13)


def test_single_path_contribution_equals_s21():
    net = bn.NodalNetwork(FREQ)
    net.add_line("a", "P1", "J2", width_mm=0.6, length_mm=12.0, substrate=RO4350B)
    net.add_line("feed", "J2", "P2", width_mm=1.1, length_mm=7.0, substrate=RO4350B)
    net.set_ports("P1", "P2")
    solution = net.solve()
    out = net.cut_contributions(solution, cut_node="J2", groups={"only": ["a"]}, downstream=["feed"])
    np.testing.assert_allclose(out["contributions"]["only"], solution.s[:, 1, 0], atol=1e-12)
    with pytest.raises(bn.NetworkModelError):
        net.cut_contributions(solution, cut_node="J2", groups={}, downstream=["feed"])


def _divider(split):
    """Port P1 feeds three quarter-wave transformers; P2 and two shunt loads terminate them."""
    f0 = 2.45e9
    freq = np.array([f0])
    net = bn.NodalNetwork(freq)
    voltages = []
    for k, fraction in enumerate(split):
        zt = 50.0 / np.sqrt(fraction)
        w = float(bn.microstrip_width_for_impedance(zt, RO4350B.h_m, RO4350B.er))
        _, ee = bn.microstrip_static(w, RO4350B.h_m, RO4350B.er)
        quarter = bn.C0 / (4 * f0 * np.sqrt(float(ee))) * 1e3
        out = "P2" if k == 0 else f"L{k}"
        net.add_line(f"branch{k}", "P1", out, width_mm=w * 1e3, length_mm=quarter, substrate=RO4350B, **LOSSLESS)
        if k:
            net.add_y(f"load{k}", (out,), np.full((1, 1, 1), 1 / 50.0))
        voltages.append(out)
    net.set_ports("P1", "P2")
    return net, voltages


def test_equal_three_way_quarter_wave_divider_splits_power_equally():
    split = [1 / 3, 1 / 3, 1 / 3]
    net, outputs = _divider(split)
    solution = net.solve()
    # Each branch is a 150-ohm equivalent load at the junction: 86.6-ohm quarter-wave lines.
    assert abs(solution.s[0, 0, 0]) < 1e-9
    assert abs(solution.s[0, 1, 0]) ** 2 == pytest.approx(1 / 3, abs=1e-9)
    delivered = [abs(2 * solution.node_voltage(n)[0]) ** 2 for n in outputs]
    np.testing.assert_allclose(delivered, split, atol=1e-9)
    np.testing.assert_allclose(sum(delivered), 1.0, atol=1e-9)


def test_unequal_divider_branch_impedances_set_power_fractions():
    split = [0.5, 0.3, 0.2]
    net, outputs = _divider(split)
    solution = net.solve()
    assert abs(solution.s[0, 0, 0]) < 1e-9
    delivered = [abs(2 * solution.node_voltage(n)[0]) ** 2 for n in outputs]
    np.testing.assert_allclose(delivered, split, atol=1e-9)


def test_chain_element_equals_explicit_internal_nodes():
    explicit = bn.NodalNetwork(FREQ)
    explicit.add_line("a", "P1", "N1", width_mm=0.4, length_mm=19.0, substrate=RO4350B)
    explicit.add_line("b", "N1", "N2", width_mm=1.1, length_mm=35.0, substrate=RO4350B)
    explicit.add_coupled_section("c", "N2", "N3", width_mm=0.9, gap_mm=0.2, length_mm=18.3, substrate=RO4350B)
    explicit.add_coupled_section("d", "N3", "P2", width_mm=1.2, gap_mm=1.0, length_mm=17.9, substrate=RO4350B)
    explicit.set_ports("P1", "P2")
    blocks = [bn.line_abcd(FREQ, 0.4e-3, 19e-3, RO4350B), bn.line_abcd(FREQ, 1.1e-3, 35e-3, RO4350B),
              bn.y_to_abcd(bn.coupled_section_y2(FREQ, 0.9e-3, 0.2e-3, 18.3e-3, RO4350B)),
              bn.y_to_abcd(bn.coupled_section_y2(FREQ, 1.2e-3, 1.0e-3, 17.9e-3, RO4350B))]
    chained = bn.NodalNetwork(FREQ)
    chained.add_abcd("chain", "P1", "P2", bn.cascade_abcd(blocks))
    chained.set_ports("P1", "P2")
    np.testing.assert_allclose(chained.solve().s, explicit.solve().s, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(bn.abcd_to_s(bn.cascade_abcd(blocks), 50.0), explicit.solve().s, atol=1e-11)


def test_population_axis_matches_individual_solutions():
    widths = np.array([0.7, 0.9, 1.3])
    gaps = np.array([0.15, 0.4, 0.9])
    batch = bn.NodalNetwork(FREQ, batch_size=3)
    batch.add_coupled_section("s0", "P1", "T", width_mm=widths, gap_mm=gaps, length_mm=18.2, substrate=PLA)
    batch.add_coupled_section("s1", "T", "P2", width_mm=widths[::-1], gap_mm=1.2, length_mm=[17.0, 18.0, 19.0],
                              substrate=PLA)
    batch.set_ports("P1", "P2")
    together = batch.solve().s
    for i in range(3):
        single = bn.NodalNetwork(FREQ)
        single.add_coupled_section("s0", "P1", "T", width_mm=widths[i], gap_mm=gaps[i], length_mm=18.2, substrate=PLA)
        single.add_coupled_section("s1", "T", "P2", width_mm=widths[::-1][i], gap_mm=1.2,
                                   length_mm=[17.0, 18.0, 19.0][i], substrate=PLA)
        single.set_ports("P1", "P2")
        np.testing.assert_allclose(together[i], single.solve().s, rtol=1e-12, atol=1e-14)


def test_batched_pivoting_solver_matches_lapack():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(40, 7, 7)) + 1j * rng.normal(size=(40, 7, 7))
    a[:, 0, 0] = 0.0          # forces a row exchange
    a[:, 3, 3] = 1e-14
    b = rng.normal(size=(40, 7, 2)) + 0j
    np.testing.assert_allclose(bn.solve_batched(a, b), np.linalg.solve(a, b), rtol=1e-9, atol=1e-10)


def test_two_port_conversions_round_trip():
    y = bn.coupled_section_y2(FREQ, 0.8e-3, 0.3e-3, 18e-3, RO4350B)
    np.testing.assert_allclose(bn.abcd_to_y(bn.y_to_abcd(y)), y, rtol=1e-11, atol=1e-12)
    m1 = bn.line_abcd(FREQ, 0.5e-3, 10e-3, RO4350B)
    m2 = bn.y_to_abcd(y)
    np.testing.assert_allclose(bn.cascade_abcd([m1, m2]), m1 @ m2, atol=1e-12)
    np.testing.assert_allclose(bn.y_to_s(y, 50.0), bn.abcd_to_s(m2, 50.0), atol=1e-12)


@pytest.mark.parametrize("kwargs", [
    dict(width_mm=0.04, gap_mm=0.3, length_mm=18.0),
    dict(width_mm=6.0, gap_mm=0.3, length_mm=18.0),
    dict(width_mm=1.0, gap_mm=0.03, length_mm=18.0),
    dict(width_mm=1.0, gap_mm=0.3, length_mm=0.0),
])
def test_out_of_domain_dimensions_are_rejected(kwargs):
    net = bn.NodalNetwork(FREQ)
    with pytest.raises(bn.NetworkModelError):
        net.add_coupled_section("s", "P1", "P2", substrate=RO4350B, **kwargs)


def test_invalid_substrates_and_models_are_rejected():
    with pytest.raises(bn.NetworkModelError):
        bn.Substrate(er=0.9, h_mm=0.5, tan_d=0.001, t_um=35)
    with pytest.raises(bn.NetworkModelError):
        bn.Substrate(er=3.0, h_mm=0.2, tan_d=0.001, t_um=35)   # t > h/10
    with pytest.raises(bn.NetworkModelError):
        bn.coupled_microstrip_modal(1e-3, 1e-3, 1e-3, 3.0, thickness_model="guess")
    net = bn.NodalNetwork(FREQ)
    with pytest.raises(bn.NetworkModelError):
        net.solve()
