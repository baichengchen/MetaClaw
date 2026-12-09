"""Synthetic HARP-044 attempt-2 tests; no field solver is invoked."""
from copy import deepcopy

import numpy as np
import pytest

from metaclaw_board import hybrid_solve as hs
from metaclaw_board.network import assemble as reference_assemble
from metaclaw_board.sblock import SBlock


FREQS = np.linspace(.1e9, 20e9, 32)
GAMMA = .15 + 1j * 2 * np.pi * FREQS / 299792458 * np.sqrt(2.9)
ZC = 48 + .2j * FREQS / 20e9


def complex_values(values):
    return [{"re": float(v.real), "im": float(v.imag)} for v in values]


def basis(z=ZC, gamma=GAMMA):
    return {"kind": "line_mode", "gamma_per_m": complex_values(gamma),
            "zc_ohm": complex_values(z), "plane_position_mm": [1., 2., .254],
            "gamma_residual": [0.] * len(FREQS), "impedance_residual": [0.] * len(FREQS),
            "mesh_levels": []}


def dataset(s, bases=None, refs=None):
    n = s.shape[1]
    result = {"frequencies_hz": FREQS.tolist(), "reference_ohms": refs or [50.] * n,
              "wave_convention": hs.WAVE_CONVENTION,
              "s": [[complex_values(row) for row in sample] for sample in s]}
    if bases is not None:
        result["port_basis"] = bases
        if any(row.get("kind") == "line_mode" for row in bases):
            result["wave_convention"] = hs.LINE_MODE_WAVE_CONVENTION
    return result


def series(impedance):
    result = np.broadcast_to(np.eye(2), (len(FREQS), 2, 2)).astype(complex).copy()
    result[:, 0, 1] = impedance
    return result


def hand_plan():
    return {"schema": "metaclaw.board-hybrid-plan/2", "runs": [
        {"id": "R1", "length_mm": 12., "cuts": ["C1", "C2"]}],
        "cuts": [{"id": "C1"}, {"id": "C2"}],
        "boxes": [{"id": "B1", "ports": [{"port": "P1", "external": "P1"},
                                           {"port": "P2", "cut": "C1"}]},
                  {"id": "B2", "ports": [{"port": "P1", "external": "P2"},
                                           {"port": "P2", "cut": "C2"}]}],
        "external_ports": ["P1", "P2"]}


def fake_mode_box(matrix, z, seed):
    """A fake worker measures a poor launch, then returns its observed-mode B/A."""
    true_s = hs.rebase_s(hs.abcd_to_s(matrix), [50., 50.], np.column_stack((np.full(len(FREQS), 50.), z)))
    # Both deliberately poor excitations contain a large reflected/cross-coupled
    # component. Modal B/A removes that launch; no scalar shunt can do so.
    excitation = np.broadcast_to(np.array([[.12 + .3j, .71], [.52j, -.17 + .08j]]) * seed,
                                (len(FREQS), 2, 2)).copy()
    response = true_s @ excitation
    extracted = response @ np.linalg.inv(excitation)
    result = dataset(extracted, [{"kind": "lumped", "reference_ohms": 50.}, basis(z)])
    result["plain_lumped_s"] = dataset(hs.abcd_to_s(matrix @ series(190 + 140j)))["s"]
    assert np.max(np.abs(np.asarray(result["plain_lumped_s"][0][0][0]["re"]) - true_s[0, 0, 0])) > .1
    return result


def test_exact_hybrid_ignores_bad_launches_and_matches_known_discontinuity():
    left = series(3 + 1j * 2 * np.pi * FREQS * 40e-12)
    right = series(1.5 + 1j * 2 * np.pi * FREQS * 12e-12)
    boxes = {"B1": fake_mode_box(left, ZC, 1.),
             "B2": fake_mode_box(right, ZC, 2.)}
    result = hs.assemble(hand_plan(), boxes)
    exact = hs.abcd_to_s(left @ hs.line_abcd(GAMMA, ZC, .012) @ right)
    assert hs.compare(result, (FREQS, exact)) < 1e-9
    assert result["diagnostics"]["G5"] == {"maximum": 0., "limit": .02, "passed": True}
    assert result["diagnostics"]["reciprocity"]["max_complex_delta"] < 1e-12
    assert result["reference_ohms"] == [50., 50.]


def test_different_end_impedances_have_exact_midpoint_basis_change():
    left_z, right_z = ZC, ZC + 4 - .15j
    left, right = series(3.), series(2.)
    boxes = {"B1": fake_mode_box(left, left_z, 1.), "B2": fake_mode_box(right, right_z, 2.)}
    result = hs.assemble(hand_plan(), boxes)
    exact = hs.abcd_to_s(left @ hs.line_abcd(GAMMA, left_z, .006)
                        @ hs.line_abcd(GAMMA, right_z, .006) @ right)
    assert hs.compare(result, (FREQS, exact)) < 1e-9
    assert result["diagnostics"]["runs"][0]["basis_change_position"] == "run_midpoint"


def test_gamma_mismatch_reported_and_mean_used_without_tuning():
    boxes = {"B1": fake_mode_box(series(3.), ZC, 1.), "B2": fake_mode_box(series(2.), ZC, 2.)}
    changed = GAMMA + 3j
    boxes["B2"]["port_basis"][1] = basis(ZC, changed)
    result = hs.assemble(hand_plan(), boxes)
    assert result["diagnostics"]["G5"]["maximum"] == pytest.approx(.036)
    assert result["diagnostics"]["G5"]["passed"] is False
    exact = hs.abcd_to_s(series(3.) @ hs.line_abcd((GAMMA + changed) / 2, ZC, .012) @ series(2.))
    assert hs.compare(result, (FREQS, exact)) < 1e-9


def test_native_admitted_negative_attenuation_reaches_join_unchanged():
    measured = GAMMA - .35
    boxes = {"B1": fake_mode_box(series(3.), ZC, 1.),
             "B2": fake_mode_box(series(2.), ZC, 2.)}
    for box in boxes.values():
        box["port_basis"][1] = basis(ZC, measured)
    result = hs.assemble(hand_plan(), boxes)
    exact = hs.abcd_to_s(series(3.) @ hs.line_abcd(measured, ZC, .012) @ series(2.))
    assert hs.compare(result, (FREQS, exact)) < 1e-9
    mode_run = hs.mode_run(measured, ZC, ZC, .012)
    np.testing.assert_allclose(mode_run[:, 1, 0], np.exp(-measured * .012), atol=1e-14)
    assert np.all(np.abs(mode_run[:, 1, 0]) > 1.)
    assert result["diagnostics"]["G5"]["maximum"] == 0.


def test_basis_round_trip_and_mode_run_reciprocity():
    matrix = hs.abcd_to_s(series(3.) @ hs.line_abcd(GAMMA, ZC, .004))
    refs = np.column_stack((ZC, ZC + 5))
    mixed = hs.rebase_s(matrix, [50., 50.], refs)
    np.testing.assert_allclose(hs.rebase_s(mixed, refs, [50., 50.]), matrix, atol=1e-14)
    np.testing.assert_allclose(hs.s_to_abcd(matrix), series(3.) @ hs.line_abcd(GAMMA, ZC, .004), atol=1e-13)
    run = hs.mode_run(GAMMA, ZC, ZC + 5, .012)
    np.testing.assert_array_equal(run[:, 0, 1], run[:, 1, 0])


def test_connect_matches_existing_network_assembly():
    matrices = [hs.line_abcd(GAMMA, 48., .002), series(3.), hs.line_abcd(GAMMA, 48., .004)]
    blocks = list(zip(("a", "b", "c"), [hs.abcd_to_s(m) for m in matrices]))
    result = hs.connect(blocks, [(("a", 1), ("b", 0)), (("b", 1), ("c", 0))], [("a", 0), ("c", 1)])
    np.testing.assert_allclose(result, hs.abcd_to_s(matrices[0] @ matrices[1] @ matrices[2]), atol=1e-13)
    reference = []
    for i, (name, s) in enumerate(blocks):
        ports = [{"node": f"n{node}", "net": "signal", "land_owner": f"land{node}",
                  "reference_conductor": "ground"} for node in (i, i + 1)]
        reference.append(SBlock(name, "line", FREQS, s, ports, [50, 50], "analytic_estimate", "Synthetic line"))
    np.testing.assert_allclose(result, reference_assemble(reference, exposed=["n0", "n3"]).s, atol=2e-14)


def test_no_run_returns_unchanged_real_port_network():
    original = hs.abcd_to_s(series(7.))
    plan = {"schema": "metaclaw.board-hybrid-plan/2", "runs": [],
            "boxes": [{"id": "B1", "ports": [{"port": "P1", "external": "P1"},
                                               {"port": "P2", "external": "P2"}]}],
            "external_ports": ["P1", "P2"]}
    result = hs.assemble(plan, {"B1": dataset(original, refs=[75., 63.])})
    assert result["reference_ohms"] == [75., 63.]
    np.testing.assert_array_equal(hs.dataset_s(result)[1], original)


@pytest.mark.parametrize("mutation", [
    lambda d: d.pop("port_basis"),
    lambda d: d["port_basis"][1].update(kind="lumped"),
    lambda d: d["port_basis"][1].update(gamma_per_m=[]),
    lambda d: d["port_basis"][1].update(impedance_residual=[float("nan")] * len(FREQS)),
    lambda d: d["port_basis"][1].update(zc_ohm=complex_values(-ZC)),
])
def test_cut_basis_refusal(mutation):
    boxes = {"B1": fake_mode_box(series(3.), ZC, 1.), "B2": fake_mode_box(series(2.), ZC, 2.)}
    mutation(boxes["B1"])
    with pytest.raises(ValueError):
        hs.assemble(hand_plan(), boxes)


def test_dataset_and_comparison_refuse_wrong_contracts():
    s = hs.abcd_to_s(series(3.))
    data = dataset(s)
    np.testing.assert_array_equal(hs.dataset_s({"dataset": data})[1], s)
    for key, wrong in (("wave_convention", "exp(-jwt)"), ("reference_ohms", [50., -1.])):
        bad = deepcopy(data)
        bad[key] = wrong
        with pytest.raises(ValueError):
            hs.dataset_s(bad)
    with pytest.raises(ValueError, match="identical frequencies"):
        hs.compare((FREQS, s), (FREQS + 1, s))
    with pytest.raises(ValueError, match="frequency and scattering pair"):
        hs.compare(s, s)
    with pytest.raises(ValueError, match="exactly once"):
        hs.connect([("a", s)], [(("a", 0), ("a", 1))], [("a", 0)])
    with pytest.raises(ValueError, match="explicitly exposed"):
        hs.connect([("a", s)], [], [("a", 0)])


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(wave_convention=hs.WAVE_CONVENTION),
    lambda d: d.pop("port_basis"),
    lambda d: d["port_basis"].pop(),
    lambda d: d["port_basis"][0].update(reference_ohms=75.),
    lambda d: d["port_basis"][0].update(kind="unknown"),
    lambda d: d["port_basis"][1].update(plane_position_mm=[1., 2.]),
    lambda d: d["port_basis"][1].pop("mesh_levels"),
    lambda d: d["port_basis"][1].update(kind="lumped", reference_ohms=50.),
])
def test_mixed_marker_requires_complete_and_consistent_bases(mutation):
    data = fake_mode_box(series(3.), ZC, 1.)
    mutation(data)
    with pytest.raises(ValueError):
        hs.dataset_s(data)
