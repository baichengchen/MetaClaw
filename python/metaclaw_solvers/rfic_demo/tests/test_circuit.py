"""The circuit assertions of the six bounded RFIC acceptance gates.

Independent references below do not call the compiler, use MNA coefficients,
or derive expected current from the returned result. Field amplitudes for
gate 3 are independently exercised in the field lane with solved currents.
"""

from __future__ import annotations

import copy
import json
import math

import pytest

from metaclaw_solvers.rfic_demo.circuit import (
    CircuitCancelled, CircuitError, compile_circuit, solve_circuit,
    solve_primitives, spice_export, unpack_complex,
)
from metaclaw_solvers.rfic_demo.contracts import default_project


def independent_reference(project: dict, frequency_hz: float | None = None) -> dict:
    """Fixed-chain voltage division / series impedance, separate from MNA."""
    frequency = frequency_hz or project["analysis"]["carrier_Hz"]
    tx, amp, ant = (project["parts"][name] for name in ("TX1", "AMP1", "ANT1"))
    c0, mu0 = 299792458.0, 4 * math.pi * 1e-7
    eps0 = 1 / (mu0 * c0 * c0)
    eta0 = math.sqrt(mu0 / eps0)
    omega = 2 * math.pi * frequency
    rrad = eta0 * (omega / c0 * 0.006) ** 2 / (6 * math.pi)
    available = 10 ** ((tx["available_power_dBm"] - 30) / 10) if tx["enabled"] else 0
    vtx = math.sqrt(8 * 50 * available)
    vin = vtx / 2
    vdrive = 2 * 10 ** (amp["matched_gain_dB"] / 20) * vin
    impedance = rrad + 0.5 + 1j * omega * ant["tuning_inductance_H"] + 1 / (1j * omega * 0.5e-12)
    current = vdrive / (50 + impedance)
    return {
        "current": current, "vin": vin, "vtx": vtx, "vdrive": vdrive,
        "antenna_voltage": current * impedance, "impedance": impedance,
        "rrad": rrad, "radiated_power_W": 0.5 * abs(current) ** 2 * rrad,
    }


def _projects() -> dict[str, dict]:
    baseline = default_project()
    detuned = copy.deepcopy(baseline)
    detuned["parts"]["ANT1"]["tuning_inductance_H"] = 12e-9
    gain20 = copy.deepcopy(baseline)
    gain20["parts"]["AMP1"]["matched_gain_dB"] = 20.0
    off = copy.deepcopy(baseline)
    off["parts"]["TX1"]["enabled"] = False
    return {"baseline": baseline, "detuned": detuned, "gain20": gain20, "rf_off": off}


@pytest.fixture(scope="module")
def runs() -> dict[str, dict]:
    return {name: solve_circuit(project) for name, project in _projects().items()}


@pytest.mark.parametrize("case", ["baseline", "detuned"])
def test_gate1_mna_independent_complex_reference_and_finite_sweep(runs, case):
    project = _projects()[case]
    result = runs[case]
    for sample in result["sweep"]:
        reference = independent_reference(project, sample["frequency_Hz"])
        assert unpack_complex(sample["feed_current_peak_A"]) == pytest.approx(reference["current"], rel=1e-6, abs=1e-14)
        for port, key in (("VTX", "vtx"), ("VIN", "vin"), ("VAMP", "vdrive"), ("VANT", "antenna_voltage")):
            assert unpack_complex(sample["voltages_peak_V"][port]) == pytest.approx(reference[key], rel=1e-6, abs=1e-13)
        assert sample["normalized_residual"] < 1e-9
    json.dumps(result, allow_nan=False)
    assert len(result["sweep"]) == 101
    assert result["selected"] in result["sweep"]
    assert result["selected"]["frequency_Hz"] == project["analysis"]["carrier_Hz"]
    # Recomputed frequency-dependent radiation resistance, not a frozen sweep.
    first, last = result["sweep"][0], result["sweep"][-1]
    assert last["radiation_resistance_ohm"] / first["radiation_resistance_ohm"] == pytest.approx(2.25)


@pytest.mark.parametrize("case", ["baseline", "detuned"])
def test_gate2_antenna_and_complete_active_circuit_power_balance(runs, case):
    for sample in runs[case]["sweep"]:
        assert sample["accepted_power_W"] == pytest.approx(
            sample["radiated_power_W"] + sample["loss_power_W"], rel=1e-6, abs=1e-14,
        )
        powers = sample["component_power_W"]
        assert powers["VTX"] < 0 and powers["EAMP"] < 0
        supplied = -powers["VTX"] - powers["EAMP"]
        dissipated = math.fsum(value for key, value in powers.items() if key not in {"VTX", "EAMP"})
        assert supplied == pytest.approx(dissipated, rel=1e-6, abs=1e-14)
        assert abs(sample["total_power_balance_W"]) < supplied * 1e-6 + 1e-14


def matched_load_fixture(project: dict) -> dict:
    """Replace only the antenna assembly with an explicit 50-ohm control load."""
    compiled = compile_circuit(project)
    compiled["primitives"] = [
        primitive for primitive in compiled["primitives"]
        if primitive["id"] not in {"LTUNE", "CANT", "RRAD", "RLOSS"}
    ] + [{"id": "RLOAD", "kind": "R", "p": "tuned", "n": "0", "value": 50.0}]
    compiled["nodes"] = [node for node in compiled["nodes"] if node not in {"cap", "rad", "loss"}]
    return solve_primitives(compiled)


def test_gate2_matched_load_control_verifies_factor_two():
    for gain in (0.0, 10.0, 20.0):
        project = default_project()
        project["parts"]["AMP1"]["matched_gain_dB"] = gain
        fixture = matched_load_fixture(project)
        p_in = fixture["component_power_W"]["RIN"]
        p_out = fixture["component_power_W"]["RLOAD"]
        assert p_in == pytest.approx(1e-5, rel=1e-6)
        assert p_out / p_in == pytest.approx(10 ** (gain / 10), rel=1e-6)
        assert abs(fixture["total_power_balance_W"]) < 1e-14


def test_gate3_gain_scaling_zero_excitation_and_positive_tuning_change(runs):
    baseline, gain20, off, detuned = (runs[name]["selected"] for name in ("baseline", "gain20", "rf_off", "detuned"))
    current_ratio = unpack_complex(gain20["feed_current_peak_A"]) / unpack_complex(baseline["feed_current_peak_A"])
    assert current_ratio == pytest.approx(math.sqrt(10), rel=0.001, abs=1e-14)
    for key in ("accepted_power_W", "radiated_power_W", "loss_power_W"):
        assert gain20[key] / baseline[key] == pytest.approx(10, rel=0.001)
        assert off[key] == 0
    for sample in runs["rf_off"]["sweep"]:
        assert unpack_complex(sample["feed_current_peak_A"]) == 0j
        assert all(unpack_complex(value) == 0j for value in sample["node_voltages_peak_V"].values())
        assert all(value == 0 for value in sample["component_power_W"].values())
        assert sample["accepted_power_dBm"] is None
    assert abs(unpack_complex(detuned["feed_current_peak_A"])) < abs(unpack_complex(baseline["feed_current_peak_A"]))
    assert abs(unpack_complex(detuned["feed_current_peak_A"]).imag) > 1e-4
    assert detuned["radiated_power_W"] < baseline["radiated_power_W"]


def test_gate1_zero_inductance_is_explicit_short_and_off_grid_carrier_is_solved():
    project = default_project()
    project["parts"]["ANT1"]["tuning_inductance_H"] = 0.0
    project["analysis"]["carrier_Hz"] = 2.456789e9
    result = solve_circuit(project)
    selected = result["selected"]
    assert len(result["sweep"]) == 102
    assert selected["frequency_Hz"] == 2.456789e9
    assert unpack_complex(selected["feed_current_peak_A"]) == pytest.approx(independent_reference(project)["current"], rel=1e-6, abs=1e-14)
    nodes = selected["node_voltages_peak_V"]
    assert unpack_complex(nodes["tuned"]) == pytest.approx(unpack_complex(nodes["cap"]), rel=1e-6, abs=1e-13)
    assert "VLTUNE tuned cap DC 0 AC 0" in result["spice"]
    assert "LTUNE tuned cap 0" not in result["spice"]
    assert selected["normalized_residual"] < 1e-9


def test_gate1_compile_export_and_invalid_inputs_fail_closed(runs):
    compiled = runs["baseline"]["compiled_netlist"]
    assert compiled["terminal_nodes"]["AMP1.rf_out"] == compiled["terminal_nodes"]["ANT1.feed"]
    assert compiled["net_membership"] == default_project()["nets"]
    assert len(compiled["primitives"]) == 10
    assert spice_export(compiled) == runs["baseline"]["spice"]
    assert "Single-frequency equivalent model" in runs["baseline"]["spice"]
    assert ".ac lin 1 2450000000 2450000000" in runs["baseline"]["spice"]
    for bad_value in (float("nan"), float("inf"), -float("inf"), True):
        project = default_project()
        project["analysis"]["carrier_Hz"] = bad_value
        with pytest.raises(ValueError):
            solve_circuit(project)
    project = default_project()
    project["nets"]["rf_out"] = ["TX1.rf_out", "ANT1.feed"]
    with pytest.raises(ValueError, match="connectivity"):
        solve_circuit(project)
    invalid = copy.deepcopy(compiled)
    invalid["primitives"][1]["value"] = 0
    with pytest.raises(CircuitError, match="positive"):
        solve_primitives(invalid)
    invalid = copy.deepcopy(compiled)
    invalid["primitives"][1]["kind"] = "transistor"
    with pytest.raises(CircuitError, match="Unsupported"):
        solve_primitives(invalid)
    singular = {"frequency_Hz": 2.45e9, "nodes": ["0", "a", "b"], "primitives": [
        {"id": "R1", "kind": "R", "p": "a", "n": "b", "value": 50.0},
    ]}
    with pytest.raises(CircuitError) as failure:
        solve_primitives(singular)
    assert failure.value.as_dict()["code"] == "singular_circuit"


def test_gate1_cancellation_before_and_between_sweep_samples():
    with pytest.raises(CircuitCancelled):
        solve_circuit(default_project(), cancel_check=lambda: True)
    count = 0

    def after_some_work():
        nonlocal count
        count += 1
        return count > 5

    with pytest.raises(CircuitCancelled):
        solve_circuit(default_project(), cancel_check=after_some_work)
    assert count == 6


def circuit_gate_evidence() -> dict:
    """Actual numerical observations for the retained execution receipt."""
    projects = _projects()
    runs = {name: solve_circuit(project) for name, project in projects.items()}
    evidence = {}
    for name, result in runs.items():
        selected = result["selected"]
        reference = independent_reference(projects[name])
        current = unpack_complex(selected["feed_current_peak_A"])
        error = abs(current - reference["current"])
        evidence[name] = {
            "frequency_Hz": selected["frequency_Hz"],
            "feed_current_peak_A": selected["feed_current_peak_A"],
            "independent_current_peak_A": {"re": reference["current"].real, "im": reference["current"].imag},
            "current_absolute_error_A": error,
            "current_relative_error": error / abs(reference["current"]) if reference["current"] else None,
            **{key: selected[key] for key in (
                "normalized_residual", "accepted_power_W", "radiated_power_W", "loss_power_W",
                "antenna_power_balance_W", "total_power_balance_W", "radiation_resistance_ohm",
            )},
            "max_sweep_normalized_residual": max(row["normalized_residual"] for row in result["sweep"]),
        }
    baseline, changed = runs["baseline"]["selected"], runs["gain20"]["selected"]
    evidence["gain_change"] = {
        "current_amplitude_ratio": abs(unpack_complex(changed["feed_current_peak_A"]) / unpack_complex(baseline["feed_current_peak_A"])),
        "radiated_power_ratio": changed["radiated_power_W"] / baseline["radiated_power_W"],
        "expected_current_ratio": math.sqrt(10), "expected_power_ratio": 10.0,
    }
    matched = matched_load_fixture(default_project())
    evidence["matched_load_control"] = {
        "input_power_W": matched["component_power_W"]["RIN"],
        "output_power_W": matched["component_power_W"]["RLOAD"],
        "power_gain_ratio": matched["component_power_W"]["RLOAD"] / matched["component_power_W"]["RIN"],
    }
    return evidence
