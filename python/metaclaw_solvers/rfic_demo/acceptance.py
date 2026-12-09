"""Execute the five bounded RFIC scientific gates and retain a YAML receipt.

Run with ``python -m metaclaw_solvers.rfic_demo.acceptance --out report.yaml``.
The sixth gate is an actual browser/runtime/persistence walkthrough and is
deliberately not claimed by this headless numerical program. No native SPICE
or full-wave engine is invoked. Failed gates stop subsequent gate execution;
their observations are retained without changing the frozen tolerances.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable

import numpy as np

from metaclaw_core import yaml_io

from .circuit import compile_circuit, solve_circuit, solve_primitives, unpack_complex
from .contracts import CONSTANTS, MODEL_REVISION, default_project, validate_project
from .fields import FIELD_MODEL, compute_field, evaluate_fields


GATE_NAMES = (
    "Circuit correctness", "Power correctness", "Causal circuit-to-field change",
    "EM normalization and pattern", "Propagation and orientation",
)


class GateFailure(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _check(gate: dict, name: str, passed: bool, **observations: Any) -> None:
    gate["checks"].append({"name": name, "status": "passed" if passed else "failed", **observations})
    if not passed:
        raise GateFailure(name)


def _relative_error(actual: complex | float, expected: complex | float, absolute_floor: float) -> float:
    return float(abs(actual - expected) / max(abs(expected), absolute_floor))


def _reference(project: dict, frequency: float) -> dict:
    """Independent fixed-chain series/voltage-divider expressions (not MNA)."""
    tx, amp, antenna = (project["parts"][key] for key in ("TX1", "AMP1", "ANT1"))
    c0, mu0 = 299792458.0, 4 * math.pi * 1e-7
    eps0 = 1 / (mu0 * c0 * c0)
    omega = 2 * math.pi * frequency
    rrad = math.sqrt(mu0 / eps0) * (omega * 0.006 / c0) ** 2 / (6 * math.pi)
    available = 10 ** ((tx["available_power_dBm"] - 30) / 10) if tx["enabled"] else 0.0
    vtx = math.sqrt(8 * 50 * available)
    vin = vtx / 2
    vdrive = 2 * 10 ** (amp["matched_gain_dB"] / 20) * vin
    za = rrad + 0.5 + 1j * omega * antenna["tuning_inductance_H"] + 1 / (1j * omega * 0.5e-12)
    return {"feed_current": vdrive / (50 + za), "VTX": vtx, "VIN": vin,
            "VAMP": vdrive, "VANT": vdrive * za / (50 + za), "radiation_resistance_ohm": rrad}


def _run_case(context: dict, name: str, project: dict) -> dict:
    snapshot = copy.deepcopy(project)
    result = solve_circuit(project)
    case = {"project": snapshot, "circuit": result, "input_unchanged": project == snapshot}
    context[name] = case
    return case


def _gate1(context: dict, gate: dict) -> None:
    baseline = default_project()
    detuned = copy.deepcopy(baseline)
    detuned["parts"]["ANT1"]["tuning_inductance_H"] = 12e-9
    for name, project in (("baseline", baseline), ("detuned", detuned)):
        case = _run_case(context, name, project)
        result = case["circuit"]
        max_current_error = 0.0
        max_voltage_error = 0.0
        max_residual = 0.0
        for sample in result["sweep"]:
            reference = _reference(project, sample["frequency_Hz"])
            max_current_error = max(max_current_error, _relative_error(
                unpack_complex(sample["feed_current_peak_A"]), reference["feed_current"], 1e-14,
            ))
            for port in ("VTX", "VIN", "VAMP", "VANT"):
                max_voltage_error = max(max_voltage_error, _relative_error(
                    unpack_complex(sample["voltages_peak_V"][port]), reference[port], 1e-13,
                ))
            max_residual = max(max_residual, sample["normalized_residual"])
        selected = result["selected"]
        _check(gate, f"{name}: independent current and voltage reference across sweep",
               max_current_error <= 1e-6 and max_voltage_error <= 1e-6,
               current_max_relative_error=max_current_error, voltage_max_relative_error=max_voltage_error,
               relative_tolerance=1e-6, current_absolute_floor_A=1e-14, voltage_absolute_floor_V=1e-13,
               selected_current_peak_A=selected["feed_current_peak_A"],
               selected_frequency_Hz=selected["frequency_Hz"], sweep_samples=len(result["sweep"]))
        _check(gate, f"{name}: normalized equation residual", max_residual < 1e-9,
               observed_max=max_residual, strict_upper_bound=1e-9)
        json.dumps(result, allow_nan=False)
        _check(gate, f"{name}: finite serialized outputs and immutable input", case["input_unchanged"],
               json_finite=True, input_mapping_unchanged=case["input_unchanged"])
    zero_l = default_project()
    zero_l["parts"]["ANT1"]["tuning_inductance_H"] = 0.0
    zero_l["analysis"]["carrier_Hz"] = 2.456789e9
    result = solve_circuit(zero_l)
    selected = result["selected"]
    short_error = abs(unpack_complex(selected["node_voltages_peak_V"]["tuned"])
                      - unpack_complex(selected["node_voltages_peak_V"]["cap"]))
    current_error = _relative_error(unpack_complex(selected["feed_current_peak_A"]),
                                    _reference(zero_l, 2.456789e9)["feed_current"], 1e-14)
    _check(gate, "Explicit zero-L short and exact off-grid carrier",
           short_error < 1e-13 and current_error < 1e-6 and selected["frequency_Hz"] == 2.456789e9
           and "VLTUNE tuned cap DC 0 AC 0" in result["spice"],
           short_voltage_error_V=short_error, current_relative_error=current_error,
           selected_frequency_Hz=selected["frequency_Hz"], sweep_samples=len(result["sweep"]),
           sweep_policy="101 uniformly spaced samples union exact carrier; 102 when off grid")
    rejected = []
    for label, mutate in (
        ("nonfinite_carrier", lambda p: p["analysis"].update(carrier_Hz=float("nan"))),
        ("nonfinite_gain", lambda p: p["parts"]["AMP1"].update(matched_gain_dB=float("inf"))),
        ("unsupported_component", lambda p: p["parts"]["AMP1"].update(kind="unmodeled_transistor")),
        ("unsupported_nets", lambda p: p["nets"].update(rf_out=["TX1.rf_out", "ANT1.feed"])),
    ):
        project = default_project()
        mutate(project)
        try:
            validate_project(project)
        except ValueError:
            rejected.append(label)
        else:
            _check(gate, f"Reject {label}", False)
    _check(gate, "Reject nonfinite values and unsupported physics before solving", len(rejected) == 4,
           rejected_inputs=rejected)


def _gate2(context: dict, gate: dict) -> None:
    for name in ("baseline", "detuned"):
        result = context[name]["circuit"]
        antenna_error, complete_error = 0.0, 0.0
        for sample in result["sweep"]:
            antenna_error = max(antenna_error, _relative_error(
                sample["accepted_power_W"], sample["radiated_power_W"] + sample["loss_power_W"], 1e-14,
            ))
            powers = sample["component_power_W"]
            supplied = -powers["VTX"] - powers["EAMP"]
            absorbed = math.fsum(value for key, value in powers.items() if key not in {"VTX", "EAMP"})
            complete_error = max(complete_error, _relative_error(absorbed, supplied, 1e-14))
        selected = result["selected"]
        _check(gate, f"{name}: antenna and complete active-circuit power balance",
               antenna_error <= 1e-6 and complete_error <= 1e-6,
               antenna_max_relative_error=antenna_error, complete_max_relative_error=complete_error,
               relative_tolerance=1e-6, absolute_floor_W=1e-14,
               accepted_power_W=selected["accepted_power_W"], radiated_power_W=selected["radiated_power_W"],
               loss_power_W=selected["loss_power_W"],
               amplifier_supplied_power_W=-selected["component_power_W"]["EAMP"])
    for gain in (0.0, 10.0, 20.0):
        project = default_project()
        project["parts"]["AMP1"]["matched_gain_dB"] = gain
        compiled = compile_circuit(project)
        compiled["primitives"] = [primitive for primitive in compiled["primitives"]
                                  if primitive["id"] not in {"LTUNE", "CANT", "RRAD", "RLOSS"}]
        compiled["primitives"].append({"id": "RLOAD", "kind": "R", "p": "tuned", "n": "0", "value": 50.0})
        compiled["nodes"] = [node for node in compiled["nodes"] if node not in {"cap", "rad", "loss"}]
        solved = solve_primitives(compiled)
        ratio = solved["component_power_W"]["RLOAD"] / solved["component_power_W"]["RIN"]
        expected = 10 ** (gain / 10)
        _check(gate, f"Matched 50-ohm control fixture, gain {gain:g} dB",
               _relative_error(ratio, expected, 1e-14) <= 1e-6,
               gain_dB=gain, expected_power_ratio=expected, observed_power_ratio=ratio,
               relative_tolerance=1e-6,
               input_power_W=solved["component_power_W"]["RIN"],
               load_power_W=solved["component_power_W"]["RLOAD"])


def _array_relative_error(actual: np.ndarray, expected: np.ndarray, floor: float = 1e-30) -> float:
    return float(np.max(np.abs(actual - expected)) / max(float(np.max(np.abs(expected))), floor))


def _gate3(context: dict, gate: dict) -> None:
    for name in ("gain20", "rf_off"):
        project = default_project()
        if name == "gain20":
            project["parts"]["AMP1"]["matched_gain_dB"] = 20.0
        else:
            project["parts"]["TX1"]["enabled"] = False
        _run_case(context, name, project)
    for name in ("baseline", "detuned", "gain20", "rf_off"):
        case = context[name]
        before = copy.deepcopy(case["project"])
        selected = case["circuit"]["selected"]
        current = unpack_complex(selected["feed_current_peak_A"])
        case["field"] = compute_field(case["project"], current)
        arrays = case["field"]["arrays"]
        json.dumps(case["field"]["transport"], allow_nan=False)
        _check(gate, f"{name}: finite full E/H from exact solved current and unchanged input",
               all(bool(np.isfinite(value).all()) for value in arrays.values()) and case["project"] == before
               and case["field"]["transport"]["current_peak_A"] == selected["feed_current_peak_A"],
               current_peak_A=selected["feed_current_peak_A"], shape=list(arrays["E_V_m"].shape),
               excluded_sample_count=int(np.count_nonzero(~arrays["valid_mask"])),
               immutable_input=case["project"] == before)
    baseline, gain20, off, detuned = (context[name] for name in ("baseline", "gain20", "rf_off", "detuned"))
    base_current = unpack_complex(baseline["circuit"]["selected"]["feed_current_peak_A"])
    current_ratio = unpack_complex(gain20["circuit"]["selected"]["feed_current_peak_A"]) / base_current
    expected_ratio = math.sqrt(10)
    _check(gate, "Fresh 10 to 20 dB circuit current scaling",
           abs(current_ratio / expected_ratio - 1) <= 0.001,
           observed_ratio={"re": current_ratio.real, "im": current_ratio.imag},
           expected_ratio=expected_ratio, relative_tolerance=0.001)
    for name in ("E_V_m", "H_A_m"):
        base = baseline["field"]["arrays"][name]
        changed = gain20["field"]["arrays"][name]
        error = _array_relative_error(changed, expected_ratio * base)
        _check(gate, f"Full complex {name} gain scaling", error <= 0.001,
               max_scaled_relative_error=error, relative_tolerance=0.001,
               peak_amplitude_ratio=float(np.max(np.abs(changed)) / np.max(np.abs(base))))
    for name in ("accepted_power_W", "radiated_power_W", "loss_power_W"):
        ratio = gain20["circuit"]["selected"][name] / baseline["circuit"]["selected"][name]
        _check(gate, f"{name} gain scaling", abs(ratio / 10 - 1) <= 0.001,
               observed_ratio=ratio, expected_ratio=10.0, relative_tolerance=0.001)
    off_current = unpack_complex(off["circuit"]["selected"]["feed_current_peak_A"])
    nonzero = {name: int(np.count_nonzero(off["field"]["arrays"][name]))
               for name in ("E_V_m", "H_A_m", "S_average_W_m2")}
    zero_power = all(off["circuit"]["selected"][key] == 0 for key in
                     ("accepted_power_W", "radiated_power_W", "loss_power_W"))
    _check(gate, "RF-off has exactly zero raw circuit excitation, powers, E and H",
           off_current == 0j and zero_power and all(value == 0 for value in nonzero.values()),
           current_peak_A=off["circuit"]["selected"]["feed_current_peak_A"],
           nonzero_field_value_counts=nonzero, all_reported_linear_powers_zero=zero_power)
    detuned_ratio = unpack_complex(detuned["circuit"]["selected"]["feed_current_peak_A"]) / base_current
    detuned_errors = {key: _array_relative_error(detuned["field"]["arrays"][key],
                                                detuned_ratio * baseline["field"]["arrays"][key])
                     for key in ("E_V_m", "H_A_m")}
    _check(gate, "Positive tuning change alters the solve and retains its complex phase in full E/H",
           abs(detuned_ratio) < 0.999 and abs(detuned_ratio.imag) > 1e-6
           and all(value <= 0.001 for value in detuned_errors.values()),
           tuning_inductance_H=12e-9,
           current_ratio={"re": detuned_ratio.real, "im": detuned_ratio.imag},
           field_max_relative_errors=detuned_errors, relative_tolerance=0.001)


def _sphere_power(current: complex, frequency: float, tilt: float) -> float:
    cos_theta, weights = np.polynomial.legendre.leggauss(48)
    phi = np.arange(64) * (2 * math.pi / 64)
    ct, azimuth = np.meshgrid(cos_theta, phi, indexing="ij")
    st = np.sqrt(1 - ct * ct)
    radial = np.stack((st * np.cos(azimuth), st * np.sin(azimuth), ct), axis=-1)
    radius = 3 * 299792458.0 / frequency
    evaluated = evaluate_fields(radius * radial, current, frequency, tilt)
    # Integrate the actual complex E/H vectors, not a fitted radiation curve.
    poynting = 0.5 * np.real(np.cross(evaluated["E_V_m"], np.conjugate(evaluated["H_A_m"])))
    outward = np.sum(poynting * radial, axis=-1)
    return float(np.sum(outward * weights[:, None]) * radius * radius * (2 * math.pi / 64))


def _gate4(context: dict, gate: dict) -> None:
    selected = context["baseline"]["circuit"]["selected"]
    current = unpack_complex(selected["feed_current_peak_A"])
    frequency = selected["frequency_Hz"]
    radius = 3 * 299792458.0 / frequency
    integrated = _sphere_power(current, frequency, 0.0)
    error = _relative_error(integrated, selected["radiated_power_W"], 1e-14)
    context["sphere_power_0_W"] = integrated
    _check(gate, "Sphere-integrated mean E cross H* flux equals circuit radiated power", error <= 0.01,
           quadrature="48-point Gauss-Legendre in cos(theta), 64 uniform azimuths",
           radius_m=radius, radius_wavelengths=3.0,
           integrated_power_W=integrated, circuit_radiated_power_W=selected["radiated_power_W"],
           relative_error=error, relative_tolerance=0.01)
    theta = np.linspace(0, math.pi, 181)
    radial = np.stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)), axis=-1)
    evaluated = evaluate_fields(radius * radial, current, frequency)
    flux = np.sum(evaluated["S_average_W_m2"] * radial, axis=-1)
    axial = max(abs(float(flux[0])), abs(float(flux[-1])))
    broadside = float(flux[90])
    _check(gate, "Dipole axial radiated-flux null and broadside angular maximum",
           axial <= 1e-20 and broadside > 0 and int(np.argmax(flux)) == 90,
           axial_flux_W_m2=axial, axial_absolute_tolerance_W_m2=1e-20,
           broadside_flux_W_m2=broadside, maximum_theta_deg=int(np.argmax(flux)),
           angular_samples=181,
           axial_E_peak_V_m=float(np.linalg.norm(evaluated["E_V_m"][0])),
           note="Axial E includes non-radiative terms and is not required to vanish")
    broadside_fields = evaluate_fields([[0.3, 0, 0]], current, frequency)
    e_peak = float(np.linalg.norm(broadside_fields["E_V_m"][0]))
    power_density = float(broadside_fields["S_average_W_m2"][0, 0])
    _check(gate, "Independent supplied broadside reference at 0.3 m",
           _relative_error(e_peak, 0.1172697040269173, 1e-14) <= 1e-6
           and _relative_error(power_density, 1.832894157887802e-5, 1e-14) <= 1e-6,
           E_peak_V_m=e_peak, reference_E_peak_V_m=0.1172697040269173,
           mean_outward_flux_W_m2=power_density, reference_flux_W_m2=1.832894157887802e-5,
           relative_tolerance=1e-6)


def _gate5(context: dict, gate: dict) -> None:
    selected = context["baseline"]["circuit"]["selected"]
    current = unpack_complex(selected["feed_current_peak_A"])
    frequency = selected["frequency_Hz"]
    wavelength = 299792458.0 / frequency
    evaluated = evaluate_fields([[3 * wavelength, 0, 0], [3.25 * wavelength, 0, 0]], current, frequency)
    phase = float(np.angle(evaluated["E_V_m"][1, 2] / evaluated["E_V_m"][0, 2]))
    _check(gate, "Broadside propagation phase from 3 to 3.25 wavelengths",
           abs(phase + math.pi / 2) <= 0.02,
           observed_phase_difference_rad=phase, expected_phase_difference_rad=-math.pi / 2,
           absolute_error_rad=abs(phase + math.pi / 2), absolute_tolerance_rad=0.02)
    rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    points = np.array([[0.3, 0.0, 0.0], [0.0, 0.0, 0.3], [0.07, 0.04, 0.11]])
    original = evaluate_fields(points, current, frequency, 0.0)
    rotated = evaluate_fields(points @ rotation.T, current, frequency, 90.0)
    errors = {key: _array_relative_error(rotated[key], original[key] @ rotation.T)
              for key in ("E_V_m", "H_A_m")}
    _check(gate, "90-degree orientation rotates full complex E/H vectors",
           all(value <= 1e-6 for value in errors.values()),
           max_relative_vector_errors=errors, relative_tolerance=1e-6)
    power90 = _sphere_power(current, frequency, 90.0)
    power0 = context["sphere_power_0_W"]
    error = _relative_error(power90, power0, 1e-14)
    _check(gate, "Rotation preserves total sphere-integrated power", error <= 0.01,
           power_0_deg_W=power0, power_90_deg_W=power90,
           relative_error=error, relative_tolerance=0.01)
    ez = context["baseline"]["field"]["arrays"]["E_V_m"][..., 2]
    initial_phase = 0.37
    frame0 = np.real(ez * np.exp(1j * initial_phase))
    frame2pi = np.real(ez * np.exp(1j * (initial_phase + 2 * math.pi)))
    cycle_error = float(np.max(np.abs(frame2pi - frame0)))
    scaled_error = _array_relative_error(frame2pi, frame0)
    _check(gate, "Signed Ez phase rendering returns after 2*pi", scaled_error <= 1e-12,
           initial_phase_rad=initial_phase, cycle_phase_rad=2 * math.pi,
           max_absolute_frame_error_V_m=cycle_error, max_relative_frame_error=scaled_error,
           relative_tolerance=1e-12,
           evidence_scope="Numerical Re(Ez exp(j phase)) rendering-cycle check; browser playback is gate 6")


def run_acceptance() -> dict[str, Any]:
    """Run the exact five named scientific gates, stopping after any failure."""
    started = time.monotonic()
    report: dict[str, Any] = {
        "schema": "metahz.rfic-scientific-acceptance/v1", "started_at": _now(),
        "status": "running", "model_revision": MODEL_REVISION,
        "circuit_method": "complex NumPy MNA over compiled R/C/L/V/E primitives",
        "field_method": FIELD_MODEL, "phasor_convention": "peak_exp_positive_jwt",
        "reference_methods": {
            "circuit": "Independent source voltage division and series antenna impedance; no MNA result reused in the reference",
            "power": "Peak-phasor 0.5*Re(V*conj(I)); active VCVS contribution retained; separate matched 50-ohm fixture",
            "field": "Numerical sphere integral of 0.5*Re(E cross conj(H)), plus coordinate rotation and retarded phase",
            "field_equations_source": "https://engineering.purdue.edu/wcchew/ece604f20/Lecture%20Notes/Lect25.pdf",
        },
        "constants": dict(CONSTANTS),
        "environment": {"python_version": platform.python_version(), "python_executable": sys.executable,
                        "numpy_version": np.__version__, "platform": platform.platform()},
        "gates": [], "native_spice_executed": False,
        "evidence_boundary": "Numerical equivalent-model acceptance; no fabricated hardware or full-wave geometry validation",
        "browser_gate_6": {"status": "not_run", "reason": "Requires the separate real browser/runtime/persistence walkthrough"},
    }
    context: dict[str, Any] = {}
    failed = False
    runners: tuple[Callable[[dict, dict], None], ...] = (_gate1, _gate2, _gate3, _gate4, _gate5)
    for number, (name, runner) in enumerate(zip(GATE_NAMES, runners), start=1):
        gate: dict[str, Any] = {"number": number, "name": name, "status": "not_run", "checks": []}
        report["gates"].append(gate)
        if failed:
            gate["reason"] = "Execution stopped after a preceding failed gate"
            continue
        gate_started = time.monotonic()
        try:
            runner(context, gate)
            gate["status"] = "passed"
        except Exception as error:
            failed = True
            gate["status"] = "failed"
            gate["error"] = {"type": type(error).__name__, "message": str(error)}
        gate["elapsed_seconds"] = time.monotonic() - gate_started
    report["status"] = "failed" if failed else "passed"
    report["finished_at"] = _now()
    report["elapsed_seconds"] = time.monotonic() - started
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New YAML evidence file; existing reports are preserved")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out already exists; choose a new filename to preserve the earlier receipt")
    report = run_acceptance()
    yaml_io.write_yaml(args.out, report)
    for gate in report["gates"]:
        print(f"Gate {gate['number']}: {gate['status'].upper()} - {gate['name']}")
        if "error" in gate:
            print(f"  {gate['error']['type']}: {gate['error']['message']}")
    print(f"Retained numerical receipt: {args.out.resolve()}")
    print("Gate 6: separate browser/runtime/persistence evidence required")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
