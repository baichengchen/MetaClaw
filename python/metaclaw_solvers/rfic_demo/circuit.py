"""Complex modified nodal analysis for the bounded RFIC demonstration.

All phasors are peak amplitudes with Re(X exp(+j omega t)). The runtime solves
the compiled primitive equations; the fixed-chain closed form is used only by
independent acceptance tests. This is a linear equivalent circuit, not a model
of transistor internals, DC consumption, compression, or fabricated hardware.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .contracts import CONSTANTS, MODEL_REVISION, validate_project


class CircuitError(ValueError):
    """A structured, safe-to-report model or numerical failure."""

    def __init__(self, message: str, code: str = "invalid_circuit") -> None:
        super().__init__(message)
        self.code = code

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


class CircuitCancelled(CircuitError):
    def __init__(self) -> None:
        super().__init__("RFIC circuit calculation cancelled", "cancelled")


def _number(value: Any, label: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, (bool, complex, np.complexfloating)) or not isinstance(value, (int, float, np.number)):
        raise CircuitError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise CircuitError(f"{label} must be a finite number") from error
    if not math.isfinite(number):
        raise CircuitError(f"{label} must be a finite number")
    if positive and number <= 0:
        raise CircuitError(f"{label} must be positive")
    if nonnegative and number < 0:
        raise CircuitError(f"{label} must be nonnegative")
    return number


def pack_complex(value: complex) -> dict[str, float]:
    """JSON/YAML-safe peak phasor with finite real and imaginary parts."""
    value = complex(value)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise CircuitError("Circuit returned a nonfinite phasor", "nonfinite_solution")
    return {"re": float(value.real), "im": float(value.imag)}


def unpack_complex(value: Any, label: str = "phasor") -> complex:
    if isinstance(value, Mapping):
        if set(value) != {"re", "im"}:
            raise CircuitError(f"{label} must have exactly re and im")
        return complex(_number(value["re"], f"{label}.re"), _number(value["im"], f"{label}.im"))
    return complex(_number(value, label))


def _check_cancel(cancel_check: Callable[[], Any] | None) -> None:
    # A callback may either return true or raise the worker's cancellation type.
    if cancel_check is not None and cancel_check():
        raise CircuitCancelled()


def solve_primitives(compiled: Mapping[str, Any], frequency_hz: float | None = None) -> dict[str, Any]:
    """Solve explicit R/C/L/V/VCVS primitives using complex NumPy MNA.

    Positive passive values are in SI units. An L with value 0 adds an exact
    zero-volt branch, preserving both terminal nodes and its current unknown.
    Branch currents are positive from p to n, including source currents.
    The primitive kernel is exposed for small independent control fixtures;
    imported Studio projects are separately restricted to the supported chain.
    """
    frequency = _number(
        compiled.get("frequency_Hz") if frequency_hz is None else frequency_hz,
        "frequency_Hz", positive=True,
    )
    omega = 2 * math.pi * frequency
    raw_nodes = compiled.get("nodes")
    primitives = compiled.get("primitives")
    if not isinstance(raw_nodes, (list, tuple)) or not raw_nodes or len(raw_nodes) > 64:
        raise CircuitError("Compiled model must declare 1–64 node names including ground 0")
    if any(not isinstance(node, str) or not node for node in raw_nodes):
        raise CircuitError("Every node name must be a nonempty string")
    if len(set(raw_nodes)) != len(raw_nodes) or "0" not in raw_nodes:
        raise CircuitError("Compiled model requires unique nodes and ground 0")
    if not isinstance(primitives, (list, tuple)) or not primitives or len(primitives) > 128:
        raise CircuitError("Compiled model must contain 1–128 primitives")
    node_names = [node for node in raw_nodes if node != "0"]
    node_index = {node: index for index, node in enumerate(node_names)}
    declared_nodes = set(raw_nodes)
    branch_ids: list[str] = []
    seen_ids: set[str] = set()
    values: dict[str, complex | float] = {}
    supported = {"R", "C", "L", "V", "E"}
    for primitive in primitives:
        if not isinstance(primitive, Mapping):
            raise CircuitError("Each compiled primitive must be a mapping")
        name, kind = primitive.get("id"), primitive.get("kind")
        if not isinstance(name, str) or not name or name in seen_ids:
            raise CircuitError("Primitive identifiers must be nonempty and unique")
        seen_ids.add(name)
        if kind not in supported:
            raise CircuitError(f"Unsupported primitive type {kind!r}")
        for terminal in (("p", "n", "cp", "cn") if kind == "E" else ("p", "n")):
            if primitive.get(terminal) not in declared_nodes:
                raise CircuitError(f"{name}.{terminal} references an undeclared node")
        if primitive["p"] == primitive["n"]:
            raise CircuitError(f"{name} cannot have identical p and n terminals")
        if kind == "V":
            value = unpack_complex(primitive.get("value"), f"{name}.value")
        elif kind == "E":
            value = _number(primitive.get("value"), f"{name}.gain")
        else:
            value = _number(
                primitive.get("value"), f"{name}.value", positive=kind in {"R", "C"},
                nonnegative=kind == "L",
            )
        values[name] = value
        if kind in {"V", "E"} or (kind == "L" and value == 0):
            branch_ids.append(name)
    branch_index = {name: len(node_names) + index for index, name in enumerate(branch_ids)}
    dimension = len(node_names) + len(branch_ids)
    if not dimension:
        raise CircuitError("Compiled circuit has no unknowns")
    matrix = np.zeros((dimension, dimension), dtype=np.complex128)
    rhs = np.zeros(dimension, dtype=np.complex128)
    admittances: dict[str, complex] = {}
    for primitive in primitives:
        name, kind = primitive["id"], primitive["kind"]
        p, n = node_index.get(primitive["p"]), node_index.get(primitive["n"])
        value = values[name]
        if name in branch_index:
            branch = branch_index[name]
            if p is not None:
                matrix[p, branch] += 1
                matrix[branch, p] += 1
            if n is not None:
                matrix[n, branch] -= 1
                matrix[branch, n] -= 1
            if kind == "V":
                rhs[branch] = value
            elif kind == "E":
                cp, cn = node_index.get(primitive["cp"]), node_index.get(primitive["cn"])
                # Only the constraint ROW sees the control terminals. A VCVS
                # matrix is generally nonsymmetric and draws no input current.
                if cp is not None:
                    matrix[branch, cp] -= value
                if cn is not None:
                    matrix[branch, cn] += value
        else:
            if kind == "R":
                admittance = 1 / value
            elif kind == "C":
                admittance = 1j * omega * value
            else:
                admittance = 1 / (1j * omega * value)
            admittances[name] = complex(admittance)
            if p is not None:
                matrix[p, p] += admittance
            if n is not None:
                matrix[n, n] += admittance
            if p is not None and n is not None:
                matrix[p, n] -= admittance
                matrix[n, p] -= admittance
    if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
        raise CircuitError("Circuit coefficients are nonfinite", "nonfinite_matrix")
    try:
        solution = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as error:
        raise CircuitError("Circuit matrix is singular; inspect its connections", "singular_circuit") from error
    if not np.isfinite(solution).all():
        raise CircuitError("Circuit solution is nonfinite", "nonfinite_solution")
    numerator = float(np.linalg.norm(matrix @ solution - rhs, ord=np.inf))
    denominator = float(
        np.linalg.norm(matrix, ord=np.inf) * np.linalg.norm(solution, ord=np.inf)
        + np.linalg.norm(rhs, ord=np.inf)
    )
    residual = numerator / denominator if denominator else 0.0
    if not math.isfinite(residual) or residual >= 1e-9:
        raise CircuitError("Circuit equation residual exceeds 1e-9", "equation_residual")
    voltages = {"0": 0j, **{name: complex(solution[index]) for name, index in node_index.items()}}
    currents: dict[str, complex] = {}
    powers: dict[str, float] = {}
    reactive_powers: dict[str, float] = {}
    for primitive in primitives:
        name = primitive["id"]
        voltage = voltages[primitive["p"]] - voltages[primitive["n"]]
        current = (complex(solution[branch_index[name]]) if name in branch_index
                   else voltage * admittances[name])
        currents[name] = current
        power = 0.5 * voltage * current.conjugate()
        if not all(math.isfinite(value) for value in (current.real, current.imag, power.real, power.imag)):
            raise CircuitError("Circuit power or branch current is nonfinite", "nonfinite_solution")
        powers[name], reactive_powers[name] = float(power.real), float(power.imag)
    return {
        "frequency_Hz": frequency,
        "node_voltages_peak_V": {name: pack_complex(value) for name, value in voltages.items()},
        "branch_currents_peak_A": {name: pack_complex(value) for name, value in currents.items()},
        "component_power_W": powers,
        "component_reactive_power_var": reactive_powers,
        "total_power_balance_W": math.fsum(powers.values()),
        "normalized_residual": residual,
        "unknown_count": dimension,
    }


def _compile_validated(project: Mapping[str, Any], frequency_hz: float) -> dict[str, Any]:
    frequency = _number(frequency_hz, "frequency_Hz", positive=True)
    if not 2e9 <= frequency <= 3e9:
        raise CircuitError("The RFIC demo supports frequencies from 2 to 3 GHz")
    tx, amp, ant = (project["parts"][name] for name in ("TX1", "AMP1", "ANT1"))
    terminal_nodes = {
        terminal: ("0" if net == "ground" else net)
        for net, terminals in project["nets"].items() for terminal in terminals
    }
    vin = terminal_nodes["TX1.rf_out"]
    feed = terminal_nodes["ANT1.feed"]
    ground = terminal_nodes["TX1.gnd"]
    available_power = 10 ** ((tx["available_power_dBm"] - 30) / 10) if tx["enabled"] else 0.0
    voltage = math.sqrt(8 * tx["source_resistance_ohm"] * available_power)
    gain = 2 * 10 ** (amp["matched_gain_dB"] / 20)
    wave_number = 2 * math.pi * frequency / CONSTANTS["c0_m_s"]
    rrad = CONSTANTS["eta0_ohm"] * (wave_number * ant["effective_length_m"]) ** 2 / (6 * math.pi)
    primitives = [
        {"id": "VTX", "kind": "V", "p": "tx", "n": ground, "value": pack_complex(voltage)},
        {"id": "RSRC", "kind": "R", "p": "tx", "n": vin, "value": tx["source_resistance_ohm"]},
        {"id": "RIN", "kind": "R", "p": terminal_nodes["AMP1.rf_in"], "n": terminal_nodes["AMP1.gnd"], "value": amp["input_resistance_ohm"]},
        {"id": "EAMP", "kind": "E", "p": "drv", "n": terminal_nodes["AMP1.gnd"], "cp": terminal_nodes["AMP1.rf_in"], "cn": terminal_nodes["AMP1.gnd"], "value": gain},
        {"id": "ROUT", "kind": "R", "p": "drv", "n": terminal_nodes["AMP1.rf_out"], "value": amp["output_resistance_ohm"]},
        {"id": "VSENSE", "kind": "V", "p": feed, "n": "tuned", "value": pack_complex(0)},
        {"id": "LTUNE", "kind": "L", "p": "tuned", "n": "cap", "value": ant["tuning_inductance_H"]},
        {"id": "CANT", "kind": "C", "p": "cap", "n": "rad", "value": ant["capacitance_F"]},
        {"id": "RRAD", "kind": "R", "p": "rad", "n": "loss", "value": rrad},
        {"id": "RLOSS", "kind": "R", "p": "loss", "n": terminal_nodes["ANT1.gnd"], "value": ant["loss_resistance_ohm"]},
    ]
    nodes = list(dict.fromkeys(["0", *[primitive[terminal] for primitive in primitives for terminal in ("p", "n")]]))
    return {
        "schema": "metahz.rfic-compiled/v1",
        "model_revision": MODEL_REVISION,
        "method": "complex_modified_nodal_analysis_numpy",
        "model_description": "Linear generic RF transmitter, VCVS amplifier and tuned Hertzian equivalent input circuit",
        "phasor_convention": "peak_exp_positive_jwt",
        "frequency_Hz": frequency,
        "constants": dict(CONSTANTS),
        "constant_note": "mu0 = 4*pi*1e-7 H/m is the chosen coherent engineering approximation, not an exact modern SI value",
        "units": {"R": "ohm", "C": "F", "L": "H", "V": "V peak", "E": "V/V", "current": "A peak", "power": "W time-average"},
        "nodes": nodes,
        "net_membership": {key: list(value) for key, value in project["nets"].items()},
        "terminal_nodes": terminal_nodes,
        "primitives": primitives,
        "ports": {
            "VTX": {"p": "tx", "n": ground, "description": "Chip internal Thevenin source"},
            "VIN": {"p": vin, "n": ground, "description": "Amplifier input"},
            "VAMP": {"p": "drv", "n": ground, "description": "Amplifier internal source before output resistance"},
            "VANT": {"p": feed, "n": ground, "description": "Antenna plus tuner assembly port / amplifier external RF output"},
        },
        "feed_current_branch": "VSENSE",
        "feed_current_direction": "positive into the antenna and tuner assembly",
        "chip_available_power_W": available_power,
        "amplifier_voltage_gain": gain,
        "radiation_resistance_ohm": rrad,
        "effective_length_m": ant["effective_length_m"],
        "limitations": [
            "Equivalent capacitance is declared; it is not extracted from geometry.",
            "Reactive tuning is not a 50-ohm match.",
            "The VCVS supplies ideal RF power; no DC current or efficiency is modeled.",
            "The field is a one-way free-space prescribed-current dipole calculation.",
        ],
    }


def compile_circuit(project: Mapping[str, Any], frequency_hz: float | None = None) -> dict[str, Any]:
    """Expand the validated saved parts and explicit nets into canonical primitives."""
    validated = validate_project(project)
    return _compile_validated(
        validated, validated["analysis"]["carrier_Hz"] if frequency_hz is None else frequency_hz,
    )


def spice_export(compiled: Mapping[str, Any]) -> str:
    """Selected-frequency SPICE AC deck from the exact MNA primitives.

    This export has not been executed in a native SPICE program. RRAD is frozen
    at this frequency; the deck is not a causal broadband transient model.
    """
    frequency = _number(compiled["frequency_Hz"], "frequency_Hz", positive=True)
    lines = [
        "* RFIC generic TX -> linear amplifier -> tuned Hertzian equivalent",
        "* Single-frequency equivalent model; peak AC phasors, exp(+j omega t)",
        "* RRAD frozen at selected carrier; not a causal broadband transient model",
        "* Export only: no native SPICE execution is implied",
    ]
    for primitive in compiled["primitives"]:
        name, kind = primitive["id"], primitive["kind"]
        terminals = f"{primitive['p']} {primitive['n']}"
        value = primitive["value"]
        if kind == "V":
            phasor = unpack_complex(value, name)
            phase = math.degrees(math.atan2(phasor.imag, phasor.real)) if phasor else 0.0
            lines.append(f"{name} {terminals} DC 0 AC {abs(phasor):.17g} {phase:.17g}")
        elif kind == "E":
            lines.append(f"{name} {terminals} {primitive['cp']} {primitive['cn']} {value:.17g}")
        elif kind == "L" and value == 0:
            lines.append(f"* {name} = 0 H is an explicit ideal short")
            lines.append(f"V{name} {terminals} DC 0 AC 0")
        elif kind in {"R", "C", "L"}:
            lines.append(f"{name} {terminals} {value:.17g}")
        else:
            raise CircuitError(f"Unsupported SPICE primitive {kind!r}")
    lines.extend([f".ac lin 1 {frequency:.17g} {frequency:.17g}", ".end", ""])
    return "\n".join(lines)


def _selected_result(compiled: Mapping[str, Any], solved: Mapping[str, Any]) -> dict[str, Any]:
    voltages = {name: unpack_complex(value) for name, value in solved["node_voltages_peak_V"].items()}
    ports = {
        name: voltages[port["p"]] - voltages[port["n"]]
        for name, port in compiled["ports"].items()
    }
    feed_current = unpack_complex(solved["branch_currents_peak_A"][compiled["feed_current_branch"]])
    primitive_values = {primitive["id"]: primitive["value"] for primitive in compiled["primitives"]}
    omega = 2 * math.pi * compiled["frequency_Hz"]
    impedance = complex(
        primitive_values["RRAD"] + primitive_values["RLOSS"],
        omega * primitive_values["LTUNE"] - 1 / (omega * primitive_values["CANT"]),
    )
    accepted = float(0.5 * (ports["VANT"] * feed_current.conjugate()).real)
    radiated = float(0.5 * abs(feed_current) ** 2 * primitive_values["RRAD"])
    loss = float(0.5 * abs(feed_current) ** 2 * primitive_values["RLOSS"])
    # True zero excitation stays exactly zero; no log10(0), NaN or hidden floor.
    accepted_dbm = 10 * math.log10(accepted / 1e-3) if accepted > 0 else None
    reflection = (impedance - 50) / (impedance + 50)
    return {
        "frequency_Hz": compiled["frequency_Hz"],
        "voltages_peak_V": {name: pack_complex(value) for name, value in ports.items()},
        "node_voltages_peak_V": dict(solved["node_voltages_peak_V"]),
        "feed_current_peak_A": pack_complex(feed_current),
        "branch_currents_peak_A": dict(solved["branch_currents_peak_A"]),
        "antenna_impedance_ohm": pack_complex(impedance),
        "radiation_resistance_ohm": primitive_values["RRAD"],
        "accepted_power_W": accepted,
        "accepted_power_dBm": accepted_dbm,
        "radiated_power_W": radiated,
        "loss_power_W": loss,
        "radiation_efficiency": primitive_values["RRAD"] / (primitive_values["RRAD"] + primitive_values["RLOSS"]),
        "antenna_power_balance_W": accepted - radiated - loss,
        "component_power_W": dict(solved["component_power_W"]),
        "component_reactive_power_var": dict(solved["component_reactive_power_var"]),
        "total_power_balance_W": solved["total_power_balance_W"],
        "normalized_residual": solved["normalized_residual"],
        "reflection_50ohm": pack_complex(reflection),
        "reflection_label": "Antenna + tuner reflection, 50-ohm reference",
    }


def solve_circuit(project: Mapping[str, Any], cancel_check: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Solve selected carrier and the real 101-point sweep plus the exact carrier.

    If the carrier is off the uniform grid, the union has 102 samples. RRAD and
    every reactive coefficient are rebuilt for each sample. Cancellation is
    checked before and after each small solve and before returning a result.
    """
    validated = validate_project(project)
    _check_cancel(cancel_check)
    carrier = validated["analysis"]["carrier_Hz"]
    sweep_spec = validated["analysis"]["sweep_Hz"]
    frequencies = sorted(set(np.linspace(
        sweep_spec["start"], sweep_spec["stop"], int(sweep_spec["points"]),
    ).tolist()) | {carrier})
    sweep: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_compiled: dict[str, Any] | None = None
    for frequency in frequencies:
        _check_cancel(cancel_check)
        compiled = _compile_validated(validated, frequency)
        solved = solve_primitives(compiled)
        record = _selected_result(compiled, solved)
        _check_cancel(cancel_check)
        sweep.append(record)
        if frequency == carrier:
            selected, selected_compiled = record, compiled
    if selected is None or selected_compiled is None:
        raise CircuitError("Selected carrier was not included in the circuit sweep", "missing_carrier")
    _check_cancel(cancel_check)
    return {
        "selected": selected,
        "sweep": sweep,
        "compiled_netlist": selected_compiled,
        "spice": spice_export(selected_compiled),
    }
