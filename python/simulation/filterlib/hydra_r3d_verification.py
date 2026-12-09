"""Fail-closed electrical verification for Hydra-R3D HFSS results.

This module does not launch a solver.  It evaluates immutable two-port
Touchstone artifacts and the native evidence emitted by an owned HFSS run.
Passing the circuit checks alone is not called full-wave validation: geometry
readback, convergence, modal-scope, and independent fine-mesh evidence are all
required for that promotion.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from metaclaw_core import yaml_io
from .artifact_io import ENCODING, artifact_identity
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from touchstone_utils import parse_touchstone

from .parallel_paths import synthesize_hydra6, three_path_sparameters


VERIFICATION_SCHEMA = "metaclaw.hydra-r3d-fullwave-verification/1.1"
MAX_TOUCHSTONE_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class HydraElectricalLimits:
    sweep_start_hz: float
    sweep_stop_hz: float
    passband_start_hz: float
    passband_stop_hz: float
    center_hz: float
    bandwidth_hz: float
    zero_targets_hz: tuple[float, ...]
    port1_wr90_deembed_length_mm: float
    port2_wr90_deembed_length_mm: float
    wr90_broad_dimension_mm: float = 22.86
    passband_return_loss_db_min: float = 15.0
    passband_transmission_db_min: float = -2.5
    center_transmission_db_min: float = -1.0
    notch_db_max: float = -30.0
    notch_frequency_tolerance_hz: float = 25.0e6
    reciprocity_max_abs: float = 0.01
    ideal_power_balance_max_abs: float = 0.01
    complex_target_error_max_abs: float = 0.05
    coarse_spacing_max_hz: float = 5.01e6
    notch_spacing_max_hz: float = 0.51e6
    fine_zero_shift_max_hz: float = 2.0e6
    fine_metric_shift_max_db: float = 0.25

    def to_payload(self) -> dict[str, Any]:
        return {
            name: (list(value) if isinstance(value, tuple) else value)
            for name, value in {
                "sweep_start_hz": self.sweep_start_hz,
                "sweep_stop_hz": self.sweep_stop_hz,
                "passband_start_hz": self.passband_start_hz,
                "passband_stop_hz": self.passband_stop_hz,
                "center_hz": self.center_hz,
                "bandwidth_hz": self.bandwidth_hz,
                "zero_targets_hz": self.zero_targets_hz,
                "port1_wr90_deembed_length_mm": self.port1_wr90_deembed_length_mm,
                "port2_wr90_deembed_length_mm": self.port2_wr90_deembed_length_mm,
                "wr90_broad_dimension_mm": self.wr90_broad_dimension_mm,
                "passband_return_loss_db_min": self.passband_return_loss_db_min,
                "passband_transmission_db_min": self.passband_transmission_db_min,
                "center_transmission_db_min": self.center_transmission_db_min,
                "notch_db_max": self.notch_db_max,
                "notch_frequency_tolerance_hz": self.notch_frequency_tolerance_hz,
                "reciprocity_max_abs": self.reciprocity_max_abs,
                "ideal_power_balance_max_abs": self.ideal_power_balance_max_abs,
                "complex_target_error_max_abs": self.complex_target_error_max_abs,
                "coarse_spacing_max_hz": self.coarse_spacing_max_hz,
                "notch_spacing_max_hz": self.notch_spacing_max_hz,
                "fine_zero_shift_max_hz": self.fine_zero_shift_max_hz,
                "fine_metric_shift_max_db": self.fine_metric_shift_max_db,
            }.items()
        }


def canonical_hydra_limits() -> HydraElectricalLimits:
    from .hydra_r3d_v2 import generate_hydra_r3d_v2_design

    design = generate_hydra_r3d_v2_design()
    f0_hz = float(design.circuit_spec["f0_hz"])
    bandwidth_hz = float(design.circuit_spec["bw_hz"])
    fractional_bandwidth = bandwidth_hz / f0_hz

    def bandpass_frequency(omega: float) -> float:
        term = float(omega) * fractional_bandwidth
        return f0_hz * (term + math.sqrt(term * term + 4.0)) / 2.0

    passband = [bandpass_frequency(-1.0), bandpass_frequency(1.0)]
    sweep = [8.5e9, 11.8e9]
    boxes = {item.id: item for item in design.boxes}
    input_match_x0 = float(boxes["air_input_match"].bounds_mm[0][0])
    output_match_x1 = float(boxes["air_output_match"].bounds_mm[1][0])
    return HydraElectricalLimits(
        sweep_start_hz=float(sweep[0]),
        sweep_stop_hz=float(sweep[1]),
        passband_start_hz=float(passband[0]),
        passband_stop_hz=float(passband[1]),
        center_hz=f0_hz,
        bandwidth_hz=bandwidth_hz,
        zero_targets_hz=tuple(
            float(value) for value in design.circuit_spec["tx_zero_frequencies_hz"]
        ),
        port1_wr90_deembed_length_mm=input_match_x0 - float(design.ports[0].x_mm),
        port2_wr90_deembed_length_mm=float(design.ports[1].x_mm) - output_match_x1,
    )


def _gate(name: str, passed: bool, **evidence: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "evidence": evidence}


def _db(values: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(values), 1.0e-15))


def _immutable_touchstone(path_value: str | Path) -> dict[str, Any]:
    requested = Path(path_value)
    if requested.is_symlink():
        raise ValueError("Touchstone path must not be a symlink")
    path = requested.resolve(strict=True)
    if path.suffix.lower() != ".s2p":
        raise ValueError("Hydra production result must have a .s2p extension")
    if not path.is_file() or path.is_symlink():
        raise ValueError("Touchstone path must be a regular non-symlink file")
    before = path.stat()
    if before.st_size <= 0 or before.st_size > MAX_TOUCHSTONE_BYTES:
        raise ValueError("Touchstone size is outside the bounded verifier range")
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Touchstone changed while it was being read")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("Touchstone must be ASCII") from exc
    parsed = parse_touchstone(text, is_content=True)
    if parsed.get("parse_complete") is not True or parsed.get("parse_errors"):
        raise ValueError(
            f"Touchstone parser rejected the artifact: {parsed.get('parse_errors')}"
        )
    if parsed.get("option_line_seen") is not True:
        raise ValueError("Touchstone is missing its option line")
    if str(parsed.get("parameter_type", "")).upper() != "S":
        raise ValueError("Touchstone must contain scattering parameters")
    if parsed.get("n_ports") != 2:
        raise ValueError("Hydra production result must contain exactly two ports")
    frequencies = np.asarray(parsed["freq_hz"], dtype=float)
    matrices_raw = parsed.get("S_matrices", [])
    if len(matrices_raw) != frequencies.size:
        raise ValueError("Touchstone matrix count does not match frequency count")
    matrices = np.empty((frequencies.size, 2, 2), dtype=complex)
    for index, matrix in enumerate(matrices_raw):
        candidate = np.asarray(matrix, dtype=float)
        if candidate.shape != (2, 2, 2):
            raise ValueError("Touchstone contains a malformed two-port matrix")
        matrices[index] = candidate[:, :, 0] + 1j * candidate[:, :, 1]
    if frequencies.size < 3 or not np.all(np.isfinite(frequencies)):
        raise ValueError("Touchstone frequency vector is incomplete")
    if np.any(np.diff(frequencies) <= 0.0):
        raise ValueError("Touchstone frequencies must be strictly increasing")
    if not np.all(np.isfinite(matrices.real)) or not np.all(np.isfinite(matrices.imag)):
        raise ValueError("Touchstone contains non-finite scattering values")
    return {
        "path": str(path),
        "sha256": sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "frequencies_hz": frequencies,
        "S": matrices,
        "z0_ohm": float(parsed["z0"]),
    }


def _touchstone_bundle(
    path_value: str | Path | Sequence[str | Path],
) -> dict[str, Any]:
    if isinstance(path_value, (str, Path)):
        requested = [path_value]
    elif isinstance(path_value, Sequence) and not isinstance(path_value, (bytes, bytearray)):
        requested = list(path_value)
    else:
        raise TypeError("Touchstone input must be a path or nonempty path sequence")
    if not requested:
        raise ValueError("Touchstone path sequence must not be empty")
    members = [_immutable_touchstone(item) for item in requested]
    if len({member["path"].casefold() for member in members}) != len(members):
        raise ValueError("Touchstone bundle contains a duplicate path")
    reference_z0 = float(members[0]["z0_ohm"])
    if any(not math.isclose(float(item["z0_ohm"]), reference_z0) for item in members):
        raise ValueError("Touchstone bundle reference impedances disagree")
    rows: list[tuple[float, np.ndarray]] = []
    member_evidence = []
    for member in members:
        frequencies = member.pop("frequencies_hz")
        matrices = member.pop("S")
        rows.extend((float(frequency), matrices[index].copy()) for index, frequency in enumerate(frequencies))
        member_evidence.append(member)
    rows.sort(key=lambda item: item[0])
    combined_frequencies: list[float] = []
    combined_matrices: list[np.ndarray] = []
    duplicate_count = 0
    for frequency, matrix in rows:
        if combined_frequencies and math.isclose(
            frequency, combined_frequencies[-1], rel_tol=0.0, abs_tol=0.5
        ):
            duplicate_count += 1
            disagreement = float(np.max(np.abs(matrix - combined_matrices[-1])))
            if disagreement > 1.0e-3:
                raise ValueError(
                    "overlapping Touchstone sweeps disagree at "
                    f"{frequency:.6f} Hz by {disagreement:.3e}"
                )
            combined_matrices[-1] = 0.5 * (combined_matrices[-1] + matrix)
            continue
        combined_frequencies.append(frequency)
        combined_matrices.append(matrix)
    binding = {
        "members": [
            {
                "path": member["path"],
                "sha256": member["sha256"],
                "size_bytes": member["size_bytes"],
                "z0_ohm": member["z0_ohm"],
            }
            for member in member_evidence
        ]
    }
    binding_identity = artifact_identity(binding)
    return {
        "artifact": {
            "bundle_sha256": binding_identity,
            "sha256": binding_identity,
            "member_count": len(member_evidence),
            "members": binding["members"],
            "duplicate_frequency_rows_merged": duplicate_count,
            "z0_ohm": reference_z0,
        },
        "frequencies_hz": np.asarray(combined_frequencies, dtype=float),
        "S": np.asarray(combined_matrices, dtype=complex),
    }


def _nearest_index(frequencies: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(frequencies - target)))


def _window_spacing(
    frequencies: np.ndarray, low: float, high: float
) -> tuple[int, float]:
    values = frequencies[(frequencies >= low) & (frequencies <= high)]
    if values.size < 2:
        return int(values.size), math.inf
    return int(values.size), float(np.max(np.diff(values)))


def _deembed_wr90_and_fit_modal_phase_gauge(
    frequencies: np.ndarray,
    measured: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    *,
    port1_length_mm: float,
    port2_length_mm: float,
    broad_dimension_mm: float,
) -> dict[str, Any]:
    """Remove declared WR-90 lead phase and fit only modal phase gauges."""
    chosen_f = frequencies[mask]
    chosen_target = target[mask]
    if chosen_f.size < 8:
        raise ValueError("too few passband samples for reference-plane alignment")
    length1_m = float(port1_length_mm) * 1.0e-3
    length2_m = float(port2_length_mm) * 1.0e-3
    broad_m = float(broad_dimension_mm) * 1.0e-3
    if length1_m < 0.0 or length2_m < 0.0 or broad_m <= 0.0:
        raise ValueError("WR-90 de-embedding dimensions must be physical")
    cutoff_hz = 299_792_458.0 / (2.0 * broad_m)
    if np.any(frequencies <= cutoff_hz):
        raise ValueError("WR-90 de-embedding requires all samples above TE10 cutoff")
    beta = (2.0 * np.pi / 299_792_458.0) * np.sqrt(
        frequencies**2 - cutoff_hz**2
    )
    deembedded = measured.copy()
    deembedded[:, 0, 0] *= np.exp(2j * beta * length1_m)
    deembedded[:, 1, 1] *= np.exp(2j * beta * length2_m)
    cross = np.exp(1j * beta * (length1_m + length2_m))
    deembedded[:, 0, 1] *= cross
    deembedded[:, 1, 0] *= cross
    chosen_deembedded = deembedded[mask]

    def apply_gauge(values: np.ndarray, parameters: np.ndarray) -> np.ndarray:
        phi1, phi2 = parameters
        result = values.copy()
        result[:, 0, 0] *= np.exp(2j * phi1)
        result[:, 1, 1] *= np.exp(2j * phi2)
        cross_phase = np.exp(1j * (phi1 + phi2))
        result[:, 0, 1] *= cross_phase
        result[:, 1, 0] *= cross_phase
        return result

    def residual(parameters: np.ndarray) -> np.ndarray:
        delta = apply_gauge(chosen_deembedded, parameters) - chosen_target
        return np.concatenate((delta.real.ravel(), delta.imag.ravel()))

    starts = (
        np.zeros(2),
        np.array([np.pi / 2.0, 0.0]),
        np.array([0.0, np.pi / 2.0]),
        np.array([-np.pi / 2.0, np.pi / 2.0]),
        np.array([np.pi / 2.0, -np.pi / 2.0]),
    )
    best = None
    for start in starts:
        fit = least_squares(
            residual,
            start,
            bounds=(np.array([-np.pi, -np.pi]), np.array([np.pi, np.pi])),
            max_nfev=3000,
        )
        corrected_full = apply_gauge(deembedded, fit.x)
        score = float(np.max(np.abs(corrected_full - target)))
        if best is None or score < best[0]:
            best = (score, fit)
    assert best is not None
    score, fit = best
    return {
        "max_complex_error": score,
        "deembed_model": "dispersive_wr90_te10",
        "wr90_te10_cutoff_hz": cutoff_hz,
        "port1_deembed_length_mm": float(port1_length_mm),
        "port2_deembed_length_mm": float(port2_length_mm),
        "port1_modal_phase_gauge_rad": float(fit.x[0]),
        "port2_modal_phase_gauge_rad": float(fit.x[1]),
        "fitted_delay_applied": False,
        "error_evaluated_over_full_sweep": True,
        "magnitude_scaling_applied": False,
        "optimizer_success": bool(fit.success),
    }


def evaluate_hydra_touchstone(
    path: str | Path | Sequence[str | Path],
    *,
    limits: HydraElectricalLimits | None = None,
    ideal_pec: bool = True,
) -> dict[str, Any]:
    """Evaluate one nominal HFSS Touchstone against Hydra's RF mask."""
    chosen = canonical_hydra_limits() if limits is None else limits
    bundle = _touchstone_bundle(path)
    artifact = bundle["artifact"]
    f = bundle["frequencies_hz"]
    scattering = bundle["S"]
    s11 = scattering[:, 0, 0]
    s12 = scattering[:, 0, 1]
    s21 = scattering[:, 1, 0]
    s22 = scattering[:, 1, 1]
    s11_db, s12_db, s21_db, s22_db = map(_db, (s11, s12, s21, s22))
    gates: list[dict[str, Any]] = []

    coverage_pass = bool(
        f[0] <= chosen.sweep_start_hz + 1.0
        and f[-1] >= chosen.sweep_stop_hz - 1.0
    )
    gates.append(
        _gate(
            "frequency_coverage",
            coverage_pass,
            observed_hz=[float(f[0]), float(f[-1])],
            required_hz=[chosen.sweep_start_hz, chosen.sweep_stop_hz],
            n_points=int(f.size),
        )
    )
    passband_mask = (f >= chosen.passband_start_hz) & (f <= chosen.passband_stop_hz)
    pb_count, pb_gap = _window_spacing(
        f, chosen.passband_start_hz, chosen.passband_stop_hz
    )
    gates.append(
        _gate(
            "passband_sampling",
            pb_count >= 3 and pb_gap <= chosen.coarse_spacing_max_hz,
            sample_count=pb_count,
            maximum_spacing_hz=pb_gap,
            allowed_spacing_hz=chosen.coarse_spacing_max_hz,
        )
    )
    if pb_count:
        worst_s11 = float(np.max(s11_db[passband_mask]))
        worst_s22 = float(np.max(s22_db[passband_mask]))
        worst_s21 = float(np.min(s21_db[passband_mask]))
        worst_s12 = float(np.min(s12_db[passband_mask]))
    else:
        worst_s11 = worst_s22 = worst_s21 = worst_s12 = math.nan
    passband_ok = bool(
        pb_count
        and worst_s11 <= -chosen.passband_return_loss_db_min
        and worst_s22 <= -chosen.passband_return_loss_db_min
        and worst_s21 >= chosen.passband_transmission_db_min
        and worst_s12 >= chosen.passband_transmission_db_min
    )
    gates.append(
        _gate(
            "passband_mask",
            passband_ok,
            worst_s11_db=worst_s11,
            worst_s22_db=worst_s22,
            worst_s21_db=worst_s21,
            worst_s12_db=worst_s12,
        )
    )
    center_index = _nearest_index(f, chosen.center_hz)
    center_offset = abs(float(f[center_index]) - chosen.center_hz)
    center_s21 = float(s21_db[center_index])
    gates.append(
        _gate(
            "center_transmission",
            center_offset <= chosen.coarse_spacing_max_hz / 2.0 + 1.0
            and center_s21 >= chosen.center_transmission_db_min,
            sampled_frequency_hz=float(f[center_index]),
            offset_hz=center_offset,
            s21_db=center_s21,
        )
    )

    notch_rows = []
    for target in chosen.zero_targets_hz:
        low = target - chosen.notch_frequency_tolerance_hz
        high = target + chosen.notch_frequency_tolerance_hz
        mask = (f >= low) & (f <= high)
        count, gap = _window_spacing(f, low, high)
        if count:
            local_indices = np.flatnonzero(mask)
            found_index = int(local_indices[int(np.argmin(s21_db[mask]))])
            found_frequency = float(f[found_index])
            found_db = float(s21_db[found_index])
        else:
            found_frequency = math.nan
            found_db = math.nan
        row = {
            "target_hz": target,
            "found_hz": found_frequency,
            "offset_hz": abs(found_frequency - target) if count else math.inf,
            "s21_db": found_db,
            "sample_count": count,
            "maximum_spacing_hz": gap,
            "sampling_passed": count >= 5 and gap <= chosen.notch_spacing_max_hz,
            "depth_passed": bool(count and found_db <= chosen.notch_db_max),
        }
        row["passed"] = bool(row["sampling_passed"] and row["depth_passed"])
        notch_rows.append(row)
    gates.append(
        _gate(
            "four_refined_transmission_zeros",
            len(notch_rows) == 4 and all(row["passed"] for row in notch_rows),
            notches=notch_rows,
        )
    )

    reciprocity = float(np.max(np.abs(s21 - s12)))
    gates.append(
        _gate(
            "reciprocity",
            reciprocity <= chosen.reciprocity_max_abs,
            maximum_abs_error=reciprocity,
            tolerance=chosen.reciprocity_max_abs,
        )
    )
    source_balance = np.abs(np.abs(s11) ** 2 + np.abs(s21) ** 2 - 1.0)
    load_balance = np.abs(np.abs(s22) ** 2 + np.abs(s12) ** 2 - 1.0)
    balance = float(max(np.max(source_balance), np.max(load_balance)))
    gates.append(
        _gate(
            "ideal_pec_power_balance",
            (not ideal_pec) or balance <= chosen.ideal_power_balance_max_abs,
            applicable=bool(ideal_pec),
            maximum_abs_error=balance,
            tolerance=chosen.ideal_power_balance_max_abs,
        )
    )

    target_response = three_path_sparameters(
        synthesize_hydra6(),
        f,
        chosen.center_hz,
        chosen.bandwidth_hz,
    )
    target = np.empty_like(scattering)
    target[:, 0, 0] = target_response["S11"]
    target[:, 0, 1] = target_response["S12"]
    target[:, 1, 0] = target_response["S21"]
    target[:, 1, 1] = target_response["S22"]
    phase_fit = _deembed_wr90_and_fit_modal_phase_gauge(
        f,
        scattering,
        target,
        passband_mask,
        port1_length_mm=chosen.port1_wr90_deembed_length_mm,
        port2_length_mm=chosen.port2_wr90_deembed_length_mm,
        broad_dimension_mm=chosen.wr90_broad_dimension_mm,
    )
    gates.append(
        _gate(
            "complex_target_closure_after_reference_plane_deembed",
            phase_fit["optimizer_success"]
            and phase_fit["max_complex_error"]
            <= chosen.complex_target_error_max_abs,
            **phase_fit,
            tolerance=chosen.complex_target_error_max_abs,
        )
    )

    return {
        "schema": VERIFICATION_SCHEMA,
        "encoding": ENCODING,
        "scope": "electrical_touchstone_only",
        "artifact": artifact,
        "limits": chosen.to_payload(),
        "gates": gates,
        "passed": all(gate["passed"] for gate in gates),
        "metrics": {
            "worst_passband_s11_db": worst_s11,
            "worst_passband_s22_db": worst_s22,
            "worst_passband_s21_db": worst_s21,
            "worst_passband_s12_db": worst_s12,
            "center_s21_db": center_s21,
            "notches": notch_rows,
            "reciprocity_max_abs_error": reciprocity,
            "ideal_power_balance_max_abs_error": balance,
            "complex_target_phase_fit": phase_fit,
        },
        "fullwave_validated": False,
    }


def _verified_boolean(record: Mapping[str, Any], key: str) -> bool:
    return record.get(key) is True


def _evaluate_native_evidence(native: Mapping[str, Any]) -> list[dict[str, Any]]:
    convergence = native.get("convergence", {})
    passes = convergence.get("passes", []) if isinstance(convergence, Mapping) else []
    last_two = passes[-2:] if isinstance(passes, Sequence) else []
    convergence_passed = bool(
        native.get("solve_returned") is True
        and str(native.get("terminal_status", "")).strip().lower()
        in {"normal completion", "converged"}
        and len(last_two) == 2
        and all(
            isinstance(row, Mapping)
            and row.get("converged") is True
            and math.isfinite(float(row.get("delta_s", math.nan)))
            and float(row["delta_s"]) <= 0.005
            for row in last_two
        )
        and native.get("new_error_messages") == []
    )
    readback = native.get("readback", {})
    readback_passed = bool(
        isinstance(readback, Mapping)
        and _verified_boolean(readback, "post_boolean_geometry_verified")
        and _verified_boolean(readback, "connected_solution_volume_verified")
        and _verified_boolean(readback, "vacuum_material_verified")
        and _verified_boolean(readback, "pec_exterior_except_ports_verified")
        and int(readback.get("port_count", -1)) == 2
        and list(readback.get("modes_per_port", [])) == [1, 1]
        and readback.get("port_reference") == "modal_zpi"
        and readback.get("renormalized") is False
        and _verified_boolean(readback, "setup_verified")
        and _verified_boolean(readback, "discrete_sweep_verified")
        and _verified_boolean(readback, "mesh_assignments_verified")
        and _verified_boolean(readback, "pre_solve_checkpoint_verified")
        and _verified_boolean(readback, "owned_session_release_verified")
    )
    modal = native.get("modal_scope", {})
    modal_passed = bool(
        isinstance(modal, Mapping)
        and modal.get("intended_mode_count") == 6
        and modal.get("dominant_pole_count") == 6
        and modal.get("unexplained_observable_poles") == []
        and modal.get("field_subspace_correlation_passed") is True
    )
    binding = native.get("binding", {})
    binding_passed = bool(
        isinstance(binding, Mapping)
        and binding.get("verified") is True
        and isinstance(binding.get("input_manifest_sha256"), str)
        and len(binding["input_manifest_sha256"]) == 64
        and isinstance(binding.get("geometry_sha256"), str)
        and len(binding["geometry_sha256"]) == 64
        and isinstance(binding.get("runtime_snapshot_sha256"), str)
        and len(binding["runtime_snapshot_sha256"]) == 64
    )
    runtime = native.get("runtime_contract", {})
    runtime_passed = bool(
        isinstance(runtime, Mapping)
        and runtime.get("user_authorized_current_machine_runtime") is True
        and runtime.get("loopback_only") is True
        and runtime.get("remote_transport_used") is False
        and runtime.get("legacy_fallback_used") is False
        and runtime.get("owned_process_verified") is True
        and runtime.get("python_version") == "3.11.7"
        and runtime.get("pyaedt_version") == "1.0.1"
        and runtime.get("aedt_version") == "2024.2.0.1"
        and runtime.get("aedt_executable_sha256")
        == "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199"
        and runtime.get("standard_v242_transport_compliant") is False
        and runtime.get("exception_scope") == "exact_installed_v242_base_binary"
    )
    mesh = native.get("mesh_independence", {})
    mesh_passed = bool(
        isinstance(mesh, Mapping)
        and mesh.get("fine_mesh_stricter_verified") is True
        and isinstance(mesh.get("nominal_case_sha256"), str)
        and len(mesh["nominal_case_sha256"]) == 64
        and isinstance(mesh.get("fine_case_sha256"), str)
        and len(mesh["fine_case_sha256"]) == 64
        and mesh["nominal_case_sha256"] != mesh["fine_case_sha256"]
        and isinstance(mesh.get("nominal_solve_id"), str)
        and isinstance(mesh.get("fine_solve_id"), str)
        and mesh["nominal_solve_id"] != mesh["fine_solve_id"]
    )
    return [
        _gate("native_convergence_and_messages", convergence_passed, record=convergence),
        _gate("native_model_readback", readback_passed, record=readback),
        _gate("six_mode_scope_without_extra_poles", modal_passed, record=modal),
        _gate("hash_bound_case_evidence", binding_passed, record=binding),
        _gate(
            "user_authorized_exact_current_runtime_exception",
            runtime_passed,
            record=runtime,
        ),
        _gate("independent_mesh_run_identity", mesh_passed, record=mesh),
    ]


def _compare_meshes(
    nominal: Mapping[str, Any], fine: Mapping[str, Any], limits: HydraElectricalLimits
) -> dict[str, Any]:
    nominal_metrics = nominal["metrics"]
    fine_metrics = fine["metrics"]
    zero_shifts = [
        abs(float(left["found_hz"]) - float(right["found_hz"]))
        for left, right in zip(nominal_metrics["notches"], fine_metrics["notches"])
    ]
    metric_names = (
        "worst_passband_s11_db",
        "worst_passband_s22_db",
        "worst_passband_s21_db",
        "worst_passband_s12_db",
    )
    metric_shifts = {
        name: abs(float(nominal_metrics[name]) - float(fine_metrics[name]))
        for name in metric_names
    }
    passed = bool(
        nominal.get("passed") is True
        and fine.get("passed") is True
        and len(zero_shifts) == 4
        and max(zero_shifts) <= limits.fine_zero_shift_max_hz
        and max(metric_shifts.values()) <= limits.fine_metric_shift_max_db
    )
    return _gate(
        "independent_fine_mesh_stability",
        passed,
        zero_frequency_shifts_hz=zero_shifts,
        allowed_zero_shift_hz=limits.fine_zero_shift_max_hz,
        passband_metric_shifts_db=metric_shifts,
        allowed_metric_shift_db=limits.fine_metric_shift_max_db,
        nominal_touchstone_sha256=nominal["artifact"]["sha256"],
        fine_touchstone_sha256=fine["artifact"]["sha256"],
    )


def verify_hydra_fullwave_run(
    nominal_touchstone: str | Path | Sequence[str | Path],
    fine_mesh_touchstone: str | Path | Sequence[str | Path],
    native_evidence: Mapping[str, Any] | str | Path,
    *,
    limits: HydraElectricalLimits | None = None,
) -> dict[str, Any]:
    """Apply every nominal full-wave promotion gate.

    This validates an ideal-PEC numerical model.  It intentionally does not
    claim manufacturing yield, finite-conductivity loss, or measured hardware.
    """
    chosen = canonical_hydra_limits() if limits is None else limits
    if isinstance(native_evidence, (str, Path)):
        evidence_path = Path(native_evidence).resolve(strict=True)
        raw = evidence_path.read_bytes()
        native = yaml_io.loads(raw)
        native_artifact = {
            "path": str(evidence_path),
            "size_bytes": len(raw),
            "sha256": sha256(raw).hexdigest(),
        }
    elif isinstance(native_evidence, Mapping):
        native = dict(native_evidence)
        native_artifact = None
    else:
        raise TypeError("native_evidence must be a mapping or YAML path")
    nominal = evaluate_hydra_touchstone(
        nominal_touchstone, limits=chosen, ideal_pec=True
    )
    fine = evaluate_hydra_touchstone(
        fine_mesh_touchstone, limits=chosen, ideal_pec=True
    )
    gates = [
        _gate("nominal_electrical_mask", nominal["passed"], sha256=nominal["artifact"]["sha256"]),
        _gate("fine_mesh_electrical_mask", fine["passed"], sha256=fine["artifact"]["sha256"]),
        *_evaluate_native_evidence(native),
        _compare_meshes(nominal, fine, chosen),
    ]
    passed = all(gate["passed"] for gate in gates)
    payload = {
        "schema": VERIFICATION_SCHEMA,
        "encoding": ENCODING,
        "scope": "ideal_pec_fullwave_model",
        "limits": chosen.to_payload(),
        "nominal": nominal,
        "fine_mesh": fine,
        "native_evidence_artifact": native_artifact,
        "gates": gates,
        "passed": passed,
        "fullwave_validated": passed,
        "validation_class": (
            "current_machine_v242_base_fullwave_validated" if passed else "not_validated"
        ),
        "standard_v242_transport_compliant": False,
        "engineering_loss_validated": False,
        "fabricated_hardware_validated": False,
        "nonclaims": [
            "A passing result validates only the exact hash-bound ideal-PEC numerical model.",
            "Finite conductivity, roughness, seams, tolerances, fabrication yield, and measurement are not validated.",
        ],
    }
    payload["verification_sha256"] = artifact_identity(payload)
    return payload


__all__ = [
    "HydraElectricalLimits",
    "VERIFICATION_SCHEMA",
    "canonical_hydra_limits",
    "evaluate_hydra_touchstone",
    "verify_hydra_fullwave_run",
]
