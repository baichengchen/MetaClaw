"""Replay retained observability-native openEMS calibration evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
try:
    from scripts import yaml_data as yaml_io
except ImportError:
    import yaml_data as yaml_io
import math
from pathlib import Path

import numpy as np


SCHEMA = "metaclaw.observability-native-openems-calibration/5.0"
ORIGINAL_SCHEMA = "metaclaw.observability-native-openems-calibration/4.0"
RAW_NAMES = {"port_ut_0", "port_it_0", "port_ut_1", "port_it_1"}
C0 = 299_792_458.0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _self_hash(report: dict[str, object], *, original_calibration: bool = False) -> str:
    body = dict(report)
    body.pop("report_sha256", None)
    if original_calibration:
        serialized = json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    else:
        serialized = yaml_io.dumps(body, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _parse_openems_port_trace(path: Path, name: str) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    expected_kind = "voltage" if "ut" in name else "current"
    if not lines or not lines[0].startswith(
        f"% time-domain {expected_kind} mode matching by openEMS v0.37.0-rc1"
    ):
        raise ValueError("unexpected openEMS trace header")
    numeric = [line for line in lines if line and not line.startswith("%")]
    if len(numeric) < 100:
        raise ValueError("too few openEMS trace samples")
    values = np.asarray(
        [[float(field) for field in line.split()] for line in numeric], dtype=float
    )
    if values.ndim != 2 or values.shape[1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("invalid openEMS trace table")
    if np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("openEMS trace time is not strictly increasing")


def _fault_metrics(reference: np.ndarray, mutated: np.ndarray) -> dict[str, float]:
    phase = np.unwrap(np.angle(mutated / reference))
    return {
        "maximum_magnitude_change": float(
            np.max(np.abs(np.abs(mutated) - np.abs(reference)))
        ),
        "relative_complex_l2": float(
            np.linalg.norm(mutated - reference) / np.linalg.norm(reference)
        ),
        "minimum_absolute_phase_change_rad": float(np.min(np.abs(phase))),
        "maximum_absolute_phase_change_rad": float(np.max(np.abs(phase))),
    }


def _close_mapping(
    observed: object, expected: dict[str, float], *, tolerance: float = 1e-12
) -> bool:
    if not isinstance(observed, dict) or set(observed) != set(expected):
        return False
    return all(
        isinstance(observed[key], (int, float))
        and math.isclose(
            float(observed[key]), value, rel_tol=tolerance, abs_tol=tolerance
        )
        for key, value in expected.items()
    )


def verify(
    report_path: Path,
    *,
    require_local_runtime: bool = False,
    original_calibration: bool = False,
    local_runtime_executable: Path | None = None,
) -> dict[str, object]:
    suffix = report_path.suffix.lower()
    if original_calibration and suffix != ".json":
        raise ValueError("Original JSON4 calibration schema required")
    if not original_calibration and suffix not in {".yaml", ".yml"}:
        raise ValueError('Original calibration requires its retained original verifier; current YAML5 required')
    report_path = report_path.resolve(strict=True)
    text = report_path.read_text(encoding="utf-8")
    report = json.loads(text) if original_calibration else yaml_io.loads(text)
    schema = ORIGINAL_SCHEMA if original_calibration else SCHEMA
    if not isinstance(report, dict) or report.get("schema") != schema:
        qualifier = "Original JSON4" if original_calibration else "Current YAML5"
        raise ValueError(f"{qualifier} calibration schema required")
    errors: list[str] = []
    if report.get("report_sha256") != _self_hash(report, original_calibration=original_calibration):
        errors.append("report_self_hash_mismatch")
    if report.get("native_execution") is not True:
        errors.append("native_execution_not_recorded")
    if report.get("semantic_faults_are_postprocessing_mutations") is not True:
        errors.append("mutation_scope_not_disclosed")
    if report.get("performance_claim_authorized") is not False:
        errors.append("calibration_must_not_authorize_performance_claim")
    calibration = report.get("probe_calibration", {})
    if not isinstance(calibration, dict):
        errors.append("probe_calibration_missing")
        calibration = {}

    root = report_path.parent
    raw_artifacts = report.get("raw_artifacts", [])
    if not isinstance(raw_artifacts, list):
        raw_artifacts = []
        errors.append("raw_artifact_inventory_invalid")
    raw_names = {
        item.get("name") for item in raw_artifacts if isinstance(item, dict)
    }
    if len(raw_artifacts) != len(RAW_NAMES) or raw_names != RAW_NAMES:
        errors.append("raw_artifact_inventory_mismatch")
    artifacts = list(raw_artifacts)
    array_artifact = report.get("array_artifact")
    if isinstance(array_artifact, dict):
        artifacts.append(array_artifact)
    else:
        errors.append("array_artifact_missing")
    verified_artifacts = 0
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            errors.append("invalid_artifact_record")
            continue
        name = artifact.get("name")
        if not isinstance(name, str) or Path(name).name != name:
            errors.append("unsafe_artifact_name")
            continue
        path = root / name
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing_or_unsafe_artifact:{name}")
            continue
        if path.stat().st_size != artifact.get("size_bytes"):
            errors.append(f"artifact_size_mismatch:{name}")
            continue
        if _sha256_file(path) != artifact.get("sha256"):
            errors.append(f"artifact_hash_mismatch:{name}")
            continue
        if name in RAW_NAMES:
            try:
                _parse_openems_port_trace(path, name)
            except (OSError, UnicodeError, ValueError) as error:
                errors.append(f"raw_trace_parse_failed:{name}:{error}")
                continue
        verified_artifacts += 1

    if (
        not isinstance(array_artifact, dict)
        or array_artifact.get("name") != "native-sparameters.npz"
    ):
        errors.append("native_array_name_mismatch")
    else:
        array_path = root / "native-sparameters.npz"
        try:
            with np.load(array_path, allow_pickle=False) as arrays:
                required_arrays = {
                    "frequencies_hz",
                    "s11",
                    "s21",
                    "reference_plane_shift_s21",
                    "phasor_conjugation_s21",
                    "reversed_orientation_s21",
                }
                if set(arrays.files) != required_arrays:
                    raise ValueError("unexpected native array inventory")
                frequencies = np.asarray(arrays["frequencies_hz"], dtype=float)
                s11 = np.asarray(arrays["s11"], dtype=np.complex128)
                s21 = np.asarray(arrays["s21"], dtype=np.complex128)
                shifted = np.asarray(
                    arrays["reference_plane_shift_s21"], dtype=np.complex128
                )
                conjugated = np.asarray(
                    arrays["phasor_conjugation_s21"], dtype=np.complex128
                )
                reversed_orientation = np.asarray(
                    arrays["reversed_orientation_s21"], dtype=np.complex128
                )
        except (OSError, ValueError) as error:
            errors.append(f"native_array_parse_failed:{error}")
            frequencies = s11 = s21 = shifted = conjugated = reversed_orientation = (
                np.asarray([])
            )
        if frequencies.size:
            if (
                frequencies.ndim != 1
                or any(
                    value.shape != frequencies.shape
                    for value in (s11, s21, shifted, conjugated, reversed_orientation)
                )
                or not all(
                    np.all(np.isfinite(value))
                    for value in (
                        frequencies,
                        s11,
                        s21,
                        shifted,
                        conjugated,
                        reversed_orientation,
                    )
                )
                or np.any(np.diff(frequencies) <= 0)
            ):
                errors.append("native_array_shape_or_finiteness_invalid")
            else:
                simulation = report.get("simulation", {})
                if not isinstance(simulation, dict):
                    errors.append("simulation_record_invalid")
                    simulation = {}
                if (
                    frequencies.size != simulation.get("frequency_points")
                    or not math.isclose(
                        float(frequencies[0]),
                        float(simulation.get("frequency_start_hz", math.nan)),
                    )
                    or not math.isclose(
                        float(frequencies[-1]),
                        float(simulation.get("frequency_stop_hz", math.nan)),
                    )
                ):
                    errors.append("native_frequency_grid_mismatch")
                width_m = float(simulation.get("width_m", math.nan))
                shift_record = report.get("fault_calibration", {}).get(
                    "reference_plane_shift", {}
                )
                shift_m = (
                    float(shift_record.get("shift_m", math.nan))
                    if isinstance(shift_record, dict)
                    else math.nan
                )
                cutoff = C0 / (2.0 * width_m)
                beta = (2.0 * math.pi / C0) * np.sqrt(
                    np.maximum(frequencies**2 - cutoff**2, 0.0)
                )
                expected_shifted = s21 * np.exp(-1j * beta * shift_m)
                if not np.allclose(shifted, expected_shifted, rtol=1e-13, atol=1e-13):
                    errors.append("reference_plane_mutation_mismatch")
                if not np.array_equal(conjugated, np.conjugate(s21)):
                    errors.append("phasor_conjugation_mutation_mismatch")
                if not np.array_equal(reversed_orientation, -s21):
                    errors.append("orientation_mutation_mismatch")

                reported_faults = report.get("fault_calibration", {})
                expected_faults = {
                    "phasor_conjugation": _fault_metrics(s21, conjugated),
                    "reversed_orientation": _fault_metrics(
                        s21, reversed_orientation
                    ),
                }
                for fault_id, metrics in expected_faults.items():
                    if not _close_mapping(
                        reported_faults.get(fault_id)
                        if isinstance(reported_faults, dict)
                        else None,
                        metrics,
                    ):
                        errors.append(f"fault_metric_mismatch:{fault_id}")
                reference_metrics = _fault_metrics(s21, shifted)
                reference_metrics["shift_m"] = shift_m
                if not _close_mapping(shift_record, reference_metrics):
                    errors.append("fault_metric_mismatch:reference_plane_shift")

                stacked = np.stack((s21, shifted, conjugated, reversed_orientation))
                scale = float(np.median(np.abs(s21)))
                separations = []
                for frequency_index in range(frequencies.size):
                    values = stacked[:, frequency_index]
                    separations.append(
                        min(
                            abs(values[left] - values[right]) / scale
                            for left in range(stacked.shape[0])
                            for right in range(left + 1, stacked.shape[0])
                        )
                    )
                best_index = int(np.argmax(separations))
                if calibration.get("selected_frequency_index") != best_index:
                    errors.append("selected_frequency_index_mismatch")
                if not math.isclose(
                    float(calibration.get("selected_frequency_hz", math.nan)),
                    float(frequencies[best_index]),
                ):
                    errors.append("selected_frequency_value_mismatch")
                if not math.isclose(
                    float(
                        calibration.get(
                            "minimum_pairwise_complex_separation_over_median_s21",
                            math.nan,
                        )
                    ),
                    float(separations[best_index]),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ):
                    errors.append("selected_probe_separation_mismatch")

                robustness = calibration.get(
                    "complex_probe_noise_robustness", {}
                )
                if not isinstance(robustness, dict):
                    errors.append("noise_robustness_record_invalid")
                else:
                    seed = robustness.get("seed")
                    trials = robustness.get("trials_per_class")
                    results = robustness.get("results")
                    expected_sigmas = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
                    if seed != 20_260_814 or trials != 10_000 or not isinstance(results, list):
                        errors.append("noise_robustness_protocol_mismatch")
                    else:
                        random = np.random.default_rng(seed)
                        best_prototypes = stacked[:, best_index]
                        labels = np.repeat(
                            np.arange(stacked.shape[0]), trials
                        )
                        repeated = np.repeat(best_prototypes, trials)
                        expected_results = []
                        for relative_sigma in expected_sigmas:
                            noise = (
                                random.normal(size=labels.size)
                                + 1j * random.normal(size=labels.size)
                            ) * (relative_sigma * scale / math.sqrt(2.0))
                            observations = repeated + noise
                            predictions = np.argmin(
                                np.abs(
                                    observations[:, None]
                                    - best_prototypes[None, :]
                                ),
                                axis=1,
                            )
                            expected_results.append(
                                {
                                    "relative_complex_noise_sigma": relative_sigma,
                                    "exact_localization_accuracy": float(
                                        np.mean(predictions == labels)
                                    ),
                                }
                            )
                        if results != expected_results:
                            errors.append("noise_robustness_replay_mismatch")

    if calibration.get("selected_scalar_readout_count") != 1:
        errors.append("selected_readout_count_mismatch")
    exhaustive_count = calibration.get("exhaustive_scalar_readout_count")
    if exhaustive_count != report.get("simulation", {}).get("frequency_points"):
        errors.append("exhaustive_readout_count_mismatch")
    if calibration.get("readout_reduction_factor") != exhaustive_count:
        errors.append("readout_reduction_factor_mismatch")
    accounting = calibration.get("solver_execution_accounting", {})
    if not isinstance(accounting, dict) or accounting != {
        "broadband_solver_run_count": 1,
        "frequency_samples_are_batched_by_one_fdtd_run": True,
        "optimization_time_reduction_claimed": False,
        "solver_run_reduction_factor": 1.0,
    }:
        errors.append("solver_execution_accounting_mismatch")
    magnitude_only = calibration.get("magnitude_only", {})
    if not isinstance(magnitude_only, dict):
        errors.append("magnitude_only_result_missing")
    else:
        spread = magnitude_only.get("maximum_pairwise_magnitude_spread")
        if not isinstance(spread, (int, float)) or not math.isfinite(spread):
            errors.append("magnitude_spread_invalid")
        elif spread > 1e-12:
            errors.append("magnitude_invariance_not_demonstrated")
        if magnitude_only.get("indistinguishable_class_count_at_1e_12_tolerance") != 4:
            errors.append("magnitude_class_count_mismatch")

    local_runtime_verified = False
    runtime = report.get("runtime", {})
    if isinstance(runtime, dict):
        executable_value = runtime.get("executable_path")
        if isinstance(executable_value, str):
            executable = (
                local_runtime_executable
                if local_runtime_executable is not None
                else Path(executable_value)
            )
            if executable.is_file() and not executable.is_symlink():
                local_runtime_verified = (
                    _sha256_file(executable) == runtime.get("executable_sha256")
                )
    if (require_local_runtime or local_runtime_executable is not None) and not local_runtime_verified:
        errors.append("local_runtime_identity_not_verified")

    source_verified = False
    if len(report_path.parents) >= 4:
        source_path = report_path.parents[3] / "scripts" / "run_observability_native_openems.py"
        source_record = report.get("source", {})
        source_verified = (
            isinstance(source_record, dict)
            and source_path.is_file()
            and not source_path.is_symlink()
            and _sha256_file(source_path) == source_record.get("sha256")
        )
    if not source_verified:
        errors.append("generator_source_identity_not_verified")

    return {
        "schema": "metaclaw.observability-native-openems-replay/2.0",
        "verified": not errors,
        "errors": errors,
        "source_report_sha256": _sha256_file(report_path),
        "report_self_hash": report.get("report_sha256"),
        "verified_artifact_count": verified_artifacts,
        "evidence_class": "retained_openems_trace_internal_consistency",
        "native_execution_recorded": report.get("native_execution") is True,
        "native_execution_independently_verified": False,
        "raw_traces_retained_as_provenance": True,
        "sparameters_recomputed_from_raw_traces": False,
        "local_runtime_identity_verified": local_runtime_verified,
        "generator_source_identity_verified": source_verified,
        "performance_claim_authorized": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--require-local-runtime", action="store_true")
    parser.add_argument(
        "--original-calibration", action="store_true", help="read a retained JSON4 report"
    )
    parser.add_argument(
        "--local-runtime-executable",
        type=Path,
        help="require the recorded executable identity at this path",
    )
    args = parser.parse_args()
    result = verify(
        args.report,
        require_local_runtime=args.require_local_runtime,
        original_calibration=args.original_calibration,
        local_runtime_executable=args.local_runtime_executable,
    )
    print(yaml_io.dumps(result, sort_keys=True))
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
