"""Evaluate one frozen observability certificate across native openEMS reruns."""

from __future__ import annotations

import argparse
import hashlib
try:
    from scripts import yaml_data as yaml_io
except ImportError:
    import yaml_data as yaml_io
from pathlib import Path

import numpy as np

from scientific_compiler.observability_certified import (
    PhysicalProbe,
    build_observation_evidence,
    classify_observation,
    compile_observability_certificate,
    replay_observation_classification,
    replay_observability_report,
)


SCHEMA = "metaclaw.observability-native-repeatability/2.0"
KEY_ID = "local-native-repeatability-calibration"
KEY = b"metaclaw-native-repeatability-calibration-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path.resolve(strict=True), allow_pickle=False) as data:
        return {name: np.asarray(data[name]) for name in data.files}


def _fault_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "reference_plane_shift": arrays["reference_plane_shift_s21"],
        "phasor_conjugation": arrays["phasor_conjugation_s21"],
        "reversed_orientation": arrays["reversed_orientation_s21"],
    }


def evaluate(base_path: Path, repeat_paths: list[Path]) -> dict[str, object]:
    paths = [base_path.resolve(strict=True)] + [
        path.resolve(strict=True) for path in repeat_paths
    ]
    runs = [_load(path) for path in paths]
    base = runs[0]
    frequencies = np.asarray(base["frequencies_hz"], dtype=float)
    clean = np.asarray(base["s21"], dtype=np.complex128)
    faults = _fault_arrays(base)
    for run in runs[1:]:
        if not np.array_equal(run["frequencies_hz"], frequencies):
            raise ValueError("native rerun frequency grids differ")

    stacked = np.stack((clean, *faults.values()))
    scale = float(np.median(np.abs(clean)))
    separations = []
    for index in range(frequencies.size):
        values = stacked[:, index]
        separations.append(
            min(
                abs(values[left] - values[right]) / scale
                for left in range(stacked.shape[0])
                for right in range(left + 1, stacked.shape[0])
            )
        )
    maximum_margin_index = int(np.argmax(separations))
    candidate_indices = sorted(
        set(
            np.linspace(0, frequencies.size - 1, 7, dtype=int).tolist()
            + [maximum_margin_index]
        )
    )
    probes = [
        PhysicalProbe(
            f"frequency_{index:03d}", 1.0, (0.05 * scale) ** 2
        )
        for index in candidate_indices
    ]
    reference = {
        f"frequency_{index:03d}": clean[index] for index in candidate_indices
    }
    fault_responses = {
        fault_id: {
            f"frequency_{index:03d}": values[index]
            for index in candidate_indices
        }
        for fault_id, values in faults.items()
    }
    certificate = compile_observability_certificate(
        probes,
        reference,
        fault_responses,
        minimum_pairwise_separation=5.0,
        minimum_sparse_singular_value=5.0,
        maximum_fault_sparsity=1,
        evaluator_key_id=KEY_ID,
        evaluator_signing_key=KEY,
        exact_probe_limit=8,
    )
    certificate_replay = replay_observability_report(
        certificate, trusted_evaluator_keys={KEY_ID: KEY}
    )
    selected = certificate["selection"]["selected_probe_ids"]

    classification_rows = []
    for run_index, (path, arrays) in enumerate(zip(paths, runs)):
        run_faults = _fault_arrays(arrays)
        for expected, values in (
            ("clean", arrays["s21"]),
            *run_faults.items(),
        ):
            observed = {
                probe_id: values[int(probe_id.rsplit("_", 1)[1])]
                for probe_id in selected
            }
            evidence = build_observation_evidence(
                certificate,
                observed,
                evaluator_key_id=KEY_ID,
                evaluator_signing_key=KEY,
                solver="openems",
                solver_version="v0.37.0-rc1",
                artifact_sha256=_sha256(path),
            )
            classification = classify_observation(
                certificate,
                evidence,
                trusted_evaluator_keys={KEY_ID: KEY},
                maximum_whitened_residual=3.0,
                minimum_runner_up_margin=3.0,
            )
            replay = replay_observation_classification(
                classification,
                certificate,
                evidence,
                trusted_evaluator_keys={KEY_ID: KEY},
            )
            classified = classification.get("classified_hypothesis_id")
            classification_rows.append(
                {
                    "run_index": run_index,
                    "expected_hypothesis_id": expected,
                    "classified_hypothesis_id": classified,
                    "terminal": classification["terminal"],
                    "correct": classified == expected,
                    "semantic_replay_valid": replay["valid"],
                }
            )

    pairwise_drift = []
    for left in range(len(runs)):
        for right in range(left + 1, len(runs)):
            row: dict[str, object] = {"left_run": left, "right_run": right}
            for quantity in ("s11", "s21"):
                left_values = np.asarray(runs[left][quantity], dtype=np.complex128)
                right_values = np.asarray(runs[right][quantity], dtype=np.complex128)
                row[f"{quantity}_maximum_absolute_difference"] = float(
                    np.max(np.abs(left_values - right_values))
                )
                row[f"{quantity}_relative_l2_difference"] = float(
                    np.linalg.norm(left_values - right_values)
                    / np.linalg.norm(left_values)
                )
            pairwise_drift.append(row)

    run_summaries = []
    for index, (path, arrays) in enumerate(zip(paths, runs)):
        run_stacked = np.stack(
            (arrays["s21"], *_fault_arrays(arrays).values())
        )
        run_scale = float(np.median(np.abs(arrays["s21"])))
        run_separations = []
        for frequency_index in range(frequencies.size):
            values = run_stacked[:, frequency_index]
            run_separations.append(
                min(
                    abs(values[left] - values[right]) / run_scale
                    for left in range(run_stacked.shape[0])
                    for right in range(left + 1, run_stacked.shape[0])
                )
            )
        best = int(np.argmax(run_separations))
        run_summaries.append(
            {
                "run_index": index,
                "array_sha256": _sha256(path),
                "maximum_margin_frequency_hz": float(frequencies[best]),
                "maximum_margin_minimum_pairwise_separation": float(
                    run_separations[best]
                ),
            }
        )

    return {
        "schema": SCHEMA,
        "evidence_class": "three_local_openems_reruns_with_fixed_base_certificate",
        "independent_evaluator_attestation": False,
        "performance_claim_authorized": False,
        "solver_run_reduction_factor": 1.0,
        "certificate_compiled_once_from_run_index": 0,
        "certificate_report_sha256": certificate["report_sha256"],
        "certificate_replay_valid": certificate_replay["valid"],
        "selected_probe_ids": selected,
        "run_summaries": run_summaries,
        "pairwise_drift": pairwise_drift,
        "classifications": classification_rows,
        "exact_classification_accuracy": float(
            np.mean([row["correct"] for row in classification_rows])
        ),
        "all_classification_replays_valid": all(
            row["semantic_replay_valid"] for row in classification_rows
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("repeats", type=Path, nargs="+")
    args = parser.parse_args()
    report = evaluate(args.base, list(args.repeats))
    print(yaml_io.dumps(report, sort_keys=True))
    valid = (
        report["certificate_replay_valid"]
        and report["exact_classification_accuracy"] == 1.0
        and report["all_classification_replays_valid"]
    )
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
