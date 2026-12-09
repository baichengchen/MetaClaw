"""Replay the observability certificate on retained native openEMS traces.

This is a local mechanism calibration.  The fixed HMAC key makes the artifact
deterministically replayable; it is not an independent evaluator trust root.
"""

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


SCHEMA = "metaclaw.observability-native-certificate-calibration/2.0"
KEY_ID = "local-native-calibration"
KEY = b"metaclaw-native-observability-calibration-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(array_path: Path) -> dict[str, object]:
    array_path = array_path.resolve(strict=True)
    with np.load(array_path) as data:
        frequencies = np.asarray(data["frequencies_hz"], dtype=float)
        clean = np.asarray(data["s21"], dtype=np.complex128)
        fault_arrays = {
            "reference_plane_shift": np.asarray(
                data["reference_plane_shift_s21"], dtype=np.complex128
            ),
            "phasor_conjugation": np.asarray(
                data["phasor_conjugation_s21"], dtype=np.complex128
            ),
            "reversed_orientation": np.asarray(
                data["reversed_orientation_s21"], dtype=np.complex128
            ),
        }
    if frequencies.ndim != 1 or clean.shape != frequencies.shape:
        raise ValueError("invalid native trace shape")
    if any(values.shape != clean.shape for values in fault_arrays.values()):
        raise ValueError("fault trace shape mismatch")

    stacked = np.stack((clean, *fault_arrays.values()))
    scale = float(np.median(np.abs(clean)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid native trace scale")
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
    maximum_margin_index = int(np.argmax(separations))
    candidate_indices = sorted(
        set(
            np.linspace(0, frequencies.size - 1, 7, dtype=int).tolist()
            + [maximum_margin_index]
        )
    )
    if len(candidate_indices) > 8:
        raise AssertionError("candidate construction exceeded exact-search cap")

    probe_variance = (0.05 * scale) ** 2
    probes = [
        PhysicalProbe(f"frequency_{index:03d}", 1.0, probe_variance)
        for index in candidate_indices
    ]
    reference = {
        f"frequency_{index:03d}": clean[index] for index in candidate_indices
    }
    faults = {
        fault_id: {
            f"frequency_{index:03d}": values[index]
            for index in candidate_indices
        }
        for fault_id, values in fault_arrays.items()
    }
    certificate = compile_observability_certificate(
        probes,
        reference,
        faults,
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

    artifact_sha256 = _sha256_file(array_path)
    selected_probe_ids = certificate["selection"]["selected_probe_ids"]
    classifications = []
    for expected_hypothesis_id, values in (
        ("clean", clean),
        *fault_arrays.items(),
    ):
        observations = {
            probe_id: values[int(probe_id.rsplit("_", 1)[1])]
            for probe_id in selected_probe_ids
        }
        evidence = build_observation_evidence(
            certificate,
            observations,
            evaluator_key_id=KEY_ID,
            evaluator_signing_key=KEY,
            solver="openems",
            solver_version="v0.37.0-rc1",
            artifact_sha256=artifact_sha256,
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
        classifications.append(
            {
                "expected_hypothesis_id": expected_hypothesis_id,
                "terminal": classification["terminal"],
                "classified_hypothesis_id": classification.get(
                    "classified_hypothesis_id"
                ),
                "correct": classification.get("classified_hypothesis_id")
                == expected_hypothesis_id,
                "semantic_replay_valid": replay["valid"],
            }
        )

    return {
        "schema": SCHEMA,
        "evidence_class": "native_trace_with_evaluator_postprocessing_mutations",
        "independent_evaluator_attestation": False,
        "performance_claim_authorized": False,
        "selection_cost_interpretation": (
            "abstract_scalar_readout_count_from_one_broadband_solver_run"
        ),
        "solver_run_reduction_factor": 1.0,
        "optimization_time_reduction_claimed": False,
        "native_array_sha256": artifact_sha256,
        "candidate_frequency_count": len(candidate_indices),
        "candidate_frequencies_hz": [
            float(frequencies[index]) for index in candidate_indices
        ],
        "certificate_terminal": certificate["terminal"],
        "certificate_report_sha256": certificate["report_sha256"],
        "certificate_replay_valid": certificate_replay["valid"],
        "selection": certificate["selection"],
        "metrics": {
            "minimum_pairwise_separation": certificate["metrics"][
                "minimum_pairwise_separation"
            ],
            "minimum_restricted_singular_value": certificate["metrics"][
                "minimum_restricted_singular_value"
            ],
            "certified_threshold_margin": certificate["metrics"][
                "certified_threshold_margin"
            ],
        },
        "classifications": classifications,
        "exact_classification_accuracy": float(
            np.mean([row["correct"] for row in classifications])
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("array", type=Path)
    args = parser.parse_args()
    report = evaluate(args.array)
    print(yaml_io.dumps(report, sort_keys=True))
    valid = (
        report["certificate_terminal"] == "certified"
        and report["certificate_replay_valid"]
        and report["exact_classification_accuracy"] == 1.0
        and all(
            row["semantic_replay_valid"] for row in report["classifications"]
        )
    )
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
