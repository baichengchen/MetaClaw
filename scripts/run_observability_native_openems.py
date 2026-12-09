"""Run a retained openEMS waveguide calibration for semantic observability.

The native solver produces the underlying complex S-parameter trace.  The
semantic faults in this calibration are evaluator-owned post-processing
mutations of that trace; they are not claimed as independent native models.
"""

from __future__ import annotations

import argparse
import hashlib
try:
    from scripts import yaml_data as yaml_io
except ImportError:
    import yaml_data as yaml_io
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import C0


SCHEMA = "metaclaw.observability-native-openems-calibration/5.0"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    """Legacy name for current create-only YAML storage."""
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current calibration reports require YAML')
    yaml_io.write_yaml(path, value, sort_keys=True)


def _fault_metrics(reference: np.ndarray, mutated: np.ndarray) -> dict[str, float]:
    phase_difference = np.unwrap(np.angle(mutated / reference))
    return {
        "maximum_magnitude_change": float(
            np.max(np.abs(np.abs(mutated) - np.abs(reference)))
        ),
        "relative_complex_l2": float(
            np.linalg.norm(mutated - reference) / np.linalg.norm(reference)
        ),
        "minimum_absolute_phase_change_rad": float(
            np.min(np.abs(phase_difference))
        ),
        "maximum_absolute_phase_change_rad": float(
            np.max(np.abs(phase_difference))
        ),
    }


def _probe_calibration(
    frequencies: np.ndarray,
    clean: np.ndarray,
    shifted: np.ndarray,
    conjugated: np.ndarray,
    reversed_orientation: np.ndarray,
) -> dict[str, object]:
    class_names = (
        "clean",
        "reference_plane_shift",
        "phasor_conjugation",
        "reversed_orientation",
    )
    prototypes = np.stack((clean, shifted, conjugated, reversed_orientation))
    scale = float(np.median(np.abs(clean)))
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("native S21 scale is invalid")
    minimum_pairwise_separation = []
    for frequency_index in range(frequencies.size):
        values = prototypes[:, frequency_index]
        distances = [
            abs(values[left] - values[right]) / scale
            for left in range(len(class_names))
            for right in range(left + 1, len(class_names))
        ]
        minimum_pairwise_separation.append(min(distances))
    best_index = int(np.argmax(minimum_pairwise_separation))
    best_prototypes = prototypes[:, best_index]

    # Evaluator-only Monte Carlo: this tests measurement-noise sensitivity of
    # the selected complex witness, not independent solver generalization.
    seed = 20_260_814
    trials_per_class = 10_000
    robustness = []
    random = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(class_names)), trials_per_class)
    repeated = np.repeat(best_prototypes, trials_per_class)
    for relative_sigma in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        noise = (
            random.normal(size=labels.size)
            + 1j * random.normal(size=labels.size)
        ) * (relative_sigma * scale / math.sqrt(2.0))
        observations = repeated + noise
        predictions = np.argmin(
            np.abs(observations[:, None] - best_prototypes[None, :]), axis=1
        )
        robustness.append(
            {
                "relative_complex_noise_sigma": relative_sigma,
                "exact_localization_accuracy": float(
                    np.mean(predictions == labels)
                ),
            }
        )

    magnitude_spread = float(
        np.max(
            np.abs(
                np.abs(prototypes)[:, None, :]
                - np.abs(prototypes)[None, :, :]
            )
        )
    )
    return {
        "class_names": list(class_names),
        "selected_frequency_index": best_index,
        "selected_frequency_hz": float(frequencies[best_index]),
        "selected_scalar_readout_count": 1,
        "exhaustive_scalar_readout_count": int(frequencies.size),
        "readout_reduction_factor": int(frequencies.size),
        "solver_execution_accounting": {
            "broadband_solver_run_count": 1,
            "solver_run_reduction_factor": 1.0,
            "frequency_samples_are_batched_by_one_fdtd_run": True,
            "optimization_time_reduction_claimed": False,
        },
        "minimum_pairwise_complex_separation_over_median_s21": float(
            minimum_pairwise_separation[best_index]
        ),
        "magnitude_only": {
            "maximum_pairwise_magnitude_spread": magnitude_spread,
            "indistinguishable_class_count_at_1e_12_tolerance": len(class_names),
            "balanced_four_class_accuracy_ceiling": 1.0 / len(class_names),
            "fault_recall_when_ties_abstain_as_clean": 0.0,
        },
        "complex_probe_noise_robustness": {
            "seed": seed,
            "trials_per_class": trials_per_class,
            "results": robustness,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frequency-points", type=int, default=201)
    return parser


def main() -> int:
    args = _parser().parse_args()
    runtime_root = args.runtime_root.resolve(strict=True)
    executable = (runtime_root / "openEMS.exe").resolve(strict=True)
    if args.threads < 1 or args.frequency_points < 21:
        raise ValueError("threads must be positive and at least 21 frequencies are required")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    simulation_dir = output_dir / "native-run"

    unit = 1e-6
    width = 10_700.0
    height = 4_300.0
    length = 50_000.0
    start_frequency = 20e9
    center_frequency = 24e9
    stop_frequency = 26e9
    mesh_resolution = (C0 / center_frequency / unit) / 30.0

    fdtd = openEMS(NrTS=10_000)
    fdtd.SetGaussExcite(
        0.5 * (start_frequency + stop_frequency),
        0.5 * (stop_frequency - start_frequency),
    )
    fdtd.SetBoundaryCond([0, 0, 0, 0, 3, 3])
    structure = ContinuousStructure()
    fdtd.SetCSX(structure)
    mesh = structure.GetGrid()
    mesh.SetDeltaUnit(unit)
    mesh.AddLine("x", [0, width])
    mesh.AddLine("y", [0, height])
    mesh.AddLine("z", [0, length])

    ports = []
    start = [0, 0, 10 * mesh_resolution]
    stop = [width, height, 15 * mesh_resolution]
    mesh.AddLine("z", [start[2], stop[2]])
    ports.append(
        fdtd.AddRectWaveGuidePort(
            0,
            start,
            stop,
            "z",
            width * unit,
            height * unit,
            "TE10",
            1,
        )
    )
    start = [0, 0, length - 10 * mesh_resolution]
    stop = [width, height, length - 15 * mesh_resolution]
    mesh.AddLine("z", [start[2], stop[2]])
    ports.append(
        fdtd.AddRectWaveGuidePort(
            1,
            start,
            stop,
            "z",
            width * unit,
            height * unit,
            "TE10",
        )
    )
    mesh.SmoothMeshLines("all", mesh_resolution, ratio=1.4)

    started = time.time()
    fdtd.Run(str(simulation_dir), cleanup=True, numThreads=args.threads)
    elapsed = time.time() - started

    frequencies = np.linspace(
        start_frequency, stop_frequency, args.frequency_points, dtype=float
    )
    for port in ports:
        port.CalcPort(str(simulation_dir), frequencies)
    s11 = np.asarray(ports[0].uf_ref / ports[0].uf_inc, dtype=np.complex128)
    s21 = np.asarray(ports[1].uf_ref / ports[0].uf_inc, dtype=np.complex128)
    if not np.all(np.isfinite(s11)) or not np.all(np.isfinite(s21)):
        raise RuntimeError("native port post-processing produced non-finite values")

    # A reference-plane error is a semantic post-processing fault.  In a TE10
    # guide it changes phase while leaving magnitude invariant.
    cutoff = C0 / (2.0 * width * unit)
    beta = (2.0 * math.pi / C0) * np.sqrt(
        np.maximum(frequencies**2 - cutoff**2, 0.0)
    )
    reference_plane_shift_m = 0.002
    shifted_s21 = s21 * np.exp(-1j * beta * reference_plane_shift_m)
    conjugated_s21 = np.conjugate(s21)
    reversed_orientation_s21 = -s21

    array_path = output_dir / "native-sparameters.npz"
    np.savez_compressed(
        array_path,
        frequencies_hz=frequencies,
        s11=s11,
        s21=s21,
        reference_plane_shift_s21=shifted_s21,
        phasor_conjugation_s21=conjugated_s21,
        reversed_orientation_s21=reversed_orientation_s21,
    )

    raw_names = ("port_ut_0", "port_it_0", "port_ut_1", "port_it_1")
    raw_artifacts = []
    for name in raw_names:
        source = simulation_dir / name
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f"missing or unsafe native port artifact: {name}")
        retained = output_dir / name
        shutil.copyfile(source, retained)
        raw_artifacts.append(
            {
                "name": name,
                "sha256": _sha256_file(retained),
                "size_bytes": retained.stat().st_size,
            }
        )

    report_body = {
        "schema": SCHEMA,
        "solver_id": "openems",
        "native_execution": True,
        "semantic_faults_are_postprocessing_mutations": True,
        "performance_claim_authorized": False,
        "runtime": {
            "executable_path": str(executable),
            "executable_sha256": _sha256_file(executable),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "simulation": {
            "mode": "TE10",
            "width_m": width * unit,
            "height_m": height * unit,
            "length_m": length * unit,
            "frequency_start_hz": start_frequency,
            "frequency_stop_hz": stop_frequency,
            "frequency_points": args.frequency_points,
            "threads": args.threads,
            "wall_seconds": elapsed,
        },
        "fault_calibration": {
            "reference_plane_shift": {
                "shift_m": reference_plane_shift_m,
                **_fault_metrics(s21, shifted_s21),
            },
            "phasor_conjugation": _fault_metrics(s21, conjugated_s21),
            "reversed_orientation": _fault_metrics(
                s21, reversed_orientation_s21
            ),
        },
        "probe_calibration": _probe_calibration(
            frequencies,
            s21,
            shifted_s21,
            conjugated_s21,
            reversed_orientation_s21,
        ),
        "raw_artifacts": raw_artifacts,
        "array_artifact": {
            "name": array_path.name,
            "sha256": _sha256_file(array_path),
            "size_bytes": array_path.stat().st_size,
        },
        "source": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256_file(Path(__file__).resolve()),
        },
        "process": {
            "pid": os.getpid(),
            "argv": list(sys.argv),
        },
    }
    report_body["report_sha256"] = hashlib.sha256(
        yaml_io.dumps(report_body, sort_keys=True).encode("utf-8")
    ).hexdigest()
    _atomic_json(output_dir / "native-calibration-report.yaml", report_body)
    print(yaml_io.dumps(report_body, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
