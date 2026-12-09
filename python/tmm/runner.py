"""
Command-line bridge for MetaClaw's absorbed TMM backend.

The TypeScript control plane launches this file as a subprocess, streams the
log lines, and reads one length-prefixed UTF-8 YAML result frame.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from metaclaw_core.yaml_io import dumps, loads, YamlError
import math
import os
from pathlib import Path
from typing import Any, Dict
import uuid

import numpy as np

try:  # Package import.
    from .config import OptimizationConfig
    from .tmm_engine import TMMOptimizer
except ImportError:  # Direct-script compatibility for the subprocess entrypoint.
    from config import OptimizationConfig
    from tmm_engine import TMMOptimizer

MM_TO_M = 1e-3
RESULT_PREFIX = "__METACLAW_TMM_YAML_V1__:"
MAX_RESULT_BYTES = 16 * 1024 * 1024
MAX_OVERRIDE_BYTES = 16 * 1024
OUTCOME_SCHEMA = "metaclaw.simulation-outcome/v1"
RESULT_SCHEMA = "metaclaw.tmm-result/1.0"
ALLOWED_OVERRIDES = {
    "target_freq_ghz",
    "freq_start_ghz",
    "freq_stop_ghz",
    "freq_step_ghz",
    "max_iterations",
    "total_max_thickness_mm",
    "solver",
}


def _finite_override(overrides: Dict[str, str], key: str) -> float:
    try:
        value = float(overrides[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_overrides(config: OptimizationConfig, overrides: Dict[str, str]) -> None:
    """
    Apply a conservative set of CLI overrides.

    The intent layer passes generic key=value pairs, but TMM is config-heavy.
    To keep the first integration predictable, this bridge only applies
    well-defined global sweep/solver overrides here.
    """

    unknown = sorted(set(overrides) - ALLOWED_OVERRIDES)
    if unknown:
        raise ValueError("Unsupported TMM overrides: " + ", ".join(unknown))

    params = config.global_params
    if "freq_start_ghz" in overrides:
        params.freq_start = _finite_override(overrides, "freq_start_ghz") * 1e9
    if "freq_stop_ghz" in overrides:
        params.freq_stop = _finite_override(overrides, "freq_stop_ghz") * 1e9
    if "freq_step_ghz" in overrides:
        params.freq_step = _finite_override(overrides, "freq_step_ghz") * 1e9
    if "max_iterations" in overrides:
        raw_iterations = _finite_override(overrides, "max_iterations")
        if not raw_iterations.is_integer():
            raise ValueError("max_iterations must be an integer")
        params.max_iterations = int(raw_iterations)
    if "total_max_thickness_mm" in overrides:
        params.total_max_thickness = _finite_override(overrides, "total_max_thickness_mm") * MM_TO_M
    if "solver" in overrides:
        params.solver = str(overrides["solver"]).strip().lower()
    if "target_freq_ghz" in overrides:
        target_ghz = _finite_override(overrides, "target_freq_ghz")
        target_hz = target_ghz * 1e9
        frequencies = np.arange(params.freq_start, params.freq_stop + params.freq_step / 2, params.freq_step)
        if frequencies.size == 0 or target_hz < frequencies[0] or target_hz > frequencies[-1]:
            raise ValueError("target_freq_ghz must fall within the configured frequency sweep")
        params.target_freq_idx = int(np.argmin(np.abs(frequencies - target_hz)))
    config.validate()


def build_layer_results(config: OptimizationConfig, optimizer: TMMOptimizer, x_opt: np.ndarray):
    infill_all, thickness_all = optimizer._unpack_variables(x_opt)
    results = []
    for index, layer in enumerate(config.layers.layers):
        results.append(
            {
                "name": layer.name,
                "is_fixed": layer.is_fixed,
                "material_fill_fraction": float(infill_all[index]),
                "infill": float(infill_all[index]),
                "thickness_mm": float(thickness_all[index]) / MM_TO_M,
            }
        )
    return results


def parse_overrides(text: str) -> Dict[str, str]:
    try:
        overrides = loads(text, max_bytes=MAX_OVERRIDE_BYTES, max_depth=4, max_nodes=64)
    except (YamlError, UnicodeError) as exc:
        raise ValueError("Invalid bounded overrides YAML") from exc
    if not isinstance(overrides, dict):
        raise ValueError("overrides-yaml must decode to a mapping.")
    for key, value in overrides.items():
        if key not in ALLOWED_OVERRIDES or not isinstance(value, str) or len(value) > 128 or any(ord(ch) < 32 for ch in value):
            raise ValueError("TMM override keys and values must be approved bounded strings.")
    return overrides


def write_result(payload: Dict[str, Any], stream=None) -> None:
    encoded = dumps(payload, max_bytes=MAX_RESULT_BYTES).encode("utf-8")
    if stream is None:
        sys.stdout.flush()
        stream = sys.stdout.buffer
    stream.write((RESULT_PREFIX + str(len(encoded)) + "\n").encode("ascii"))
    stream.write(encoded)
    stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a TMM YAML configuration (legacy JSON flow inputs are readable).")
    parser.add_argument(
        "--overrides-yaml",
        default="{}",
        help="Optional bounded YAML mapping with string-valued intent-layer overrides.",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"TMM config not found: {config_path}")

    overrides = parse_overrides(args.overrides_yaml)

    config = OptimizationConfig.load_yaml(str(config_path))
    apply_overrides(config, overrides)

    print(f"Loaded TMM config: {config_path}")
    print(f"Running 1-D stratified transfer-matrix optimizer for {config.name}...")

    output_root = Path(__file__).resolve().parent / "results"
    output_root.mkdir(parents=True, exist_ok=True)
    run_folder = output_root / (
        Path(config_path).stem
        + "_"
        + np.datetime64("now", "ms").astype(str).replace(":", "").replace("-", "").replace(".", "")
        + "_"
        + uuid.uuid4().hex[:12]
    )
    run_folder.mkdir(parents=True, exist_ok=False)

    optimizer = TMMOptimizer(config, str(run_folder))

    def on_progress(iteration: int, max_iterations: int, cost: float) -> None:
        print(f"Iteration {iteration}/{max_iterations} cost={cost:.6f}")

    x_opt, fval = optimizer.optimize(progress_callback=on_progress)
    optimizer.save_results(x_opt, fval)
    s_params = optimizer.compute_s_parameters(x_opt)
    optimize_warning = getattr(optimizer, "last_optimize_warning", None)

    frequencies = np.asarray(s_params["frequencies"], dtype=float)
    traces = {name: np.asarray(s_params[name], dtype=complex) for name in ("S11", "S21", "S12", "S22")}
    if frequencies.ndim != 1 or frequencies.size == 0 or not np.all(np.isfinite(frequencies)):
        raise FloatingPointError("TMM frequency trace is empty or non-finite")
    for name, trace in traces.items():
        if trace.shape != frequencies.shape or not np.all(np.isfinite(trace)):
            raise FloatingPointError(f"TMM {name} trace is incomplete or non-finite")

    artifact_paths = sorted(path for path in run_folder.iterdir() if path.is_file())
    artifacts = [
        {
            "name": path.name,
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in artifact_paths
    ]
    optimizer_converged = optimize_warning is None
    outcome_contract: Dict[str, Any]
    if optimizer_converged:
        outcome_contract = {
            "schema": OUTCOME_SCHEMA,
            "phase": "terminal",
            "status": "scientific_success",
            "terminal": True,
            "operation_completed": True,
            "scientific_success": True,
        }
    else:
        outcome_contract = {
            "schema": OUTCOME_SCHEMA,
            "phase": "terminal",
            "status": "evidence_only",
            "terminal": True,
            "operation_completed": True,
            "scientific_success": False,
            "evidence_scope": "nonconverged_1d_tmm_candidate_only",
        }

    payload: Dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "success": optimizer_converged,
        "engine": "tmm",
        "stage": "scientific_success" if optimizer_converged else "nonconverged_candidate_retained",
        "executionMode": "reduced_order_transfer_matrix",
        "operationCompleted": True,
        "scientificSuccess": optimizer_converged,
        "solverExecutionVerified": True,
        "resultSemanticsVerified": True,
        "optimizerConverged": optimizer_converged,
        "outcomeContract": outcome_contract,
        "scientificScope": (
            "One-dimensional stratified, linear, homogeneous effective-medium transfer-matrix "
            "model using material fill fraction with reviewed parallel/series dielectric mixing "
            "and neutral calibration factors; not a 3-D full-wave solver."
        ),
        "configPath": str(config_path),
        "configSha256": _sha256_file(config_path),
        "outputDir": str(run_folder),
        "targetFrequencyGHz": float(s_params["frequencies"][config.global_params.target_freq_idx] / 1e9)
        if len(s_params["frequencies"]) > config.global_params.target_freq_idx
        else None,
        "layerResults": build_layer_results(config, optimizer, x_opt),
        "plotData": {
            "frequencies": (frequencies / 1e9).tolist(),
            "S11_dB": (20 * np.log10(np.abs(traces["S11"]) + 1e-30)).tolist(),
            "S21_dB": (20 * np.log10(np.abs(traces["S21"]) + 1e-30)).tolist(),
            "S12_dB": (20 * np.log10(np.abs(traces["S12"]) + 1e-30)).tolist(),
            "S22_dB": (20 * np.log10(np.abs(traces["S22"]) + 1e-30)).tolist(),
        },
        "artifacts": artifacts,
    }
    if optimize_warning:
        payload["warning"] = str(optimize_warning)
        print(f"WARNING: {optimize_warning}")
    print(
        ("Optimization converged" if optimizer_converged else "Non-converged candidate retained")
        + f" with cost={fval:.6f}"
    )
    write_result(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
