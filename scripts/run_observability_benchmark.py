#!/usr/bin/env python3
"""Run the deterministic semantic-observability benchmark.

This command runs only the evaluator-owned synthetic experiment.  It does not
load or merge the separate native openEMS calibration artifacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "python"
SIMULATION_ROOT = ROOT / "python" / "simulation"
for _path in (SIMULATION_ROOT, PYTHON_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from metaclaw_core import yaml_io  # noqa: E402

from scientific_compiler.observability_benchmark import (  # noqa: E402
    ObservabilityBenchmarkConfig,
    _canonicalize,
    run_observability_benchmark,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic evaluator-owned observability results for "
            "complex two-port semantic faults."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write YAML to this path instead of standard output",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run a reduced deterministic robustness grid for CI/smoke use",
    )
    parser.add_argument(
        "--no-sweeps",
        action="store_true",
        help="run only the base scenario",
    )
    return parser.parse_args()


def _configuration(args: argparse.Namespace) -> ObservabilityBenchmarkConfig:
    if not args.quick:
        return ObservabilityBenchmarkConfig(
            include_robustness_sweeps=not args.no_sweeps
        )
    return ObservabilityBenchmarkConfig(
        development_family_seeds=(101, 211),
        evaluation_family_seeds=(509, 601),
        normalized_frequencies=(0.80, 0.86, 0.92, 1.00, 1.08, 1.14, 1.20),
        samples_per_hypothesis=1,
        compiler_candidate_limit=8,
        random_baseline_repetitions=2,
        noise_sweep=(1.0, 2.0),
        fault_magnitude_sweep=(0.5, 1.0),
        discretization_sweep=(1.0, 2.0),
        simultaneous_fault_sweep=(1, 2),
        probe_budget_sweep=(6.0, 12.0),
        include_robustness_sweeps=not args.no_sweeps,
    )


def main() -> int:
    args = _parse_args()
    if args.output is not None and (args.output.suffix.lower() not in {'.yaml','.yml'} or args.output.exists()):
        raise ValueError('Current report requires a new YAML path')
    report = run_observability_benchmark(_configuration(args))
    rendered = yaml_io.dumps(_canonicalize(report), sort_keys=True, max_bytes=64 * 1024 * 1024) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        yaml_io.write_yaml(args.output, _canonicalize(report), sort_keys=True, max_bytes=64*1024*1024)
        sys.stdout.write(
            yaml_io.dumps({
                    "evidence_class": report["evidence_class"],
                    "output": str(args.output.resolve()),
                    "result_sha256": report["result_sha256"],
                    "scenario_count": len(report["scenario_results"]),
                }, sort_keys=True, max_bytes=64 * 1024 * 1024)
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
