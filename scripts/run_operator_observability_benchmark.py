#!/usr/bin/env python3
"""Run or replay the operator-observability mechanism benchmark.

The default preset executes the complete evaluator-controlled study.  The
``quick`` and ``smoke`` presets reduce the number of held-out families and
Monte Carlo repetitions for development only; they are not publication
artifacts.  Retained output is always created atomically and never overwritten.

Replay requires the HMAC integrity key as raw bytes in a separate file.  A
caller-supplied generation key may be held privately, but the built-in default
key is public and provides reproducibility integrity only.  HMAC never
establishes evaluator identity or public non-repudiation; the semantic rerun is
the public-reproducibility check.  The key file is deliberately not inferred
from or written beside the report.  Its bytes are consumed exactly, including
any trailing newline.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SIMULATION_ROOT = ROOT / "python" / "simulation"
for _path in (SIMULATION_ROOT, ROOT / "python"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from metaclaw_core import yaml_io  # noqa: E402

from scientific_compiler.operator_observability_benchmark import (  # noqa: E402
    OperatorBenchmarkConfig,
    OperatorObservabilityBenchmarkError,
    replay_operator_observability_benchmark,
    run_operator_observability_benchmark,
    write_operator_observability_benchmark,
)


class OperatorBenchmarkCliError(ValueError):
    """Raised for an invalid command-line artifact or key contract."""


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the sparse operator-derived observability study, or "
            "semantically replay a retained integrity-tagged report."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preset",
        choices=("full", "quick", "smoke"),
        help="study size (default: full)",
    )
    mode.add_argument(
        "--quick",
        action="store_true",
        help="alias for --preset quick",
    )
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="alias for --preset smoke",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="atomically retain a new report; an existing path is refused",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        metavar="REPORT.yaml",
        help="verify and semantically rerun an existing report instead of generating one",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        help=(
            "raw HMAC integrity-key bytes; required for replay and optional "
            "for generation (the built-in generation key is public)"
        ),
    )
    parser.add_argument(
        "--key-id",
        help=(
            "HMAC integrity key ID for generation, or an expected integrity "
            "key ID for replay; generation requires --key-file when this is set"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="override the preset's maximum parallel worker count",
    )
    return parser.parse_args(argv)


def _preset_name(args: argparse.Namespace) -> str:
    if args.quick:
        return "quick"
    if args.smoke:
        return "smoke"
    return args.preset or "full"


def _configuration(preset: str) -> OperatorBenchmarkConfig:
    """Return a named, deterministic study configuration."""

    if preset == "full":
        return OperatorBenchmarkConfig()
    if preset == "quick":
        return OperatorBenchmarkConfig(
            development_seeds=(17, 29),
            evaluation_seeds=(73, 89),
            grid_sizes=(9, 13),
            angular_frequencies=(0.42, 0.58, 0.74),
            perturbation_scales=(0.03, 0.08),
            noise_std_scales=(1.0, 2.0),
            monte_carlo_repetitions=24,
            maximum_parallel_workers=2,
        )
    if preset == "smoke":
        return OperatorBenchmarkConfig(
            development_seeds=(17,),
            evaluation_seeds=(73,),
            grid_sizes=(9,),
            angular_frequencies=(0.42, 0.58, 0.74),
            perturbation_scales=(0.08,),
            noise_std_scales=(1.0,),
            monte_carlo_repetitions=16,
            maximum_parallel_workers=1,
        )
    raise OperatorBenchmarkCliError(f"unknown preset: {preset}")


def _read_key_file(path: Path) -> bytes:
    try:
        key = path.read_bytes()
    except OSError as exc:
        raise OperatorBenchmarkCliError(
            f"could not read HMAC integrity key file {path}: {exc}"
        ) from exc
    if len(key) < 32:
        raise OperatorBenchmarkCliError(
            "HMAC integrity key file must contain at least 32 raw bytes"
        )
    return key


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise OperatorBenchmarkCliError(
                f"report YAML contains duplicate object key: {key!r}"
            )
        result[key] = value
    return result


def _read_report(path: Path) -> Mapping[str, Any]:
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise OperatorBenchmarkCliError('Current replay requires a YAML report; retained originals are inspection-only')
    try:
        value = yaml_io.loads(path.read_text(encoding="utf-8"), max_bytes=64 * 1024 * 1024)
    except OSError as exc:
        raise OperatorBenchmarkCliError(f"could not read report {path}: {exc}") from exc
    except (UnicodeDecodeError, ValueError) as exc:
        raise OperatorBenchmarkCliError(
            f"report is not valid UTF-8 YAML: {path}"
        ) from exc
    if not isinstance(value, Mapping):
        raise OperatorBenchmarkCliError("report YAML must be an object")
    return value


def _report_key_id(report: Mapping[str, Any]) -> str:
    attestation = report.get("evaluator_attestation")
    if not isinstance(attestation, Mapping):
        raise OperatorBenchmarkCliError("report HMAC integrity tag is missing")
    key_id = attestation.get("evaluator_key_id")
    if not isinstance(key_id, str) or not key_id:
        raise OperatorBenchmarkCliError("report HMAC integrity key ID is invalid")
    return key_id


def _render(value: Any, *, pretty: bool = False) -> str:
    return (
        yaml_io.dumps(value, sort_keys=True, max_bytes=64 * 1024 * 1024)
        + "\n"
    )


def _run_generation(args: argparse.Namespace) -> int:
    if args.output is not None and args.output.exists():
        raise OperatorBenchmarkCliError(
            f"refusing to overwrite existing report: {args.output}"
        )
    if args.key_id is not None and args.key_file is None:
        raise OperatorBenchmarkCliError("--key-id for generation requires --key-file")
    config = _configuration(_preset_name(args))
    if args.workers is not None:
        if args.workers < 1:
            raise OperatorBenchmarkCliError("--workers must be positive")
        config = replace(config, maximum_parallel_workers=args.workers)
    if args.key_file is not None:
        config = replace(
            config,
            evaluator_signing_key=_read_key_file(args.key_file),
            evaluator_key_id=args.key_id or config.evaluator_key_id,
        )

    if args.output is None:
        report = run_operator_observability_benchmark(config)
        sys.stdout.write(_render(report, pretty=True))
        return 0

    report = write_operator_observability_benchmark(args.output, config)
    sys.stdout.write(
        _render(
            {
                "mode": "generate",
                "preset": _preset_name(args),
                "output": str(args.output.resolve()),
                "report_sha256": report["report_sha256"],
                "deterministic_results_sha256": report["deterministic_results_sha256"],
                "performance_claim_authorized": report["claims"][
                    "performance_claim_authorized"
                ],
            }
        )
    )
    return 0


def _run_replay(args: argparse.Namespace) -> int:
    if args.output is not None:
        raise OperatorBenchmarkCliError("--output cannot be combined with --replay")
    if args.key_file is None:
        raise OperatorBenchmarkCliError("--replay requires --key-file")
    if args.preset is not None or args.quick or args.smoke:
        raise OperatorBenchmarkCliError("a preset cannot be combined with --replay")
    if args.workers is not None:
        raise OperatorBenchmarkCliError("--workers cannot be combined with --replay")

    report = _read_report(args.replay)
    report_key_id = _report_key_id(report)
    if args.key_id is not None and args.key_id != report_key_id:
        raise OperatorBenchmarkCliError(
            f"report key ID {report_key_id!r} does not match --key-id {args.key_id!r}"
        )
    result = replay_operator_observability_benchmark(
        report,
        trusted_evaluator_keys={report_key_id: _read_key_file(args.key_file)},
    )
    sys.stdout.write(
        _render(
            {
                "mode": "replay",
                "input": str(args.replay.resolve()),
                **result,
            }
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.replay is not None:
            return _run_replay(args)
        return _run_generation(args)
    except (
        FileExistsError,
        OperatorBenchmarkCliError,
        OperatorObservabilityBenchmarkError,
    ) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
