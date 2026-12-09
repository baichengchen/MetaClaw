#!/usr/bin/env python3
"""Generate or semantically replay the fixed uniform-remainder study.

Generation always uses the complete frozen study configuration and requires an
explicit output path.  The underlying writer atomically publishes a new file
and refuses every overwrite.  Replay requires raw HMAC key bytes from a
separate file; key bytes are consumed exactly, including trailing newlines.

The built-in generation key is public and provides reproducibility integrity
only.  It does not authenticate an evaluator, prove nonrepudiation, or provide
independent scientific attestation.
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

from scientific_compiler.uniform_remainder_benchmark import (  # noqa: E402
    UniformRemainderBenchmarkConfig,
    UniformRemainderBenchmarkError,
    replay_uniform_remainder_benchmark,
    write_uniform_remainder_benchmark,
)


class UniformRemainderBenchmarkCliError(ValueError):
    """Raised for an invalid command-line artifact or key contract."""


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--output",
        type=Path,
        metavar="REPORT.yaml",
        help="atomically retain the complete fixed study at a new path",
    )
    mode.add_argument(
        "--replay",
        type=Path,
        metavar="REPORT.yaml",
        help="verify and fully recompute an existing retained report",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        help=(
            "raw HMAC key bytes; required for replay and optional for generation "
            "(generation otherwise uses the public reproducibility key)"
        ),
    )
    parser.add_argument(
        "--key-id",
        help=(
            "key ID for externally keyed generation, or expected report key ID "
            "for replay; generation requires --key-file when this is set"
        ),
    )
    return parser.parse_args(argv)


def _read_key_file(path: Path) -> bytes:
    try:
        key = path.read_bytes()
    except OSError as error:
        raise UniformRemainderBenchmarkCliError(
            f"could not read HMAC key file {path}: {error}"
        ) from error
    if len(key) < 32:
        raise UniformRemainderBenchmarkCliError(
            "HMAC key file must contain at least 32 raw bytes"
        )
    return key


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise UniformRemainderBenchmarkCliError(
                f"report YAML contains duplicate object key: {key!r}"
            )
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise UniformRemainderBenchmarkCliError(
        f"report YAML contains forbidden non-finite token: {value}"
    )


def _read_report(path: Path) -> Mapping[str, Any]:
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise UniformRemainderBenchmarkCliError('Current replay requires a YAML report; retained originals are inspection-only')
    try:
        value = yaml_io.loads(path.read_text(encoding="utf-8"), max_bytes=64 * 1024 * 1024)
    except UniformRemainderBenchmarkCliError:
        raise
    except OSError as error:
        raise UniformRemainderBenchmarkCliError(
            f"could not read report {path}: {error}"
        ) from error
    except (UnicodeDecodeError, ValueError) as error:
        raise UniformRemainderBenchmarkCliError(
            f"report is not valid UTF-8 YAML: {path}"
        ) from error
    if not isinstance(value, Mapping):
        raise UniformRemainderBenchmarkCliError("report YAML must be an object")
    return value


def _report_key_id(report: Mapping[str, Any]) -> str:
    envelope = report.get("integrity_envelope")
    if not isinstance(envelope, Mapping):
        raise UniformRemainderBenchmarkCliError("report integrity envelope is missing")
    key_id = envelope.get("evaluator_key_id")
    if not isinstance(key_id, str) or not key_id:
        raise UniformRemainderBenchmarkCliError("report HMAC key ID is invalid")
    definition = report.get("benchmark_definition")
    if (
        not isinstance(definition, Mapping)
        or definition.get("evaluator_key_id") != key_id
    ):
        raise UniformRemainderBenchmarkCliError(
            "report integrity-envelope and benchmark key IDs disagree"
        )
    return key_id


def _render(value: Any) -> str:
    return (
        yaml_io.dumps(value, sort_keys=True, max_bytes=64 * 1024 * 1024)
        + "\n"
    )


def _run_generation(args: argparse.Namespace) -> int:
    if args.output is None:
        raise UniformRemainderBenchmarkCliError(
            "generation requires an explicit --output path"
        )
    if args.output.exists():
        raise UniformRemainderBenchmarkCliError(
            f"refusing to overwrite existing report: {args.output}"
        )
    if args.key_id is not None and args.key_file is None:
        raise UniformRemainderBenchmarkCliError(
            "--key-id for generation requires --key-file"
        )
    if args.key_file is not None and args.key_id is None:
        raise UniformRemainderBenchmarkCliError(
            "externally keyed generation requires an explicit --key-id"
        )
    config = UniformRemainderBenchmarkConfig()
    if args.key_file is not None:
        config = replace(
            config,
            evaluator_integrity_key=_read_key_file(args.key_file),
            evaluator_key_id=args.key_id or config.evaluator_key_id,
        )
    report = write_uniform_remainder_benchmark(args.output, config)
    sys.stdout.write(
        _render(
            {
                "mode": "generate",
                "configuration": "fixed_full",
                "output": str(args.output.resolve()),
                "report_sha256": report["report_sha256"],
                "deterministic_results_sha256": report["deterministic_results_sha256"],
                "hmac_key_scope": report["benchmark_definition"]["hmac_key_scope"],
                "hmac_authenticity_or_nonrepudiation": report["claims"][
                    "hmac_authenticity_or_nonrepudiation"
                ],
                "third_party_attestation": report["claims"]["third_party_attestation"],
                "native_solver_evidence": report["claims"]["native_solver_evidence"],
                "performance_claim_authorized": report["claims"][
                    "performance_claim_authorized"
                ],
            }
        )
    )
    return 0


def _run_replay(args: argparse.Namespace) -> int:
    if args.key_file is None:
        raise UniformRemainderBenchmarkCliError("--replay requires --key-file")
    report = _read_report(args.replay)
    report_key_id = _report_key_id(report)
    if args.key_id is not None and args.key_id != report_key_id:
        raise UniformRemainderBenchmarkCliError(
            f"report key ID {report_key_id!r} does not match --key-id {args.key_id!r}"
        )
    result = replay_uniform_remainder_benchmark(
        report,
        trusted_integrity_keys={report_key_id: _read_key_file(args.key_file)},
    )
    definition = report["benchmark_definition"]
    sys.stdout.write(
        _render(
            {
                "mode": "semantic_replay",
                "input": str(args.replay.resolve()),
                "hmac_key_scope": definition["hmac_key_scope"],
                "hmac_authenticity_or_nonrepudiation": False,
                "independent_scientific_validation": False,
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
        UniformRemainderBenchmarkCliError,
        UniformRemainderBenchmarkError,
    ) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
