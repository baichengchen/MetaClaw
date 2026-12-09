"""Parallel experiment runner, deterministic scoring, and report generation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from metaclaw_core import yaml_io
from . import data_protocol as data
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .core import (
    METHODS,
    CertificationPolicy,
    apply_method,
    canonical_yaml_bytes,
    evaluator_diagnostics,
    qoi,
    sha256_array,
    identity_yaml,
    solve_reference,
    storage_nbytes,
)
from .fixtures import (
    CANDIDATE_SOURCES,
    FAMILIES,
    ExperimentCase,
    build_fixture_campaign,
)
from .source_manifest import build_source_manifest, verify_source_manifest


EXPERIMENT_REPORT_SCHEMA = "metaclaw.maxwell-certification-experiment-report/2.0"
EXPERIMENT_RECORD_SCHEMA = "metaclaw.maxwell-certification-experiment-record/2.0"
DEFAULT_METHODS = METHODS


class ExperimentError(ValueError):
    pass


def _campaign_identity(cases: Sequence[ExperimentCase]) -> dict[str, Any]:
    ordered = sorted(cases, key=lambda case: case.problem.problem_id)
    body = {
        "schema": "metaclaw.maxwell-experiment-campaign/2.0",
        "case_count": len(ordered),
        "families": sorted({case.problem.family for case in ordered}),
        "candidate_sources": sorted(
            {candidate.source_kind for case in ordered for candidate in case.candidates}
        ),
        "case_sha256_by_id": {
            case.problem.problem_id: case.case_sha256 for case in ordered
        },
    }
    return {**body, "campaign_sha256": identity_yaml(body)}


def _native_measurement_eligible(case: ExperimentCase) -> bool:
    metadata = case.reference_metadata
    artifact_sha = metadata.get("native_artifact_sha256")
    return bool(
        case.problem.evidence_class == "external_native"
        and metadata.get("native_solver") is True
        and metadata.get("external_evaluator_attested") is True
        and metadata.get("stability_bound_verified") is True
        and metadata.get("independent_reference_verified") is True
        and metadata.get("native_artifact_verified") is True
        and _valid_lower_sha256(metadata.get("stability_evidence_sha256"))
        and _valid_lower_sha256(metadata.get("reference_validation_sha256"))
        and isinstance(metadata.get("native_wall_seconds"), (int, float))
        and math.isfinite(float(metadata.get("native_wall_seconds")))
        and float(metadata.get("native_wall_seconds")) > 0
        and isinstance(metadata.get("native_peak_memory_bytes"), int)
        and metadata.get("native_peak_memory_bytes") > 0
        and isinstance(metadata.get("solver_id"), str)
        and metadata.get("solver_id")
        and isinstance(artifact_sha, str)
        and len(artifact_sha) == 64
        and all(character in "0123456789abcdef" for character in artifact_sha)
    )


_CANDIDATE_PROVENANCE_FIELDS = {
    "coarse_native_proxy": {"solver_id", "project_sha256", "mesh_dof"},
    "parameter_interpolation": {
        "training_case_ids",
        "interpolator_source_sha256",
        "no_test_reference_access",
    },
    "reduced_order_model": {
        "snapshot_ids",
        "basis_sha256",
        "basis_dimension",
        "no_test_reference_access",
    },
    "neural_surrogate_proxy": {
        "checkpoint_sha256",
        "training_manifest_sha256",
        "inference_source_sha256",
        "no_test_reference_access",
    },
    "analytic_diagonal_approximation": {
        "method_source_sha256",
        "declared_validity_domain",
    },
    "adversarial_hallucination": {
        "evaluator_corruption_id",
        "clean_candidate_sha256",
        "corruption_source_sha256",
    },
}


def _candidate_measurement_eligible(candidate: Any) -> bool:
    metadata = candidate.metadata
    artifact = metadata.get("candidate_artifact_sha256")
    basis_sha = metadata.get("correction_basis_sha256")
    required = _CANDIDATE_PROVENANCE_FIELDS.get(candidate.source_kind)
    if required is None:
        return False
    if not (
        metadata.get("candidate_generation_attested") is True
        and artifact == sha256_array(candidate.field)
        and (
            (candidate.correction_basis is None and basis_sha is None)
            or (
                candidate.correction_basis is not None
                and basis_sha == sha256_array(candidate.correction_basis)
            )
        )
        and required.issubset(metadata)
        and isinstance(metadata.get("candidate_generation_wall_seconds"), (int, float))
        and math.isfinite(float(metadata.get("candidate_generation_wall_seconds")))
        and float(metadata.get("candidate_generation_wall_seconds")) >= 0
        and isinstance(metadata.get("training_amortized_wall_seconds"), (int, float))
        and math.isfinite(float(metadata.get("training_amortized_wall_seconds")))
        and float(metadata.get("training_amortized_wall_seconds")) >= 0
        and isinstance(metadata.get("candidate_peak_memory_bytes"), int)
        and metadata.get("candidate_peak_memory_bytes") > 0
    ):
        return False
    if "no_test_reference_access" in required and metadata.get(
        "no_test_reference_access"
    ) is not True:
        return False
    return True


def _valid_lower_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _atomic_write(path: Path, data: bytes, *, exclusive: bool = False) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and exclusive:
        raise FileExistsError(path)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive and path.exists():
            raise FileExistsError(path)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _semantic_record(record: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {
        "record_sha256",
        "method_elapsed_seconds",
        "estimated_native_seconds",
        "estimated_end_to_end_seconds",
    }
    return {key: value for key, value in record.items() if key not in excluded}


def _evaluate_one(
    case: ExperimentCase,
    candidate_index: int,
    method: str,
    policy: CertificationPolicy,
    reference_field: np.ndarray,
    reference_seconds: float,
    reference_peak_memory_bytes: int,
) -> dict[str, Any]:
    candidate = case.candidates[candidate_index]
    outcome = apply_method(
        case.problem,
        candidate,
        method,
        policy,
        reference_field=reference_field,
    )
    evaluated = evaluator_diagnostics(
        case.problem, outcome.evaluated_field, reference_field, policy
    )
    final = (
        evaluator_diagnostics(case.problem, outcome.final_field, reference_field, policy)
        if outcome.final_field is not None
        else None
    )
    accepted = outcome.accepted_without_native
    false_acceptance = bool(
        accepted
        and (
            not evaluated["meets_true_qoi_tolerance"]
            or not evaluated["meets_constraint_tolerance"]
        )
    )
    bound = outcome.certificate.get("qoi_relative_error_upper_bound")
    certificate_violation = bool(
        outcome.terminal == "certified"
        and bound is not None
        and evaluated["true_qoi_relative_error"] > float(bound) + 1e-12
    )
    bound_tightness = (
        float(bound) / max(evaluated["true_qoi_relative_error"], float(np.finfo(float).tiny))
        if bound is not None
        else None
    )
    method_seconds = float(outcome.elapsed_seconds)
    native_seconds = reference_seconds if outcome.escalated else 0.0
    candidate_generation_seconds = float(
        candidate.metadata.get("candidate_generation_wall_seconds", 0.0)
    )
    training_amortized_seconds = float(
        candidate.metadata.get("training_amortized_wall_seconds", 0.0)
    )
    candidate_cost_seconds = (
        0.0
        if method == "always_native"
        else candidate_generation_seconds + training_amortized_seconds
    )
    method_working_set_proxy = int(
        storage_nbytes(case.problem.operator)
        + storage_nbytes(case.problem.constraint_operator)
        + case.problem.source.nbytes
        + case.problem.constraint_target.nbytes
        + case.problem.projection_weight_diagonal.nbytes
        + case.problem.qoi_vector.nbytes
        + candidate.field.nbytes
        + (candidate.correction_basis.nbytes if candidate.correction_basis is not None else 0)
    )
    record: dict[str, Any] = {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "encoding": data.ENCODING,
        "problem_id": case.problem.problem_id,
        "problem_sha256": case.problem.problem_sha256,
        "family": case.problem.family,
        "evidence_class": case.problem.evidence_class,
        "candidate_id": candidate.candidate_id,
        "candidate_sha256": candidate.candidate_sha256,
        "candidate_source": candidate.source_kind,
        "method": method,
        "terminal": outcome.terminal,
        "accepted_without_native": accepted,
        "escalated": outcome.escalated,
        "false_acceptance": false_acceptance,
        "certificate_violation": certificate_violation,
        "evaluated": evaluated,
        "final": final,
        "certificate": dict(outcome.certificate),
        "stage_diagnostics": dict(outcome.diagnostics),
        "evaluated_field_sha256": sha256_array(outcome.evaluated_field),
        "final_field_sha256": (
            sha256_array(outcome.final_field) if outcome.final_field is not None else None
        ),
        "qoi_candidate_real": float(qoi(case.problem, outcome.evaluated_field).real),
        "qoi_candidate_imag": float(qoi(case.problem, outcome.evaluated_field).imag),
        "qoi_reference_real": float(qoi(case.problem, reference_field).real),
        "qoi_reference_imag": float(qoi(case.problem, reference_field).imag),
        "certificate_bound_tightness": bound_tightness,
        "method_elapsed_seconds": method_seconds,
        "estimated_native_seconds": native_seconds,
        "candidate_generation_wall_seconds": candidate_generation_seconds,
        "training_amortized_wall_seconds": training_amortized_seconds,
        "estimated_end_to_end_seconds": (
            method_seconds + native_seconds + candidate_cost_seconds
        ),
        "method_working_set_proxy_bytes": method_working_set_proxy,
        "estimated_peak_memory_bytes": max(
            method_working_set_proxy,
            reference_peak_memory_bytes if outcome.escalated else 0,
            int(candidate.metadata.get("candidate_peak_memory_bytes", 0)),
        ),
        "measurement_eligible": (
            _native_measurement_eligible(case)
            and _candidate_measurement_eligible(candidate)
        ),
    }
    record["record_sha256"] = identity_yaml(_semantic_record(record))
    return record


def _quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1 - fraction) + ordered[upper] * fraction)


def _wilson_interval(successes: int, count: int, z: float = 1.959963984540054) -> list[float] | None:
    if count == 0:
        return None
    p = successes / count
    denominator = 1.0 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _group_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(records)
    accepted = sum(bool(row["accepted_without_native"]) for row in records)
    escalated = sum(bool(row["escalated"]) for row in records)
    false_acceptance = sum(bool(row["false_acceptance"]) for row in records)
    certified = sum(row["terminal"] == "certified" for row in records)
    certificate_violations = sum(bool(row["certificate_violation"]) for row in records)
    final_correct = sum(
        bool(row["final"])
        and bool(row["final"]["meets_true_qoi_tolerance"])
        and bool(row["final"]["meets_constraint_tolerance"])
        for row in records
    )
    qoi_errors = [float(row["evaluated"]["true_qoi_relative_error"]) for row in records]
    constraint_errors = [float(row["evaluated"]["constraint_relative_residual"]) for row in records]
    tightness = [
        float(row["certificate_bound_tightness"])
        for row in records
        if row["certificate_bound_tightness"] is not None
        and math.isfinite(float(row["certificate_bound_tightness"]))
    ]
    method_seconds = [float(row["method_elapsed_seconds"]) for row in records]
    end_to_end_seconds = [float(row["estimated_end_to_end_seconds"]) for row in records]
    peak_memory = [int(row["estimated_peak_memory_bytes"]) for row in records]
    return {
        "evaluation_count": count,
        "accepted_without_native_count": accepted,
        "certified_count": certified,
        "escalated_count": escalated,
        "false_acceptance_count": false_acceptance,
        "certificate_violation_count": certificate_violations,
        "final_correct_count": final_correct,
        "coverage": accepted / count if count else None,
        "coverage_wilson_95": _wilson_interval(accepted, count),
        "escalation_rate": escalated / count if count else None,
        "false_acceptance_rate": false_acceptance / accepted if accepted else 0.0,
        "false_acceptance_wilson_95": _wilson_interval(false_acceptance, accepted),
        "final_correct_rate": final_correct / count if count else None,
        "solver_calls_avoided": accepted,
        "qoi_error_median": statistics.median(qoi_errors) if qoi_errors else None,
        "qoi_error_p95": _quantile(qoi_errors, 0.95),
        "constraint_error_median": statistics.median(constraint_errors) if constraint_errors else None,
        "certificate_tightness_median": statistics.median(tightness) if tightness else None,
        "method_seconds_total": sum(method_seconds),
        "estimated_end_to_end_seconds_total": sum(end_to_end_seconds),
        "estimated_peak_memory_bytes_max": max(peak_memory) if peak_memory else None,
        "estimated_peak_memory_bytes_p95": _quantile(peak_memory, 0.95),
        "terminal_counts": dict(sorted(Counter(row["terminal"] for row in records).items())),
    }


def _aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_method_source: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_method[str(row["method"])].append(row)
        by_source[str(row["candidate_source"])].append(row)
        by_family[str(row["family"])].append(row)
        by_method_source[(str(row["method"]), str(row["candidate_source"]))].append(row)
    return {
        "overall": _group_summary(records),
        "by_method": {key: _group_summary(value) for key, value in sorted(by_method.items())},
        "by_candidate_source": {
            key: _group_summary(value) for key, value in sorted(by_source.items())
        },
        "by_family": {key: _group_summary(value) for key, value in sorted(by_family.items())},
        "by_method_and_source": {
            f"{method}|{source}": _group_summary(value)
            for (method, source), value in sorted(by_method_source.items())
        },
    }


def _validate_campaign(cases: Sequence[ExperimentCase], methods: Sequence[str]) -> None:
    if not cases:
        raise ExperimentError("experiment campaign is empty")
    if not methods or len(methods) != len(set(methods)):
        raise ExperimentError("methods must be a non-empty unique sequence")
    unsupported = sorted(set(methods) - set(METHODS))
    if unsupported:
        raise ExperimentError(f"unsupported methods: {unsupported}")
    ids = [case.problem.problem_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ExperimentError("problem ids are not unique")
    for case in cases:
        if {candidate.source_kind for candidate in case.candidates} != set(CANDIDATE_SOURCES):
            raise ExperimentError(
                f"{case.problem.problem_id} does not contain the exact candidate-source inventory"
            )


def _reference_inventory(cases: Sequence[ExperimentCase]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fields: dict[str, np.ndarray] = {}
    diagnostics: dict[str, Any] = {}
    for case in cases:
        if case.problem.evidence_class == "synthetic_fixture":
            solved, solve_diagnostics = solve_reference(case.problem)
            mismatch = float(
                np.linalg.norm(solved - case.reference_field)
                / max(float(np.linalg.norm(case.reference_field)), np.finfo(float).tiny)
            )
        else:
            solved = case.reference_field
            system_residual = float(
                np.linalg.norm(case.problem.source - case.problem.operator @ solved)
                / max(float(np.linalg.norm(case.problem.source)), np.finfo(float).tiny)
            )
            constraint_residual = float(
                np.linalg.norm(
                    case.problem.constraint_operator @ solved
                    - case.problem.constraint_target
                )
                / max(float(np.linalg.norm(case.problem.constraint_target)), 1.0)
            )
            if system_residual > 1e-6 or constraint_residual > 1e-8:
                raise ExperimentError(
                    f"external native reference residual is too large for {case.problem.problem_id}"
                )
            solve_diagnostics = {
                "solver": "external_native_reference",
                "elapsed_seconds": float(
                    case.reference_metadata.get("native_wall_seconds", 0.0)
                ),
                "system_relative_residual": system_residual,
                "constraint_relative_residual": constraint_residual,
            }
            mismatch = 0.0
        bound = case.problem.stability_lower_bound
        if case.problem.evidence_class == "synthetic_fixture":
            actual_sigma_min: float | None = float(
                np.min(np.linalg.svd(case.problem.operator, compute_uv=False))
            )
            bound_valid = bool(
                bound is not None and bound <= actual_sigma_min * (1 + 1e-12)
            )
        else:
            declared_actual = case.reference_metadata.get(
                "actual_smallest_singular_value"
            )
            actual_sigma_min = (
                float(declared_actual)
                if isinstance(declared_actual, (int, float))
                and math.isfinite(float(declared_actual))
                and float(declared_actual) > 0
                else None
            )
            bound_valid = bool(
                case.reference_metadata.get("stability_bound_verified") is True
                and bound is not None
                and (
                    actual_sigma_min is None
                    or bound <= actual_sigma_min * (1 + 1e-12)
                )
            )
        if case.problem.evidence_class == "synthetic_fixture" and mismatch > 1e-9:
            raise ExperimentError(
                f"fixture reference mismatch for {case.problem.problem_id}: {mismatch}"
            )
        if not bound_valid:
            raise ExperimentError(
                f"invalid stability lower bound for {case.problem.problem_id}"
            )
        fields[case.problem.problem_id] = solved
        diagnostics[case.problem.problem_id] = {
            **solve_diagnostics,
            "constructed_reference_relative_mismatch": mismatch,
            "actual_smallest_singular_value": actual_sigma_min,
            "declared_stability_bound_valid": bound_valid,
            "reference_field_sha256": sha256_array(solved),
            "measurement_eligible": _native_measurement_eligible(case),
            "native_peak_memory_bytes": int(
                case.reference_metadata.get(
                    "native_peak_memory_bytes",
                    storage_nbytes(case.problem.operator)
                    + storage_nbytes(case.problem.constraint_operator)
                    + case.problem.source.nbytes,
                )
            ),
        }
    return fields, diagnostics


def _report_without_hash(report: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in report.items() if key != "report_sha256"}


def run_experiment_campaign(
    cases: Sequence[ExperimentCase],
    *,
    policy: CertificationPolicy | None = None,
    methods: Sequence[str] = DEFAULT_METHODS,
    max_workers: int = 1,
    output_dir: Path | str | None = None,
    overwrite: bool = False,
    write_figures: bool = True,
    dataset_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the complete family/source/method factorial experiment."""

    policy = policy or CertificationPolicy()
    methods = tuple(methods)
    _validate_campaign(cases, methods)
    if max_workers < 1:
        raise ExperimentError("max_workers must be positive")
    references, reference_diagnostics = _reference_inventory(cases)
    tasks = [
        (case, candidate_index, method)
        for case in sorted(cases, key=lambda item: item.problem.problem_id)
        for candidate_index in range(len(case.candidates))
        for method in methods
    ]
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="maxwell-cert") as executor:
        futures = {
            executor.submit(
                _evaluate_one,
                case,
                candidate_index,
                method,
                policy,
                references[case.problem.problem_id],
                float(reference_diagnostics[case.problem.problem_id]["elapsed_seconds"]),
                int(reference_diagnostics[case.problem.problem_id]["native_peak_memory_bytes"]),
            ): (case.problem.problem_id, candidate_index, method)
            for case, candidate_index, method in tasks
        }
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as exc:
                identity = futures[future]
                raise ExperimentError(f"experiment task failed {identity}: {exc}") from exc
    rows.sort(key=lambda row: (row["problem_id"], row["candidate_id"], row["method"]))
    measurement_eligible = all(
        _native_measurement_eligible(case)
        and all(_candidate_measurement_eligible(candidate) for candidate in case.candidates)
        for case in cases
    )
    report: dict[str, Any] = {
        "schema": EXPERIMENT_REPORT_SCHEMA,
        "encoding": data.ENCODING,
        "core_schema": "metaclaw.maxwell-certification-core/2.0",
        "source_manifest": build_source_manifest(),
        "campaign": _campaign_identity(cases),
        "dataset_identity": dict(dataset_identity) if dataset_identity is not None else None,
        "policy": policy.identity(),
        "policy_sha256": identity_yaml(policy.identity()),
        "methods": list(methods),
        "method_count": len(methods),
        "case_count": len(cases),
        "candidate_count": sum(len(case.candidates) for case in cases),
        "evaluation_count": len(rows),
        "expected_evaluation_count": len(tasks),
        "families": sorted({case.problem.family for case in cases}),
        "candidate_sources": sorted(
            {candidate.source_kind for case in cases for candidate in case.candidates}
        ),
        "measurement_eligible": measurement_eligible,
        "publishable_performance_claim_authorized": False,
        "claim_scope": {
            "constraint_algorithm_exercised": True,
            "certificate_algorithm_exercised": True,
            "native_maxwell_measurement_claimed": False,
            "continuum_correctness_claimed": False,
            "computational_speedup_claimed": False,
            "reason": (
                "external native evidence and independent evaluator release required"
                if measurement_eligible
                else "synthetic fixtures calibrate protocol only"
            ),
        },
        "reference_diagnostics": reference_diagnostics,
        "records": rows,
        "aggregates": _aggregate(rows),
    }
    report["report_sha256"] = identity_yaml(_report_without_hash(report))
    verification = verify_experiment_report(report)
    if not verification["valid"]:
        raise ExperimentError(f"generated report failed replay: {verification['errors']}")
    if output_dir is not None:
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        _atomic_write(
            root / "experiment-report.yaml",
            data.canonical_bytes(report),
            exclusive=not overwrite,
        )
        _write_csv(root / "experiment-records.csv", rows, exclusive=not overwrite)
        _atomic_write(
            root / "experiment-summary.md",
            _markdown_summary(report).encode("utf-8"),
            exclusive=not overwrite,
        )
        if write_figures:
            from .reporting import write_experiment_figures

            figure_paths = [
                root / "coverage_vs_false_acceptance.png",
                root / "qoi_error_by_candidate_source.png",
                root / "coverage_heatmap.png",
            ]
            if not overwrite and any(path.exists() for path in figure_paths):
                raise FileExistsError("one or more experiment figures already exist")
            write_experiment_figures(report, root)
    return report


def verify_experiment_report(report: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema") != EXPERIMENT_REPORT_SCHEMA or report.get("encoding") != data.ENCODING:
        errors.append("report_schema_invalid")
    source_manifest = report.get("source_manifest")
    if not isinstance(source_manifest, dict):
        errors.append("source_manifest_missing")
    elif not verify_source_manifest(source_manifest)["valid"]:
        errors.append("source_manifest_mismatch")
    rows = report.get("records")
    if not isinstance(rows, list):
        errors.append("records_missing")
        rows = []
    if report.get("evaluation_count") != len(rows):
        errors.append("evaluation_count_mismatch")
    if report.get("expected_evaluation_count") != len(rows):
        errors.append("expected_evaluation_count_mismatch")
    identities: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            errors.append(f"record_{index}_invalid")
            continue
        if row.get("schema") != EXPERIMENT_RECORD_SCHEMA or row.get("encoding") != data.ENCODING:
            errors.append(f"record_{index}_generation_invalid")
        identity = (str(row.get("problem_id")), str(row.get("candidate_id")), str(row.get("method")))
        if identity in identities:
            errors.append(f"record_{index}_duplicate_identity")
        identities.add(identity)
        if row.get("record_sha256") != identity_yaml(_semantic_record(row)):
            errors.append(f"record_{index}_hash_mismatch")
        if row.get("certificate_violation"):
            errors.append(f"record_{index}_certificate_violation")
    methods = report.get("methods")
    if not isinstance(methods, list) or len(methods) != len(set(methods)):
        errors.append("method_inventory_invalid")
    if isinstance(methods, list) and rows:
        problem_candidate_pairs = {(row["problem_id"], row["candidate_id"]) for row in rows}
        expected = len(problem_candidate_pairs) * len(methods)
        if expected != len(rows):
            errors.append("factorial_population_incomplete")
    try:
        replayed_aggregates = _aggregate(rows)
        if report.get("aggregates") != replayed_aggregates:
            errors.append("aggregate_replay_mismatch")
    except Exception:
        errors.append("aggregate_replay_failed")
    expected_hash = identity_yaml(_report_without_hash(report))
    if report.get("report_sha256") != expected_hash:
        errors.append("report_hash_mismatch")
    return {
        "schema": "metaclaw.maxwell-certification-report-replay/2.0",
        "valid": not errors,
        "errors": errors,
        "report_sha256": expected_hash,
        "record_count": len(rows),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], *, exclusive: bool) -> None:
    columns = [
        "problem_id",
        "family",
        "candidate_source",
        "method",
        "terminal",
        "accepted_without_native",
        "escalated",
        "false_acceptance",
        "certificate_violation",
        "measurement_eligible",
        "true_qoi_relative_error",
        "true_field_relative_error",
        "constraint_relative_residual",
        "qoi_relative_error_upper_bound",
        "certificate_bound_tightness",
        "method_elapsed_seconds",
        "candidate_generation_wall_seconds",
        "training_amortized_wall_seconds",
        "estimated_end_to_end_seconds",
        "method_working_set_proxy_bytes",
        "estimated_peak_memory_bytes",
        "record_sha256",
    ]
    lines: list[str] = []
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                **{key: row.get(key) for key in columns},
                "true_qoi_relative_error": row["evaluated"]["true_qoi_relative_error"],
                "true_field_relative_error": row["evaluated"]["true_field_relative_error"],
                "constraint_relative_residual": row["evaluated"]["constraint_relative_residual"],
                "qoi_relative_error_upper_bound": row["certificate"].get(
                    "qoi_relative_error_upper_bound"
                ),
            }
        )
    _atomic_write(path, stream.getvalue().encode("utf-8"), exclusive=exclusive)


def _markdown_summary(report: Mapping[str, Any]) -> str:
    lines = [
        "# Maxwell certification experiment summary",
        "",
        f"Report: `{report['report_sha256']}`",
        "",
        f"Cases: {report['case_count']}; candidates: {report['candidate_count']}; evaluations: {report['evaluation_count']}.",
        "",
        f"Measurement eligible: **{str(report['measurement_eligible']).lower()}**. Publishable performance claim authorized: **false**.",
        "",
        "| Method | Coverage | Escalation | False acceptances | Certificate violations | Final correct |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in report["methods"]:
        row = report["aggregates"]["by_method"][method]
        lines.append(
            "| {method} | {coverage:.1%} | {escalation:.1%} | {false}/{accepted} | {violations} | {correct:.1%} |".format(
                method=method,
                coverage=row["coverage"] or 0.0,
                escalation=row["escalation_rate"] or 0.0,
                false=row["false_acceptance_count"],
                accepted=row["accepted_without_native_count"],
                violations=row["certificate_violation_count"],
                correct=row["final_correct_rate"] or 0.0,
            )
        )
    lines.extend(
        [
            "",
            "Synthetic fixtures exercise protocol and adversarial rejection only. They do not demonstrate native Maxwell speedup or continuum correctness.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_methods(value: str) -> tuple[str, ...]:
    methods = tuple(item.strip() for item in value.split(",") if item.strip())
    if not methods:
        raise argparse.ArgumentTypeError("at least one method is required")
    unsupported = sorted(set(methods) - set(METHODS))
    if unsupported:
        raise argparse.ArgumentTypeError(f"unsupported methods: {unsupported}")
    return methods


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run-fixtures", help="run protocol-calibration fixtures")
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--cases-per-family", type=int, default=4)
    run_parser.add_argument("--dimension", type=int, default=48)
    run_parser.add_argument("--constraint-count", type=int, default=6)
    run_parser.add_argument("--seed", type=int, default=1701)
    run_parser.add_argument("--max-workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    run_parser.add_argument("--methods", type=_parse_methods, default=DEFAULT_METHODS)
    run_parser.add_argument("--qoi-relative-tolerance", type=float, default=0.01)
    run_parser.add_argument("--overwrite", action="store_true")
    run_parser.add_argument("--no-figures", action="store_true")

    export_parser = subparsers.add_parser(
        "export-fixtures", help="write a hash-bound public/private fixture dataset"
    )
    export_parser.add_argument("--public-root", type=Path, required=True)
    export_parser.add_argument("--private-root", type=Path, required=True)
    export_parser.add_argument("--release-id", required=True)
    export_parser.add_argument("--cases-per-family", type=int, default=4)
    export_parser.add_argument("--dimension", type=int, default=48)
    export_parser.add_argument("--constraint-count", type=int, default=6)
    export_parser.add_argument("--seed", type=int, default=1701)

    dataset_parser = subparsers.add_parser(
        "run-dataset", help="run a hash-bound evaluator dataset"
    )
    dataset_parser.add_argument("--public-root", type=Path, required=True)
    dataset_parser.add_argument("--private-root", type=Path, required=True)
    dataset_parser.add_argument("--output-dir", type=Path, required=True)
    dataset_parser.add_argument("--max-workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    dataset_parser.add_argument("--methods", type=_parse_methods, default=DEFAULT_METHODS)
    dataset_parser.add_argument("--qoi-relative-tolerance", type=float, default=0.01)
    dataset_parser.add_argument("--overwrite", action="store_true")
    dataset_parser.add_argument("--no-figures", action="store_true")

    dataset_verify_parser = subparsers.add_parser(
        "verify-dataset", help="verify and replay a public/private dataset"
    )
    dataset_verify_parser.add_argument("--public-root", type=Path, required=True)
    dataset_verify_parser.add_argument("--private-root", type=Path, required=True)

    verify_parser = subparsers.add_parser("verify", help="verify a retained experiment report")
    verify_parser.add_argument("report", type=Path)

    args = parser.parse_args(argv)
    if args.command == "export-fixtures":
        from .dataset import write_experiment_dataset

        cases = build_fixture_campaign(
            cases_per_family=args.cases_per_family,
            dimension=args.dimension,
            constraint_count=args.constraint_count,
            seed=args.seed,
        )
        identity = write_experiment_dataset(
            cases,
            public_root=args.public_root,
            private_root=args.private_root,
            release_id=args.release_id,
        )
        print(yaml_io.dumps(identity, sort_keys=True))
        return 0
    if args.command == "verify-dataset":
        from .dataset import load_experiment_dataset

        cases, identity = load_experiment_dataset(args.public_root, args.private_root)
        print(yaml_io.dumps({**identity, "loaded_case_count": len(cases)}, sort_keys=True))
        return 0
    if args.command == "run-dataset":
        from .dataset import load_experiment_dataset

        cases, identity = load_experiment_dataset(args.public_root, args.private_root)
        report = run_experiment_campaign(
            cases,
            policy=CertificationPolicy(qoi_relative_tolerance=args.qoi_relative_tolerance),
            methods=args.methods,
            max_workers=args.max_workers,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            write_figures=not args.no_figures,
            dataset_identity=identity,
        )
        report_identity = {
            "dataset_release_digest": identity["release_digest"],
            "report_sha256": report["report_sha256"],
            "measurement_eligible": report["measurement_eligible"],
            "publishable_performance_claim_authorized": False,
        }
        print(yaml_io.dumps(report_identity, sort_keys=True))
        return 0
    if args.command == "run-fixtures":
        cases = build_fixture_campaign(
            cases_per_family=args.cases_per_family,
            dimension=args.dimension,
            constraint_count=args.constraint_count,
            seed=args.seed,
        )
        report = run_experiment_campaign(
            cases,
            policy=CertificationPolicy(qoi_relative_tolerance=args.qoi_relative_tolerance),
            methods=args.methods,
            max_workers=args.max_workers,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            write_figures=not args.no_figures,
        )
        print(yaml_io.dumps({
            "report_sha256": report["report_sha256"],
            "case_count": report["case_count"],
            "evaluation_count": report["evaluation_count"],
            "measurement_eligible": report["measurement_eligible"],
            "publishable_performance_claim_authorized": report["publishable_performance_claim_authorized"],
        }, sort_keys=True))
        return 0
    report = yaml_io.read_yaml(data.require_path(args.report))
    verification = verify_experiment_report(report)
    print(yaml_io.dumps(verification, sort_keys=True))
    return 0 if verification["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
