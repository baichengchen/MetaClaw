#!/usr/bin/env python3
"""Fail-closed integrity/replay gate for retained observability artifacts.

The gate deliberately distinguishes deterministic artifact replay from
independent scientific validation.  In particular, a passing native replay
must continue to state that it is neither independent attestation nor evidence
of a solver/optimization performance improvement.  The retained operator
study receives a fast, exact integrity check by default; its roughly eight
minute semantic recomputation is available only through an explicit flag.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import hmac
import json as original_json  # Exact original study inspection only.
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "python"
SIMULATION_ROOT = ROOT / "python" / "simulation"
for _path in (ROOT, SIMULATION_ROOT, PYTHON_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from metaclaw_core import yaml_io  # noqa: E402
from scientific_compiler.observability_benchmark import (  # noqa: E402
    ObservabilityBenchmarkConfig,
    replay_observability_benchmark_report,
)
from scientific_compiler.operator_observability_benchmark import (  # noqa: E402
    OperatorBenchmarkConfig,
    OperatorObservabilityBenchmarkError,
    _runtime_manifest as _operator_current_runtime_manifest,
    replay_operator_observability_benchmark,
)
from canonical_jcs import jcs_json, sha256_jcs  # noqa: E402
from scripts.evaluate_observability_native_openems import (  # noqa: E402
    evaluate as evaluate_native_certificate,
)
from scripts.evaluate_observability_native_repeatability import (  # noqa: E402
    evaluate as evaluate_native_repeatability,
)
from scripts.run_orbit_role_benchmark import (  # noqa: E402
    FROZEN_EXPECTED_METRICS,
    run_benchmark as run_orbit_benchmark,
)
from scripts.verify_observability_native_openems import (  # noqa: E402
    verify as verify_native_openems,
)


class StudyVerificationError(RuntimeError):
    """Raised when any retained study claim fails integrity or replay checks."""


@dataclass(frozen=True)
class StudyPaths:
    """All retained inputs consumed by the study gate."""

    synthetic_artifact: Path
    operator_artifact: Path
    native_directories: tuple[Path, ...]
    native_certificate_artifact: Path
    native_repeatability_artifact: Path
    orbit_artifact: Path

    @classmethod
    def from_root(cls, root: Path = ROOT) -> "StudyPaths":
        artifact_root = root / "research" / "artifacts"
        return cls(
            synthetic_artifact=(
                artifact_root / "observability_synthetic_benchmark_v1.json"
            ),
            operator_artifact=(
                artifact_root / "operator_observability_benchmark_2026-08-14.json"
            ),
            native_directories=(
                artifact_root / "observability_native_openems_v4",
                artifact_root / "observability_native_openems_v4_repeat_a",
                artifact_root / "observability_native_openems_v4_repeat_b",
            ),
            native_certificate_artifact=(
                artifact_root
                / "observability_native_certificate_calibration_2026-08-14.json"
            ),
            native_repeatability_artifact=(
                artifact_root / "observability_native_repeatability_2026-08-14.json"
            ),
            orbit_artifact=(
                artifact_root / "orbit_role_benchmark_calibration_2026-08-14.json"
            ),
        )


# This is an exact retention allow-list, not a claim that the artifact was
# independently published.  The source tree deliberately exposes the default
# HMAC key, so its HMAC integrity tag is reproducible but not an authenticity
# proof.  The exact file digest is the local retention anchor and must be
# updated by review, never inferred from the file under verification.
OPERATOR_ARTIFACT_FILE_SHA256 = (
    "1a511fb5f7058ca4573818998cb6417f574c5a895d4ddb87e0146736b0872351"
)
OPERATOR_REPORT_SHA256 = (
    "84e4180af67140f09f6f766791553cf430edb7d24c20a8af779f1ee2deba3367"
)
OPERATOR_DETERMINISTIC_RESULTS_SHA256 = (
    "112dce0949c019a37912c12bd69700211cb0739d296adf0f5285fdde02d80eeb"
)
OPERATOR_BENCHMARK_DEFINITION_SHA256 = (
    "78759df12b388a9cff336cf88dda8e2a3a4f5aaaa07552cdb7ea22bc5622ccf4"
)
OPERATOR_SOURCE_MANIFEST_SHA256 = (
    "0a4609851727ae192a0565398f4a148ac5e40d8dec30924ed8e24e97af41d680"
)
OPERATOR_ATTESTATION_BODY_SHA256 = (
    "15f29f0bfe52a06697436046cf3028f87b71d291d73b1b611b1e0654631a1ce8"
)
OPERATOR_ATTESTATION_HMAC_SHA256 = (
    "a9186d66017d1731d946fe43e4b5479872f12b095335390c21b9dfdec6d209b6"
)
OPERATOR_REPRODUCIBILITY_KEY_ID = "metaclaw-operator-observability-evaluator-v1"
OPERATOR_PUBLIC_DEFAULT_REPRODUCIBILITY_KEY = (
    b"metaclaw-operator-observability-key-2026"
)
OPERATOR_SOURCE_ENTRY_SHA256 = {
    "python/simulation/canonical_jcs.py": (
        "dfaa743f77d7c411000938e69331fcc6ff92e876f0fe7291e89204f3fc075b23"
    ),
    "python/simulation/scientific_compiler/open_world_guard.py": (
        "ccc83da21a9a2dc0b023544ba578d2e6c7002c1ed714d98952dd3360b4ae9340"
    ),
    "python/simulation/scientific_compiler/operator_observability_benchmark.py": (
        "1f74c90199fd7d912243474e8083e42e348f4cd1e085cf8207df4abd48510f93"
    ),
    "python/simulation/scientific_compiler/operator_signature_compiler.py": (
        "12304d90b8298e058fd480111d5e7781766f75b968994ef4d627ec20f9e33e9d"
    ),
    "python/simulation/scientific_compiler/risk_calibrated_observability.py": (
        "3730d9d97b1bd0244e15493f0cdcb6172de7af92a1f7cb61ac96297c07033540"
    ),
}
OPERATOR_REPORT_SCHEMA = "metaclaw.operator-observability-study-report/1.1"
OPERATOR_RUNTIME_MANIFEST_SCHEMA = (
    "metaclaw.operator-observability-runtime-manifest/1.0"
)
OPERATOR_RUNTIME_MANIFEST_SHA256 = (
    "1510fb1421f6fd74994599a0f704ff8e3059d72ef8619b1c709ed0d67f1e0029"
)
OPERATOR_EXPECTED_CLAIMS = {
    "operator_semantics_checked_against_separately_reassembled_positive_and_negative_samples": True,
    "goal_oriented_model_error_subtracted_from_risk_margin": True,
    "known_fault_mahalanobis_risk_separation_threshold_derived_not_manually_tuned": True,
    "bounded_open_world_detection_only": True,
    "minimum_cost_subset_over_declared_finite_probe_catalog_proven_by_exact_enumeration": True,
    "hmac_reproducible_integrity_only": True,
    "hmac_authenticity_or_nonrepudiation": False,
    "third_party_attestation": False,
    "public_default_reproducibility_key_used": True,
    "native_solver_evidence": False,
    "maxwell_physics_certified": False,
    "native_scale_acceleration": False,
    "performance_claim_authorized": False,
}
OPERATOR_EXPECTED_ATTESTATION_LIMITATION = (
    "public_default_key_HMAC_is_reproducible_integrity_only_not_"
    "authentication_nonrepudiation_or_independent_attestation"
)


def _canonical_bytes(value: Any) -> bytes:
    try:
        rendered = original_json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise StudyVerificationError(f"non-canonical study value: {error}") from error
    return rendered.encode("utf-8")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StudyVerificationError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink():
        raise StudyVerificationError(f"{label} must not be a symbolic link")
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            raise StudyVerificationError(f"{label} is not a regular file")
        value = original_json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
        )
    except (OSError, UnicodeError, original_json.JSONDecodeError) as error:
        raise StudyVerificationError(f"{label} could not be loaded: {error}") from error
    if not isinstance(value, dict):
        raise StudyVerificationError(f"{label} must be a JSON object")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise StudyVerificationError(
            f"could not hash retained file {path}: {error}"
        ) from error
    return digest.hexdigest()


def _operator_sha256_json(value: Any) -> str:
    try:
        return sha256_jcs(value)[1]
    except (TypeError, ValueError) as error:
        raise StudyVerificationError(
            f"operator artifact contains a non-canonical value: {error}"
        ) from error


def _operator_canonical_bytes(value: Any) -> bytes:
    try:
        return jcs_json(value).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise StudyVerificationError(
            f"operator artifact contains a non-canonical value: {error}"
        ) from error


def _operator_deterministic_projection(
    results: Mapping[str, Any],
) -> dict[str, Any]:
    """Project out only the benchmark's explicitly descriptive wall timings."""

    projected = copy.deepcopy(dict(results))
    scaling = projected.get("adjoint_scaling")
    if isinstance(scaling, Mapping):
        normalized_scaling = copy.deepcopy(dict(scaling))
        rows = normalized_scaling.get("rows")
        _require(isinstance(rows, list), "operator adjoint-scaling rows are invalid")
        normalized_rows = []
        for raw in rows:
            _require(
                isinstance(raw, Mapping),
                "operator adjoint-scaling row is not an object",
            )
            row = dict(raw)
            row.pop("median_wall_seconds", None)
            row.pop("descriptive_wall_speed_ratio_exact_over_adjoint", None)
            normalized_rows.append(row)
        normalized_scaling["rows"] = normalized_rows
        projected["adjoint_scaling"] = normalized_scaling
    return projected


def _current_operator_source_manifest() -> dict[str, Any]:
    component_ids = {
        "python/simulation/canonical_jcs.py": "canonical_jcs",
        "python/simulation/scientific_compiler/open_world_guard.py": (
            "open_world_guard"
        ),
        "python/simulation/scientific_compiler/operator_observability_benchmark.py": (
            "operator_observability_benchmark"
        ),
        "python/simulation/scientific_compiler/operator_signature_compiler.py": (
            "operator_signature_compiler"
        ),
        "python/simulation/scientific_compiler/risk_calibrated_observability.py": (
            "risk_calibrated_observability"
        ),
    }
    entries = []
    for relative_path in sorted(OPERATOR_SOURCE_ENTRY_SHA256):
        current_sha256 = _sha256_file(ROOT / relative_path)
        expected_sha256 = OPERATOR_SOURCE_ENTRY_SHA256[relative_path]
        _require(
            hmac.compare_digest(current_sha256, expected_sha256),
            f"operator source hash drift: {relative_path}",
        )
        entries.append(
            {
                "component_id": component_ids[relative_path],
                "path": relative_path,
                "sha256": current_sha256,
            }
        )
    body = {
        "schema": "metaclaw.operator-observability-source-manifest/1.0",
        "entries": entries,
    }
    return {**body, "manifest_sha256": _operator_sha256_json(body)}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StudyVerificationError(message)


def _require_canonical_equal(actual: Any, retained: Any, label: str) -> None:
    if _canonical_bytes(actual) != _canonical_bytes(retained):
        raise StudyVerificationError(f"{label} canonical replay mismatch")


def _require_false(mapping: Mapping[str, Any], key: str, label: str) -> None:
    if mapping.get(key) is not False:
        raise StudyVerificationError(f"{label}.{key} must remain exactly false")


def _verify_synthetic(path: Path) -> dict[str, Any]:
    raise StudyVerificationError('Original synthetic replay requires the retained original source generation; use current YAML benchmark readers for new reports')
    retained = _load_json_object(path, "synthetic benchmark artifact")
    config = ObservabilityBenchmarkConfig()
    replay = replay_observability_benchmark_report(
        retained,
        trusted_evaluator_keys={
            config.evaluator_key_id: config.evaluator_signing_key,
        },
        verify_source_manifest=True,
    )
    _require(replay.get("valid") is True, "synthetic benchmark replay failed")
    _require(
        replay.get("source_manifest_verified") is True,
        "synthetic benchmark is not bound to the current source manifest",
    )
    _require_canonical_equal(
        retained.get("benchmark"),
        config.public_identity(),
        "synthetic benchmark definition",
    )
    limitations = retained.get("claims_and_limitations")
    _require(
        isinstance(limitations, Mapping),
        "synthetic benchmark claim limitations are missing",
    )
    assert isinstance(limitations, Mapping)
    for claim in (
        "native_solver_evidence",
        "hardware_measurement_evidence",
        "continuum_maxwell_correctness_claimed",
        "wall_clock_or_compute_speedup_claimed",
        "probe_selection_novelty_claimed",
        "multi_fault_localization_certified",
    ):
        _require_false(limitations, claim, "synthetic claims_and_limitations")
    _require(
        limitations.get("abstract_probe_cost_only") is True,
        "synthetic benchmark must label cost as abstract probe cost",
    )
    return {
        "valid": True,
        "result_sha256": replay["result_sha256"],
        "source_manifest_verified": True,
        "evidence_class": retained.get("evidence_class"),
    }


def _verify_operator_report_envelope(retained: Mapping[str, Any]) -> None:
    expected_fields = {
        "schema",
        "benchmark_definition",
        "source_manifest",
        "runtime_manifest",
        "results",
        "summary",
        "deterministic_results_sha256",
        "claims",
        "limitations",
        "evaluator_attestation",
        "report_sha256",
    }
    _require(
        set(retained) == expected_fields,
        "operator study report fields are invalid",
    )
    _require(
        retained.get("schema") == OPERATOR_REPORT_SCHEMA,
        "operator study report schema is invalid",
    )
    report_sha256 = retained.get("report_sha256")
    _require(
        isinstance(report_sha256, str)
        and hmac.compare_digest(report_sha256, OPERATOR_REPORT_SHA256),
        "operator retained report SHA-256 is not the reviewed value",
    )
    semantic = dict(retained)
    semantic.pop("report_sha256")
    recomputed = _operator_sha256_json(semantic)
    _require(
        hmac.compare_digest(report_sha256, recomputed),
        "operator study report SHA-256 mismatch",
    )


def _verify_operator_benchmark_definition(retained: Mapping[str, Any]) -> None:
    definition = retained.get("benchmark_definition")
    _require(
        isinstance(definition, Mapping),
        "operator benchmark definition is missing",
    )
    assert isinstance(definition, Mapping)
    _require(
        definition.get("hmac_key_scope") == "public_default_reproducibility_key",
        "operator benchmark HMAC key scope is invalid",
    )
    digest = definition.get("benchmark_definition_sha256")
    _require(
        isinstance(digest, str)
        and hmac.compare_digest(digest, OPERATOR_BENCHMARK_DEFINITION_SHA256),
        "operator benchmark-definition SHA-256 is not the reviewed value",
    )
    body = dict(definition)
    body.pop("benchmark_definition_sha256", None)
    _require(
        hmac.compare_digest(digest, _operator_sha256_json(body)),
        "operator benchmark-definition SHA-256 mismatch",
    )
    default_definition = OperatorBenchmarkConfig().public_identity()
    _require(
        _operator_canonical_bytes(definition)
        == _operator_canonical_bytes(default_definition),
        "operator benchmark definition is not the reviewed full preset",
    )


def _verify_operator_source_manifest(retained: Mapping[str, Any]) -> None:
    manifest = retained.get("source_manifest")
    _require(isinstance(manifest, Mapping), "operator source manifest is missing")
    assert isinstance(manifest, Mapping)
    digest = manifest.get("manifest_sha256")
    _require(
        isinstance(digest, str)
        and hmac.compare_digest(digest, OPERATOR_SOURCE_MANIFEST_SHA256),
        "operator source-manifest SHA-256 is not the reviewed value",
    )
    body = dict(manifest)
    body.pop("manifest_sha256", None)
    _require(
        hmac.compare_digest(digest, _operator_sha256_json(body)),
        "operator source-manifest SHA-256 mismatch",
    )
    current = _current_operator_source_manifest()
    _require(
        hmac.compare_digest(
            str(current.get("manifest_sha256")), OPERATOR_SOURCE_MANIFEST_SHA256
        ),
        "current operator source-manifest SHA-256 is not the reviewed value",
    )
    _require(
        _operator_canonical_bytes(manifest) == _operator_canonical_bytes(current),
        "operator study source manifest drift",
    )


def _verify_operator_runtime_manifest(retained: Mapping[str, Any]) -> str:
    manifest = retained.get("runtime_manifest")
    _require(isinstance(manifest, Mapping), "operator runtime manifest is missing")
    assert isinstance(manifest, Mapping)
    _require(
        manifest.get("schema") == OPERATOR_RUNTIME_MANIFEST_SCHEMA,
        "operator runtime-manifest schema is invalid",
    )
    digest = manifest.get("runtime_manifest_sha256")
    _require(
        isinstance(digest, str)
        and hmac.compare_digest(digest, OPERATOR_RUNTIME_MANIFEST_SHA256),
        "operator runtime-manifest SHA-256 is not the reviewed value",
    )
    body = dict(manifest)
    body.pop("runtime_manifest_sha256", None)
    _require(
        hmac.compare_digest(digest, _operator_sha256_json(body)),
        "operator runtime-manifest SHA-256 mismatch",
    )
    current = _operator_current_runtime_manifest()
    _require(
        _operator_canonical_bytes(manifest) == _operator_canonical_bytes(current),
        "operator study runtime manifest drift",
    )
    return digest


def _verify_operator_deterministic_results(retained: Mapping[str, Any]) -> None:
    results = retained.get("results")
    _require(isinstance(results, Mapping), "operator study results are missing")
    assert isinstance(results, Mapping)
    digest = retained.get("deterministic_results_sha256")
    _require(
        isinstance(digest, str)
        and hmac.compare_digest(digest, OPERATOR_DETERMINISTIC_RESULTS_SHA256),
        "operator deterministic-results SHA-256 is not the reviewed value",
    )
    recomputed = _operator_sha256_json(_operator_deterministic_projection(results))
    _require(
        hmac.compare_digest(digest, recomputed),
        "operator deterministic-results SHA-256 mismatch",
    )


def _verify_operator_hmac(retained: Mapping[str, Any]) -> None:
    default_config = OperatorBenchmarkConfig()
    _require(
        default_config.evaluator_key_id == OPERATOR_REPRODUCIBILITY_KEY_ID
        and default_config.evaluator_signing_key
        == OPERATOR_PUBLIC_DEFAULT_REPRODUCIBILITY_KEY,
        "operator default reproducibility key identity drift",
    )
    attestation = retained.get("evaluator_attestation")
    _require(
        isinstance(attestation, Mapping),
        "operator evaluator attestation is missing",
    )
    assert isinstance(attestation, Mapping)
    _require(
        set(attestation)
        == {"schema", "evaluator_key_id", "body_sha256", "hmac_sha256"},
        "operator evaluator attestation fields are invalid",
    )
    _require(
        attestation.get("schema")
        == "metaclaw.operator-observability-study-attestation/1.0",
        "operator evaluator attestation schema is invalid",
    )
    _require(
        attestation.get("evaluator_key_id") == OPERATOR_REPRODUCIBILITY_KEY_ID,
        "operator evaluator reproducibility key ID is invalid",
    )
    body_sha256 = attestation.get("body_sha256")
    _require(
        isinstance(body_sha256, str)
        and hmac.compare_digest(body_sha256, OPERATOR_ATTESTATION_BODY_SHA256),
        "operator attestation body SHA-256 is not the reviewed value",
    )
    supplied_hmac = attestation.get("hmac_sha256")
    _require(
        isinstance(supplied_hmac, str)
        and hmac.compare_digest(supplied_hmac, OPERATOR_ATTESTATION_HMAC_SHA256),
        "operator attestation HMAC is not the reviewed value",
    )
    semantic = dict(retained)
    semantic.pop("report_sha256", None)
    body = {
        key: value for key, value in semantic.items() if key != "evaluator_attestation"
    }
    recomputed_body_sha256 = _operator_sha256_json(body)
    _require(
        hmac.compare_digest(body_sha256, recomputed_body_sha256),
        "operator attestation body SHA-256 mismatch",
    )
    recomputed_hmac = hmac.new(
        OPERATOR_PUBLIC_DEFAULT_REPRODUCIBILITY_KEY,
        _operator_canonical_bytes(body),
        hashlib.sha256,
    ).hexdigest()
    _require(
        hmac.compare_digest(supplied_hmac, recomputed_hmac),
        "operator attestation HMAC mismatch",
    )


def _verify_operator_claim_scope(retained: Mapping[str, Any]) -> None:
    claims = retained.get("claims")
    limitations = retained.get("limitations")
    _require(isinstance(claims, Mapping), "operator study claims are missing")
    _require(
        isinstance(limitations, Mapping),
        "operator study limitations are missing",
    )
    assert isinstance(claims, Mapping)
    _require(
        _operator_canonical_bytes(claims)
        == _operator_canonical_bytes(OPERATOR_EXPECTED_CLAIMS),
        "operator study claim contract drift",
    )
    assert isinstance(limitations, Mapping)
    _require(
        limitations.get("attestation") == OPERATOR_EXPECTED_ATTESTATION_LIMITATION,
        "operator attestation limitation drift",
    )
    _require(
        limitations.get("native_solver") == "not_run",
        "operator artifact must state that no native solver was run",
    )


def _operator_semantic_replay_status(
    retained: Mapping[str, Any], *, execute: bool
) -> dict[str, Any]:
    if not execute:
        return {
            "status": "previously_witnessed_not_executed_now",
            "requested": False,
            "executed_now": False,
            "verified_now": False,
            "witness_scope": ("out_of_band_retention_run_not_independent_attestation"),
        }
    try:
        replay = replay_operator_observability_benchmark(
            retained,
            trusted_evaluator_keys={
                OPERATOR_REPRODUCIBILITY_KEY_ID: (
                    OPERATOR_PUBLIC_DEFAULT_REPRODUCIBILITY_KEY
                )
            },
        )
    except OperatorObservabilityBenchmarkError as error:
        raise StudyVerificationError(
            f"operator semantic replay failed: {error}"
        ) from error
    _require(replay.get("valid") is True, "operator semantic replay failed")
    _require(
        replay.get("semantic_replay_verified") is True,
        "operator semantic replay did not verify deterministic semantics",
    )
    return {
        "status": "verified_in_this_invocation",
        "requested": True,
        "executed_now": True,
        "verified_now": True,
        "witness_scope": "local_same_source_recomputation_not_independent_attestation",
    }


def _verify_operator(path: Path, *, execute_semantic_replay: bool) -> dict[str, Any]:
    file_sha256 = _sha256_file(path)
    _require(
        hmac.compare_digest(file_sha256, OPERATOR_ARTIFACT_FILE_SHA256),
        "operator artifact file SHA-256 is not the reviewed retained value",
    )
    retained = _load_json_object(path, "operator observability artifact")
    _require(
        hmac.compare_digest(_sha256_file(path), file_sha256),
        "operator artifact changed while it was being verified",
    )
    _verify_operator_report_envelope(retained)
    _verify_operator_benchmark_definition(retained)
    _verify_operator_source_manifest(retained)
    runtime_manifest_sha256 = _verify_operator_runtime_manifest(retained)
    _verify_operator_deterministic_results(retained)
    _verify_operator_hmac(retained)
    _verify_operator_claim_scope(retained)
    return {
        "valid": True,
        "artifact_file_sha256": file_sha256,
        "report_sha256": retained["report_sha256"],
        "deterministic_results_sha256": retained["deterministic_results_sha256"],
        "benchmark_definition_sha256": retained["benchmark_definition"][
            "benchmark_definition_sha256"
        ],
        "source_manifest_sha256": retained["source_manifest"]["manifest_sha256"],
        "source_manifest_verified_against_current_files": True,
        "runtime_manifest_sha256": runtime_manifest_sha256,
        "runtime_manifest_verified_against_current_runtime": True,
        "hmac_integrity_tag_verified": True,
        "hmac_key_publicly_embedded_in_source": True,
        "hmac_authenticity_or_nonrepudiation": False,
        "hmac_independent_attestation": False,
        "hmac_key_scope": retained["benchmark_definition"]["hmac_key_scope"],
        "hmac_integrity_scope": (
            "public_default_reproducibility_key_not_authenticity_or_nonrepudiation"
        ),
        "semantic_replay": _operator_semantic_replay_status(
            retained, execute=execute_semantic_replay
        ),
        "native_solver_evidence": False,
        "independent_scientific_validation": False,
        "performance_claim_authorized": False,
    }


def _verify_native_runs(
    directories: tuple[Path, ...], *, require_local_runtime: bool
) -> dict[str, Any]:
    _require(
        len(directories) == 3,
        "the retained native study must contain one base run and two reruns",
    )
    replay_rows: list[dict[str, Any]] = []
    for directory in directories:
        report_path = directory / "native-calibration-report.json"
        retained_report = _load_json_object(
            report_path, f"native report {directory.name}"
        )
        _require_false(
            retained_report,
            "performance_claim_authorized",
            f"native report {directory.name}",
        )
        for independence_key in (
            "independent_evaluator_attestation",
            "native_execution_independently_verified",
            "independent_scientific_validation",
        ):
            independence_value = retained_report.get(independence_key)
            _require(
                independence_value is None or independence_value is False,
                f"native report {directory.name}.{independence_key} "
                "must not claim independence",
            )
        replay = verify_native_openems(
            report_path, require_local_runtime=require_local_runtime
        )
        _require(
            replay.get("verified") is True,
            f"native artifact replay failed for {directory.name}: "
            f"{replay.get('errors')}",
        )
        _require_false(
            replay,
            "native_execution_independently_verified",
            f"native replay {directory.name}",
        )
        _require_false(
            replay,
            "performance_claim_authorized",
            f"native replay {directory.name}",
        )
        _require(
            replay.get("sparameters_recomputed_from_raw_traces") is False,
            f"native replay {directory.name} overstates raw-trace verification",
        )
        replay_rows.append(
            {
                "directory": directory.name,
                "source_report_sha256": replay["source_report_sha256"],
                "artifact_count": replay["verified_artifact_count"],
                "local_runtime_identity_verified": replay[
                    "local_runtime_identity_verified"
                ],
            }
        )
    return {
        "valid": True,
        "run_count": len(replay_rows),
        "native_execution_independently_verified": False,
        "performance_claim_authorized": False,
        "runs": replay_rows,
    }


def _verify_native_certificate(base_array: Path, retained_path: Path) -> dict[str, Any]:
    retained = _load_json_object(retained_path, "native certificate artifact")
    recomputed = evaluate_native_certificate(base_array)
    _require_canonical_equal(
        recomputed, retained, "native certificate calibration artifact"
    )
    _require_false(
        retained,
        "independent_evaluator_attestation",
        "native certificate artifact",
    )
    _require_false(
        retained,
        "performance_claim_authorized",
        "native certificate artifact",
    )
    _require_false(
        retained,
        "optimization_time_reduction_claimed",
        "native certificate artifact",
    )
    _require(
        retained.get("solver_run_reduction_factor") == 1.0,
        "native certificate must not claim fewer solver runs",
    )
    _require(
        retained.get("certificate_replay_valid") is True,
        "native certificate semantic replay failed",
    )
    return {
        "valid": True,
        "certificate_report_sha256": retained["certificate_report_sha256"],
        "exact_classification_accuracy": retained["exact_classification_accuracy"],
        "solver_run_reduction_factor": 1.0,
    }


def _verify_native_repeatability(
    base_array: Path, repeat_arrays: list[Path], retained_path: Path
) -> dict[str, Any]:
    retained = _load_json_object(retained_path, "native repeatability artifact")
    recomputed = evaluate_native_repeatability(base_array, repeat_arrays)
    _require_canonical_equal(recomputed, retained, "native repeatability artifact")
    _require_false(
        retained,
        "independent_evaluator_attestation",
        "native repeatability artifact",
    )
    _require_false(
        retained,
        "performance_claim_authorized",
        "native repeatability artifact",
    )
    _require(
        retained.get("solver_run_reduction_factor") == 1.0,
        "native repeatability must not claim fewer solver runs",
    )
    _require(
        retained.get("certificate_compiled_once_from_run_index") == 0,
        "native repeatability did not freeze the certificate on the base run",
    )
    _require(
        retained.get("all_classification_replays_valid") is True,
        "native repeatability contains an invalid classification replay",
    )
    return {
        "valid": True,
        "certificate_report_sha256": retained["certificate_report_sha256"],
        "run_count": len(retained["run_summaries"]),
        "classification_count": len(retained["classifications"]),
        "exact_classification_accuracy": retained["exact_classification_accuracy"],
        "solver_run_reduction_factor": 1.0,
    }


def _orbit_artifact_variants(current: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Return the exact full and CLI-compact encodings accepted by the gate."""

    full = dict(current)
    full_verified = {**full, "frozen_snapshot_verified": True}
    compact_verified = dict(full_verified)
    compact_verified.pop("cases", None)
    return full, full_verified, compact_verified


def _verify_orbit(path: Path) -> dict[str, Any]:
    current = run_orbit_benchmark()
    projection = {
        "artifact_sha256": current.get("artifact_sha256"),
        "aggregate": current.get("aggregate"),
        "before_after": current.get("before_after"),
    }
    _require_canonical_equal(
        projection, FROZEN_EXPECTED_METRICS, "orbit frozen metrics"
    )
    retained = _load_json_object(path, "orbit role benchmark artifact")
    retained_bytes = _canonical_bytes(retained)
    _require(
        any(
            retained_bytes == _canonical_bytes(candidate)
            for candidate in _orbit_artifact_variants(current)
        ),
        "orbit role benchmark artifact canonical replay mismatch",
    )
    aggregate = current["aggregate"]["orbit_active"]
    _require(
        aggregate["false_claim_rate_per_claim"] == 0.0,
        "orbit active selector has a nonzero false-claim rate",
    )
    return {
        "valid": True,
        "artifact_sha256": current["artifact_sha256"],
        "case_count": current["frozen_case_count"],
        "correct_decision_rate": aggregate["correct_decision_rate"],
        "false_claim_rate_per_claim": aggregate["false_claim_rate_per_claim"],
    }


def verify_observability_study(
    paths: StudyPaths | None = None,
    *,
    require_local_runtime: bool = False,
    replay_operator_semantics: bool = False,
) -> dict[str, Any]:
    """Verify retained artifacts or raise ``StudyVerificationError``.

    ``replay_operator_semantics`` opts into the expensive full operator-study
    recomputation.  Fast verification still binds the exact artifact, internal
    digests, public-default-key HMAC integrity tag, deterministic projection,
    and current sources.
    """

    if replay_operator_semantics:
        raise StudyVerificationError('Original semantic replay requires the retained original source generation; current YAML2 kernels cannot replay it')
    paths = paths or StudyPaths.from_root()
    try:
        synthetic = _verify_synthetic(paths.synthetic_artifact)
        operator = _verify_operator(
            paths.operator_artifact,
            execute_semantic_replay=replay_operator_semantics,
        )
        native = _verify_native_runs(
            paths.native_directories,
            require_local_runtime=require_local_runtime,
        )
        base_array = paths.native_directories[0] / "native-sparameters.npz"
        repeat_arrays = [
            directory / "native-sparameters.npz"
            for directory in paths.native_directories[1:]
        ]
        native_certificate = _verify_native_certificate(
            base_array, paths.native_certificate_artifact
        )
        native_repeatability = _verify_native_repeatability(
            base_array,
            repeat_arrays,
            paths.native_repeatability_artifact,
        )
        orbit = _verify_orbit(paths.orbit_artifact)
    except StudyVerificationError:
        raise
    except Exception as error:
        raise StudyVerificationError(
            f"study replay dependency failed: {type(error).__name__}: {error}"
        ) from error
    return {
        "schema": "metaclaw.observability-study-replay/2.0",
        "verified": True,
        "independent_scientific_validation": False,
        "performance_claim_authorized": False,
        "checks": {
            "synthetic": synthetic,
            "operator_observability": operator,
            "native_v4": native,
            "native_certificate": native_certificate,
            "native_repeatability": native_repeatability,
            "orbit_role_binding": orbit,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-local-runtime",
        action="store_true",
        help="also bind native reports to the locally installed openEMS binary",
    )
    parser.add_argument(
        "--replay-operator-semantics",
        action="store_true",
        help=(
            "also rerun the complete operator study (approximately eight minutes); "
            "the default performs exact fast integrity checks only"
        ),
    )
    args = parser.parse_args(argv)
    try:
        result = verify_observability_study(
            require_local_runtime=args.require_local_runtime,
            replay_operator_semantics=args.replay_operator_semantics,
        )
    except StudyVerificationError as error:
        print(
            yaml_io.dumps({
                    "schema": "metaclaw.observability-study-replay/2.0",
                    "verified": False,
                    "error": str(error),
                }, sort_keys=True)
        )
        return 1
    print(yaml_io.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
