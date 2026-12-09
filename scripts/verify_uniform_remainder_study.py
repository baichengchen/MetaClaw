#!/usr/bin/env python3
"""Fail-closed gate for the frozen uniform-remainder mechanism study.

The default path is intentionally fast: it verifies reviewed file identities,
all internal digests, the source/runtime manifests, claim scope, and the
public-default-key HMAC without rerunning the experiment.  Full deterministic
semantic recomputation is opt-in because it is materially more expensive.
Neither mode is independent scientific attestation.
"""

from __future__ import annotations

import argparse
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
from scientific_compiler.uniform_remainder_benchmark import (  # noqa: E402
    PUBLIC_DEFAULT_INTEGRITY_KEY,
    _runtime_manifest as _current_runtime_manifest,
    replay_uniform_remainder_benchmark,
)


# This inspector retains the original evidence identity, never the new YAML one.
from canonical_jcs import jcs_json as _original_jcs, sha256_jcs as _original_identity

def _canonical_json_bytes(value):
    return _original_jcs(value).encode('utf-8')

def _sha256_json(value):
    return _original_identity(value)[1]


class UniformRemainderStudyVerificationError(RuntimeError):
    """Raised when a retained identity or scoped claim fails closed."""


DEFAULT_ARTIFACT = (
    ROOT / "research" / "artifacts" / "uniform_remainder_benchmark_2026-08-14.json"
)

# Reviewed retention anchors.  These constants must only change through an
# explicit artifact/source review; they must never be inferred from the file
# currently under verification.
UNIFORM_ARTIFACT_FILE_SHA256 = (
    "7c83073f0d932122aa644257ab864ab5d5cf1325135e527e3f261e0a54ef4b63"
)
UNIFORM_REPORT_SHA256 = (
    "88cee7ca0381b2fff2ccc8fe8c3c796ea54984eb15ebcfe522f126dec40695ae"
)
UNIFORM_DETERMINISTIC_RESULTS_SHA256 = (
    "db336ee84fc10cd2be40d05ea38507a07c193d7a8d4ca9d234967f694a3c205e"
)
UNIFORM_BENCHMARK_DEFINITION_SHA256 = (
    "e7c4e59f6e0fba01929baa326e474e54c54f133ce7c6730058074903c57411b9"
)
UNIFORM_SOURCE_MANIFEST_SHA256 = (
    "3dc209f2e5d1a9f475fa6cb9890a2f15ef5f075ed3ece6f5c49edc8a00a5da62"
)
UNIFORM_RUNTIME_MANIFEST_SHA256 = (
    "8efb90b9b4de9dc9346e5e61a6c4205e379f67a2ceab9721ad2a07616502ae8a"
)
UNIFORM_INTEGRITY_BODY_SHA256 = (
    "3c1d4d2ce086f97d9651c1e126a68c14badd4da9a9b675b78386ea77c9dfafe7"
)
UNIFORM_INTEGRITY_HMAC_SHA256 = (
    "52e23430a04cc49d65c9e2b811d3fda876460ecb3f2e3f0bf8774052a67f3201"
)
UNIFORM_REPRODUCIBILITY_KEY_ID = "metaclaw-uniform-remainder-evaluator-v1"

FROZEN_STUDY_FILE_SHA256 = {
    "python/simulation/scientific_compiler/uniform_goal_remainder.py": (
        "7080e2de74cea6f699cd22ad979c9443e2945f356fd31c9c4cab0a530149b768"
    ),
    "python/simulation/test_uniform_goal_remainder.py": (
        "c82258c1f1c2b20619f78670c3f2ba5df93938af84efc3f629d52e866d9beaed"
    ),
    "python/simulation/scientific_compiler/uniform_remainder_benchmark.py": (
        "fd6740180f6b92be7d3937f13ddfcf54befa806bb1a3eca30e760704e1c05de7"
    ),
    "python/simulation/test_uniform_remainder_benchmark.py": (
        "18045c1b38e11ec72fe60df92535f4d70d7e0cac81959878217a56aceb040168"
    ),
}

SOURCE_ENTRY_IDENTITIES = {
    "python/simulation/canonical_jcs.py": (
        "canonical_jcs",
        "dfaa743f77d7c411000938e69331fcc6ff92e876f0fe7291e89204f3fc075b23",
    ),
    "python/simulation/scientific_compiler/operator_observability_benchmark.py": (
        "operator_observability_benchmark",
        "1f74c90199fd7d912243474e8083e42e348f4cd1e085cf8207df4abd48510f93",
    ),
    "python/simulation/scientific_compiler/operator_signature_compiler.py": (
        "operator_signature_compiler",
        "12304d90b8298e058fd480111d5e7781766f75b968994ef4d627ec20f9e33e9d",
    ),
    "python/simulation/scientific_compiler/uniform_goal_remainder.py": (
        "uniform_goal_remainder",
        "7080e2de74cea6f699cd22ad979c9443e2945f356fd31c9c4cab0a530149b768",
    ),
    "python/simulation/scientific_compiler/uniform_remainder_benchmark.py": (
        "uniform_remainder_benchmark",
        "fd6740180f6b92be7d3937f13ddfcf54befa806bb1a3eca30e760704e1c05de7",
    ),
}

EXPECTED_CLAIMS = {
    "affine_A_only_zero_delta_b_zero_delta_C_enforced": True,
    "hmac_authenticity_or_nonrepudiation": False,
    "hmac_reproducible_integrity_only": True,
    "maxwell_physics_certified": False,
    "minimum_cost_subset_over_declared_finite_probe_catalog_proven_by_exact_enumeration": True,
    "native_scale_acceleration": False,
    "native_solver_evidence": False,
    "new_neumann_or_krylov_theorem_claimed": False,
    "non_affine_rejection_execution_claimed": False,
    "novelty_claim_authorized": False,
    "performance_claim_authorized": False,
    "public_default_reproducibility_key_used": True,
    "signed_interval_validation_is_not_certificate_construction": True,
    "target_weighted_neumann_output_moment_certificate_evaluated": True,
    "third_party_attestation": False,
    "uniform_bound_is_conditional_on_supplied_affine_A_only_path_and_covariance": True,
    "unsupported_non_affine_path_marked_out_of_scope": True,
}

EXPECTED_LIMITATIONS = {
    "affine_path": (
        "certificate applies only to the supplied finite-dimensional affine "
        "A-only path; exact delta_b=0 and delta_C=0 are enforced"
    ),
    "covariance": "conditional on the evaluator-supplied covariance",
    "cross_probe_noise": (
        "block-diagonal frequency independence is declared, not estimated"
    ),
    "floating_point": (
        "residual-inflated finite-dimensional direct solves without "
        "directed-rounding interval arithmetic"
    ),
    "integrity_envelope": (
        "public-default-key HMAC is reproducible integrity only, not "
        "authentication, nonrepudiation, or independent attestation"
    ),
    "model": "synthetic_sparse_lossy_scalar_TE_mechanism",
    "native_solver": "not_run",
    "novelty": "not_established_by_this_mechanism_experiment",
    "output_channel_order": (
        "measurement then diagnostic channel IDs and ordered C/covariance row "
        "hashes are content-bound before entering the kernel"
    ),
    "robustness_design": (
        "one-factor-at-a-time sweeps only; joint interactions among radius, "
        "noise, grid, and direction were not evaluated"
    ),
    "tangent_separation": (
        "uses the operator-certified floating tangent after direct/adjoint "
        "parity checks; it is not an interval lower bound on sensitivity"
    ),
    "validation": "121-point grid is validation evidence not a proof",
    "validation_ancestry": (
        "semantic reassembly is a separate code path from the declared tangent "
        "payload but shares the benchmark repository/process; independent or "
        "disjoint implementation ancestry is not claimed"
    ),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise UniformRemainderStudyVerificationError(message)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise UniformRemainderStudyVerificationError(
            f"could not hash retained file {path}: {error}"
        ) from error
    return digest.hexdigest()


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise UniformRemainderStudyVerificationError(
                f"duplicate JSON object key: {key}"
            )
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise UniformRemainderStudyVerificationError(
        f"non-finite JSON token is forbidden: {value}"
    )


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = original_json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_nonfinite_json,
        )
    except UniformRemainderStudyVerificationError:
        raise
    except (OSError, UnicodeError, original_json.JSONDecodeError) as error:
        raise UniformRemainderStudyVerificationError(
            f"could not load uniform-remainder artifact {path}: {error}"
        ) from error
    _require(isinstance(value, dict), "uniform-remainder artifact must be an object")
    return value


def _verify_frozen_files() -> dict[str, str]:
    verified: dict[str, str] = {}
    for relative_path, expected in FROZEN_STUDY_FILE_SHA256.items():
        actual = _file_sha256(ROOT / relative_path)
        _require(
            hmac.compare_digest(actual, expected),
            f"frozen uniform-remainder file SHA-256 drift: {relative_path}",
        )
        verified[relative_path] = actual
    return verified


def _verify_internal_digests(report: Mapping[str, Any]) -> None:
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
        "integrity_envelope",
        "report_sha256",
    }
    _require(set(report) == expected_fields, "uniform-remainder report fields drifted")
    _require(
        report.get("schema") == "metaclaw.uniform-remainder-study-report/1.0",
        "uniform-remainder report schema drifted",
    )
    semantic = dict(report)
    retained_report_sha256 = semantic.pop("report_sha256", None)
    _require(
        retained_report_sha256 == UNIFORM_REPORT_SHA256,
        "uniform-remainder reviewed report SHA-256 drifted",
    )
    _require(
        retained_report_sha256 == _sha256_json(semantic),
        "uniform-remainder internal report SHA-256 mismatch",
    )

    definition = report.get("benchmark_definition")
    _require(isinstance(definition, Mapping), "benchmark definition must be an object")
    definition_body = dict(definition)
    definition_sha256 = definition_body.pop("benchmark_definition_sha256", None)
    _require(
        definition_sha256 == UNIFORM_BENCHMARK_DEFINITION_SHA256,
        "uniform-remainder benchmark-definition identity drifted",
    )
    _require(
        definition_sha256 == _sha256_json(definition_body),
        "uniform-remainder benchmark-definition SHA-256 mismatch",
    )
    _require(
        definition.get("evaluator_key_id") == UNIFORM_REPRODUCIBILITY_KEY_ID,
        "uniform-remainder evaluator key ID drifted",
    )
    _require(
        definition.get("hmac_key_scope") == "public_default_reproducibility_key",
        "uniform-remainder retained key scope must remain public-default",
    )
    for key in (
        "native_solver_evidence",
        "maxwell_physics_certified",
        "performance_claim_authorized",
    ):
        _require(definition.get(key) is False, f"benchmark_definition.{key} drifted")

    results_sha256 = report.get("deterministic_results_sha256")
    _require(
        results_sha256 == UNIFORM_DETERMINISTIC_RESULTS_SHA256,
        "uniform-remainder deterministic-results identity drifted",
    )
    _require(
        results_sha256 == _sha256_json(report.get("results")),
        "uniform-remainder deterministic-results SHA-256 mismatch",
    )


def _verify_source_manifest(report: Mapping[str, Any]) -> None:
    manifest = report.get("source_manifest")
    _require(isinstance(manifest, Mapping), "source manifest must be an object")
    _require(
        manifest.get("schema") == "metaclaw.uniform-remainder-source-manifest/1.0",
        "uniform-remainder source-manifest schema drifted",
    )
    body = dict(manifest)
    manifest_sha256 = body.pop("manifest_sha256", None)
    _require(
        manifest_sha256 == UNIFORM_SOURCE_MANIFEST_SHA256,
        "uniform-remainder source-manifest identity drifted",
    )
    _require(
        manifest_sha256 == _sha256_json(body),
        "uniform-remainder source-manifest SHA-256 mismatch",
    )
    rows = manifest.get("entries")
    _require(isinstance(rows, list), "source-manifest entries must be a list")
    expected_rows = [
        {"component_id": component_id, "path": path, "sha256": sha256}
        for path, (component_id, sha256) in sorted(SOURCE_ENTRY_IDENTITIES.items())
    ]
    _require(rows == expected_rows, "uniform-remainder source entries drifted")
    for path, (_, expected) in SOURCE_ENTRY_IDENTITIES.items():
        actual = _file_sha256(ROOT / path)
        _require(
            hmac.compare_digest(actual, expected),
            f"uniform-remainder source hash drift: {path}",
        )


def _verify_runtime_manifest(report: Mapping[str, Any]) -> None:
    manifest = report.get("runtime_manifest")
    _require(isinstance(manifest, Mapping), "runtime manifest must be an object")
    _require(
        manifest.get("schema") == "metaclaw.uniform-remainder-runtime-manifest/1.0",
        "uniform-remainder runtime-manifest schema drifted",
    )
    body = dict(manifest)
    manifest_sha256 = body.pop("runtime_manifest_sha256", None)
    _require(
        manifest_sha256 == UNIFORM_RUNTIME_MANIFEST_SHA256,
        "uniform-remainder runtime-manifest identity drifted",
    )
    _require(
        manifest_sha256 == _sha256_json(body),
        "uniform-remainder runtime-manifest SHA-256 mismatch",
    )
    _require(
        report["runtime_manifest"] == _current_runtime_manifest(),
        "uniform-remainder runtime manifest does not match this runtime",
    )


def _verify_integrity_envelope(report: Mapping[str, Any]) -> None:
    envelope = report.get("integrity_envelope")
    _require(isinstance(envelope, Mapping), "integrity envelope must be an object")
    _require(
        set(envelope)
        == {
            "schema",
            "evaluator_key_id",
            "body_sha256",
            "hmac_sha256",
        },
        "uniform-remainder integrity-envelope fields drifted",
    )
    _require(
        envelope.get("schema") == "metaclaw.uniform-remainder-study-integrity/1.0",
        "uniform-remainder integrity-envelope schema drifted",
    )
    _require(
        envelope.get("evaluator_key_id") == UNIFORM_REPRODUCIBILITY_KEY_ID,
        "uniform-remainder integrity-envelope key ID drifted",
    )
    semantic = dict(report)
    semantic.pop("report_sha256", None)
    body = {
        key: value for key, value in semantic.items() if key != "integrity_envelope"
    }
    _require(
        envelope.get("body_sha256") == UNIFORM_INTEGRITY_BODY_SHA256,
        "uniform-remainder integrity body identity drifted",
    )
    _require(
        envelope.get("body_sha256") == _sha256_json(body),
        "uniform-remainder integrity body SHA-256 mismatch",
    )
    expected_hmac = hmac.new(
        PUBLIC_DEFAULT_INTEGRITY_KEY,
        _canonical_json_bytes(body),
        hashlib.sha256,
    ).hexdigest()
    _require(
        envelope.get("hmac_sha256") == UNIFORM_INTEGRITY_HMAC_SHA256,
        "uniform-remainder reviewed HMAC identity drifted",
    )
    _require(
        hmac.compare_digest(str(envelope.get("hmac_sha256")), expected_hmac),
        "uniform-remainder public-default-key HMAC mismatch",
    )


def _verify_claim_scope(report: Mapping[str, Any]) -> None:
    _require(
        report.get("claims") == EXPECTED_CLAIMS, "uniform-remainder claims drifted"
    )
    _require(
        report.get("limitations") == EXPECTED_LIMITATIONS,
        "uniform-remainder limitations drifted",
    )
    summary = report.get("summary")
    _require(
        isinstance(summary, Mapping), "uniform-remainder summary must be an object"
    )
    for key in (
        "native_solver_evidence",
        "maxwell_physics_certified",
        "performance_claim_authorized",
    ):
        _require(summary.get(key) is False, f"uniform-remainder summary.{key} drifted")
    _require(
        summary.get("non_affine_stress_terminal")
        == "not_attempted_unsupported_non_affine_family",
        "uniform-remainder non-affine terminal drifted",
    )


def _semantic_replay_status(
    report: Mapping[str, Any], *, execute: bool
) -> dict[str, Any]:
    if not execute:
        return {
            "status": "not_executed_in_this_invocation",
            "requested": False,
            "executed_now": False,
            "verified_now": False,
            "witness_scope": "fast_retained_identity_check_only",
        }
    try:
        replay = replay_uniform_remainder_benchmark(
            report,
            trusted_integrity_keys={
                UNIFORM_REPRODUCIBILITY_KEY_ID: PUBLIC_DEFAULT_INTEGRITY_KEY
            },
        )
    except Exception as error:
        raise UniformRemainderStudyVerificationError(
            f"uniform-remainder semantic replay failed: {error}"
        ) from error
    for key in (
        "valid",
        "source_manifest_verified",
        "runtime_manifest_verified",
        "semantic_replay_verified",
        "benchmark_definition_semantics_verified",
        "claim_semantics_verified",
        "limitation_semantics_verified",
    ):
        _require(replay.get(key) is True, f"semantic replay did not verify {key}")
    for key in (
        "native_solver_evidence",
        "maxwell_physics_certified",
        "performance_claim_authorized",
    ):
        _require(replay.get(key) is False, f"semantic replay overstated {key}")
    return {
        "status": "verified_in_this_invocation",
        "requested": True,
        "executed_now": True,
        "verified_now": True,
        "witness_scope": "local_same_source_recomputation_not_independent_attestation",
    }


def verify_uniform_remainder_study(
    artifact_path: str | Path = DEFAULT_ARTIFACT,
    *,
    replay_semantics: bool = False,
) -> dict[str, Any]:
    """Verify the frozen study, optionally rerunning its full semantics."""

    if replay_semantics:
        raise UniformRemainderStudyVerificationError('Original semantic replay requires the retained original source generation; current YAML2 kernels cannot replay it')
    path = Path(artifact_path).resolve()
    file_sha256 = _file_sha256(path)
    _require(
        hmac.compare_digest(file_sha256, UNIFORM_ARTIFACT_FILE_SHA256),
        "uniform-remainder artifact file SHA-256 is not the reviewed value",
    )
    frozen_files = _verify_frozen_files()
    report = _load_json_object(path)
    _require(
        hmac.compare_digest(_file_sha256(path), file_sha256),
        "uniform-remainder artifact changed while it was being verified",
    )
    _verify_internal_digests(report)
    _verify_source_manifest(report)
    _verify_runtime_manifest(report)
    _verify_integrity_envelope(report)
    _verify_claim_scope(report)
    semantic_replay = _semantic_replay_status(report, execute=replay_semantics)
    return {
        "schema": "metaclaw.uniform-remainder-study-replay/2.0",
        "verified": True,
        "artifact_file_sha256": file_sha256,
        "report_sha256": report["report_sha256"],
        "deterministic_results_sha256": report["deterministic_results_sha256"],
        "benchmark_definition_sha256": report["benchmark_definition"][
            "benchmark_definition_sha256"
        ],
        "source_manifest_sha256": report["source_manifest"]["manifest_sha256"],
        "runtime_manifest_sha256": report["runtime_manifest"][
            "runtime_manifest_sha256"
        ],
        "integrity_body_sha256": report["integrity_envelope"]["body_sha256"],
        "integrity_hmac_sha256": report["integrity_envelope"]["hmac_sha256"],
        "frozen_study_files": frozen_files,
        "source_manifest_verified_against_current_files": True,
        "runtime_manifest_verified_against_current_runtime": True,
        "hmac_integrity_tag_verified": True,
        "hmac_key_publicly_embedded_in_source": True,
        "hmac_authenticity_or_nonrepudiation": False,
        "independent_scientific_validation": False,
        "native_solver_evidence": False,
        "maxwell_physics_certified": False,
        "performance_claim_authorized": False,
        "semantic_replay": semantic_replay,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT,
        help="retained uniform-remainder report (defaults to the reviewed artifact)",
    )
    parser.add_argument(
        "--replay-semantics",
        action="store_true",
        help="rerun the complete deterministic experiment; default is identity-only",
    )
    args = parser.parse_args(argv)
    try:
        result = verify_uniform_remainder_study(
            args.artifact, replay_semantics=args.replay_semantics
        )
    except UniformRemainderStudyVerificationError as error:
        print(
            yaml_io.dumps({
                    "schema": "metaclaw.uniform-remainder-study-replay/2.0",
                    "verified": False,
                    "error": str(error),
                }, sort_keys=True)
        )
        return 1
    print(yaml_io.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
