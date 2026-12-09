from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import hmac
import json
from pathlib import Path

import pytest

import scripts.verify_observability_study as study_gate
from scripts.verify_observability_study import (
    OPERATOR_EXPECTED_ATTESTATION_LIMITATION,
    OPERATOR_EXPECTED_CLAIMS,
    OPERATOR_PUBLIC_DEFAULT_REPRODUCIBILITY_KEY,
    OPERATOR_REPRODUCIBILITY_KEY_ID,
    StudyPaths,
    StudyVerificationError,
    _load_json_object,
    _operator_canonical_bytes,
    _operator_deterministic_projection,
    _operator_semantic_replay_status,
    _operator_sha256_json,
    _require_canonical_equal,
    _require_false,
    _verify_operator,
    _verify_operator_benchmark_definition,
    _verify_operator_deterministic_results,
    _verify_operator_hmac,
    _verify_operator_claim_scope,
    _verify_operator_report_envelope,
    _verify_operator_runtime_manifest,
    _verify_operator_source_manifest,
    verify_observability_study,
)


ROOT = Path(__file__).resolve().parents[2]


# The retained synthetic study is an original JSON1 generation.  Since the
# YAML migration (5c831f67c) the current gate refuses original-generation
# replay outright instead of reaching the per-check drift messages, so the
# retained study fails closed at that boundary.
ORIGINAL_SYNTHETIC_REFUSAL = (
    "Original synthetic replay requires the retained original source generation"
)


def test_retained_observability_study_rejects_owner_test_drift() -> None:
    with pytest.raises(StudyVerificationError, match=ORIGINAL_SYNTHETIC_REFUSAL):
        verify_observability_study(StudyPaths.from_root(ROOT))


def test_synthetic_envelope_tamper_stops_before_other_checks(
    tmp_path: Path,
) -> None:
    paths = StudyPaths.from_root(ROOT)
    report = json.loads(paths.synthetic_artifact.read_text(encoding="utf-8"))
    report["primary_metrics"]["fault_localization_exact_rate"] = -1.0
    tampered = tmp_path / "tampered-synthetic.json"
    tampered.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(StudyVerificationError, match=ORIGINAL_SYNTHETIC_REFUSAL):
        verify_observability_study(replace(paths, synthetic_artifact=tampered))


def test_canonical_replay_rejects_semantic_change() -> None:
    with pytest.raises(StudyVerificationError, match="canonical replay mismatch"):
        _require_canonical_equal(
            {"accuracy": 1.0, "cost": 4},
            {"accuracy": 0.99, "cost": 4},
            "test artifact",
        )


def test_json_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    artifact = tmp_path / "duplicate.json"
    artifact.write_text('{"metric": 1, "metric": 2}', encoding="utf-8")

    with pytest.raises(StudyVerificationError, match="duplicate JSON key"):
        _load_json_object(artifact, "test artifact")


@pytest.mark.parametrize("value", [True, None, 0, "false"])
def test_claim_scope_requires_boolean_false(value: object) -> None:
    with pytest.raises(StudyVerificationError, match="exactly false"):
        _require_false(
            {"performance_claim_authorized": value},
            "performance_claim_authorized",
            "test",
        )


def test_claim_scope_accepts_only_boolean_false() -> None:
    _require_false(
        {"performance_claim_authorized": False},
        "performance_claim_authorized",
        "test",
    )


def _operator_report() -> dict[str, object]:
    path = StudyPaths.from_root(ROOT).operator_artifact
    return json.loads(path.read_text(encoding="utf-8"))


def test_operator_fast_gate_does_not_execute_semantic_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_replay(*args: object, **kwargs: object) -> None:
        raise AssertionError("expensive semantic replay was called")

    monkeypatch.setattr(
        study_gate,
        "replay_operator_observability_benchmark",
        forbidden_replay,
    )
    # The retained operator definition is benchmark schema 1.0; the current
    # preset is 2.0 (5c831f67c), so the definition check refuses first.
    with pytest.raises(
        StudyVerificationError,
        match="operator benchmark definition is not the reviewed full preset",
    ):
        _verify_operator(
            StudyPaths.from_root(ROOT).operator_artifact,
            execute_semantic_replay=False,
        )


def test_operator_semantic_replay_is_explicit_and_live_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, object]] = []

    def witnessed_replay(
        retained: object, *, trusted_evaluator_keys: object
    ) -> dict[str, object]:
        calls.append((retained, trusted_evaluator_keys))
        return {"valid": True, "semantic_replay_verified": True}

    monkeypatch.setattr(
        study_gate,
        "replay_operator_observability_benchmark",
        witnessed_replay,
    )
    report = _operator_report()
    status = _operator_semantic_replay_status(report, execute=True)

    assert status["status"] == "verified_in_this_invocation"
    assert status["executed_now"] is True
    assert status["verified_now"] is True
    assert len(calls) == 1
    assert calls[0][1] == {
        OPERATOR_REPRODUCIBILITY_KEY_ID: (OPERATOR_PUBLIC_DEFAULT_REPRODUCIBILITY_KEY)
    }


def test_operator_requested_semantic_replay_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rejected_replay(*args: object, **kwargs: object) -> None:
        raise study_gate.OperatorObservabilityBenchmarkError("semantic drift")

    monkeypatch.setattr(
        study_gate,
        "replay_operator_observability_benchmark",
        rejected_replay,
    )

    with pytest.raises(StudyVerificationError, match="semantic drift"):
        _operator_semantic_replay_status(_operator_report(), execute=True)


def test_operator_file_byte_tamper_is_rejected_before_semantic_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = StudyPaths.from_root(ROOT).operator_artifact
    tampered = tmp_path / source.name
    tampered.write_bytes(source.read_bytes() + b"\n")

    def forbidden_replay(*args: object, **kwargs: object) -> None:
        raise AssertionError("semantic replay must not run after hash failure")

    monkeypatch.setattr(
        study_gate,
        "replay_operator_observability_benchmark",
        forbidden_replay,
    )
    with pytest.raises(StudyVerificationError, match="file SHA-256"):
        _verify_operator(tampered, execute_semantic_replay=True)


def test_operator_self_rehashed_and_public_default_key_retagged_forgery_is_rejected(
    tmp_path: Path,
) -> None:
    forged = copy.deepcopy(_operator_report())
    forged["results"]["noise_robustness"]["rows"][0]["classification_accuracy"] = -1.0
    forged["deterministic_results_sha256"] = _operator_sha256_json(
        _operator_deterministic_projection(forged["results"])
    )
    body = {
        key: value
        for key, value in forged.items()
        if key not in {"evaluator_attestation", "report_sha256"}
    }
    forged["evaluator_attestation"]["body_sha256"] = _operator_sha256_json(body)
    forged["evaluator_attestation"]["hmac_sha256"] = hmac.new(
        OPERATOR_PUBLIC_DEFAULT_REPRODUCIBILITY_KEY,
        _operator_canonical_bytes(body),
        hashlib.sha256,
    ).hexdigest()
    semantic = {key: value for key, value in forged.items() if key != "report_sha256"}
    forged["report_sha256"] = _operator_sha256_json(semantic)
    path = tmp_path / "self-rehashed-retagged.json"
    path.write_text(json.dumps(forged), encoding="utf-8")

    with pytest.raises(StudyVerificationError, match="reviewed retained value"):
        _verify_operator(path, execute_semantic_replay=False)


def test_operator_report_duplicate_key_is_rejected(tmp_path: Path) -> None:
    source = StudyPaths.from_root(ROOT).operator_artifact
    raw = source.read_text(encoding="utf-8").rstrip()
    duplicate = tmp_path / "duplicate-operator-report.json"
    duplicate.write_text(
        raw[:-1] + ',"schema":"metaclaw.operator-observability-study-report/1.0"}',
        encoding="utf-8",
    )

    with pytest.raises(StudyVerificationError, match="duplicate JSON key"):
        _load_json_object(duplicate, "operator observability artifact")


def test_operator_envelope_rejects_semantic_change_without_rehash() -> None:
    forged = copy.deepcopy(_operator_report())
    forged["summary"]["performance_claim_authorized"] = True

    with pytest.raises(StudyVerificationError, match="report SHA-256 mismatch"):
        _verify_operator_report_envelope(forged)


def test_operator_deterministic_projection_excludes_only_descriptive_timing() -> None:
    report = copy.deepcopy(_operator_report())
    report["results"]["adjoint_scaling"]["rows"][0]["median_wall_seconds"] = {
        "fresh_exact_perturbed_solve_per_fault": 999.0,
        "one_factorization_adjoint_tangent": 999.0,
        "one_factorization_direct_tangent": 999.0,
    }
    _verify_operator_deterministic_results(report)

    report["results"]["adjoint_scaling"]["rows"][0][
        "maximum_first_order_relative_error"
    ] = -1.0
    with pytest.raises(StudyVerificationError, match="deterministic-results"):
        _verify_operator_deterministic_results(report)


def test_operator_definition_source_manifest_and_hmac_are_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Re-pinned on current source (owner decision A8, 2026-11-29, basis
    # ca6e8110). The retained definition still carries the reviewed SHA-256
    # and a consistent self-hash, and its HMAC still verifies. Current source
    # is no longer that preset: OperatorBenchmarkConfig().public_identity()
    # moved schema metaclaw.operator-observability-benchmark/1.0 -> /2.0 and
    # writes noise_std_scales [0.5, 1, 2, 4] as [0.5, 1.0, 2.0, 4.0]; and
    # scientific_compiler/open_world_guard.py drifted from the source manifest.
    # Both anchors therefore refuse; neither was rebaselined.
    report = _operator_report()
    _verify_operator_hmac(report)
    with pytest.raises(
        StudyVerificationError,
        match="operator benchmark definition is not the reviewed full preset",
    ):
        _verify_operator_benchmark_definition(report)
    current = study_gate.OperatorBenchmarkConfig().public_identity()
    assert current["schema"] == "metaclaw.operator-observability-benchmark/2.0"
    assert report["benchmark_definition"]["schema"] == (
        "metaclaw.operator-observability-benchmark/1.0"
    )
    with pytest.raises(
        StudyVerificationError,
        match="operator source hash drift: python/simulation/scientific_compiler/open_world_guard.py",
    ):
        _verify_operator_source_manifest(report)

    # The reviewed-SHA and self-hash checks pass: with the retained preset as
    # the reference, the definition verifies in full.
    retained = copy.deepcopy(report["benchmark_definition"])

    class RetainedPreset:
        def public_identity(self) -> dict[str, object]:
            return copy.deepcopy(retained)

    monkeypatch.setattr(study_gate, "OperatorBenchmarkConfig", RetainedPreset)
    _verify_operator_benchmark_definition(report)
    tampered = copy.deepcopy(report)
    tampered["benchmark_definition"]["noise_std_scales"] = [0.5, 1, 2, 8]
    with pytest.raises(StudyVerificationError, match="benchmark-definition SHA-256 mismatch"):
        _verify_operator_benchmark_definition(tampered)


def test_operator_current_runtime_cannot_replace_frozen_owner_contract() -> None:
    contract = {
        "runtime_manifest": study_gate._operator_current_runtime_manifest(),
        "claims": copy.deepcopy(OPERATOR_EXPECTED_CLAIMS),
        "limitations": {
            "attestation": OPERATOR_EXPECTED_ATTESTATION_LIMITATION,
            "native_solver": "not_run",
        },
    }

    # The current runtime manifest is schema 2.0 (5c831f67c); the frozen owner
    # contract pins 1.0, so the schema check refuses first.
    with pytest.raises(
        StudyVerificationError,
        match="operator runtime-manifest schema is invalid",
    ):
        _verify_operator_runtime_manifest(contract)
    # Relabelling the current manifest with the frozen schema still cannot
    # replace the reviewed runtime-manifest digest.
    relabelled = copy.deepcopy(contract)
    relabelled["runtime_manifest"]["schema"] = (
        study_gate.OPERATOR_RUNTIME_MANIFEST_SCHEMA
    )
    with pytest.raises(
        StudyVerificationError,
        match="runtime-manifest SHA-256 is not the reviewed value",
    ):
        _verify_operator_runtime_manifest(relabelled)
    _verify_operator_claim_scope(contract)


@pytest.mark.parametrize(
    "mutation",
    ("extra_claim", "authentication_claim", "old_attestation_wording"),
)
def test_operator_claim_contract_tamper_is_rejected(mutation: str) -> None:
    contract = {
        "claims": copy.deepcopy(OPERATOR_EXPECTED_CLAIMS),
        "limitations": {
            "attestation": OPERATOR_EXPECTED_ATTESTATION_LIMITATION,
            "native_solver": "not_run",
        },
    }
    if mutation == "extra_claim":
        contract["claims"]["unreviewed_claim"] = False
    elif mutation == "authentication_claim":
        contract["claims"]["hmac_authenticity_or_nonrepudiation"] = True
    else:
        contract["limitations"][
            "attestation"
        ] = "local_shared_secret_HMAC_not_public_nonrepudiation"

    with pytest.raises(StudyVerificationError, match="claim contract|limitation"):
        _verify_operator_claim_scope(contract)


@pytest.mark.parametrize(
    ("section", "helper", "message"),
    [
        (
            "benchmark_definition",
            _verify_operator_benchmark_definition,
            "benchmark-definition",
        ),
        ("source_manifest", _verify_operator_source_manifest, "source-manifest"),
        ("evaluator_attestation", _verify_operator_hmac, "attestation"),
    ],
)
def test_operator_nested_identity_tamper_is_rejected(
    section: str,
    helper: object,
    message: str,
) -> None:
    forged = copy.deepcopy(_operator_report())
    if section == "benchmark_definition":
        forged[section]["benchmark_definition_sha256"] = "0" * 64
    elif section == "source_manifest":
        forged[section]["manifest_sha256"] = "0" * 64
    else:
        forged[section]["hmac_sha256"] = "0" * 64

    with pytest.raises(StudyVerificationError, match=message):
        helper(forged)
