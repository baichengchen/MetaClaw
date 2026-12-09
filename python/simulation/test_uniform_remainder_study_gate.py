from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import scripts.verify_uniform_remainder_study as gate
from scripts.verify_uniform_remainder_study import (
    DEFAULT_ARTIFACT,
    UNIFORM_REPRODUCIBILITY_KEY_ID,
    UniformRemainderStudyVerificationError,
    _load_json_object,
    _semantic_replay_status,
    _verify_claim_scope,
    _verify_runtime_manifest,
    verify_uniform_remainder_study,
)
from scientific_compiler.uniform_remainder_benchmark import (
    PUBLIC_DEFAULT_INTEGRITY_KEY,
)


def _retained_report() -> dict[str, object]:
    return json.loads(DEFAULT_ARTIFACT.read_text(encoding="utf-8"))


def test_retained_uniform_remainder_study_rejects_owner_test_drift() -> None:
    with pytest.raises(
        UniformRemainderStudyVerificationError,
        match="frozen uniform-remainder file SHA-256 drift",
    ):
        verify_uniform_remainder_study()


def test_retained_uniform_remainder_study_rejects_unreviewed_runtime() -> None:
    with pytest.raises(
        UniformRemainderStudyVerificationError,
        match="runtime manifest does not match this runtime",
    ):
        _verify_runtime_manifest(_retained_report())


def test_fast_gate_never_calls_expensive_semantic_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("semantic replay was called")

    monkeypatch.setattr(gate, "replay_uniform_remainder_benchmark", forbidden)
    with pytest.raises(
        UniformRemainderStudyVerificationError,
        match="frozen uniform-remainder file SHA-256 drift",
    ):
        verify_uniform_remainder_study()


def test_semantic_replay_is_explicit_and_checks_every_scope_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, object]] = []

    def witnessed(
        report: object, *, trusted_integrity_keys: object
    ) -> dict[str, object]:
        calls.append((report, trusted_integrity_keys))
        return {
            "valid": True,
            "source_manifest_verified": True,
            "runtime_manifest_verified": True,
            "semantic_replay_verified": True,
            "benchmark_definition_semantics_verified": True,
            "claim_semantics_verified": True,
            "limitation_semantics_verified": True,
            "native_solver_evidence": False,
            "maxwell_physics_certified": False,
            "performance_claim_authorized": False,
        }

    monkeypatch.setattr(gate, "replay_uniform_remainder_benchmark", witnessed)
    report = _retained_report()
    status = _semantic_replay_status(report, execute=True)

    assert status["status"] == "verified_in_this_invocation"
    assert status["verified_now"] is True
    assert calls == [
        (
            report,
            {UNIFORM_REPRODUCIBILITY_KEY_ID: PUBLIC_DEFAULT_INTEGRITY_KEY},
        )
    ]


def test_requested_semantic_replay_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed(*args: object, **kwargs: object) -> dict[str, object]:
        return {
            "valid": True,
            "source_manifest_verified": True,
            "runtime_manifest_verified": True,
            "semantic_replay_verified": False,
            "benchmark_definition_semantics_verified": True,
            "claim_semantics_verified": True,
            "limitation_semantics_verified": True,
            "native_solver_evidence": False,
            "maxwell_physics_certified": False,
            "performance_claim_authorized": False,
        }

    monkeypatch.setattr(gate, "replay_uniform_remainder_benchmark", failed)
    with pytest.raises(
        UniformRemainderStudyVerificationError,
        match="semantic_replay_verified",
    ):
        _semantic_replay_status(_retained_report(), execute=True)


def test_artifact_byte_change_fails_before_internal_replay(tmp_path: Path) -> None:
    changed = tmp_path / "changed.json"
    changed.write_bytes(DEFAULT_ARTIFACT.read_bytes() + b" ")

    with pytest.raises(
        UniformRemainderStudyVerificationError,
        match="artifact file SHA-256",
    ):
        verify_uniform_remainder_study(changed)


def test_frozen_test_source_drift_is_part_of_fast_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_hash = gate._file_sha256

    def drift_one(path: Path) -> str:
        if path.name == "test_uniform_goal_remainder.py":
            return "0" * 64
        return real_hash(path)

    monkeypatch.setattr(gate, "_file_sha256", drift_one)
    with pytest.raises(
        UniformRemainderStudyVerificationError,
        match="frozen uniform-remainder file SHA-256 drift",
    ):
        verify_uniform_remainder_study()


def test_json_loader_rejects_duplicate_and_nonfinite_values(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"metric":1,"metric":2}', encoding="utf-8")
    with pytest.raises(
        UniformRemainderStudyVerificationError, match="duplicate JSON object key"
    ):
        _load_json_object(duplicate)

    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"metric":NaN}', encoding="utf-8")
    with pytest.raises(
        UniformRemainderStudyVerificationError, match="non-finite JSON token"
    ):
        _load_json_object(nonfinite)


def test_claim_and_limitation_scope_must_match_exactly() -> None:
    report = _retained_report()
    tampered = copy.deepcopy(report)
    tampered["claims"]["performance_claim_authorized"] = True
    with pytest.raises(UniformRemainderStudyVerificationError, match="claims drifted"):
        _verify_claim_scope(tampered)

    tampered = copy.deepcopy(report)
    tampered["limitations"]["validation"] = "proof"
    with pytest.raises(
        UniformRemainderStudyVerificationError, match="limitations drifted"
    ):
        _verify_claim_scope(tampered)
