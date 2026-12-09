from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import scripts.verify_native_maxwell_reassembly_study as gate


def _retained(name: str) -> dict[str, object]:
    return gate._load_json_object(gate.DEFAULT_ARTIFACT_DIR / name, name)


def test_original_study_gate_refuses_under_current_generation() -> None:
    # Owner decision A8 (2026-11-29): refusal is the contract. The pinned
    # original JSON1 study cannot be replayed or approved by the current YAML2
    # broker/coordinator, so the entry point refuses before reading the tree.
    # The former fast-gate pins (4,327 files, 91,071,745 bytes, 871 strict JSON
    # files, 162 + 54 executions) stay in git history at ca6e8110.
    for arguments in (
        {},
        {"require_local_runtime": True},
        {"replay_native_semantics": True},
    ):
        with pytest.raises(
            gate.NativeMaxwellStudyVerificationError,
            match="cannot replay or approve original JSON1 records",
        ):
            gate.verify_native_maxwell_reassembly_study(**arguments)
    assert gate.DEFAULT_ARTIFACT_DIR.is_dir()
    assert isinstance(gate.REVIEWED_TREE_SHA256, str) and len(gate.REVIEWED_TREE_SHA256) == 64


def test_default_raw_replay_status_never_calls_coordinator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("coordinator resume was called")

    monkeypatch.setattr(gate, "_run_coordinator_resume", forbidden)
    status = gate._native_semantic_replay_status(
        gate.DEFAULT_ARTIFACT_DIR,
        _retained("native-study-precommit.json"),
        execute=False,
    )
    assert status["status"] == "not_executed_in_this_invocation"
    assert status["executed_now"] is False
    assert status["new_solver_execution_permitted"] is False


def test_tree_tamper_fails_reviewed_identity(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    retained = artifact / "evidence.bin"
    retained.write_bytes(b"reviewed")
    identity = gate._tree_identity(artifact)
    assert (
        gate._verify_tree_identity(
            artifact,
            expected_sha256=identity.sha256,
            expected_file_count=identity.file_count,
            expected_size_bytes=identity.size_bytes,
        )
        == identity
    )

    retained.write_bytes(b"tampered")
    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="artifact tree SHA-256",
    ):
        gate._verify_tree_identity(
            artifact,
            expected_sha256=identity.sha256,
            expected_file_count=identity.file_count,
            expected_size_bytes=identity.size_bytes,
        )


def test_strict_json_rejects_duplicate_keys_and_nonfinite_values(
    tmp_path: Path,
) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"claim":false,"claim":true}', encoding="utf-8")
    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="duplicate JSON object key",
    ):
        gate._load_json_object(duplicate)

    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"metric":NaN}', encoding="utf-8")
    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="non-finite JSON token",
    ):
        gate._load_json_object(nonfinite)


@pytest.mark.parametrize(
    ("target", "claim"),
    (
        ("report", "independent_evaluator_attestation"),
        ("manifest", "publication_authorized"),
        ("mesh", "native_uniform_B2_certificate"),
        ("precommit", "performance_claim_authorized"),
    ),
)
def test_claim_scope_escalation_fails_closed(target: str, claim: str) -> None:
    report = _retained("native-maxwell-benchmark-report.json")
    manifest = _retained("native-maxwell-study-manifest.json")
    mesh = _retained("native-maxwell-mesh-robustness.json")
    precommit = _retained("native-study-precommit.json")
    objects = {
        "report": report,
        "manifest": manifest,
        "mesh": mesh,
        "precommit": precommit,
    }
    tampered = copy.deepcopy(objects[target])
    if target == "report":
        tampered["claims"][claim] = True
    else:
        tampered["scope"][claim] = True
    objects[target] = tampered

    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="claims drifted|scope drifted",
    ):
        gate._verify_claim_scope(
            objects["report"],
            objects["manifest"],
            objects["mesh"],
            objects["precommit"],
        )


def test_duplicate_execution_id_fails_unique_execution_inventory() -> None:
    manifest = copy.deepcopy(_retained("native-maxwell-study-manifest.json"))
    spec = _retained("study-spec.json")
    manifest["run_entries"][1]["execution_id"] = manifest["run_entries"][0][
        "execution_id"
    ]

    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="execution IDs are not unique",
    ):
        gate._verify_manifest_run_inventory_shape(manifest, spec)


def test_current_source_drift_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    precommit = _retained("native-study-precommit.json")
    real_hash = gate._sha256_file
    target = (gate.ROOT / gate.SOURCE_IDENTITIES["participant_compiler"][0]).resolve()

    def drift_one(path: Path) -> str:
        if path.resolve() == target:
            return "0" * 64
        return real_hash(path)

    monkeypatch.setattr(gate, "_sha256_file", drift_one)
    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="current native-Maxwell source hash drift",
    ):
        gate._verify_source_manifest(precommit)


def test_retained_output_semantic_replay_failure_is_not_suppressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed(*args: object, **kwargs: object) -> None:
        raise ValueError("planted replay failure")

    monkeypatch.setattr(gate, "replay_native_maxwell_reassembly", failed)
    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="retained output semantic replay failed",
    ):
        gate._fast_output_semantic_replay(
            _retained("native-maxwell-benchmark-report.json"),
            _retained("native-maxwell-mesh-robustness.json"),
            _retained("study-spec.json"),
            _retained("participant-declarations.json"),
            [],
            {},
        )


def test_requested_native_raw_semantic_replay_failure_is_not_suppressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed(*args: object, **kwargs: object) -> None:
        raise RuntimeError("raw replay failed")

    monkeypatch.setattr(gate, "_run_coordinator_resume", failed)
    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="native raw semantic replay failed",
    ):
        gate._native_semantic_replay_status(
            gate.DEFAULT_ARTIFACT_DIR,
            _retained("native-study-precommit.json"),
            execute=True,
        )


def test_requested_native_raw_semantic_replay_requires_exact_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid = _retained("native-maxwell-study-manifest.json")
    invalid["total_physical_solver_execution_count"] = 215
    monkeypatch.setattr(gate, "_run_coordinator_resume", lambda *args: invalid)

    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="returned an invalid manifest",
    ):
        gate._native_semantic_replay_status(
            gate.DEFAULT_ARTIFACT_DIR,
            _retained("native-study-precommit.json"),
            execute=True,
        )


def test_artifact_reference_rejects_parent_traversal(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"valid": True}), encoding="utf-8")
    root = tmp_path / "artifact"
    root.mkdir()
    reference = {
        "path": "../outside.json",
        "sha256": gate._sha256_file(outside),
        "size_bytes": outside.stat().st_size,
    }

    with pytest.raises(
        gate.NativeMaxwellStudyVerificationError,
        match="escapes the artifact root",
    ):
        gate._artifact_reference(root, reference, "malicious reference")
