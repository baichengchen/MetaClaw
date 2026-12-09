from __future__ import annotations

import hashlib
from pathlib import Path

from scripts import repo_context


def _profile(path: str, payload: bytes) -> dict[str, object]:
    return {
        "artifact_bindings": [
            {
                "role": "static_project",
                "path": path,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "byte_count": len(payload),
                "evidence_scope": "byte identity only",
            }
        ]
    }


def test_repository_artifact_binding_checks_exact_bytes(tmp_path: Path) -> None:
    payload = b"bound artifact\n"
    target = tmp_path / "evidence" / "artifact.bin"
    target.parent.mkdir()
    target.write_bytes(payload)
    profile = _profile("evidence/artifact.bin", payload)

    assert repo_context._validate_profile_artifact_bindings(
        profile, label="fixture", root=tmp_path
    ) == []

    target.write_bytes(payload + b"tampered")
    errors = repo_context._validate_profile_artifact_bindings(
        profile, label="fixture", root=tmp_path
    )
    assert any("byte_count mismatch" in error for error in errors)
    assert any("sha256 mismatch" in error for error in errors)


def test_repository_artifact_binding_rejects_escape_and_duplicate_role(
    tmp_path: Path,
) -> None:
    payload = b"bound artifact\n"
    profile = _profile("../outside.bin", payload)
    profile["artifact_bindings"].append(dict(profile["artifact_bindings"][0]))

    errors = repo_context._validate_profile_artifact_bindings(
        profile, label="fixture", root=tmp_path
    )

    assert any("repository-relative POSIX path" in error for error in errors)
    assert any("duplicates 'static_project'" in error for error in errors)
