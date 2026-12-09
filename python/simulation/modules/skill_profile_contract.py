"""Shared baseline contract for MetaClaw runtime skill profiles.

Solver-specific subtrees remain engine-owned. This module validates only the
cross-engine fields that every Python consumer must interpret identically.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any, Collection, Mapping


RUNTIME_SKILL_PROFILE_SCHEMA = "metaclaw.runtime-skill-profile/1.0"
SKILL_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
ARTIFACT_ROLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ARTIFACT_BINDING_FIELDS = {
    "role",
    "path",
    "sha256",
    "byte_count",
    "evidence_scope",
}


class SkillProfileError(ValueError):
    """Raised when a runtime profile violates the shared baseline contract."""


def _normalize_artifact_bindings(value: Any, *, skill_key: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value or len(value) > 32:
        raise SkillProfileError(
            f"Skill '{skill_key}' artifact_bindings must be a non-empty array of at most 32 entries"
        )
    normalized: list[dict[str, Any]] = []
    roles: set[str] = set()
    paths: set[str] = set()
    for index, raw in enumerate(value):
        context = f"Skill '{skill_key}' artifact_bindings[{index}]"
        if not isinstance(raw, Mapping) or set(raw) != ARTIFACT_BINDING_FIELDS:
            raise SkillProfileError(
                f"{context} must contain exactly {sorted(ARTIFACT_BINDING_FIELDS)}"
            )
        role = raw.get("role")
        if not isinstance(role, str) or ARTIFACT_ROLE_RE.fullmatch(role) is None:
            raise SkillProfileError(f"{context}.role must be a canonical lowercase identifier")
        if role in roles:
            raise SkillProfileError(f"Skill '{skill_key}' artifact_bindings contains duplicate role {role!r}")

        raw_path = raw.get("path")
        if (
            not isinstance(raw_path, str)
            or not raw_path
            or len(raw_path) > 512
            or "\\" in raw_path
            or ":" in raw_path
            or raw_path.startswith("/")
        ):
            raise SkillProfileError(f"{context}.path must be a canonical repository-relative POSIX path")
        pure_path = PurePosixPath(raw_path)
        if (
            pure_path.as_posix() != raw_path
            or any(part in {"", ".", ".."} for part in pure_path.parts)
            or raw_path in paths
        ):
            raise SkillProfileError(
                f"{context}.path must be unique, canonical, and stay within the repository"
            )

        digest = raw.get("sha256")
        if not isinstance(digest, str) or SHA256_RE.fullmatch(digest) is None:
            raise SkillProfileError(f"{context}.sha256 must be a lowercase SHA-256 digest")
        byte_count = raw.get("byte_count")
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
            raise SkillProfileError(f"{context}.byte_count must be a positive integer")
        evidence_scope = raw.get("evidence_scope")
        if (
            not isinstance(evidence_scope, str)
            or not evidence_scope.strip()
            or len(evidence_scope) > 500
        ):
            raise SkillProfileError(f"{context}.evidence_scope must be a bounded non-empty string")

        roles.add(role)
        paths.add(raw_path)
        normalized.append(
            {
                "role": role,
                "path": raw_path,
                "sha256": digest,
                "byte_count": byte_count,
                "evidence_scope": evidence_scope.strip(),
            }
        )
    return normalized


def validate_runtime_skill_profile(
    payload: Mapping[str, Any],
    *,
    expected_key: str,
    registered_engine_ids: Collection[str],
) -> dict[str, Any]:
    """Validate and normalize fields shared by all runtime profile consumers."""

    normalized_expected = str(expected_key or "").strip().lower()
    if not SKILL_KEY_RE.fullmatch(normalized_expected):
        raise SkillProfileError("skill_key must be a bounded lowercase identifier")
    if payload.get("skill_source") == "batch_extracted" or "extraction_errors" in payload:
        raise SkillProfileError(f"Skill '{normalized_expected}' is a rejected extraction record")
    if payload.get("catalog_schema_version") != RUNTIME_SKILL_PROFILE_SCHEMA:
        raise SkillProfileError(
            f"Skill '{normalized_expected}' catalog schema must be "
            f"{RUNTIME_SKILL_PROFILE_SCHEMA!r}"
        )

    declared_key = payload.get("key")
    if (
        not isinstance(declared_key, str)
        or declared_key != normalized_expected
        or not SKILL_KEY_RE.fullmatch(declared_key)
    ):
        raise SkillProfileError(f"Skill '{normalized_expected}' has an invalid or mismatched key")

    raw_engine = payload.get("engine")
    engine = raw_engine.strip().lower() if isinstance(raw_engine, str) else ""
    if not engine or engine not in registered_engine_ids:
        raise SkillProfileError(f"Skill '{normalized_expected}' has an unknown engine declaration")
    if not isinstance(payload.get("defaults"), Mapping):
        raise SkillProfileError(f"Skill '{normalized_expected}' defaults must be a JSON object")
    if not isinstance(payload.get("implemented"), bool) or not isinstance(
        payload.get("ui_enabled"), bool
    ):
        raise SkillProfileError(
            f"Skill '{normalized_expected}' requires explicit boolean execution flags"
        )
    if not (
        isinstance(payload.get("status"), str) and payload["status"].strip()
    ) and not (
        isinstance(payload.get("maturity"), str) and payload["maturity"].strip()
    ):
        raise SkillProfileError(f"Skill '{normalized_expected}' requires an explicit lifecycle")

    normalized = dict(payload)
    normalized["engine"] = engine
    alternates = payload.get("engines")
    if alternates is not None:
        if (
            not isinstance(alternates, list)
            or not alternates
            or any(not isinstance(name, str) or not name.strip() for name in alternates)
        ):
            raise SkillProfileError(
                f"Skill '{normalized_expected}' engines must be a non-empty string list"
            )
        normalized_alternates = [name.strip().lower() for name in alternates]
        if (
            len(normalized_alternates) != len(set(normalized_alternates))
            or engine not in normalized_alternates
            or any(name not in registered_engine_ids for name in normalized_alternates)
        ):
            raise SkillProfileError(
                f"Skill '{normalized_expected}' engines must be unique, registered, "
                "and include its primary engine"
            )
        normalized["engines"] = normalized_alternates
    artifact_bindings = payload.get("artifact_bindings")
    if artifact_bindings is not None:
        normalized["artifact_bindings"] = _normalize_artifact_bindings(
            artifact_bindings,
            skill_key=normalized_expected,
        )
    return normalized


__all__ = [
    "RUNTIME_SKILL_PROFILE_SCHEMA",
    "SKILL_KEY_RE",
    "ARTIFACT_ROLE_RE",
    "SHA256_RE",
    "SkillProfileError",
    "validate_runtime_skill_profile",
]
