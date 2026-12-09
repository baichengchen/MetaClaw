from __future__ import annotations

from metaclaw_core import yaml_io
from pathlib import Path

import pytest

from modules.engine_ids import REGISTERED_ENGINE_IDS
from modules.skill_profile_contract import (
    RUNTIME_SKILL_PROFILE_SCHEMA,
    SkillProfileError,
    validate_runtime_skill_profile,
)


ROOT = Path(__file__).resolve().parent


def test_schema_document_binds_the_shared_runtime_version() -> None:
    schema = yaml_io.loads(
        (ROOT / "runtime_skill_profile.schema.yaml").read_text(encoding="utf-8")
    )

    assert (
        schema["properties"]["catalog_schema_version"]["const"]
        == RUNTIME_SKILL_PROFILE_SCHEMA
    )
    assert set(
        {
            "catalog_schema_version",
            "key",
            "engine",
            "defaults",
            "implemented",
            "ui_enabled",
        }
    ).issubset(schema["required"])


def test_all_shipped_profiles_pass_the_shared_python_contract() -> None:
    paths = sorted((ROOT / "skills").glob("*.yaml"))

    assert len(paths) == 41
    for path in paths:
        payload = yaml_io.loads(path.read_text(encoding="utf-8"))
        normalized = validate_runtime_skill_profile(
            payload,
            expected_key=path.stem,
            registered_engine_ids=REGISTERED_ENGINE_IDS,
        )
        assert normalized["catalog_schema_version"] == RUNTIME_SKILL_PROFILE_SCHEMA


def _profile_with_binding(binding: dict[str, object]) -> dict[str, object]:
    return {
        "catalog_schema_version": RUNTIME_SKILL_PROFILE_SCHEMA,
        "key": "bound_profile",
        "engine": "hfss",
        "defaults": {},
        "status": "planned",
        "implemented": False,
        "ui_enabled": False,
        "artifact_bindings": [binding],
    }


def test_artifact_bindings_are_normalized_without_upgrading_evidence_scope() -> None:
    binding = {
        "role": "static_project",
        "path": "python/results/project.aedt",
        "sha256": "a" * 64,
        "byte_count": 123,
        "evidence_scope": "  bytes only; no solve  ",
    }
    normalized = validate_runtime_skill_profile(
        _profile_with_binding(binding),
        expected_key="bound_profile",
        registered_engine_ids=REGISTERED_ENGINE_IDS,
    )
    assert normalized["artifact_bindings"] == [
        {**binding, "evidence_scope": "bytes only; no solve"}
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"path": "../escape.aedt"},
        {"path": "python\\results\\project.aedt"},
        {"sha256": "A" * 64},
        {"byte_count": 0},
        {"role": "Static Project"},
        {"unexpected": True},
    ],
)
def test_artifact_bindings_fail_closed_on_unsafe_or_ambiguous_fields(
    change: dict[str, object],
) -> None:
    binding: dict[str, object] = {
        "role": "static_project",
        "path": "python/results/project.aedt",
        "sha256": "a" * 64,
        "byte_count": 123,
        "evidence_scope": "bytes only; no solve",
    }
    binding.update(change)
    with pytest.raises(SkillProfileError):
        validate_runtime_skill_profile(
            _profile_with_binding(binding),
            expected_key="bound_profile",
            registered_engine_ids=REGISTERED_ENGINE_IDS,
        )
