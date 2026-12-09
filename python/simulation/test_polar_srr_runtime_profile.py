from __future__ import annotations

import copy
import json
from metaclaw_core import yaml_io
from pathlib import Path

import pytest

from modules.polar_srr_handoff import validate_polar_srr_handoff_contract
from modules.skill_profiles import validate_hfss_skill_profile


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROFILE_PATH = Path(__file__).resolve().parent / "skills" / "polar_srr_flowform.yaml"


def _profile() -> dict[str, object]:
    return yaml_io.loads(PROFILE_PATH.read_text(encoding="utf-8"))


def test_polar_srr_profile_is_distinct_hash_bound_and_non_executable() -> None:
    profile = _profile()

    assert profile["key"] == "polar_srr_flowform"
    assert profile["key"] not in {"automs", "automs_77ghz"}
    assert validate_hfss_skill_profile(profile) == []
    assert validate_polar_srr_handoff_contract(
        profile,
        repository_root=REPOSITORY_ROOT,
    ) == []
    assert profile["implemented"] is False
    assert profile["ui_enabled"] is False
    assert profile["execution_contract"]["execution_authorized"] is False
    assert profile["execution_contract"]["native_results_state"] == "absent"


@pytest.mark.parametrize(
    ("path", "value", "expected_fragment"),
    [
        (("implemented",), True, "implemented must equal False"),
        (
            ("execution_contract", "execution_authorized"),
            True,
            "execution_contract.execution_authorized",
        ),
        (
            ("execution_contract", "native_results_state"),
            "present",
            "execution_contract.native_results_state",
        ),
        (("output_contract", "frequency", "step_ghz"), 1.0, "step_ghz"),
        (("output_contract", "native_result_files"), ["invented.csv"], "must remain empty"),
    ],
)
def test_polar_srr_profile_refuses_execution_result_or_sweep_claim_drift(
    path: tuple[str, ...], value: object, expected_fragment: str
) -> None:
    profile = copy.deepcopy(_profile())
    target: dict[str, object] = profile
    for key in path[:-1]:
        target = target[key]  # type: ignore[assignment]
    target[path[-1]] = value

    errors = validate_polar_srr_handoff_contract(profile)

    assert any(expected_fragment in error for error in errors), errors


def test_polar_srr_profile_refuses_stale_project_hash() -> None:
    profile = copy.deepcopy(_profile())
    profile["artifact_bindings"][0]["sha256"] = "0" * 64

    errors = validate_polar_srr_handoff_contract(
        profile,
        repository_root=REPOSITORY_ROOT,
    )

    assert "canonical_aedt_project sha256 does not match the bound file" in errors


def test_polar_srr_profile_refuses_duplicate_roles_and_path_escape() -> None:
    profile = copy.deepcopy(_profile())
    profile["artifact_bindings"].append(
        copy.deepcopy(profile["artifact_bindings"][0])
    )
    errors = validate_polar_srr_handoff_contract(profile)
    assert "artifact_bindings must contain exactly two entries" in errors

    profile = copy.deepcopy(_profile())
    profile["artifact_bindings"][0]["path"] = "../outside.aedt"
    errors = validate_polar_srr_handoff_contract(
        profile,
        repository_root=REPOSITORY_ROOT,
    )
    assert any("canonical repository-relative POSIX path" in error for error in errors)
