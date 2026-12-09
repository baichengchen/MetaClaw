from __future__ import annotations

import json
from pathlib import Path

import pytest

from metaclaw_core.aedt_edit.model import (
    SCHEMA,
    EditManifest,
    ManifestError,
    validate_linear_step,
)


def _manifest(source: Path, target: Path) -> dict:
    return {
        "schema": SCHEMA,
        "source": {"path": str(source), "sha256": "a" * 64},
        "target": {"path": str(target)},
        "operations": [
            {
                "id": "rename",
                "type": "replace_text",
                "selector": {"path": ["AnsoftProject", "HFSSModel"]},
                "old": "Name='Old'",
                "new": "Name='New'",
                "expected_count": 1,
            }
        ],
        "assertions": [],
        "metadata": {"purpose": "test"},
    }


def test_manifest_is_closed_canonical_and_hash_bound(tmp_path: Path) -> None:
    source = tmp_path / "source.aedt"
    target = tmp_path / "target.aedt"
    first = EditManifest.from_mapping(_manifest(source, target))
    second = EditManifest.from_mapping(first.to_mapping())
    assert first.sha256 == second.sha256
    assert len(first.sha256) == 64


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update(unknown=True),
        lambda value: value["operations"][0].update(type="regex_everywhere"),
        lambda value: value["operations"].append(dict(value["operations"][0])),
    ],
)
def test_manifest_rejects_unknown_surface_or_duplicate_ids(
    tmp_path: Path, mutation
) -> None:
    value = _manifest(tmp_path / "source.aedt", tmp_path / "target.aedt")
    mutation(value)
    with pytest.raises(ManifestError):
        EditManifest.from_mapping(value)


@pytest.mark.parametrize(
    "inject_duplicate",
    [
        lambda payload, target: payload.replace(
            '"sha256":', f'"path": {json.dumps(str(target))}, "sha256":', 1
        ),
        lambda payload, _target: payload.replace(
            '"new":', '"old": "ambiguous", "new":', 1
        ),
    ],
)
def test_manifest_file_rejects_duplicate_keys(
    tmp_path: Path, inject_duplicate
) -> None:
    source = tmp_path / "source.aedt"
    target = tmp_path / "target.aedt"
    payload = json.dumps(_manifest(source, target))
    request = tmp_path / "request.json"
    request.write_text(inject_duplicate(payload, target), encoding="utf-8")

    with pytest.raises(ManifestError):
        EditManifest.from_json_file(request)


def test_linear_step_derives_71_points_and_rejects_misalignment() -> None:
    assert validate_linear_step(42.0, 77.0, 0.5) == 71
    with pytest.raises(ManifestError):
        validate_linear_step(42.0, 77.1, 0.5)
    with pytest.raises(ManifestError):
        validate_linear_step(42.0, 77.0, 0.0)
