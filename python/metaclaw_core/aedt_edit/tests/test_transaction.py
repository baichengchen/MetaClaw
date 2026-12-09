from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from metaclaw_core.aedt_edit.model import SCHEMA, EditManifest
from metaclaw_core.aedt_edit.service import apply_manifest, plan_manifest
from metaclaw_core.aedt_edit.transaction import AedtEditRefusal


def _source_payload() -> bytes:
    return b"""$begin 'AnsoftProject'\r
\t$begin 'HFSSModel'\r
\t\tName='Old'\r
\t\tSolutionType='HFSS Modal Network'\r
\t$end 'HFSSModel'\r
$end 'AnsoftProject'\r
"""


def _manifest(source: Path, target: Path) -> EditManifest:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return EditManifest.from_mapping(
        {
            "schema": SCHEMA,
            "source": {"path": str(source), "sha256": digest},
            "target": {"path": str(target)},
            "operations": [
                {
                    "id": "rename-design",
                    "type": "replace_text",
                    "selector": {"path": ["AnsoftProject", "HFSSModel"]},
                    "old": "Name='Old'",
                    "new": "Name='New'",
                    "expected_count": 1,
                }
            ],
            "assertions": [
                {
                    "id": "renamed-once",
                    "type": "text_count",
                    "selector": {"path": ["AnsoftProject", "HFSSModel"]},
                    "text": "Name='New'",
                    "expected_count": 1,
                },
                {
                    "id": "old-name-absent",
                    "type": "text_absent",
                    "selector": {"path": ["AnsoftProject", "HFSSModel"]},
                    "text": "Name='Old'",
                },
            ],
            "metadata": {},
        }
    )


def test_plan_is_no_write_and_apply_is_copy_on_write_create_only(tmp_path: Path) -> None:
    source = tmp_path / "source.aedt"
    target = tmp_path / "target.aedt"
    source.write_bytes(_source_payload())
    before_bytes = source.read_bytes()
    before_stat = source.stat()
    manifest = _manifest(source, target)

    plan = plan_manifest(manifest)
    assert plan["accepted"] is True
    assert plan["dry_run"] is True
    assert not target.exists()

    evidence = apply_manifest(manifest)
    assert evidence["accepted"] is True
    assert target.read_bytes().count(b"Name='New'") == 1
    assert source.read_bytes() == before_bytes
    assert source.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert evidence["safety"]["aedt_launched"] is False
    assert evidence["safety"]["solve_performed"] is False
    with pytest.raises(AedtEditRefusal, match="existing target"):
        apply_manifest(manifest)


def test_hash_mismatch_and_source_or_target_locks_refuse_before_write(tmp_path: Path) -> None:
    source = tmp_path / "source.aedt"
    source.write_bytes(_source_payload())
    target = tmp_path / "target.aedt"
    value = _manifest(source, target).to_mapping()
    value["source"]["sha256"] = "0" * 64
    with pytest.raises(AedtEditRefusal, match="SHA-256 mismatch"):
        plan_manifest(EditManifest.from_mapping(value))
    assert not target.exists()

    source_lock = Path(str(source) + ".lock")
    source_lock.write_text("open", encoding="utf-8")
    with pytest.raises(AedtEditRefusal, match="source has an adjacent AEDT lock"):
        plan_manifest(_manifest(source, target))
    source_lock.unlink()

    target_lock = Path(str(target) + ".lock")
    target_lock.write_text("open", encoding="utf-8")
    with pytest.raises(AedtEditRefusal, match="target has an adjacent AEDT lock"):
        plan_manifest(_manifest(source, target))
    assert not target.exists()
