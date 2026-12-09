from __future__ import annotations

from scripts import yaml_data
from pathlib import Path
import shutil

from scripts import result_artifacts as artifacts


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    root.mkdir()
    for relative, payload in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def test_compare_reports_deltas_and_recorded_cross_path_byte_identity(
    tmp_path: Path,
) -> None:
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    _write_tree(
        baseline_root,
        {
            "keep.bin": b"same",
            "changed.bin": b"old",
            "removed.bin": b"recorded-at-another-path",
        },
    )
    _write_tree(
        candidate_root,
        {
            "keep.bin": b"same",
            "copy-of-keep.bin": b"same",
            "changed.bin": b"new",
            "relocated.bin": b"recorded-at-another-path",
            "added.bin": b"new-only",
        },
    )
    baseline = artifacts.build_manifest(
        baseline_root,
        producer="metaclaw.test",
        producer_version="1",
        source_sha256="a" * 64,
        parameters={"iteration": 1},
        created_at="2026-08-28T00:00:00Z",
    )
    candidate = artifacts.build_manifest(
        candidate_root,
        producer="metaclaw.test",
        producer_version="2",
        source_sha256="b" * 64,
        parameters={"iteration": 2},
        created_at="2026-08-28T00:01:00Z",
    )

    first = artifacts.compare_manifests(baseline, candidate)
    second = artifacts.compare_manifests(baseline, candidate)

    assert first == second
    assert first["schema"] == artifacts.COMPARISON_SCHEMA
    assert first["claims"] == {
        "solver_execution": False,
        "convergence": False,
        "scientific_validity": False,
        "copy_or_rename_lineage": False,
    }
    assert first["summary"] == {
        "unchanged_path_count": 1,
        "changed_path_count": 1,
        "removed_path_count": 1,
        "added_path_count": 3,
        "cross_path_byte_identity_group_count": 2,
    }
    assert first["unchanged_paths"] == ["keep.bin"]
    assert [record["path"] for record in first["changed"]] == ["changed.bin"]
    assert [record["path"] for record in first["removed"]] == ["removed.bin"]
    assert [record["path"] for record in first["added"]] == [
        "added.bin",
        "copy-of-keep.bin",
        "relocated.bin",
    ]
    identity_paths = {
        (tuple(group["baseline_paths"]), tuple(group["candidate_paths"]))
        for group in first["cross_path_byte_identity"]
    }
    assert identity_paths == {
        (("keep.bin",), ("copy-of-keep.bin", "keep.bin")),
        (("removed.bin",), ("relocated.bin",)),
    }
    assert first["metadata_changes"] == [
        "producer",
        "source",
        "parameters",
        "created_at",
    ]
    assert len(first["comparison_sha256"]) == 64


def test_compare_distinguishes_inventory_from_manifest_metadata(tmp_path: Path) -> None:
    root = tmp_path / "results"
    _write_tree(root, {"artifact.aedt": b"project-bytes"})
    baseline = artifacts.build_manifest(root, producer="metaclaw.first")
    candidate = artifacts.build_manifest(root, producer="metaclaw.second")

    report = artifacts.compare_manifests(baseline, candidate)

    assert report["identical_inventory"] is True
    assert report["identical_manifest"] is False
    assert report["metadata_changes"] == ["producer"]
    assert report["summary"] == {
        "unchanged_path_count": 1,
        "changed_path_count": 0,
        "removed_path_count": 0,
        "added_path_count": 0,
        "cross_path_byte_identity_group_count": 0,
    }


def test_compare_cli_reads_external_manifests_without_artifact_trees(
    tmp_path: Path,
    capsys,
) -> None:
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    _write_tree(baseline_root, {"old.aedt": b"same-bytes"})
    _write_tree(candidate_root, {"new.aedt": b"same-bytes"})
    baseline_path = manifest_dir / "baseline.yaml"
    candidate_path = manifest_dir / "candidate.yaml"
    artifacts.create_manifest(
        baseline_root,
        baseline_path,
        producer="metaclaw.test",
    )
    artifacts.create_manifest(
        candidate_root,
        candidate_path,
        producer="metaclaw.test",
    )
    shutil.rmtree(baseline_root)
    shutil.rmtree(candidate_root)

    exit_code = artifacts.main(
        [
            "compare",
            "--baseline-manifest",
            str(baseline_path),
            "--candidate-manifest",
            str(candidate_path),
        ]
    )

    assert exit_code == 0
    result = yaml_data.loads(capsys.readouterr().out)
    assert result["summary"]["cross_path_byte_identity_group_count"] == 1
    assert result["cross_path_byte_identity"][0]["baseline_paths"] == ["old.aedt"]
    assert result["cross_path_byte_identity"][0]["candidate_paths"] == ["new.aedt"]


def test_compare_cli_rejects_an_invalid_manifest(
    tmp_path: Path,
    capsys,
) -> None:
    root = tmp_path / "results"
    _write_tree(root, {"artifact.bin": b"bytes"})
    valid_path = tmp_path / "valid.yaml"
    artifacts.create_manifest(root, valid_path, producer="metaclaw.test")
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text('{"schema":"unsupported"}\n', encoding="utf-8")

    exit_code = artifacts.main(
        [
            "compare",
            "--baseline-manifest",
            str(valid_path),
            "--candidate-manifest",
            str(invalid_path),
        ]
    )

    assert exit_code == 2
    error = yaml_data.loads(capsys.readouterr().err)
    assert error["error"]["code"] == "invalid_manifest"
