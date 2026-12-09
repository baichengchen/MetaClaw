from __future__ import annotations

from scripts import yaml_data
from pathlib import Path

import pytest

from scripts import result_artifacts as artifacts


def _sample_tree(root: Path) -> None:
    (root / "nested").mkdir(parents=True)
    (root / "zeta.aedt").write_bytes(b"project\x00data")
    (root / "nested" / "alpha.csv").write_text("frequency,s11\n42,-1\n", encoding="utf-8")


def test_build_is_deterministic_portable_and_claim_free(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    _sample_tree(root)

    first = artifacts.build_manifest(
        root,
        producer="metaclaw.test",
        producer_version="1",
        source_sha256="A" * 64,
        parameters={"frequency_ghz": [42, 77], "polarizations": ["x", "y"]},
        created_at="2026-08-29T01:02:03-07:00",
    )
    second = artifacts.build_manifest(
        root,
        producer="metaclaw.test",
        producer_version="1",
        source_sha256="a" * 64,
        parameters={"frequency_ghz": [42, 77], "polarizations": ["x", "y"]},
        created_at="2026-08-29T08:02:03Z",
    )

    assert first == second
    assert first["created_at"] == "2026-08-29T08:02:03Z"
    assert first["source"] == {"sha256": "a" * 64}
    assert first["claims"] == {
        "solver_execution": False,
        "convergence": False,
        "scientific_validity": False,
    }
    assert [entry["path"] for entry in first["files"]] == [
        "nested/alpha.csv",
        "zeta.aedt",
    ]
    assert str(root.resolve()) not in yaml_data.dumps(first)


def test_create_and_verify_without_touching_artifacts(tmp_path: Path) -> None:
    root = tmp_path / "results"
    manifests = tmp_path / "manifests"
    root.mkdir()
    manifests.mkdir()
    _sample_tree(root)
    artifact_before = (root / "zeta.aedt").read_bytes()
    output = manifests / "inventory.yaml"

    document, published = artifacts.create_manifest(
        root,
        output,
        producer="metaclaw.test",
    )
    report = artifacts.verify_manifest(root, output)

    assert published == output.resolve()
    assert report == {
        "ok": True,
        "schema": artifacts.SCHEMA,
        "encoding": artifacts.ENCODING,
        "manifest_schema": artifacts.SCHEMA,
        "evidence_classification": artifacts.EVIDENCE_CLASSIFICATION,
        "file_count": 2,
        "total_bytes": document["total_bytes"],
        "inventory_sha256": document["inventory_sha256"],
    }
    assert (root / "zeta.aedt").read_bytes() == artifact_before


def test_verify_reports_changed_missing_and_unexpected_files(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    _sample_tree(root)
    document = artifacts.build_manifest(root, producer="metaclaw.test")

    (root / "zeta.aedt").write_bytes(b"changed")
    (root / "nested" / "alpha.csv").unlink()
    (root / "extra.txt").write_text("extra", encoding="utf-8")

    with pytest.raises(artifacts.VerificationMismatch) as captured:
        artifacts.verify_manifest(root, document)
    message = str(captured.value)
    assert "missing=['nested/alpha.csv']" in message
    assert "unexpected=['extra.txt']" in message
    assert "changed=['zeta.aedt']" in message


@pytest.mark.parametrize(
    ("limits", "code"),
    [
        (artifacts.ScanLimits(max_entries=1), "entry_limit_exceeded"),
        (artifacts.ScanLimits(max_files=1), "file_limit_exceeded"),
        (artifacts.ScanLimits(max_total_bytes=1), "byte_limit_exceeded"),
    ],
)
def test_scan_limits_fail_closed(
    tmp_path: Path,
    limits: artifacts.ScanLimits,
    code: str,
) -> None:
    root = tmp_path / "results"
    root.mkdir()
    _sample_tree(root)

    with pytest.raises(artifacts.ArtifactManifestError) as captured:
        artifacts.inventory_tree(root, limits=limits)
    assert captured.value.code == code


def test_manifest_rejects_escape_and_duplicate_json_keys(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    (root / "artifact.bin").write_bytes(b"x")
    document = artifacts.build_manifest(root, producer="metaclaw.test")
    document["files"][0]["path"] = "../escape.bin"

    with pytest.raises(artifacts.ArtifactManifestError) as escaped:
        artifacts.validate_manifest_document(document)
    assert escaped.value.code == "path_escape"

    manifest = tmp_path / "duplicate.json"
    manifest.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")
    with pytest.raises(artifacts.ArtifactManifestError) as duplicate:
        artifacts.read_manifest(manifest)
    assert duplicate.value.code == "duplicate_json_key"


def test_publish_is_create_only_and_must_be_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    (root / "artifact.bin").write_bytes(b"x")
    document = artifacts.build_manifest(root, producer="metaclaw.test")
    existing = tmp_path / "existing.yaml"
    existing.write_bytes(b"keep-me")

    with pytest.raises(artifacts.ArtifactManifestError) as overwrite:
        artifacts.publish_manifest(root, existing, document)
    assert overwrite.value.code == "output_exists"
    assert existing.read_bytes() == b"keep-me"

    with pytest.raises(artifacts.ArtifactManifestError) as inside:
        artifacts.publish_manifest(root, root / "manifest.yaml", document)
    assert inside.value.code == "output_inside_root"
    assert not (root / "manifest.yaml").exists()


def test_links_fail_closed_without_reading_external_content(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside-secret")
    link = root / "linked.bin"
    try:
        link.symlink_to(outside)
    except (NotImplementedError, OSError):
        pytest.skip("Symlink creation is unavailable on this host.")

    with pytest.raises(artifacts.ArtifactManifestError) as captured:
        artifacts.inventory_tree(root)
    assert captured.value.code == "linked_path"


def test_cli_has_stable_success_and_mismatch_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "results"
    root.mkdir()
    (root / "artifact.bin").write_bytes(b"original")
    output = tmp_path / "manifest.yaml"

    assert artifacts.main(
        [
            "create",
            "--root",
            str(root),
            "--output",
            str(output),
            "--producer",
            "metaclaw.test",
            "--parameters-yaml",
            'frequency_ghz: 60',
        ]
    ) == 0
    created = yaml_data.loads(capsys.readouterr().out)
    assert created["ok"] is True

    assert artifacts.main(
        ["verify", "--root", str(root), "--manifest", str(output)]
    ) == 0
    verified = yaml_data.loads(capsys.readouterr().out)
    assert verified["ok"] is True

    (root / "artifact.bin").write_bytes(b"changed")
    assert artifacts.main(
        ["verify", "--root", str(root), "--manifest", str(output)]
    ) == 3
    failed = yaml_data.loads(capsys.readouterr().err)
    assert failed["error"]["code"] == "inventory_mismatch"
