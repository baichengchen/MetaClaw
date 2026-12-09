from __future__ import annotations

from metaclaw_core.yaml_io import loads as yaml_loads
from pathlib import Path
import subprocess
import sys

import pytest


HERE = Path(__file__).resolve().parent
RELEASE_EVIDENCE_ROOT = (
    HERE / "certification" / "canonical_skill_sources_v2"
)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import adapters.hfss_adapter as hfss_adapter  # noqa: E402
import canonical_skill_source_certification as certification_module  # noqa: E402
from canonical_skill_source_certification import (  # noqa: E402
    CERTIFICATION_SCHEMA_VERSION,
    EVIDENCE_SCOPE,
    EXACT_SOURCE_KEYS,
    EXPECTED_BLOCKER_KEY,
    REPORT_FILENAME,
    CanonicalSkillSourceCertificationError,
    certify_canonical_skill_sources,
    load_verified_canonical_skill_source_bindings,
    main,
    verify_canonical_skill_source_certification,
)


@pytest.fixture(scope="module")
def retained_certification(tmp_path_factory: pytest.TempPathFactory):
    parent = tmp_path_factory.mktemp("canonical-source-certification")
    output = parent / "retained"
    report = certify_canonical_skill_sources(output)
    return output, report


def _entry_map(report):
    return {entry["skill_key"]: entry for entry in report["entries"]}


def test_report_certifies_five_exact_sources_and_one_expected_blocker(
    retained_certification,
) -> None:
    output, report = retained_certification
    assert report["schema_version"] == CERTIFICATION_SCHEMA_VERSION
    assert report["evidence_scope"] == EVIDENCE_SCOPE
    assert report["deterministic"] is True
    assert report["two_root_stable"] is True
    assert report["launch_attempted"] is False
    assert report["summary"] == {
        "registered_case_count": 6,
        "exact_source_generated_count": 5,
        "expected_blocker_count": 1,
        "unexpected_failure_count": 0,
        "passed": True,
    }
    assert len(report["report_core_sha256"]) == 64
    assert len(report["report_file_sha256"]) == 64
    assert (output / REPORT_FILENAME).is_file()

    entries = _entry_map(report)
    assert set(entries) == EXACT_SOURCE_KEYS | {EXPECTED_BLOCKER_KEY}
    for key in EXACT_SOURCE_KEYS:
        entry = entries[key]
        assert entry["status"] == "exact_source_generated"
        assert entry["evidence_scope"] == EVIDENCE_SCOPE
        assert entry["two_root_stable"] is True
        assert entry["projector_source_test_sha256"] == entry[
            "root_a_projector_source_test_sha256"
        ]
        assert entry["projector_source_test_sha256"] == entry[
            "root_b_projector_source_test_sha256"
        ]
        assert len(entry["compiler_manifest_sha256"]) == 64
        assert len(entry["canonical_model_sha256"]) == 64
        assert len(entry["projector_source_test_sha256"]) == 64
        assert entry["artifact_count"] == len(entry["artifact_inventory"])
        assert entry["artifact_count"] > 0
        assert entry["lifecycle"]["launch_attempted"] is False
        assert entry["lifecycle"]["native_project_created"] is False
        assert entry["lifecycle"]["solver_execution_verified"] is False
        assert entry["lifecycle"]["scientific_success"] is False

    blocker = entries[EXPECTED_BLOCKER_KEY]
    assert blocker["status"] == "expected_blocker"
    assert blocker["projector_source_test_sha256"] is None
    assert blocker["artifact_inventory"] == []
    assert blocker["lifecycle"]["source_generated"] is False
    assert blocker["blocker"]["eligible_for_solver_source_certification"] is False
    assert blocker["blocker"]["eligible_for_solve_evidence"] is False
    assert blocker["blocker"]["launch_attempted"] is False
    assert any(
        issue["feature"] == "builder_contract" and "PML" in issue["message"]
        for issue in blocker["blocker"]["issues"]
    )


def test_inventory_contains_only_retained_utf8_text_and_no_native_project(
    retained_certification,
) -> None:
    output, report = retained_certification
    entries = _entry_map(report)
    native_suffixes = {".aedt", ".mph", ".xf", ".xsim", ".input"}
    for root_label in ("source-root-a", "source-root-b"):
        for skill_key in EXACT_SOURCE_KEYS:
            case_root = output / root_label / skill_key
            files = sorted(path for path in case_root.rglob("*") if path.is_file())
            assert len(files) == entries[skill_key]["artifact_count"]
            for path in files:
                assert path.suffix.lower() not in native_suffixes
                assert "\x00" not in path.read_text(encoding="utf-8")

    assert not (output / "source-root-a" / EXPECTED_BLOCKER_KEY).exists()
    assert not (output / "source-root-b" / EXPECTED_BLOCKER_KEY).exists()


def test_two_independent_certification_roots_have_identical_report_and_source_hashes(
    retained_certification,
    tmp_path: Path,
) -> None:
    first_output, first = retained_certification
    second_output = tmp_path / "different-parent-length" / "retained"
    second_output.parent.mkdir()
    second = certify_canonical_skill_sources(second_output)

    assert first["report_core_sha256"] == second["report_core_sha256"]
    assert first["report_file_sha256"] == second["report_file_sha256"]
    first_entries = _entry_map(first)
    second_entries = _entry_map(second)
    for key in EXACT_SOURCE_KEYS:
        assert first_entries[key]["projector_source_test_sha256"] == second_entries[
            key
        ]["projector_source_test_sha256"]

    report_text = (first_output / REPORT_FILENAME).read_text(encoding="utf-8")
    assert str(first_output) not in report_text
    assert str(first_output).replace("\\", "\\\\") not in report_text


def test_verifier_regenerates_current_projector_sources_and_loader_excludes_blocker(
    retained_certification,
) -> None:
    output, _report = retained_certification
    verification = verify_canonical_skill_source_certification(output)
    assert verification["verified"] is True
    assert verification["current_projector_source_regenerated"] is True
    assert verification["two_root_stable"] is True
    assert verification["launch_attempted"] is False

    loaded = load_verified_canonical_skill_source_bindings(output)
    assert loaded["current_projector_source_regenerated"] is True
    assert set(loaded["bindings"]) == EXACT_SOURCE_KEYS
    assert EXPECTED_BLOCKER_KEY not in loaded["bindings"]
    for binding in loaded["bindings"].values():
        assert set(binding) == {
            "certificate_schema", "model_binding_format", "compiler_binding_format",
            "solver",
            "projection_profile",
            "evidence_scope",
            "compiler_manifest_sha256",
            "canonical_model_sha256",
            "projector_source_test_sha256",
        }
        assert binding["evidence_scope"] == EVIDENCE_SCOPE


def test_inventory_only_release_evidence_regenerates_without_claiming_source_paths(
    tmp_path: Path,
) -> None:
    output = tmp_path / "release-owned"
    report = certify_canonical_skill_sources(output, retain_artifacts=False)
    assert report["artifact_retention_mode"] == "normalized_inventory_only"
    assert not (output / "source-root-a").exists()
    assert not (output / "source-root-b").exists()
    for key in EXACT_SOURCE_KEYS:
        entry = _entry_map(report)[key]
        assert entry["lifecycle"]["retention"] == (
            "normalized_inventory_only_source_bytes_ephemeral"
        )
        assert all(
            artifact["retained_paths"] == []
            and artifact["lifecycle"]
            == "ephemeral_two_root_source_hash_inventory_retained"
            for artifact in entry["artifact_inventory"]
        )
    verification = verify_canonical_skill_source_certification(output)
    assert verification["verified"] is True
    assert verification["current_projector_source_regenerated"] is True


def test_packaged_release_evidence_is_current_inventory_only_and_loadable() -> None:
    verification = verify_canonical_skill_source_certification(
        RELEASE_EVIDENCE_ROOT
    )
    assert verification["verified"] is True
    assert verification["exact_source_generated_count"] == 5
    assert verification["expected_blocker_count"] == 1
    assert verification["current_projector_source_regenerated"] is True
    loaded = load_verified_canonical_skill_source_bindings(RELEASE_EVIDENCE_ROOT)
    assert set(loaded["bindings"]) == EXACT_SOURCE_KEYS
    assert loaded["artifact_retention_mode"] == "normalized_inventory_only"


def test_verifier_revokes_report_when_current_source_generator_changes(
    retained_certification,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output, _report = retained_certification
    original = hfss_adapter.render_hfss_pyaedt_script
    monkeypatch.setattr(
        hfss_adapter,
        "render_hfss_pyaedt_script",
        lambda: original() + "\n# certification-revocation-regression\n",
    )
    with pytest.raises(
        CanonicalSkillSourceCertificationError,
        match="current compiler/projector/source-generator behavior",
    ):
        verify_canonical_skill_source_certification(output)


def test_retained_artifact_tamper_and_existing_output_fail_closed(
    retained_certification,
    tmp_path: Path,
) -> None:
    output, report = retained_certification
    entry = _entry_map(report)["remcom_xfdtd_canonical_farfield"]
    logical_path = entry["artifact_inventory"][0]["logical_path"]
    artifact = output / "source-root-a" / entry["skill_key"] / logical_path
    original = artifact.read_bytes()
    artifact.write_text(
        artifact.read_text(encoding="utf-8") + "\n// tampered\n",
        encoding="utf-8",
    )
    try:
        with pytest.raises(
            CanonicalSkillSourceCertificationError, match="do not match the report"
        ):
            verify_canonical_skill_source_certification(output)
    finally:
        artifact.write_bytes(original)

    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(
        CanonicalSkillSourceCertificationError, match="must not already exist"
    ):
        certify_canonical_skill_sources(existing)


def test_verifier_rejects_unresolved_root_and_sidecar_reparse_points(
    retained_certification,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output, _report = retained_certification
    original = certification_module._is_link_or_reparse
    monkeypatch.setattr(
        certification_module,
        "_is_link_or_reparse",
        lambda path: Path(path) == output or original(Path(path)),
    )
    with pytest.raises(
        CanonicalSkillSourceCertificationError, match="link or reparse point"
    ):
        verify_canonical_skill_source_certification(output)

    monkeypatch.setattr(
        certification_module,
        "_is_link_or_reparse",
        lambda path: Path(path).name.endswith(".sha256") or original(Path(path)),
    )
    with pytest.raises(
        CanonicalSkillSourceCertificationError, match="sidecar is missing"
    ):
        verify_canonical_skill_source_certification(output)


def test_cli_verify_is_structured_and_never_spawns_a_process(
    retained_certification,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output, _report = retained_certification

    def forbidden_popen(*_args, **_kwargs):
        raise AssertionError("source certification must not spawn a process")

    monkeypatch.setattr(subprocess, "Popen", forbidden_popen)
    assert main(["verify", "--output-directory", str(output)]) == 0
    payload = yaml_loads(capsys.readouterr().out)
    assert payload["status"] == "verified"
    assert payload["verified"] is True
    assert payload["current_projector_source_regenerated"] is True
    assert payload["launch_attempted"] is False

    assert main(["bindings", "--output-directory", str(output)]) == 0
    bindings_payload = yaml_loads(capsys.readouterr().out)
    assert bindings_payload["status"] == "verified_bindings"
    assert set(bindings_payload["bindings"]) == EXACT_SOURCE_KEYS
    assert EXPECTED_BLOCKER_KEY not in bindings_payload["bindings"]
    assert bindings_payload["current_projector_source_regenerated"] is True
    assert bindings_payload["launch_attempted"] is False
