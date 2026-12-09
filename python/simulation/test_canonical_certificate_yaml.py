"""Report transport/identity fixtures only: never execute certification/projectors."""
from __future__ import annotations
import copy
from pathlib import Path
import pytest
from metaclaw_core.yaml_io import dumps, loads
from metaclaw_core.canonical_yaml import CANONICAL_DATA_BINDING, CANONICAL_MODEL_BINDING
import canonical_skill_source_certification as c


def _report():
    report = {"schema_version": c.CERTIFICATION_SCHEMA_VERSION, "data_format": "yaml/1", "binding_format": CANONICAL_DATA_BINDING,
              "model_binding_format": CANONICAL_MODEL_BINDING, "compiler_binding_format": CANONICAL_DATA_BINDING,
              "entries": [], "artifact_retention_mode": "normalized_inventory_only"}
    report["report_core_sha256"] = c._certificate_identity(report, "canonical-source-report")
    return report


def test_fresh_writer_is_create_only_yaml_without_running_generation(tmp_path, monkeypatch):
    report = _report()
    generated = []
    monkeypatch.setattr(c, "_certification_report", lambda root: generated.append(root) or copy.deepcopy(report))
    output = tmp_path / "new"
    result = c.certify_canonical_skill_sources(output)
    assert result["report_relative_path"] == c.REPORT_FILENAME
    assert generated == [output]
    assert not (output / c.LEGACY_REPORT_FILENAME).exists()
    loaded, raw = c._load_retained_report(output)
    assert loaded == report
    assert raw.startswith(b"artifact_retention_mode:")
    c._verify_report_core(loaded)
    with pytest.raises(c.CanonicalSkillSourceCertificationError):
        c.certify_canonical_skill_sources(output)


def test_invalid_current_yaml_never_falls_back_to_original_report(tmp_path):
    (tmp_path / c.LEGACY_REPORT_FILENAME).write_text('{"schema_version":"metaclaw.canonical-skill-source-certification/1.0"}', encoding="utf-8")
    original, _ = c._load_retained_report(tmp_path)
    assert original["schema_version"] == c.LEGACY_CERTIFICATION_SCHEMA_VERSION
    for source in ('schema_version: a\nschema_version: b\n', dumps({**_report(), "model_binding_format": "legacy-jcs-v1"}), dumps({"schema_version": c.LEGACY_CERTIFICATION_SCHEMA_VERSION})):
        (tmp_path / c.REPORT_FILENAME).write_text(source, encoding="utf-8")
        with pytest.raises(c.CanonicalSkillSourceCertificationError):
            c._load_retained_report(tmp_path)


def test_new_report_identity_rejects_changed_contents_and_preserves_original_verifier():
    report = _report()
    report["entries"].append({"unexpected": True})
    with pytest.raises(c.CanonicalSkillSourceCertificationError, match="content"):
        c._verify_report_core(report)
    original = {"schema_version": c.LEGACY_CERTIFICATION_SCHEMA_VERSION, "entries": []}
    original["report_core_sha256"] = c._jcs_sha256(original)
    c._verify_report_core(original)
    original["schema_version"] = c.CERTIFICATION_SCHEMA_VERSION
    with pytest.raises(c.CanonicalSkillSourceCertificationError):
        c._verify_report_core(original)


def test_cli_outputs_one_yaml_document_using_mocked_bindings(capsys, monkeypatch, tmp_path):
    payload = {"schema_version": c.CERTIFICATION_SCHEMA_VERSION, "launch_attempted": False, "bindings": {}}
    monkeypatch.setattr(c, "load_verified_canonical_skill_source_bindings", lambda _: copy.deepcopy(payload))
    assert c.main(["bindings", "--output-directory", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert loads(captured.out) == {**payload, "status": "verified_bindings"}


def test_fresh_hfss_yaml_normalization_preserves_physical_data_and_explicit_provenance(tmp_path):
    path = tmp_path / "hfss_manifest.yaml"
    path.write_text(dumps({"schema_version": "3.0", "encoding": "metaclaw.hfss-native-yaml/3", "run_id": "a" * 32, "path": str(tmp_path / "simir_input.yaml"), "frequency": 3.0}), encoding="utf-8")
    raw, operations = c._normalized_text_bytes(path, tmp_path, path.name)
    result = loads(raw)
    assert result["run_id"] == c.HFSS_RUN_ID_TOKEN
    assert result["frequency"] == 3.0
    assert result["encoding"] == "metaclaw.hfss-native-yaml/3"
    assert c.ROOT_TOKEN in result["path"]
    assert "owned_yaml_v2_key_order" in operations
    with pytest.raises(c.CanonicalSkillSourceCertificationError):
        c._normalized_text_bytes(path, tmp_path, path.name, legacy=True)


@pytest.mark.parametrize("legacy", [False, True])
def test_report_builder_selects_protocol_without_executing_any_projector(tmp_path, monkeypatch, legacy):
    calls = []
    def source(**kwargs):
        calls.append(kwargs["legacy"])
        return "a" * 64, {"fixture": "mocked compilation"}, [], "b" * 64, 0
    def blocker(**kwargs):
        calls.append(kwargs["legacy"])
        return "c" * 64, {"fixture": "mocked blocker"}, {"eligible_for_solve_evidence": False}
    monkeypatch.setattr(c, "_project_and_generate", source)
    monkeypatch.setattr(c, "_normalized_comsol_blocker", blocker)
    report = c._certification_report(tmp_path, legacy=legacy)
    assert calls == [legacy] * 12
    assert report["schema_version"] == (c.LEGACY_CERTIFICATION_SCHEMA_VERSION if legacy else c.CERTIFICATION_SCHEMA_VERSION)
    assert ("model_binding_format" in report) is not legacy
    c._verify_report_core(report)
    assert len(report["entries"]) == 6
    assert all(entry["lifecycle"]["scientific_success"] is False for entry in report["entries"])
