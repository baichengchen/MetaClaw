"""Serialization/policy tests; no model loading, inference or evidence audits."""
from pathlib import Path
from dataclasses import replace

import pytest

from simulation import local_hf_checkpoint as policy
from metaclaw_core.yaml_io import loads


def _report():
    return {
        "schema_version": policy.YAML_PLANNER_EVALUATION_SCHEMA_VERSION,
        "data_format": "yaml/1", "binding_format": policy.PLANNER_BINDING_FORMAT,
        "certification_tier": policy.PLANNER_CERTIFICATION_TIER,
        "planner_schema_version": policy.PLANNER_SCHEMA_VERSION,
        "tool_registry_sha256": "a" * 64,
        "fixture_corpus_sha256": policy.PLANNER_CONFORMANCE_CORPUS_SHA256,
        "checkpoint_content_sha256": "b" * 64,
        "generation": {"do_sample": False, "repeats": 2, "max_new_tokens": 4096},
        "construction_compilers": [
            {"skill": skill, **binding, "evidence_scope": "canonical_construct_and_solver_project_source_no_launch",
             "certificate_schema": "metaclaw.canonical-skill-source-certification/2.0", "model_binding_format": "metaclaw.canonical-model-binding/2", "compiler_binding_format": "metaclaw.canonical-data-binding/2",
             "compiler_manifest_sha256": "c" * 64, "canonical_model_sha256": "d" * 64, "projector_source_test_sha256": "e" * 64}
            for skill, binding in policy.PLANNER_REQUIRED_CONSTRUCTION_COMPILERS.items()
        ],
        "summary": {"case_count": 10, "passed_count": 10, "failed_count": 0, "passed_all": True, "deterministic": True},
        "coverage": list(policy.PLANNER_REQUIRED_COVERAGE),
        "cases": [{"id": item, "status": "passed", "input_sha256": "f" * 64, "output_sha256": "a" * 64, "deterministic": True, "issues": []} for item in policy.PLANNER_REQUIRED_CASE_IDS],
    }


def _verify(report, version=policy.YAML_PLANNER_EVALUATION_SCHEMA_VERSION):
    return policy._verify_evaluation_report(
        report, planner_schema=policy.PLANNER_SCHEMA_VERSION,
        tool_registry_sha256="a" * 64, fixture_corpus_sha256=policy.PLANNER_CONFORMANCE_CORPUS_SHA256,
        checkpoint_content_sha256="b" * 64, evaluation_schema_version=version,
    )


def test_current_metadata_and_original_report_are_distinct():
    current = _report()
    assert len(_verify(current)) == 3
    legacy = {key: value for key, value in current.items() if key not in {"data_format", "binding_format"}}
    legacy["construction_compilers"] = [{key: value for key, value in item.items() if key not in {"certificate_schema", "model_binding_format", "compiler_binding_format"}} for item in current["construction_compilers"]]
    legacy["schema_version"] = policy.PLANNER_EVALUATION_SCHEMA_VERSION
    assert len(_verify(legacy, policy.PLANNER_EVALUATION_SCHEMA_VERSION)) == 3
    with pytest.raises(policy.LocalHfCheckpointError):
        _verify(legacy)
    with pytest.raises(policy.LocalHfCheckpointError):
        _verify(current, policy.PLANNER_EVALUATION_SCHEMA_VERSION)


@pytest.mark.parametrize("field,value", [("data_format", "json"), ("binding_format", "jcs/1"), ("generation", {"do_sample": True, "repeats": 2, "max_new_tokens": 4096}), ("summary", {"passed_all": True})])
def test_new_format_does_not_bypass_substantive_validation(field, value):
    report = _report()
    report[field] = value
    with pytest.raises(policy.LocalHfCheckpointError):
        _verify(report)


def test_manifest_selection_preserves_old_file_and_fails_closed_on_new_directory(tmp_path):
    legacy = tmp_path / policy.CHECKPOINT_MANIFEST_NAME
    legacy.write_text("{}", encoding="utf-8")
    assert policy.resolve_checkpoint_manifest(tmp_path) == legacy
    current = tmp_path / policy.YAML_CHECKPOINT_MANIFEST_NAME
    current.mkdir()
    assert policy.resolve_checkpoint_manifest(tmp_path) == current
    with pytest.raises(policy.LocalHfCheckpointError):
        policy._load_manifest(current)
    assert legacy.read_text(encoding="utf-8") == "{}"


def test_yaml_binding_has_the_new_domain_and_stable_representation():
    value = {"model_kind": "full_model", "files": {"b.safetensors": "b", "a.safetensors": "a"}}
    text = policy.planner_binding_yaml(value, "checkpoint_content")
    assert text.startswith("kind: checkpoint_content\nschema: metaclaw.local-hf-planner-binding/2\nvalue:\n")
    assert loads(text) == {"schema": policy.PLANNER_BINDING_FORMAT, "kind": "checkpoint_content", "value": value}
    with pytest.raises(policy.LocalHfCheckpointError):
        policy.planner_binding_yaml(value, "legacy")


def test_manifest_inspection_failure_is_not_legacy_fallback(tmp_path, monkeypatch):
    original = Path.lstat
    def inspect(path, *args, **kwargs):
        if path.name == policy.YAML_CHECKPOINT_MANIFEST_NAME:
            raise PermissionError("fixture denied")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "lstat", inspect)
    with pytest.raises(PermissionError):
        policy.resolve_checkpoint_manifest(tmp_path)


def test_worker_monitors_the_selected_manifest_and_rejects_changed_selection(tmp_path, monkeypatch):
    from simulation import local_hf_worker as worker
    legacy = tmp_path / policy.CHECKPOINT_MANIFEST_NAME
    legacy.write_text("{}", encoding="utf-8")
    checkpoint = policy.VerifiedLocalHfCheckpoint(
        root=tmp_path, model_kind="full_model", manifest_sha256="fixture",
        planner_schema_version=policy.PLANNER_SCHEMA_VERSION, bound_files=(), manifest_path=legacy,
    )
    observed = []
    monkeypatch.setattr(worker, "_sha256_file", lambda path: observed.append(path) or "fixture")
    worker._assert_control_files_unchanged(checkpoint)
    assert observed == [legacy]
    current = tmp_path / policy.YAML_CHECKPOINT_MANIFEST_NAME
    current.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="selection changed"):
        worker._assert_control_files_unchanged(checkpoint)
    checkpoint = replace(checkpoint, manifest_path=current)
    worker._assert_control_files_unchanged(checkpoint)
    assert observed[-1] == current


def test_fresh_planner_evidence_cannot_inherit_original_certificate_format():
    report = _report()
    report["construction_compilers"][0]["model_binding_format"] = "legacy-jcs-v1"
    with pytest.raises(policy.LocalHfCheckpointError, match="YAML v2"):
        _verify(report)
