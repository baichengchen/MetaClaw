"""Primary YAML migration checks using temporary static files, never AEDT."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.aedt_edit import cli
from metaclaw_core.aedt_edit.legacy_v1_identity import retained_v1_identity_bytes
from metaclaw_core.aedt_edit.model import EditManifest, LEGACY_SCHEMA, SCHEMA
from metaclaw_core.aedt_edit.profiles import polar_srr_flowform as polar
from metaclaw_core.aedt_edit.request_io import MAX_REQUEST_BYTES, StrictYamlError, load_strict_yaml
from metaclaw_core.aedt_edit.transaction import AedtEditRefusal, write_yaml_create_only

from .test_transaction import _manifest, _source_payload


def test_cli_yaml_plan_apply_preserve_source_and_create_only(tmp_path, capsys):
    source = tmp_path / "source.aedt"
    source.write_bytes(_source_payload())
    original = source.read_bytes()
    target = tmp_path / "new.aedt"
    request = tmp_path / "edit.yaml"
    evidence = tmp_path / "evidence.yaml"
    yaml_io.write_yaml(request, _manifest(source, target).to_mapping())
    assert cli.main([str(request)]) == 0
    plan = yaml_io.loads(capsys.readouterr().out)
    assert plan["schema"] == "metaclaw.aedt_edit_plan/2.0"
    assert not target.exists()
    assert cli.main([str(request), "--apply", "--evidence", str(evidence)]) == 0
    result = yaml_io.loads(capsys.readouterr().out)
    assert result == yaml_io.read_yaml(evidence)
    assert result["schema"] == "metaclaw.aedt_edit_evidence/2.0"
    assert result["safety"]["aedt_launched"] is False
    assert source.read_bytes() == original
    assert target.read_bytes().count(b"Name='New'") == 1
    retained = evidence.read_bytes()
    assert cli.main([str(request), "--apply", "--evidence", str(evidence)]) == 1
    assert evidence.read_bytes() == retained
    assert source.read_bytes() == original


def test_old_request_import_is_explicit_v2_normalization_without_file_changes(tmp_path):
    source = tmp_path / "source.aedt"
    source.write_bytes(_source_payload())
    value = _manifest(source, tmp_path / "new.aedt").to_mapping()
    value["schema"] = LEGACY_SCHEMA
    path = tmp_path / "retained.json"
    raw = json.dumps(value).encode("utf8")
    path.write_bytes(raw)
    imported = EditManifest.from_json_file(path)
    assert imported.schema == SCHEMA
    assert imported.canonical_bytes() == yaml_io.dumps(imported.to_mapping(), sort_keys=True).encode("utf8")
    assert path.read_bytes() == raw
    assert not (tmp_path / "retained.yaml").exists()


@pytest.mark.parametrize("text", ["a: 1\na: 2\n", '{"a": 1, "a": 2}', "a: .nan", "a: &x [1]\nb: *x", "a: !!python/object:x {}", "a: [1"])
def test_strict_import_rejects_ambiguous_or_unsafe_data(tmp_path, text):
    request = tmp_path / "bad.yaml"
    request.write_text(text, encoding="utf8")
    with pytest.raises(StrictYamlError):
        load_strict_yaml(request)


def test_import_bounds_and_invalid_utf8(tmp_path):
    request = tmp_path / "bad.yaml"
    for raw in (b"", b"x" * (MAX_REQUEST_BYTES + 1), b"a: \xff"):
        request.write_bytes(raw)
        with pytest.raises(StrictYamlError):
            load_strict_yaml(request)
    with pytest.raises(StrictYamlError, match="regular"):
        load_strict_yaml(tmp_path)


def test_legacy_identity_encoder_cannot_be_used_for_fresh_v2():
    old = {"schema": LEGACY_SCHEMA, "text": "μ"}
    assert retained_v1_identity_bytes(old) == b'{"schema":"metaclaw.aedt_edit_manifest/1.0","text":"\\u03bc"}'
    with pytest.raises(ValueError, match="schema-1"):
        retained_v1_identity_bytes({**old, "schema": SCHEMA})


def test_json_evidence_destination_refused_before_apply(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid evidence destination reached project application")
    monkeypatch.setattr(cli, "apply_manifest", forbidden)
    assert cli.main(["unread.yaml", "--apply", "--evidence", str(tmp_path / "new.json")]) == 1
    assert ".yaml or .yml" in capsys.readouterr().err
    assert not (tmp_path / "new.json").exists()


def test_evidence_write_race_and_invalid_values_do_not_replace_files(tmp_path, monkeypatch):
    destination = tmp_path / "evidence.yaml"
    original_link = yaml_io.os.link
    def racing_link(source, target):
        Path(target).write_text("other: actor\n", encoding="utf8")
        return original_link(source, target)
    monkeypatch.setattr(yaml_io.os, "link", racing_link)
    with pytest.raises(AedtEditRefusal):
        write_yaml_create_only(destination, {"accepted": True})
    assert destination.read_text() == "other: actor\n"
    assert not list(tmp_path.glob("*.partial"))
    with pytest.raises(AedtEditRefusal):
        write_yaml_create_only(tmp_path / "invalid.yaml", {"metric": float("nan")})
    assert not (tmp_path / "invalid.yaml").exists()


def test_polar_file_and_direct_cli_use_v2_yaml_with_mocked_edit(tmp_path, monkeypatch, capsys):
    mapping = {
        "schema": "metaclaw.polar_srr_flowform_request/1.0",
        "source": {"path": str(tmp_path / "source.aedt"), "sha256": "a" * 64},
        "floquet_template": {"path": str(tmp_path / "donor.aedt"), "sha256": "b" * 64},
        "target": {"path": str(tmp_path / "new.aedt")},
        "parameters": {}, "metadata": {},
    }
    request_path = tmp_path / "polar.yaml"
    yaml_io.write_yaml(request_path, mapping)
    request = polar.PolarSrrFlowformRequest.from_yaml_file(request_path)
    assert request.to_mapping()["schema"] == polar.REQUEST_SCHEMA
    assert request.to_mapping()["schema"].endswith("/2.0")
    result = {"schema": polar.EVIDENCE_SCHEMA, "accepted": True, "safety": {"aedt_launched": False}}
    monkeypatch.setattr(polar, "apply_polar_srr_flowform", lambda parsed: result if parsed == request else None)
    output = tmp_path / "polar-evidence.yml"
    assert polar.main([str(request_path), "--apply", "--evidence", str(output)]) == 0
    assert yaml_io.loads(capsys.readouterr().out) == yaml_io.read_yaml(output) == result
    assert not (tmp_path / "new.aedt").exists()  # Explicit mock, not native proof.


def test_polar_plan_result_uses_yaml_ready_domain_values(tmp_path, monkeypatch):
    request = polar.PolarSrrFlowformRequest(
        tmp_path / "source.aedt", "a" * 64, tmp_path / "donor.aedt", "b" * 64,
        tmp_path / "new.aedt", polar.PolarSrrFlowformParameters(), {},
    )
    source = SimpleNamespace(path=request.source, sha256=request.source_sha256, payload=b"source")
    donor = SimpleNamespace(path=request.floquet_template, sha256=request.floquet_template_sha256, payload=b"donor")
    monkeypatch.setattr(polar, "_prepare_request", lambda parsed: (source, donor, b"output", {"ports": [1, 2]}, {"accepted": True}))
    result = polar.plan_polar_srr_flowform(request)
    assert yaml_io.loads(yaml_io.dumps(result)) == result
    assert result["schema"] == polar.PLAN_SCHEMA
