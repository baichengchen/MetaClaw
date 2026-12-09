"""Format-only caller checks; no translation, probes, license or solver work."""
import copy
import json

import pytest

from metaclaw_core import yaml_io
from metaclaw_hfss.runtime import native_protocol
from simulation.modules import hfss_simir_integration as facade
from simulation.validation import canonical_advertised_capability_conformance as conformance
from simulation.validation import hfss_generated_runner_smoke as smoke
from simulation.validation.report_storage import read_report


def test_facade_input_identity_is_explicit_and_preserves_large_integers(tmp_path):
    data = {"metadata": {"id": "input-only", "counter": 9007199254740993}, "values": [1.0, "铜\nline"]}
    path = tmp_path / "scene.yaml"
    yaml_io.write_yaml(path, data)
    scene, evidence = facade.HfssSimirEngineBackend._load_simir("request.simir_path", path)
    assert scene == data and evidence["canonical_encoding"] == native_protocol.ENCODING
    assert evidence["canonical_sha256"] == native_protocol.canonical_sha256(data)
    scene["metadata"]["id"] = "changed"
    assert yaml_io.read_yaml(path) == data
    with pytest.raises(facade.HfssSimirBackendError):
        facade._atomic_write_yaml(tmp_path / "wrong.json", data)


def test_generic_request_record_is_yaml_data_without_the_review_note(tmp_path):
    from metaclaw_solvers.hfss import client as hfss_client
    from metaclaw_solvers.hfss.client import GenericSimirRequest
    note_sha256 = "a" * 64
    request = GenericSimirRequest(
        skill_key="hfss_fixture", execution_id="0" * 32, run_root=str(tmp_path),
        simir={"metadata": {"id": "x", "counter": 9007199254740993}, "values": [1.0, "铜\nline"]},
        source={"kind": "nested_simir", "canonical_sha256": "b" * 64, "canonical_encoding": native_protocol.ENCODING,
                "canonical_size_bytes": 10},
        options={"allow_launch": False, "allow_mesh_policy_warnings": True, "graphical": False,
                 "mesh_policy_review_note_sha256": note_sha256, "preflight_timeout_seconds": 120.0,
                 "solve_timeout_seconds": 3600.0, "max_log_bytes_per_stream": 0})
    record = request.record()
    assert "simir" not in record and record["options"]["mesh_policy_review_note_sha256"] == note_sha256
    assert yaml_io.loads(native_protocol.document_bytes(record)) == record
    assert request.simir["metadata"]["counter"] == 9007199254740993
    assert GenericSimirRequest.from_mapping(request.to_mapping()).identity() == request.identity()
    assert facade.HFSS_API_REPLY_KEY == hfss_client.COMPAT_REPLY_KEY


def test_smoke_report_uses_shared_yaml_envelope(tmp_path):
    report = {"success": False, "message": "synthetic format fixture; no execution", "errors": []}
    result = smoke._finalize_report(report, tmp_path / "requested.json")
    path = tmp_path / "requested.yaml"
    assert result["report_path"] == str(path)
    assert read_report(path) == result
    assert not (tmp_path / "requested.json").exists()


def test_conformance_original_is_read_only_and_invalid_yaml_never_falls_back(tmp_path):
    original = {"schema_version": "metaclaw.canonical-advertised-capability-conformance/1.0", "note": "original fixture"}
    original["report_sha256"] = conformance.sha256_jcs(copy.deepcopy(original))[1]
    path = tmp_path / conformance.LEGACY_REPORT_FILENAME
    raw = json.dumps(original).encode()
    path.write_bytes(raw)
    with pytest.raises(conformance.AdvertisedCapabilityConformanceError, match="historical data"):
        conformance.verify_retained_advertised_capability_conformance(tmp_path)
    assert path.read_bytes() == raw
    (tmp_path / conformance.REPORT_FILENAME).write_text("schema_version: 1\nschema_version: 2\n")
    with pytest.raises(conformance.AdvertisedCapabilityConformanceError, match="invalid YAML"):
        conformance._load_retained_report(tmp_path)
    encoded = conformance._report_bytes({"schema_version": conformance.ADVERTISED_CONFORMANCE_SCHEMA_VERSION, "values": [1, "铜"]})
    assert encoded.startswith(b"schema_version:") and yaml_io.loads(encoded)["values"] == [1, "铜"]
