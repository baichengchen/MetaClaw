"""Saved coordinator metadata migration; no model, worker or RF execution."""

import json  # Generates legacy import fixtures only.

import pytest

from metaclaw_core import yaml_io
from simulation import surface3d_ado_runtime as coordinator

RUN = "a" * 32


def record(status="complete"):
    return {"id": RUN, "revision": 7, "status": status,
            "created_at": "2026-09-20T00:00:00.000+00:00", "updated_at": "2026-09-20T00:01:00.000+00:00",
            "request": {"contract": {}, "tile_ids": [], "allowed_faces": [], "seconds": 30,
                        "candidates_per_review": 2, "maximum_changed_tiles": 4, "model": "fixture", "goal": "No execution"},
            "decisions": [], "worker_job": None, "result": None, "_worker_endpoint": "http://127.0.0.1:8794"}


def runtime(root):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Saved metadata must not contact a worker or model")
    return coordinator.MetamaterialAdoRuntime(root, model_factory=forbidden, transport=forbidden, endpoint=forbidden)


def test_terminal_legacy_import_preserves_original_revision_and_public_shape(tmp_path):
    original = json.dumps(record()).encode()
    legacy = tmp_path / (RUN + ".json")
    legacy.write_bytes(original)
    owner = runtime(tmp_path)
    assert owner.snapshot(RUN) == {key: value for key, value in record().items() if key != "_worker_endpoint"}
    canonical = tmp_path / (RUN + ".yaml")
    assert yaml_io.read_yaml(canonical) == {"schema": coordinator.SAVED_RUN_SCHEMA, "run": record()}
    assert legacy.read_bytes() == original
    assert runtime(tmp_path).snapshot(RUN) == owner.snapshot(RUN)
    assert owner.catalog()["runs"][0]["id"] == RUN


def test_legacy_active_run_is_interrupted_in_yaml_only_without_resume(tmp_path):
    original = json.dumps(record("running")).encode()
    legacy = tmp_path / (RUN + ".json")
    legacy.write_bytes(original)
    owner = runtime(tmp_path)
    saved = yaml_io.read_yaml(tmp_path / (RUN + ".yaml"))["run"]
    assert saved["status"] == "interrupted" and saved["revision"] == 8
    assert saved["request"] == record()["request"] and not owner.threads
    assert legacy.read_bytes() == original


@pytest.mark.parametrize("damage", ["duplicate", "identity", "revision", "nonfinite"])
def test_invalid_legacy_is_not_imported_or_repaired(tmp_path, damage):
    value = record()
    if damage == "identity":
        value["id"] = "b" * 32
    elif damage == "revision":
        value["revision"] = True
    elif damage == "nonfinite":
        value["result"] = {"invalid": float("nan")}
    raw = json.dumps(value).encode()
    if damage == "duplicate":
        raw = raw[:-1] + b',"revision":7}'
    path = tmp_path / (RUN + ".json")
    path.write_bytes(raw)
    assert runtime(tmp_path).runs == {}
    assert not (tmp_path / (RUN + ".yaml")).exists()
    assert path.read_bytes() == raw


def test_bad_canonical_never_falls_back_to_valid_legacy(tmp_path):
    (tmp_path / (RUN + ".json")).write_text(json.dumps(record()))
    path = tmp_path / (RUN + ".yaml")
    path.write_text("schema: wrong/99\nrun: {}\n")
    original = path.read_bytes()
    assert runtime(tmp_path).runs == {}
    assert path.read_bytes() == original


def test_failed_yaml_update_preserves_revision_memory_and_disk(tmp_path, monkeypatch):
    (tmp_path / (RUN + ".json")).write_text(json.dumps(record()))
    owner = runtime(tmp_path)
    canonical = tmp_path / (RUN + ".yaml")
    original = canonical.read_bytes()
    def fail(*_args, **_kwargs):
        raise OSError("fixture disk failure")
    monkeypatch.setattr(coordinator.yaml_io, "write_yaml", fail)
    with pytest.raises(OSError, match="fixture disk failure"):
        owner._update(RUN, status="failed")
    assert owner.runs[RUN] == record()
    assert canonical.read_bytes() == original
