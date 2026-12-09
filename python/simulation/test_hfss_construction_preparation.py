"""Create-only file preparation tests; no native client or solver is launched."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import types

import pytest

from simulation.adapters.hfss_construction import preparation


def binding(raw, **extra):
    return {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw), **extra}


@pytest.fixture
def source_case(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "stage"
    selected = source / "design" / "selected.json"
    asset = source / "design" / "assets" / "shape.step"
    asset.parent.mkdir(parents=True)
    raw = json.dumps({"metadata": {"assumption": "explicit low-confidence PEC scattering surrogate"}, "geometry": "assets/shape.step"}).encode()
    cad = b"ISO-10303-21;\nTEST SOURCE CAD BYTES\nEND-ISO-10303-21;\n"
    selected.write_bytes(raw)
    asset.write_bytes(cad)
    record = {"source_identity": "design-source-A", "job_id": "0042",
              "selected_input": binding(raw, relative_path="design/selected.json"),
              "assets": [binding(cad, path="assets/shape.step", source_relative_path="design/assets/shape.step")],
              "assumptions": {"source_equivalent": False, "screening_only": True},
              "diagnostics": [{"code": "reviewed_source_assumption"}]}
    return source, destination, record, raw, cad


def test_plan_is_pure_deterministic_and_preserves_source_assumptions(source_case, monkeypatch):
    source, destination, record, _, _ = source_case
    unchanged = copy.deepcopy(record)
    monkeypatch.setattr(Path, "stat", lambda *args, **kwargs: pytest.fail("Pure planning accessed the filesystem"))
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    again = preparation.plan([record], source_root=source, staging_root=destination)
    assert planned == again
    assert record == unchanged
    assert planned["jobs"][0]["source_record"] == record
    planned["jobs"][0]["source_record"]["assumptions"]["screening_only"] = False
    assert record["assumptions"]["screening_only"] is True
    assert planned["jobs"][0]["input"] == "inputs/0042/simir_input.json"
    assert planned["jobs"][0]["files"][1]["relative_path"] == "inputs/0042/assets/shape.step"


def test_stream_stage_preserves_exact_bytes_and_returns_per_file_evidence(source_case):
    source, destination, record, raw, cad = source_case
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    events = []
    receipt = preparation.stage(planned, chunk_size=7, progress=events.append)
    assert receipt["file_count"] == 2 and receipt["bytes"] == len(raw) + len(cad)
    assert (destination / "inputs/0042/simir_input.json").read_bytes() == raw
    assert (destination / "inputs/0042/assets/shape.step").read_bytes() == cad
    assert (source / "design/selected.json").read_bytes() == raw
    assert (source / "design/assets/shape.step").read_bytes() == cad
    assert all(item["source_sha256_verified"] and item["destination_sha256_verified"] and item["source_stable_during_copy"] for item in receipt["files"])
    assert [event["files"] for event in events] == [1, 2]
    assert receipt["native_launched"] is False and receipt["runtime_execution_manifest_created"] is False


def test_staging_never_reuses_or_overwrites_even_identical_target(source_case):
    source, destination, record, raw, _ = source_case
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    preparation.stage(planned)
    with pytest.raises(FileExistsError, match="create-only"):
        preparation.stage(planned)
    assert (destination / "inputs/0042/simir_input.json").read_bytes() == raw


@pytest.mark.parametrize("path", ["../escape.step", "assets/../../escape.step", "/absolute.step", "C:/outside.step", "assets/shape.step:stream", "assets/NUL.step", "assets/name. "])
def test_unsafe_asset_paths_are_rejected_without_filesystem_changes(source_case, path):
    source, destination, record, _, _ = source_case
    record["assets"][0]["path"] = path
    with pytest.raises(ValueError):
        preparation.plan([record], source_root=source, staging_root=destination)
    assert not destination.exists()


@pytest.mark.parametrize("field,value", [("source_identity", ""), ("job_id", ""), ("job_id", "../bad")])
def test_identifiers_must_be_nonempty_and_job_paths_safe(source_case, field, value):
    source, destination, record, _, _ = source_case
    record[field] = value
    with pytest.raises(ValueError):
        preparation.plan([record], source_root=source, staging_root=destination)


@pytest.mark.parametrize("duplicate", ["identity", "job_id", "asset_target"])
def test_duplicate_identity_job_or_target_paths_are_rejected(source_case, duplicate):
    source, destination, record, _, _ = source_case
    other = copy.deepcopy(record)
    if duplicate == "identity":
        other["job_id"] = "0043"
    elif duplicate == "job_id":
        other["source_identity"] = "design-source-B"
    else:
        record["assets"].append(copy.deepcopy(record["assets"][0]))
        other = None
    with pytest.raises(ValueError):
        preparation.plan([record, other] if other else [record], source_root=source, staging_root=destination)


def test_missing_hash_and_invalid_size_are_not_admitted(source_case):
    source, destination, record, _, _ = source_case
    for field, value in (("sha256", "unknown"), ("size", 0), ("size", True)):
        changed = copy.deepcopy(record)
        changed["selected_input"][field] = value
        with pytest.raises(ValueError):
            preparation.plan([changed], source_root=source, staging_root=destination)


def test_changed_job_binding_is_rejected_against_retained_source_record(source_case):
    source, destination, record, _, _ = source_case
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    planned["jobs"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="retained source record"):
        preparation.stage(planned)
    assert not destination.exists()


def test_file_outside_explicit_source_root_is_rejected(source_case, tmp_path):
    source, destination, _, raw, _ = source_case
    outside = tmp_path / "outside.json"
    outside.write_bytes(raw)
    with pytest.raises(ValueError, match="escapes"):
        preparation.stage_files([binding(raw, source_path=str(outside), relative_path="model.json")], source_root=source, staging_root=destination)
    assert not destination.exists()


def test_source_change_during_streaming_fails_without_success_receipt(source_case, monkeypatch):
    source, destination, record, _, _ = source_case
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    original = preparation._copy_stream

    def changing_copy(incoming, outgoing, chunk_size):
        result = original(incoming, outgoing, chunk_size)
        with (source / "design/selected.json").open("ab") as modified:
            modified.write(b"changed during the copy")
        return result

    monkeypatch.setattr(preparation, "_copy_stream", changing_copy)
    with pytest.raises(RuntimeError, match="Source changed during copying"):
        preparation.stage(planned)
    assert not (destination / "inputs/0042/assets/shape.step").exists()


def test_bound_digest_mismatch_is_reported_as_untrusted(source_case):
    source, destination, record, _, _ = source_case
    record["selected_input"]["sha256"] = "0" * 64
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    with pytest.raises(RuntimeError, match="Source bytes differ"):
        preparation.stage(planned)


@pytest.mark.parametrize("change_open_handle", [False, True])
def test_copy_compares_ctime_within_each_metadata_source(source_case, monkeypatch, change_open_handle):
    source, destination, _, raw, _ = source_case
    path = source / "design/selected.json"
    path_stat = path.stat()
    original = os.fstat
    samples = iter([1, 2 if change_open_handle else 1])

    def descriptor_stat(fd):
        info = original(fd)
        if not os.path.samestat(path_stat, info):
            return info
        fields = {key: getattr(info, key) for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns")}
        return types.SimpleNamespace(**fields, st_ctime_ns=path_stat.st_ctime_ns + next(samples))

    monkeypatch.setattr(os, "fstat", descriptor_stat)
    files = [binding(raw, source_path=str(path), relative_path="selected.json")]
    if change_open_handle:
        with pytest.raises(RuntimeError, match="Source changed during copying"):
            preparation.stage_files(files, source_root=source, staging_root=destination)
    else:
        result = preparation.stage_files(files, source_root=source, staging_root=destination)
        assert result["file_count"] == 1 and (destination / "selected.json").read_bytes() == raw


def test_existing_bulk_file_key_can_be_staged_without_source_retranslation(source_case):
    source, destination, _, raw, _ = source_case
    receipt = preparation.stage_files([binding(raw, source_path=str(source / "design/selected.json"),
                                                runtime_relative_path="inputs/0042/simir_input.json")],
                                     source_root=source, staging_root=destination)
    assert receipt["file_count"] == 1
    assert receipt["files"][0]["relative_path"] == "inputs/0042/simir_input.json"


@pytest.mark.parametrize("location", ["source", "destination"])
def test_reparse_component_is_rejected_without_destination_write(source_case, monkeypatch, location):
    source, destination, record, _, _ = source_case
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    original = Path.lstat
    blocked = source / "design" if location == "source" else destination / "inputs"
    if location == "destination":
        blocked.mkdir(parents=True)

    def lstat(path, *args, **kwargs):
        status = original(path, *args, **kwargs)
        if path == blocked:
            return types.SimpleNamespace(st_mode=status.st_mode, st_file_attributes=0x400)
        return status

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="reparse"):
        preparation.stage(planned)
    assert not (destination / "inputs/0042").exists()


def test_destination_symlink_escape_is_rejected(source_case, tmp_path):
    source, destination, record, _, _ = source_case
    outside = tmp_path / "outside"
    outside.mkdir()
    destination.mkdir()
    try:
        (destination / "inputs").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Host cannot create symlink for regression fixture: {exc}")
    planned = preparation.plan([record], source_root=source, staging_root=destination)
    with pytest.raises(ValueError, match="Symlink"):
        preparation.stage(planned)
    assert list(outside.iterdir()) == []
