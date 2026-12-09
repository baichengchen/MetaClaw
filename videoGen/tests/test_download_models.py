"""Acquisition failure/portability contracts; no network or model downloads."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "download_models.py"
SPEC = importlib.util.spec_from_file_location("videogen_download_models_tests", MODULE_PATH)
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


@pytest.fixture
def case(tmp_path, monkeypatch):
    data = b"verified model bytes"
    archive = tmp_path / "archive"
    archive.mkdir()
    cache = tmp_path / "cache"
    staging = tmp_path / "staging"
    file_spec = {"path": "split/model.safetensors", "comfy_folder": "diffusion_models",
                 "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    model = {"id": "model-1", "maker": "Maker", "repo": "Owner/Model", "revision_sha": "a" * 40,
             "license": "apache-2.0", "license_notes": "Fixture license record.",
             "files": [file_spec], "total_bytes": len(data), "status": "downloaded",
             "archive_dir": r"K:\LLM_Backup\Maker\Model"}
    zoo = {"models": [model], "archive_root": str(archive), "local_cache_root": str(cache)}
    manifest = tmp_path / "zoo.yaml"
    downloader.protocol.write_atomic(manifest, zoo)
    monkeypatch.setattr(downloader, "REPO_ROOT", tmp_path / "source-repository")
    monkeypatch.setattr(downloader, "free_bytes", lambda _: 10**15)
    monkeypatch.setattr(downloader, "upstream_metadata", lambda m: {
        "sha": m["revision_sha"], "siblings": [
            {"rfilename": f["path"], "size": f["bytes"], "lfs": {"size": f["bytes"], "sha256": f["sha256"]}}
            for f in m["files"]],
    })

    def download(m, f, directory):
        result = directory.joinpath(*f["path"].split("/"))
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_bytes(data)
        return result

    monkeypatch.setattr(downloader, "download_file", download)
    return SimpleNamespace(data=data, archive=archive, cache=cache, staging=staging, spec=file_spec,
                           model=model, zoo=zoo, manifest=manifest,
                           args=["--manifest", str(manifest), "--staging-root", str(staging), "--reserve-bytes", "0"])


def place(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def forbid(*args, **kwargs):
    pytest.fail("unexpected network/download/storage probe")


def catalog(case, *, cache_only=False):
    directory = case.cache / "_videogen_catalog" if cache_only else case.archive / "_catalog"
    path = directory / "resolved-catalog-videogen-wave-1-model-1.yaml"
    return downloader.protocol.read(path)


def test_dry_run_is_offline_and_does_not_create_or_change_files(case, monkeypatch):
    before = {p.relative_to(case.manifest.parent): p.read_bytes() for p in case.manifest.parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(downloader, "upstream_metadata", forbid)
    monkeypatch.setattr(downloader, "download_file", forbid)
    monkeypatch.setattr(downloader, "free_bytes", forbid)
    assert downloader.main(case.args + ["--dry-run", "--archive-root", str(case.archive / "unmounted")]) == 0
    after = {p.relative_to(case.manifest.parent): p.read_bytes() for p in case.manifest.parent.rglob("*") if p.is_file()}
    assert after == before
    assert not case.cache.exists()
    assert not case.staging.exists()


def test_dry_run_does_not_resolve_storage_links_or_probe_mapped_archives(case, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", forbid)
        assert downloader.main(case.args + ["--dry-run"]) == 0


def test_pinned_acquisition_publishes_verified_archive_and_cache(case):
    assert downloader.main(case.args) == 0
    assert (case.archive / "Maker/Model/split/model.safetensors").read_bytes() == case.data
    assert (case.cache / "diffusion_models/model.safetensors").read_bytes() == case.data
    record = catalog(case)
    assert record["status"] == "downloaded"
    assert record["archive_status"] == "verified"
    assert record["selected_files"][0]["sha256"] == case.spec["sha256"]
    assert not list(case.manifest.parent.rglob("*.part"))
    assert not list(case.manifest.parent.rglob(".videogen-acquisition.lock"))


@pytest.mark.parametrize("location", ["archive", "cache"])
def test_same_size_wrong_hash_is_rejected_and_preserved(case, monkeypatch, location):
    target = (case.archive / "Maker/Model/split/model.safetensors" if location == "archive"
              else case.cache / "diffusion_models/model.safetensors")
    corrupt = b"x" * len(case.data)
    place(target, corrupt)
    before = case.manifest.read_bytes()
    monkeypatch.setattr(downloader, "download_file", forbid)
    assert downloader.main(case.args) != 0
    assert target.read_bytes() == corrupt
    assert case.manifest.read_bytes() == before


def test_good_archive_restores_missing_cache_without_downloading(case, monkeypatch):
    place(case.archive / "Maker/Model/split/model.safetensors", case.data)
    monkeypatch.setattr(downloader, "download_file", forbid)
    assert downloader.main(case.args) == 0
    assert (case.cache / "diffusion_models/model.safetensors").read_bytes() == case.data


def test_mapped_archive_preserves_the_canonical_manifest_layout(case):
    case.zoo["archive_root"] = r"K:\LLM_Backup"
    downloader.protocol.write_atomic(case.manifest, case.zoo)
    assert downloader.main(case.args + ["--archive-root", str(case.archive)]) == 0
    model = downloader.protocol.read(case.manifest)["models"][0]
    assert model["archive_dir"] == r"K:\LLM_Backup\Maker\Model"
    assert catalog(case)["destination"] == str(case.archive / "Maker/Model")


@pytest.mark.parametrize("defect", ["revision", "sha256", "bytes", "missing_lfs"])
def test_upstream_identity_disagreement_fails_before_publication(case, monkeypatch, defect):
    data = {"sha": case.model["revision_sha"], "siblings": [
        {"rfilename": case.spec["path"], "size": case.spec["bytes"],
         "lfs": {"sha256": case.spec["sha256"], "size": case.spec["bytes"]}}]}
    if defect == "revision":
        data["sha"] = "b" * 40
    elif defect == "sha256":
        data["siblings"][0]["lfs"]["sha256"] = "0" * 64
    elif defect == "bytes":
        data["siblings"][0]["size"] += 1
    else:
        data["siblings"][0].pop("lfs")
    monkeypatch.setattr(downloader, "upstream_metadata", lambda _: data)
    monkeypatch.setattr(downloader, "download_file", forbid)
    assert downloader.main(case.args) != 0
    assert not (case.cache / "diffusion_models/model.safetensors").exists()
    assert not (case.archive / "Maker").exists()


def test_download_failure_returns_nonzero_and_records_partial(case, monkeypatch):
    def fail(*args):
        raise OSError("network interrupted")
    monkeypatch.setattr(downloader, "download_file", fail)
    assert downloader.main(case.args) == 4
    assert catalog(case)["status"] == "completed_with_errors"
    assert downloader.protocol.read(case.manifest)["models"][0]["status"] == "partial"


def test_wrong_download_hash_never_reaches_final_paths(case, monkeypatch):
    def wrong(m, spec, directory):
        return place(directory / "split/model.safetensors", b"x" * len(case.data))
    monkeypatch.setattr(downloader, "download_file", wrong)
    assert downloader.main(case.args) == 4
    assert not (case.archive / "Maker/Model/split/model.safetensors").exists()
    assert not (case.cache / "diffusion_models/model.safetensors").exists()
    assert "integrity mismatch" in catalog(case)["errors"][0]["error"]


def test_interrupted_copy_never_exposes_partial_final_file(case, monkeypatch):
    source = place(case.staging / "input", case.data)
    destination = case.cache / "model.safetensors"
    def broken_copy(src, dst, length):
        dst.write(b"partial")
        raise OSError("copy interrupted")
    monkeypatch.setattr(downloader.shutil, "copyfileobj", broken_copy)
    with pytest.raises(OSError, match="copy interrupted"):
        downloader.publish_file(source, destination, case.spec)
    assert source.read_bytes() == case.data
    assert not destination.exists()
    assert not list(case.cache.glob("*.part"))


def test_atomic_publisher_checks_copied_bytes_before_replace(case, monkeypatch):
    source = place(case.staging / "input", case.data)
    destination = case.cache / "model.safetensors"
    monkeypatch.setattr(downloader.shutil, "copyfileobj", lambda src, dst, length: dst.write(b"x" * len(case.data)))
    with pytest.raises(downloader.AcquisitionError, match="integrity mismatch"):
        downloader.publish_file(source, destination, case.spec)
    assert not destination.exists()
    assert not list(case.cache.glob("*.part"))


def test_shared_volume_capacity_accounts_for_archive_cache_and_staging(case, monkeypatch):
    plans = downloader.plan_files([case.model], case.archive, case.cache, case.staging)
    monkeypatch.setattr(downloader, "volume_id", lambda _: 1)
    monkeypatch.setattr(downloader, "free_bytes", lambda _: 3 * len(case.data) + 99)
    with pytest.raises(downloader.AcquisitionError, match="insufficient space"):
        downloader.check_capacity(plans, case.archive, case.cache, case.staging, 100)
    monkeypatch.setattr(downloader, "free_bytes", lambda _: 3 * len(case.data) + 100)
    downloader.check_capacity(plans, case.archive, case.cache, case.staging, 100)


def test_reused_models_do_not_require_full_download_space_again(case, monkeypatch):
    place(case.archive / "Maker/Model/split/model.safetensors", case.data)
    place(case.cache / "diffusion_models/model.safetensors", case.data)
    plans = downloader.plan_files([case.model], case.archive, case.cache, case.staging)
    monkeypatch.setattr(downloader, "volume_id", lambda _: 1)
    monkeypatch.setattr(downloader, "free_bytes", lambda _: 100)
    downloader.check_capacity(plans, case.archive, case.cache, case.staging, 100)


def test_cache_only_verified_reuse_is_offline_without_archive_probe(case, monkeypatch):
    zoo = copy.deepcopy(case.zoo)
    zoo["archive_root"] = r"K:\LLM_Backup"
    downloader.protocol.write_atomic(case.manifest, zoo)
    place(case.cache / "diffusion_models/model.safetensors", case.data)
    monkeypatch.setattr(downloader, "upstream_metadata", forbid)
    monkeypatch.setattr(downloader, "download_file", forbid)
    probes = []
    monkeypatch.setattr(downloader, "free_bytes", lambda p: probes.append(p) or 100)
    # The ordinary 1 TB archive reserve must not apply to cache-only runs.
    assert downloader.main(["--manifest", str(case.manifest), "--cache-only"]) == 0
    record = catalog(case, cache_only=True)
    assert record["status"] == "cache_ready"
    assert record["archive_status"] == "unchanged_unverified_cache_only"
    assert record["destination"] is None
    assert all(case.cache == p or case.cache in p.parents for p in probes)
    after = downloader.protocol.read(case.manifest)
    assert after["archive_root"] == zoo["archive_root"]
    assert after["models"][0]["archive_dir"] == zoo["models"][0]["archive_dir"]
    assert after["models"][0]["status"] == zoo["models"][0]["status"]
    assert not (case.archive / "_catalog").exists()


def test_cache_only_missing_files_require_upstream_and_only_publish_cache(case, monkeypatch):
    original = downloader.upstream_metadata
    calls = []
    monkeypatch.setattr(downloader, "upstream_metadata", lambda m: calls.append(m["id"]) or original(m))
    assert downloader.main(case.args + ["--cache-only"]) == 0
    assert calls == ["model-1"]
    assert (case.cache / "diffusion_models/model.safetensors").read_bytes() == case.data
    assert not (case.archive / "Maker").exists()
    assert catalog(case, cache_only=True)["status"] == "cache_ready"


def test_missing_manifest_hash_is_rejected_even_offline(case):
    case.zoo["models"][0]["files"][0].pop("sha256")
    downloader.protocol.write_atomic(case.manifest, case.zoo)
    assert downloader.main(case.args + ["--cache-only", "--dry-run"]) != 0


@pytest.mark.parametrize("field,value", [("path", "../outside"), ("path", r"C:\outside"), ("comfy_folder", "../models")])
def test_manifest_paths_cannot_escape_roots(case, field, value):
    case.zoo["models"][0]["files"][0][field] = value
    with pytest.raises(downloader.AcquisitionError):
        downloader.validate_models(case.zoo, None)


def test_unknown_model_in_mixed_selection_is_not_silently_ignored(case):
    assert downloader.main(case.args + ["--only", "model-1", "--only", "typo", "--dry-run"]) != 0


def test_preexisting_lock_is_preserved_and_prevents_publication(case):
    lock = place(case.cache / ".videogen-acquisition.lock", b"owned by another process")
    assert downloader.main(case.args) != 0
    assert lock.read_bytes() == b"owned by another process"
    assert not (case.archive / "Maker").exists()


def test_model_roots_cannot_point_into_source_repository(case, monkeypatch):
    monkeypatch.setattr(downloader, "REPO_ROOT", case.cache.parent)
    assert downloader.main(case.args + ["--dry-run"]) != 0
