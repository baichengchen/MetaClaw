import hashlib
import json
from pathlib import Path

import pytest

from simulation.hfss_profile_discovery import discover_registered_hfss, _LOCK_SHAS


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    path.write_bytes(raw)
    return raw


def registered(tmp_path, lock_sha="6f0f37f7a8f180f51469f69d2b30070459906a69d7459db62ae6087d6eb92f29"):
    profile = tmp_path / "hfss-runtime" / ("a" * 16)
    profile.mkdir(parents=True)
    files = {}
    for name in ("python.exe", "python311.dll", "python311.zip", "python311._pth", "requirements-hfss-win-py311.lock"):
        (profile / name).write_bytes(b"fixture")
        files[name] = {"byte_count": 7, "sha256": sha(b"fixture")}
    files["requirements-hfss-win-py311.lock"]["sha256"] = lock_sha
    distributions = {}
    for name, version in (("pyaedt", "1.0.1"), ("pythonnet", "3.1.0")):
        metadata = f"Lib/site-packages/{name}-{version}.dist-info/METADATA"
        files[metadata] = {"byte_count": 0, "sha256": sha(b"")}
        distributions[name] = {"version": version, "metadata_path": metadata}
    manifest = {"schema": "metaclaw.hfss-managed-python-profile/1",
                "python": {"version": "3.11.7", "architecture_bits": 64, "executable": "python.exe", "dll": "python311.dll"},
                "files": files, "requirements_lock": {"path": "requirements-hfss-win-py311.lock", "sha256": lock_sha},
                "distributions": distributions,
                "activation_roots": {"import_roots": ["Lib/site-packages"], "dll_roots": []}, "stdlib_archive": "python311.zip"}
    raw = write_json(profile / "metaclaw-hfss-profile.json", manifest)
    descriptor = {"schema": "metaclaw.hfss-managed-runtime-descriptor/1", "license_branch": "canonical_design_solve_grpc",
                  "profile_root": str(profile), "profile_manifest_sha256": sha(raw), "profile_manifest_byte_count": len(raw),
                  "host_roots": {k: str(tmp_path) for k in ("windows_root", "user_root", "program_data_root", "program_files_root", "program_files_x86_root", "aedt_root", "ansys_root")}}
    directory = tmp_path / ".metaclaw/hfss"
    directory.mkdir(parents=True)
    record = {"schema": "metaclaw.hfss-runtime-registration/1", "descriptor": descriptor,
              "descriptorSha256": sha(json.dumps(descriptor, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())}
    write_json(directory / "runtime-registration.json", record)
    return profile, record


def test_absent_registration_preserves_source_checkout_discovery(tmp_path):
    assert discover_registered_hfss(tmp_path) is None


def test_discovery_reads_only_registration_and_manifest(tmp_path, monkeypatch):
    profile, _ = registered(tmp_path)
    observed = []
    original = Path.read_bytes
    def read(path):
        observed.append(path)
        assert path.name in {"runtime-registration.json", "metaclaw-hfss-profile.json"}
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    result = discover_registered_hfss(tmp_path)
    assert result["status"] == "discovered" and result["available"] is True
    assert result["ready_for_execution"] is result["scientific_ready"] is result["full_payload_verified"] is False
    assert result["python_executable"] == str(profile / "python.exe")
    assert len(observed) == 2
    assert "license" in result["notes"][0]


def test_missing_or_changed_manifest_does_not_fall_back(tmp_path):
    profile, _ = registered(tmp_path)
    (profile / "metaclaw-hfss-profile.json").write_bytes(b"{}")
    result = discover_registered_hfss(tmp_path)
    assert result["available"] is False and result["status"] == "invalid_registration"
    (profile / "metaclaw-hfss-profile.json").unlink()
    assert discover_registered_hfss(tmp_path)["available"] is False


def test_wrong_scope_and_descriptor_hash_are_rejected(tmp_path):
    _, record = registered(tmp_path)
    record["descriptor"]["license_branch"] = "legacy_com"
    registration = tmp_path / ".metaclaw/hfss/runtime-registration.json"
    write_json(registration, record)
    assert discover_registered_hfss(tmp_path)["available"] is False
    record["descriptorSha256"] = sha(json.dumps(record["descriptor"], sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())
    write_json(registration, record)
    assert discover_registered_hfss(tmp_path)["available"] is False


def test_duplicate_registration_keys_fail_closed(tmp_path):
    registered(tmp_path)
    (tmp_path / ".metaclaw/hfss/runtime-registration.json").write_text('{"schema":"a","schema":"b"}')
    assert discover_registered_hfss(tmp_path)["available"] is False


def test_missing_interpreter_member_is_not_discovered(tmp_path):
    profile, _ = registered(tmp_path)
    (profile / "python311.dll").unlink()
    assert discover_registered_hfss(tmp_path)["available"] is False


def test_same_size_binary_change_is_explicitly_deferred_to_launch(tmp_path):
    profile, _ = registered(tmp_path)
    (profile / "python311.dll").write_bytes(b"changed")
    result = discover_registered_hfss(tmp_path)
    assert result["available"] is True
    assert result["full_payload_verified"] is False and result["ready_for_execution"] is False


@pytest.mark.parametrize("lock_sha", sorted(_LOCK_SHAS))
def test_both_reviewed_lock_profiles_are_discoverable_but_not_execution_ready(tmp_path, lock_sha):
    registered(tmp_path, lock_sha)
    result = discover_registered_hfss(tmp_path)
    assert result["available"] is True
    assert result["ready_for_execution"] is result["full_payload_verified"] is False


def test_unknown_dependency_lock_is_not_discovered(tmp_path):
    registered(tmp_path, "1" * 64)
    assert discover_registered_hfss(tmp_path)["available"] is False


def test_mixed_reviewed_lock_binding_is_not_discovered(tmp_path):
    first, second = sorted(_LOCK_SHAS)
    profile, record = registered(tmp_path, first)
    path = profile / "metaclaw-hfss-profile.json"
    manifest = json.loads(path.read_bytes())
    manifest["files"]["requirements-hfss-win-py311.lock"]["sha256"] = second
    raw = write_json(path, manifest)
    record["descriptor"].update(profile_manifest_sha256=sha(raw), profile_manifest_byte_count=len(raw))
    record["descriptorSha256"] = sha(json.dumps(record["descriptor"], sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())
    write_json(tmp_path / ".metaclaw/hfss/runtime-registration.json", record)
    assert discover_registered_hfss(tmp_path)["available"] is False
