"""Bounded setup discovery for an installer-registered HFSS profile.

Reads the fixed registration and its small manifest only. No solver imports,
processes, full-payload hashing, license checks, or execution authorization.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from metaclaw_core.yaml_io import loads as yaml_loads, dumps as yaml_dumps

_SHA = re.compile(r"^[a-f0-9]{64}$")
_HOST_KEYS = {"windows_root", "user_root", "program_data_root", "program_files_root", "program_files_x86_root", "aedt_root", "ansys_root"}
_LOCK_SHA = "382b324d066b80c4932b1f81838c3062474329693f256b87fe794161f0366385"
_LOCK_SHAS = frozenset({_LOCK_SHA, "6f0f37f7a8f180f51469f69d2b30070459906a69d7459db62ae6087d6eb92f29"})
_UNIFIED_LOCK_SHA = "7386700f3037c8cde539055ade19cfaf798c9df8cd88bb1b061ef3e910a39019"
_UNIFIED_LOCK_SHAS = frozenset({
    _UNIFIED_LOCK_SHA,
    "1f7b5fbc941693be7fdce4c40fda9a62d576f601d0fb699fbdb2fc74ace8199e",  # CUDA 12.6
    "b47d6b19947b12b0691f793888c96392cbae2e6f7bb33e569831b51be9fdb3d0",  # CUDA 12.8
    "b3d0b0d4d2ba6bea5ece0524e7251ce62e5e479cd64de1849d5c26b481c989d4",  # CUDA 13.0
})
_REVIEWED_LOCKS = {
    "requirements-hfss-win-py311.lock": _LOCK_SHAS,
    "requirements-win-py311.lock": _UNIFIED_LOCK_SHAS,
}
_NOTE = "Managed HFSS profile registration discovered. Full payload and interpreter verification, supported Ansys identity, fresh license and launch checks still run before execution."


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, maximum):
    for part in (path, *path.parents):
        info = part.lstat()
        _require(not part.is_symlink() and not getattr(info, "st_file_attributes", 0) & 0x400, "HFSS registration path is redirected")
    before = path.stat()
    _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and 0 < before.st_size <= maximum, "HFSS registration input is not a bounded ordinary file")
    raw = path.read_bytes()
    after = path.stat()
    _require((before.st_size, before.st_mtime_ns, before.st_ino, before.st_dev) == (after.st_size, after.st_mtime_ns, after.st_ino, after.st_dev), "HFSS discovery input changed while reading")
    return raw


def _json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            _require(key not in value, "Duplicate HFSS registration key")
            value[key] = item
        return value
    def invalid(_):
        raise ValueError("Nonfinite HFSS registration value")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid)
    _require(isinstance(value, dict), "HFSS discovery JSON is not an object")
    return value


def _result(available=False, error=""):
    return {"engine": "hfss_simir", "label": "HFSS SimIR", "available": available,
            "status": "discovered" if available else "invalid_registration",
            "readiness_label": "Managed profile discovered - native preflight required" if available else "",
            "ready_for_execution": False, "scientific_ready": False, "path": "",
            "matched_modules": [], "missing_modules": [], "optional_missing_modules": [],
            "optional_modules": {}, "modules": {}, "executable_matches": [],
            "python_executable": sys.executable, "notes": [_NOTE], "error": error,
            "discovery_source": "installer_registered_hfss_profile",
            "full_payload_verified": False}


def _relative(value):
    _require(isinstance(value, str) and value and "\\" not in value and ":" not in value, "Invalid HFSS manifest relative path")
    p = PurePosixPath(value)
    _require(not p.is_absolute() and p.as_posix() == value and all(part not in {"", ".", ".."} for part in p.parts), "Invalid HFSS manifest relative path")


def discover_registered_hfss(installation_root):
    """Return None if unregistered; a bad existing registration never falls back.

    installation_root is a trusted application constant, not a browser field.
    The presence of package files or their declared versions is discovery only.
    """
    root = Path(os.path.abspath(installation_root))
    registration = root / ".metaclaw/hfss/runtime-registration.yaml"
    if not registration.exists() and not registration.is_symlink():
        registration = registration.with_suffix(".json")
    if not registration.exists() and not registration.is_symlink():
        return None
    try:
        yaml = registration.suffix == ".yaml"
        raw_record = _read(registration, 64 * 1024)
        record = yaml_loads(raw_record, max_bytes=64 * 1024) if yaml else _json(raw_record)
        keys = {"schema", "descriptor", "descriptorSha256"} | ({"descriptorEncoding"} if yaml else set())
        _require(isinstance(record, dict) and set(record) == keys and record["schema"] == f"metaclaw.hfss-runtime-registration/{2 if yaml else 1}", "HFSS registration schema differs")
        d = record["descriptor"]
        descriptor_keys = {"schema", "license_branch", "profile_root", "profile_manifest_sha256", "profile_manifest_byte_count", "host_roots"} | ({"profile_manifest_format"} if yaml else set())
        _require(isinstance(d, dict) and set(d) == descriptor_keys, "HFSS descriptor shape differs")
        if yaml:
            _require(record["descriptorEncoding"] == "metaclaw.yaml-data/1;sorted-keys;indent=2", "HFSS descriptor encoding differs")
            canonical = yaml_dumps(d, sort_keys=True, indent=2).encode("utf-8")
        else:
            canonical = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
        _require(hashlib.sha256(canonical).hexdigest() == record["descriptorSha256"], "HFSS descriptor hash differs")
        _require(d["schema"] == f"metaclaw.hfss-managed-runtime-descriptor/{2 if yaml else 1}" and d["license_branch"] == "canonical_design_solve_grpc", "HFSS descriptor scope differs")
        _require(isinstance(d["profile_root"], str) and Path(d["profile_root"]).is_absolute() and "\x00" not in d["profile_root"], "HFSS profile root is invalid")
        profile_root = Path(os.path.abspath(d["profile_root"]))
        _require(profile_root.parent in {root / "python-runtime", root / "hfss-runtime"}
                 and re.fullmatch(r"[a-f0-9]{16}", profile_root.name), "HFSS profile does not belong to this installation")
        _require(isinstance(d["profile_manifest_sha256"], str) and _SHA.fullmatch(d["profile_manifest_sha256"]) and type(d["profile_manifest_byte_count"]) is int and 0 < d["profile_manifest_byte_count"] <= 16 * 1024 * 1024, "HFSS manifest identity is invalid")
        roots = d["host_roots"]
        _require(isinstance(roots, dict) and set(roots) == _HOST_KEYS and all(isinstance(v, str) and Path(v).is_absolute() and "\x00" not in v for v in roots.values()), "HFSS host roots are invalid")
        form = d.get("profile_manifest_format", "json/1")
        _require(form in {"yaml/2", "json/1"}, "HFSS profile format differs")
        manifest_name = "metaclaw-hfss-profile.yaml" if form == "yaml/2" else "metaclaw-hfss-profile.json"
        raw = _read(profile_root / manifest_name, 16 * 1024 * 1024)
        _require(len(raw) == d["profile_manifest_byte_count"] and hashlib.sha256(raw).hexdigest() == d["profile_manifest_sha256"], "HFSS profile manifest hash differs")
        manifest = yaml_loads(raw) if form == "yaml/2" else _json(raw)
        _require(isinstance(manifest, dict) and set(manifest) == {"schema", "python", "files", "requirements_lock", "distributions", "activation_roots", "stdlib_archive"} and manifest["schema"] == f"metaclaw.hfss-managed-python-profile/{2 if form == 'yaml/2' else 1}", "HFSS profile manifest schema differs")
        _require(manifest["python"] == {"version": "3.11.7", "architecture_bits": 64, "executable": "python.exe", "dll": "python311.dll"}, "HFSS interpreter declaration differs")
        lock = manifest["requirements_lock"]
        _require(isinstance(lock, dict) and set(lock) == {"path", "sha256"} and
                 isinstance(lock["path"], str) and lock["path"] in _REVIEWED_LOCKS
                 and isinstance(lock["sha256"], str) and lock["sha256"] in _REVIEWED_LOCKS[lock["path"]],
                 "HFSS profile dependency lock differs")
        files = manifest["files"]
        _require(isinstance(files, dict) and 5 <= len(files) <= 100_000 and all(name in files for name in ("python.exe", "python311.dll", "python311.zip", "python311._pth", lock["path"])), "HFSS manifest lacks interpreter files")
        names = set()
        total = 0
        for name, item in files.items():
            _relative(name)
            _require(name.casefold() not in names and isinstance(item, dict) and set(item) == {"byte_count", "sha256"} and type(item["byte_count"]) is int and item["byte_count"] >= 0 and isinstance(item["sha256"], str) and _SHA.fullmatch(item["sha256"]), "Malformed HFSS file record")
            names.add(name.casefold())
            total += item["byte_count"]
        # Shared CUDA Torch includes its large native libraries in this tree.
        maximum_bytes = (12 if lock["path"] == "requirements-win-py311.lock" else 4) * 1024 ** 3
        _require(total <= maximum_bytes and files[lock["path"]]["sha256"] == lock["sha256"], "Malformed HFSS dependency inventory")
        activation = manifest["activation_roots"]
        _require(manifest["stdlib_archive"] == "python311.zip" and isinstance(activation, dict) and set(activation) == {"import_roots", "dll_roots"}, "Malformed HFSS activation declaration")
        for entries in activation.values():
            _require(isinstance(entries, list), "Malformed HFSS activation roots")
            for entry in entries:
                _relative(entry)
        _require("Lib/site-packages" in activation["import_roots"], "Missing HFSS dependency root")
        packages = manifest["distributions"]
        _require(isinstance(packages, dict) and packages.get("pyaedt", {}).get("version") == "1.0.1" and packages.get("pythonnet", {}).get("version") == "3.1.0", "HFSS package declaration differs")
        for name, item in packages.items():
            _require(isinstance(name, str) and isinstance(item, dict) and set(item) == {"version", "metadata_path"} and isinstance(item["version"], str) and item["metadata_path"] in files, "Malformed HFSS package declaration")
            parts = PurePosixPath(item["metadata_path"]).parts
            _require(len(parts) == 4 and parts[:2] == ("Lib", "site-packages") and parts[2].endswith(".dist-info") and parts[3] == "METADATA", "Malformed HFSS package metadata declaration")
        # Existence only: setup does not read/hash the large native binaries.
        for name in ("python.exe", "python311.dll", "python311.zip", "python311._pth"):
            info = (profile_root / name).lstat()
            _require(stat.S_ISREG(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400 and info.st_size == files[name].get("byte_count"), "HFSS interpreter member is missing or changed size")
        result = _result(True)
        result.update({"path": str(profile_root), "python_executable": str(profile_root / "python.exe"),
                       "declared_versions": {"python": "3.11.7", "pyaedt": "1.0.1", "pythonnet": "3.1.0"},
                       "profile_manifest_sha256": d["profile_manifest_sha256"]})
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        # Do not expose local paths or raw file contents in public failures.
        return _result(False, f"Registered HFSS profile is unavailable or malformed ({type(exc).__name__}).")
