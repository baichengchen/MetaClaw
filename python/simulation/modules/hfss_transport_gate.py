"""Fail-closed exact-build gate for HFSS/PyAEDT launch paths.

This module intentionally uses only the Python standard library and reads the
canonical AEDT executable as data.  It never starts AEDT, imports PyAEDT, or
invokes a licensing tool.  The policy mirrors the generated SimIR runner's
``aedt-v242-pyaedt-grpc-verified-v1`` gate so legacy product surfaces cannot
bypass the authoritative launch boundary.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, MutableMapping, Optional


AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID = "aedt-v242-pyaedt-grpc-verified-v1"
SUPPORTED_AEDT_RELEASE = "2024.2"
CANONICAL_AEDT_EXECUTABLE = Path(
    r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe"
)
LEGACY_GRPC_ARGUMENT_ENVIRONMENT = "PYAEDT_USE_PRE_GRPC_ARGS"
LEGACY_COM_ENVIRONMENT = "METACLAW_PREFER_PYAEDT_COM"

_VERIFIED_BASE_BUILD_SHA256 = (
    "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199"
)
# This exact base-v242 executable completed a retained, process-owned PyAEDT
# 1.0.1/gRPC HFSS solve with normal completion, three adaptive passes, finite
# convergence evidence, field export, and clean owned-session release.  The
# evidence report SHA-256 is retained with the identity so discovery alone can
# never become authority for an unknown binary.
LOOPBACK_VERIFIED_AEDT_EXECUTABLES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        _VERIFIED_BASE_BUILD_SHA256: MappingProxyType(
            {
                "file_version": "2024.2.0.1",
                "classification": "aedt_2024_r2_pyaedt_grpc_verified",
                "evidence_report_sha256": "332edcda7b9d2d746f9230676a5bd67c4f8284f82c354537fd63b9baf54e1051",
            }
        )
    }
)

_VENDOR_DOCUMENTATION = (
    "https://aedt.docs.pyansys.com/version/stable/Getting_started/ClientServer.html"
)
_REMEDIATION = (
    "Install Ansys Electronics Desktop 2024 R2 at the canonical v242 path, "
    "then register the exact ansysedt.exe SHA-256 only after a bounded, "
    "process-owned PyAEDT loopback-gRPC solve and release check. Legacy "
    "port-only or COM transport is not accepted."
)


class HfssTransportGateError(RuntimeError):
    """Raised before launch when the exact AEDT transport identity is unsafe."""

    def __init__(self, payload: Mapping[str, Any]):
        self.payload = dict(payload)
        reason = str(self.payload.get("reason") or "transport_gate_rejected")
        super().__init__(
            "HFSS live launch blocked by the exact-build transport gate "
            f"({reason}). {_REMEDIATION}"
        )


def sha256_file(path: Path) -> str:
    """Hash one executable without loading it into memory or executing it."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _VSFixedFileInfo(ctypes.Structure):
    _fields_ = [
        ("dwSignature", ctypes.c_uint32),
        ("dwStrucVersion", ctypes.c_uint32),
        ("dwFileVersionMS", ctypes.c_uint32),
        ("dwFileVersionLS", ctypes.c_uint32),
        ("dwProductVersionMS", ctypes.c_uint32),
        ("dwProductVersionLS", ctypes.c_uint32),
        ("dwFileFlagsMask", ctypes.c_uint32),
        ("dwFileFlags", ctypes.c_uint32),
        ("dwFileOS", ctypes.c_uint32),
        ("dwFileType", ctypes.c_uint32),
        ("dwFileSubtype", ctypes.c_uint32),
        ("dwFileDateMS", ctypes.c_uint32),
        ("dwFileDateLS", ctypes.c_uint32),
    ]


def windows_file_version(path: Path) -> str:
    """Read fixed PE version metadata without running the executable."""

    if os.name != "nt":
        raise OSError("AEDT PE version metadata is available only on Windows.")
    version_api = ctypes.windll.version  # type: ignore[attr-defined]
    ignored = ctypes.c_uint32(0)
    size = version_api.GetFileVersionInfoSizeW(str(path), ctypes.byref(ignored))
    if not size:
        raise OSError(f"File has no readable Windows version resource: {path}")
    buffer = ctypes.create_string_buffer(size)
    if not version_api.GetFileVersionInfoW(str(path), 0, size, buffer):
        raise OSError(f"Could not read Windows version resource: {path}")
    pointer = ctypes.c_void_p()
    length = ctypes.c_uint32(0)
    if not version_api.VerQueryValueW(
        buffer, "\\", ctypes.byref(pointer), ctypes.byref(length)
    ):
        raise OSError(f"Could not query fixed Windows version resource: {path}")
    if length.value < ctypes.sizeof(_VSFixedFileInfo):
        raise OSError(f"Windows version resource is truncated: {path}")
    info = ctypes.cast(pointer, ctypes.POINTER(_VSFixedFileInfo)).contents
    if info.dwSignature != 0xFEEF04BD:
        raise OSError(f"Windows version resource has an invalid signature: {path}")
    return ".".join(
        str(part)
        for part in (
            info.dwFileVersionMS >> 16,
            info.dwFileVersionMS & 0xFFFF,
            info.dwFileVersionLS >> 16,
            info.dwFileVersionLS & 0xFFFF,
        )
    )


def _enabled(environment: Mapping[str, str], name: str) -> bool:
    return str(environment.get(name, "")).strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _is_supported_aedt_file_version(file_version: str) -> bool:
    match = re.fullmatch(r"2024\.2\.(\d+)\.\d+", file_version.strip())
    return match is not None


def _is_link_or_reparse(path: Path) -> bool:
    metadata = path.stat(follow_symlinks=False)
    return path.is_symlink() or bool(
        int(getattr(metadata, "st_file_attributes", 0))
        & int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    )


def _has_reparse_component(path: Path) -> bool:
    current = path
    while True:
        if current.exists() and _is_link_or_reparse(current):
            return True
        if current.parent == current:
            return False
        current = current.parent


def _file_identity(path: Path) -> tuple[int, int, int, int]:
    metadata = path.stat(follow_symlinks=False)
    return (
        int(metadata.st_dev),
        int(metadata.st_ino),
        int(metadata.st_size),
        int(metadata.st_mtime_ns),
    )


def evaluate_hfss_transport_compatibility(
    *,
    canonical_executable: Path = CANONICAL_AEDT_EXECUTABLE,
    environment: Optional[Mapping[str, str]] = None,
    platform_name: Optional[str] = None,
    hash_reader: Callable[[Path], str] = sha256_file,
    version_reader: Callable[[Path], str] = windows_file_version,
    verified_builds: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> Dict[str, Any]:
    """Return exact, JSON-safe launch compatibility evidence without launch."""

    effective_environment = os.environ if environment is None else environment
    effective_platform = os.name if platform_name is None else platform_name
    approved_builds = (
        LOOPBACK_VERIFIED_AEDT_EXECUTABLES
        if verified_builds is None
        else verified_builds
    )
    requested_path = Path(canonical_executable)
    payload: Dict[str, Any] = {
        "policy_id": AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID,
        "accepted": False,
        "canonical_executable": str(requested_path),
        "supported_aedt_release": SUPPORTED_AEDT_RELEASE,
        "required_transport": "grpc_plaintext_loopback",
        "exact_build_allowlist_required": True,
        "allowlisted_build_count": len(approved_builds),
        "legacy_grpc_args_allowed": False,
        "legacy_grpc_args_present": (
            LEGACY_GRPC_ARGUMENT_ENVIRONMENT in effective_environment
        ),
        "legacy_com_requested": _enabled(
            effective_environment, LEGACY_COM_ENVIRONMENT
        ),
        "vendor_requirement": (
            "AEDT 2024 R2 is supported through PyAEDT 1.0.1 using loopback gRPC."
        ),
        "vendor_documentation": _VENDOR_DOCUMENTATION,
        "remediation": _REMEDIATION,
    }
    if effective_platform != "nt":
        payload["reason"] = "windows_runtime_required"
        return payload

    try:
        if _has_reparse_component(requested_path):
            payload["reason"] = "canonical_executable_reparse_forbidden"
            return payload
        canonical = requested_path.resolve(strict=True)
        if not canonical.is_file():
            payload["reason"] = "canonical_executable_not_regular_file"
            return payload
        identity_before = _file_identity(canonical)
        executable_sha256 = str(hash_reader(canonical)).strip().casefold()
        file_version = str(version_reader(canonical)).strip()
        if _file_identity(canonical) != identity_before:
            payload["reason"] = "canonical_executable_changed_during_identity_check"
            return payload
    except (OSError, RuntimeError, ValueError) as exc:
        payload.update(
            {
                "reason": "aedt_binary_identity_unavailable",
                "identity_error_type": type(exc).__name__,
            }
        )
        return payload

    payload.update(
        {
            "canonical_executable": str(canonical),
            "aedt_sha256": executable_sha256,
            "aedt_file_version": file_version,
        }
    )
    if not _is_supported_aedt_file_version(file_version):
        payload.update(
            {
                "reason": "aedt_release_not_2024_r2",
                "classification": "unsupported_aedt_release",
                "identity_metadata_matches": False,
            }
        )
        return payload

    approved = approved_builds.get(executable_sha256)
    if not isinstance(approved, Mapping):
        payload["reason"] = "aedt_transport_build_not_allowlisted"
        return payload

    metadata_matches = approved.get("file_version") == file_version
    legacy_grpc_args_absent = (
        LEGACY_GRPC_ARGUMENT_ENVIRONMENT not in effective_environment
    )
    legacy_com_absent = not _enabled(effective_environment, LEGACY_COM_ENVIRONMENT)
    accepted = bool(
        metadata_matches and legacy_grpc_args_absent and legacy_com_absent
    )
    if accepted:
        reason = "accepted"
    elif not legacy_grpc_args_absent:
        reason = "legacy_grpc_arguments_forbidden"
    elif not legacy_com_absent:
        reason = "grpc_transport_required"
    else:
        reason = "allowlisted_build_metadata_mismatch"
    payload.update(
        {
            "classification": str(
                approved.get("classification")
                or "aedt_2024_r2_pyaedt_grpc_verified"
            ),
            "identity_metadata_matches": metadata_matches,
            "accepted": accepted,
            "reason": reason,
        }
    )
    return payload


def require_hfss_transport_compatible(
    *,
    environment: Optional[MutableMapping[str, str]] = None,
) -> Dict[str, Any]:
    """Require the production exact-build gate immediately before live use."""

    mutable_environment = os.environ if environment is None else environment
    payload = evaluate_hfss_transport_compatibility(environment=mutable_environment)
    if payload.get("accepted") is not True:
        raise HfssTransportGateError(payload)

    # Bind PyAEDT's v242 selection only after the executable identity passed.
    executable = Path(str(payload["canonical_executable"]))
    mutable_environment["ANSYSEM_ROOT242"] = str(executable.parent)
    mutable_environment["PYAEDT_SERVER_AEDT_PATH"] = str(executable)
    return payload


__all__ = (
    "AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID",
    "CANONICAL_AEDT_EXECUTABLE",
    "HfssTransportGateError",
    "LEGACY_COM_ENVIRONMENT",
    "LOOPBACK_VERIFIED_AEDT_EXECUTABLES",
    "LEGACY_GRPC_ARGUMENT_ENVIRONMENT",
    "SUPPORTED_AEDT_RELEASE",
    "evaluate_hfss_transport_compatibility",
    "require_hfss_transport_compatible",
    "sha256_file",
    "windows_file_version",
)
