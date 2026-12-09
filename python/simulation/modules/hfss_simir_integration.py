"""Fail-closed SimIR execution backend for HFSS through generated PyAEDT.

The backend deliberately separates three claims:

* translation succeeded;
* the generated runner passed a no-launch preflight; and
* a live solve's operational evidence was independently evaluated without
  promoting API completion to scientific success.

It never imports PyAEDT or starts AEDT itself.  All process execution crosses an
injectable argv-only boundary, which keeps unit tests solver-independent and
lets production use the bounded ``SubprocessProcessRunner`` implementation.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import ipaddress
import copy
from metaclaw_hfss.runtime import native_protocol
import logging
import math
import ntpath
import os
import re
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Mapping, Optional, Protocol

try:  # Imported as simulation.modules.hfss_simir_integration.
    from ..adapters.hfss_adapter import HfssPyaedtAdapter
    from ..remcom_wireless_insite import (
        ProcessRunner,
        SubprocessProcessRunner,
    )
except ImportError:  # Imported with python/simulation on sys.path.
    from adapters.hfss_adapter import HfssPyaedtAdapter  # type: ignore
    from remcom_wireless_insite import (  # type: ignore
        ProcessRunner,
        SubprocessProcessRunner,
    )

try:
    from ..hfss_license_gate import (
        CANONICAL_AEDT_EXECUTABLE,
        HfssV242LicenseGate,
        validate_fresh_license_gate_report,
    )
except ImportError:  # Imported with python/simulation on sys.path.
    from hfss_license_gate import (  # type: ignore
        CANONICAL_AEDT_EXECUTABLE,
        HfssV242LicenseGate,
        validate_fresh_license_gate_report,
    )

try:
    from .engine_registry import (
        EngineBackend,
        LogFn,
        PhaseFn,
        REPORTS_DIR,
        load_skill_json,
    )
    from .simulation_outcome import evidence_only_outcome, failure_outcome, preparation_outcome
except ImportError:  # pragma: no cover - direct-file defensive import
    from engine_registry import (  # type: ignore
        EngineBackend,
        LogFn,
        PhaseFn,
        REPORTS_DIR,
        load_skill_json,
    )
    from simulation_outcome import evidence_only_outcome, failure_outcome, preparation_outcome  # type: ignore


logger = logging.getLogger(__name__)

HFSS_SIMIR_BACKEND_VERSION = "1.3.0"
HFSS_SIMIR_RESULT_SCHEMA = "metaclaw.hfss_simir_engine_result/3.0"
# Canonical HFSS API provenance added to every generic result (keys are added,
# never removed or promoted). ``hfss_api_reply`` is the same key the canonical
# ``run_compat`` route adds (``client.COMPAT_REPLY_KEY``).
HFSS_API_REPLY_KEY = "hfss_api_reply"
HFSS_API_PROVENANCE_KEY = "hfss_api_provenance"
HFSS_API_PROVENANCE_SCHEMA = "metaclaw.hfss_simir_api_provenance/1.0"
HFSS_API_RECORD_SCHEMA = "metaclaw.hfss_simir_api_record/1.0"
HFSS_API_LEDGER_DIRNAME = "api-ledger"
HFSS_GENERIC_REQUEST_RECORD = "generic-simir-request.yaml"
HFSS_GENERATED_RUN_REPORT_SCHEMA = "metaclaw.hfss_generated_runner_report/3.0"
HFSS_PROCESS_OWNERSHIP_SCHEMA = "metaclaw.hfss_owned_aedt_session/1.0"
HFSS_PRE_SOLVE_CHECKPOINT_SCHEMA = "metaclaw.hfss_pre_solve_checkpoint/1.0"
HFSS_NATIVE_BATCH_LOG_SCHEMA = "metaclaw.hfss_native_batch_log/1.0"
HFSS_AEDT_VERSION = "2024.2"
HFSS_AEDT_ROOT_ENVIRONMENT_NAME = "ANSYSEM_ROOT242"
HFSS_CANONICAL_AEDT_ROOT = str(PureWindowsPath(str(CANONICAL_AEDT_EXECUTABLE)).parent)

DEFAULT_PREFLIGHT_TIMEOUT_SECONDS = 120.0
DEFAULT_SOLVE_TIMEOUT_SECONDS = 3600.0
DEFAULT_MAX_LOG_BYTES_PER_STREAM = 1024 * 1024

MAX_SIMIR_BYTES = 64 * 1024 * 1024
MAX_RUN_REPORT_BYTES = 16 * 1024 * 1024
MAX_TRANSLATION_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_LOG_BYTES_PER_STREAM = 16 * 1024 * 1024
MAX_TIMEOUT_SECONDS = 7 * 24 * 60 * 60
MAX_REPORTED_ARTIFACTS = 4096
MAX_REPORTED_ARTIFACT_BYTES = 64 * 1024 * 1024 * 1024
HFSS_SAFE_RESULT_PATH_LIMIT = 240
HFSS_DEEP_RESULT_PATH_SENTINEL = Path("DV16_S15_V99_F99/matrixReordering_1x1_CotreeOff_Full.datx")

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_AEDT_2024_R2_FILE_VERSION_RE = re.compile(r"2024\.2\.\d+\.\d+")
_SAFE_STAGE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_ALLOWED_TOP_LEVEL_OPTIONS = {
    "allow_launch",
    "allow_mesh_policy_warnings",
    "graphical",
    "input",
    "max_log_bytes_per_stream",
    "mesh_policy_review_note",
    "preflight_timeout_seconds",
    "simir",
    "simir_path",
    "timeout_seconds",
}
_ALLOWED_INPUT_OPTIONS = {"simir", "simir_path"}
_CORE_ENVIRONMENT_NAMES = {
    "ANSYSLI_SERVERS",
    "ANSYSLMD_LICENSE_FILE",
    "APPDATA",
    "COMSPEC",
    "HOME",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "LM_LICENSE_FILE",
    "LOCALAPPDATA",
    "NUMBER_OF_PROCESSORS",
    "PATH",
    "PATHEXT",
    "PROGRAMDATA",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "WINDIR",
}
_SENSITIVE_ENVIRONMENT_NAMES = {
    "ANSYSLI_SERVERS",
    "ANSYSLMD_LICENSE_FILE",
    "LM_LICENSE_FILE",
}
_EXPECTED_RUNTIME_CONTRACT = {
    "python": "3.11.7",
    "pyaedt": "1.0.1",
    "pythonnet": "3.1.0",
    "aedt": HFSS_AEDT_VERSION,
    "transport": "grpc_plaintext_loopback",
    "transport_compatibility_policy": "aedt-v242-pyaedt-grpc-verified-v1",
    "supported_aedt_release": "2024.2",
    "legacy_grpc_args_allowed": False,
    "grpc_local": False,
    "grpc_secure_mode": False,
    "grpc_listen_all": False,
    "machine": "127.0.0.1",
    "server_mode": "InsecureMode",
    "new_desktop": True,
}
_LICENSE_POLICY_SCHEMA = "metaclaw.hfss_license_gate_policy/2.0"
_STANDARD_LICENSE_BRANCH = "standard_v242_grpc"
_STANDARD_TRANSPORT_POLICY_ID = "aedt-v242-pyaedt-grpc-verified-v1"
_STANDARD_TRANSPORT_CLASSIFICATION = "aedt_2024_r2_pyaedt_grpc_verified"
_REQUIRED_LICENSE_FEATURES = ["electronics_desktop", "elec_solve_hfss"]
_LICENSE_POLICY_KEYS = {
    "schema",
    "encoding",
    "policy_id",
    "license_branch",
    "transport",
    "standard_production_compliant",
    "required_features",
    "client_identity",
    "aedt_identity",
}
_LICENSE_POLICY_IDENTITY_KEYS = {"path", "file_version", "sha256"}


class HfssSimirBackendError(RuntimeError):
    """Typed, user-safe failure raised inside the integration boundary."""

    def __init__(self, category: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.category = category
        self.retryable = retryable


class LicenseGate(Protocol):
    """Input/runner-bound authorization boundary used immediately before launch."""

    def check(
        self,
        *,
        run_id: str,
        input_sha256: str,
        runner_sha256: str,
        work_dir: Path,
        transport_policy_id: str,
        license_policy_path: Path,
        license_policy_bytes: bytes,
        expected_license_policy_sha256: str,
    ) -> Mapping[str, Any]: ...


@dataclass
class _RunState:
    execution_id: str
    skill_key: str
    run_dir: Path
    allow_launch: bool
    allow_mesh_policy_warnings: bool
    mesh_policy_review_note: str
    graphical: bool
    preflight_timeout_seconds: float
    solve_timeout_seconds: float
    max_log_bytes_per_stream: int
    source: Dict[str, Any]
    simir: Dict[str, Any]
    catalog_fixture_binding: Dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    paths: Dict[str, Path] = field(default_factory=dict)
    hashes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    translation: Dict[str, Any] = field(default_factory=dict)
    preflight_process: Optional[Dict[str, Any]] = None
    preflight_report: Optional[Dict[str, Any]] = None
    license_policy: Dict[str, Any] = field(default_factory=dict)
    license_gate_report: Optional[Dict[str, Any]] = None
    live_process: Optional[Dict[str, Any]] = None
    live_report: Optional[Dict[str, Any]] = None
    prelaunch_gates: Dict[str, Any] = field(default_factory=dict)
    preflight_verified: bool = False
    launch_attempted: bool = False
    evidence_sequence: int = 0
    # The frozen canonical-API request (client.GenericSimirRequest) bound at
    # model(); solve() reuses exactly this object and its retained record.
    generic_request: Any = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_supported_aedt_file_version(value: Any) -> bool:
    """Accept every canonical four-part AEDT 2024 R2 file version."""

    return isinstance(value, str) and _AEDT_2024_R2_FILE_VERSION_RE.fullmatch(value) is not None


def _validate_standard_license_policy(policy: Mapping[str, Any]) -> None:
    """Require an exact standard-v242 policy before any license checkout."""

    client = policy.get("client_identity")
    aedt = policy.get("aedt_identity")
    valid = bool(
        set(policy) == _LICENSE_POLICY_KEYS
        and policy.get("schema") == _LICENSE_POLICY_SCHEMA
        and policy.get("encoding") == native_protocol.ENCODING
        and policy.get("policy_id") == _STANDARD_TRANSPORT_POLICY_ID
        and policy.get("license_branch") == _STANDARD_LICENSE_BRANCH
        and policy.get("transport") == "grpc_plaintext_loopback"
        and policy.get("standard_production_compliant") is True
        and policy.get("required_features") == _REQUIRED_LICENSE_FEATURES
        and isinstance(client, Mapping)
        and set(client) == _LICENSE_POLICY_IDENTITY_KEYS
        and _is_supported_aedt_file_version(client.get("file_version"))
        and re.fullmatch(r"[0-9a-f]{64}", str(client.get("sha256") or ""))
        and isinstance(aedt, Mapping)
        and set(aedt) == _LICENSE_POLICY_IDENTITY_KEYS
        and ntpath.normcase(str(aedt.get("path") or "")) == ntpath.normcase(str(CANONICAL_AEDT_EXECUTABLE))
        and _is_supported_aedt_file_version(aedt.get("file_version"))
        and re.fullmatch(r"[0-9a-f]{64}", str(aedt.get("sha256") or ""))
    )
    if not valid:
        raise HfssSimirBackendError(
            "license_policy_invalid",
            "HFSS license-policy artifact is not the exact standard AEDT 2024 R2 policy",
        )


def _canonical_yaml_bytes(value: Any) -> bytes:
    try:
        return native_protocol.canonical_bytes(value)
    except (TypeError, ValueError) as exc:
        raise HfssSimirBackendError("invalid_request", f"SimIR must be finite YAML data: {exc}") from exc


def _data_copy(value: Any) -> Any:
    """Validate the owned data domain and return a detached value."""
    _canonical_yaml_bytes(value)
    return copy.deepcopy(value)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _validate_catalog_fixture_binding(
    skill_key: str,
    simir: Mapping[str, Any],
    source: Mapping[str, Any],
) -> Dict[str, Any]:
    """Bind a fixture-backed profile to its reviewed input bytes."""

    try:
        profile = load_skill_json(str(skill_key))
    except FileNotFoundError:
        return {}
    fixture = profile.get("simir_fixture")
    if fixture is None:
        return {}
    if not isinstance(fixture, Mapping):
        raise HfssSimirBackendError("invalid_profile", "simir_fixture must be a data mapping")
    expected_sha256 = fixture.get("sha256")
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise HfssSimirBackendError("invalid_profile", "simir_fixture.sha256 must be a lowercase SHA-256")
    if source.get("kind") != "simir_path":
        raise HfssSimirBackendError(
            "profile_fixture_mismatch",
            "This HFSS profile requires its hash-bound SimIR fixture path",
        )
    if source.get("source_file_sha256") != expected_sha256:
        raise HfssSimirBackendError(
            "profile_fixture_mismatch",
            "Supplied SimIR bytes do not match the catalog fixture SHA-256",
        )
    expected_simir_id = fixture.get("simir_id")
    metadata = simir.get("metadata")
    actual_simir_id = metadata.get("id") if isinstance(metadata, Mapping) else None
    if expected_simir_id is not None and actual_simir_id != expected_simir_id:
        raise HfssSimirBackendError(
            "profile_fixture_mismatch",
            "Supplied SimIR identity does not match the catalog fixture",
        )
    return {
        "bound": True,
        "profile": str(skill_key),
        "source_file_sha256": expected_sha256,
        "simir_id": actual_simir_id,
    }


def _hash_regular_file(path: Path, *, max_bytes: Optional[int] = None) -> Dict[str, Any]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise HfssSimirBackendError("evidence_invalid", f"Expected a regular, non-symlink evidence file: {path}")
    before = path.stat()
    if max_bytes is not None and before.st_size > max_bytes:
        raise HfssSimirBackendError(
            "evidence_invalid",
            f"Evidence file exceeds the {max_bytes}-byte limit: {path}",
        )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise HfssSimirBackendError("evidence_invalid", f"Evidence changed while it was being hashed: {path}")
    return {
        "path": str(path),
        "sha256": digest.hexdigest(),
        "size_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
    }


def _is_reparse_point(path: Path) -> bool:
    """Recognize symlinks and Windows junction/reparse traversal."""

    try:
        metadata = path.lstat()
    except OSError as exc:
        raise HfssSimirBackendError("workspace_unavailable", f"Could not inspect HFSS workspace path: {path}") from exc
    attributes = int(getattr(metadata, "st_file_attributes", 0))
    return path.is_symlink() or bool(attributes & 0x400)


def _hfss_result_path_gate(project_path: Path, run_dir: Path) -> Dict[str, Any]:
    """Apply the conservative AEDT deep-result path gate before checkout."""

    project = Path(project_path)
    root = Path(run_dir)
    if not project.is_absolute() or not root.is_absolute():
        raise HfssSimirBackendError("path_budget_rejected", "HFSS project and run directory must be absolute")
    if project.suffix.casefold() != ".aedt":
        raise HfssSimirBackendError("path_budget_rejected", "HFSS project path must use the .aedt extension")
    if project.exists():
        raise HfssSimirBackendError("path_budget_rejected", "HFSS project target already exists before launch")
    try:
        project.relative_to(root)
    except ValueError as exc:
        raise HfssSimirBackendError(
            "path_budget_rejected",
            "HFSS project path escapes its isolated run directory",
        ) from exc
    current = root
    if _is_reparse_point(current):
        raise HfssSimirBackendError("path_budget_rejected", "HFSS run directory is a reparse point")
    for part in project.parent.relative_to(root).parts:
        current = current / part
        if current.exists() and _is_reparse_point(current):
            raise HfssSimirBackendError("path_budget_rejected", "HFSS project path traverses a reparse point")

    projected = project.with_suffix(project.suffix + "results") / "HFSSDesign1.results" / HFSS_DEEP_RESULT_PATH_SENTINEL
    projected_length = len(str(projected))
    if projected_length > HFSS_SAFE_RESULT_PATH_LIMIT:
        raise HfssSimirBackendError(
            "path_budget_rejected",
            "Projected AEDT result path exceeds the conservative Windows limit "
            f"({projected_length} > {HFSS_SAFE_RESULT_PATH_LIMIT})",
        )
    return {
        "schema": "metaclaw.hfss_windows_result_path_gate/1.0",
        "accepted": True,
        "project_path": str(project),
        "project_target_preexisting": False,
        "run_root_reparse_free": True,
        "projected_deep_result_path": str(projected),
        "projected_deep_result_path_length": projected_length,
        "safe_result_path_limit": HFSS_SAFE_RESULT_PATH_LIMIT,
        "headroom": HFSS_SAFE_RESULT_PATH_LIMIT - projected_length,
    }


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _atomic_write_yaml(path: Path, value: Any) -> None:
    try:
        native_protocol.require_yaml_path(path)
        payload = native_protocol.document_bytes(value)
    except (TypeError, ValueError) as exc:
        raise HfssSimirBackendError("evidence_invalid", f"Backend evidence is not YAML data: {exc}") from exc
    _atomic_write_bytes(path, payload)


def _retain_immutable_file(source: Path, destination: Path, *, max_bytes: int) -> Dict[str, Any]:
    """Create a non-overwritten, hash-identical retained evidence copy."""

    source_evidence = _hash_regular_file(source, max_bytes=max_bytes)
    payload = source.read_bytes()
    if len(payload) != source_evidence["size_bytes"] or _sha256_bytes(payload) != source_evidence["sha256"]:
        raise HfssSimirBackendError(
            "evidence_invalid",
            "Source evidence changed while creating its immutable copy",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise HfssSimirBackendError(
            "evidence_invalid",
            f"Immutable evidence target already exists: {destination}",
        ) from exc
    retained = _hash_regular_file(destination, max_bytes=max_bytes)
    if retained["sha256"] != source_evidence["sha256"] or retained["size_bytes"] != source_evidence["size_bytes"]:
        raise HfssSimirBackendError("evidence_invalid", "Immutable evidence copy does not match its source")
    return retained


def _read_yaml_object_with_evidence(
    path: Path, *, max_bytes: int, category: str
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise HfssSimirBackendError(category, f"Required YAML evidence is missing: {path}")
    before = path.stat()
    if before.st_size > max_bytes:
        raise HfssSimirBackendError(category, f"YAML evidence exceeds the {max_bytes}-byte limit: {path}")
    try:
        payload = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise HfssSimirBackendError(category, f"YAML evidence changed while read: {path}")
        if len(payload) > max_bytes:
            raise HfssSimirBackendError(category, f"YAML evidence exceeds the {max_bytes}-byte limit: {path}")
        value = native_protocol.object_bytes(payload, category, max_bytes=max_bytes)
    except (OSError, UnicodeError, ValueError) as exc:
        raise HfssSimirBackendError(category, f"Invalid YAML evidence at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise HfssSimirBackendError(category, f"YAML evidence must be an object: {path}")
    return value, {
        "path": str(path),
        "sha256": _sha256_bytes(payload),
        "size_bytes": len(payload),
        "mtime_ns": after.st_mtime_ns,
    }


def _read_yaml_object(path: Path, *, max_bytes: int, category: str) -> Dict[str, Any]:
    value, _ = _read_yaml_object_with_evidence(path, max_bytes=max_bytes, category=category)
    return value


def _redact_runner_report(value: Mapping[str, Any], *, secret_values: tuple[str, ...] = ()) -> Dict[str, Any]:
    """Remove credential-like values while retaining verification fields."""

    sensitive_keys = {
        "api_key",
        "authorization",
        "credential",
        "credentials",
        "command_line",
        "license_server",
        "password",
        "secret",
        "stderr",
        "stdout",
        "token",
    }

    def redact(item: Any, *, key: str = "") -> Any:
        normalized = key.casefold()
        if normalized == "license_environment" and isinstance(item, Mapping):
            variables = item.get("variables")
            if item.get("values_redacted") is True and isinstance(variables, list):
                return {
                    "variables": sorted(str(name) for name in variables),
                    "values_redacted": True,
                }
            return {
                "variables": sorted(str(name) for name in item),
                "values_redacted": True,
            }
        if not isinstance(item, bool) and (
            normalized in sensitive_keys or any(normalized.endswith(f"_{suffix}") for suffix in sensitive_keys)
        ):
            return "[REDACTED]"
        if isinstance(item, Mapping):
            return {str(name): redact(child, key=str(name)) for name, child in item.items()}
        if isinstance(item, list):
            return [redact(child) for child in item]
        if isinstance(item, str):
            result = item
            for secret in secret_values:
                if secret:
                    result = result.replace(secret, "[REDACTED]")
            return result
        return item

    result = redact(value)
    if not isinstance(result, dict):  # Defensive; callers pass a mapping.
        raise HfssSimirBackendError("evidence_invalid", "Runner report redaction failed")
    return result


def _redact_log_bytes(payload: bytes, secret_values: tuple[str, ...]) -> bytes:
    """Remove exact configured license references before logs become durable."""

    result = bytes(payload)
    for secret in secret_values:
        if not secret:
            continue
        for encoding in ("utf-8", "utf-16-le"):
            token = secret.encode(encoding, errors="ignore")
            if token:
                result = result.replace(token, b"[REDACTED]")
    return result


def _bounded_number(
    value: Any,
    *,
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HfssSimirBackendError("invalid_request", f"{name} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < minimum or numeric > maximum:
        raise HfssSimirBackendError("invalid_request", f"{name} must be between {minimum} and {maximum}")
    return numeric


def _bounded_integer(
    value: Any,
    *,
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, int):
        raise HfssSimirBackendError("invalid_request", f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise HfssSimirBackendError("invalid_request", f"{name} must be between {minimum} and {maximum}")
    return value


def _safe_callback(callback: Any, *args: Any) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:  # Callbacks must not corrupt solver state.
        logger.exception("HFSS SimIR progress callback failed")


def _canonical_control_result(result: Dict[str, Any], *, allow_launch: bool) -> Dict[str, Any]:
    """Map the sealed native workflow outcome to control-plane semantics.

    Native workflow completion and adaptive convergence never imply independent
    scientific validation. Preserve the host's nested report and artifact pins.
    """
    result = copy.deepcopy(result)
    if (allow_launch is False and result.get("success") is True
            and result.get("stage") == "bound_preflight_verified"):
        result.update(execution_mode="preflight_only", allow_launch=False,
                      launch_attempted=False, workflow_success=False,
                      outcome_contract=preparation_outcome("bound_preflight_verified"))
        return result
    host = result.get("host_execution", {})
    completed = (allow_launch is True and result.get("success") is True
        and all(result.get(key) is True for key in (
            "operational_completion_observed", "artifact_integrity_observed", "solver_execution_verified"))
        and bool(result.get("artifact_evidence")) and host.get("accepted") is True
        and host.get("process_release_verified") is True
        and host.get("terminal_artifacts", {}).get("verified") is True
        and not isinstance(result.get("failure"), Mapping))
    result.update(success=False, workflow_success=completed,
                  scientific_validation_verified=False, result_semantics_verified=False)
    if completed:
        result["outcome_contract"] = evidence_only_outcome(
            "canonical_native_s11_sweep_without_independent_scientific_validation")
    else:
        result["outcome_contract"] = failure_outcome("canonical_design_failed")
        result.setdefault("failure", {"category": "canonical_design_failed",
            "message": result.get("message", "Canonical native workflow did not complete with sealed evidence."),
            "retryable": False, "evidence": []})
    return result


class HfssSimirEngineBackend(EngineBackend):
    """Translate SimIR and supervise a generated HFSS runner fail-closed.

    ``allow_launch`` is accepted only as the literal JSON boolean ``true``.
    Omission (or ``false``) produces a successful, evidence-bearing preflight
    result without launching AEDT.  Any other value is rejected.

    Command dispatch is owned by the canonical HFSS API: the public
    ``model``/``solve``/``report`` compatibility entrypoints (and
    ``simulate_skill`` through them) send one registered generic SimIR
    compatibility command per operation through a backend-owned
    ``metaclaw_solvers.hfss.client.HfssSession`` whose private executor is this
    backend's pinned translation/preflight/license/runner/readback
    implementation. There is no recursion: the private executor never calls the
    public wrappers, ``simulate_skill``, ``design_host.run_registered_or_pinned``
    or ``run_compat``. A top-level ``simir`` mapping carrying
    ``metadata.canonical_design`` is routed by ``simulate_skill`` to the canonical
    managed host instead; the generic route refuses canonical-marked input.
    """

    engine_name = "hfss_simir"

    def __init__(
        self,
        *,
        adapter: Optional[HfssPyaedtAdapter] = None,
        process_runner: Optional[ProcessRunner] = None,
        license_gate: Optional[LicenseGate] = None,
        reports_root: Optional[Path] = None,
        python_executable: Optional[os.PathLike[str] | str] = None,
        environment: Optional[Mapping[str, str]] = None,
        default_preflight_timeout_seconds: float = DEFAULT_PREFLIGHT_TIMEOUT_SECONDS,
        default_solve_timeout_seconds: float = DEFAULT_SOLVE_TIMEOUT_SECONDS,
        default_max_log_bytes_per_stream: int = DEFAULT_MAX_LOG_BYTES_PER_STREAM,
        api_ledger_root: Optional[Path] = None,
    ) -> None:
        self._adapter = adapter or HfssPyaedtAdapter()
        self._process_runner = process_runner or SubprocessProcessRunner()
        self._reports_root = Path(reports_root or (REPORTS_DIR / "hfss_simir")).expanduser().resolve(strict=False)
        # Durable operation ledger of the backend-owned API session; it outlives
        # every per-request _RunState so an unresolved operation is never erased.
        self._api_ledger_root = (
            Path(api_ledger_root).expanduser().resolve(strict=False)
            if api_ledger_root is not None
            else self._reports_root / HFSS_API_LEDGER_DIRNAME
        )
        self._api_session: Any = None
        self._python_executable = Path(python_executable or sys.executable).expanduser().resolve(strict=False)
        if not self._python_executable.is_file():
            raise ValueError(f"Python executable does not exist: {self._python_executable}")
        self._environment = self._build_environment(environment)
        self._license_gate: LicenseGate = license_gate or HfssV242LicenseGate(
            process_runner=self._process_runner,
            environment=self._environment,
        )
        self._default_preflight_timeout_seconds = _bounded_number(
            default_preflight_timeout_seconds,
            name="default_preflight_timeout_seconds",
            default=DEFAULT_PREFLIGHT_TIMEOUT_SECONDS,
            minimum=1.0,
            maximum=MAX_TIMEOUT_SECONDS,
        )
        self._default_solve_timeout_seconds = _bounded_number(
            default_solve_timeout_seconds,
            name="default_solve_timeout_seconds",
            default=DEFAULT_SOLVE_TIMEOUT_SECONDS,
            minimum=1.0,
            maximum=MAX_TIMEOUT_SECONDS,
        )
        self._default_max_log_bytes_per_stream = _bounded_integer(
            default_max_log_bytes_per_stream,
            name="default_max_log_bytes_per_stream",
            default=DEFAULT_MAX_LOG_BYTES_PER_STREAM,
            minimum=0,
            maximum=MAX_LOG_BYTES_PER_STREAM,
        )
        self._lock = threading.RLock()
        self._state: Optional[_RunState] = None
        self._last_result: Optional[Dict[str, Any]] = None

    @staticmethod
    def _build_environment(explicit: Optional[Mapping[str, str]]) -> Dict[str, str]:
        source = os.environ if explicit is None else explicit
        if not isinstance(source, Mapping):
            raise ValueError("environment must be a string mapping")
        result: Dict[str, str] = {}
        for raw_name, raw_value in source.items():
            if not isinstance(raw_name, str) or not isinstance(raw_value, str):
                raise ValueError("environment keys and values must be strings")
            name = raw_name.upper()
            if name not in _CORE_ENVIRONMENT_NAMES and name not in {
                "AWP_ROOT242",
                HFSS_AEDT_ROOT_ENVIRONMENT_NAME,
            }:
                continue
            if "\x00" in raw_name or "\x00" in raw_value:
                raise ValueError("environment keys and values cannot contain NUL bytes")
            if name in result and result[name] != raw_value:
                raise ValueError(f"environment contains conflicting values for {name}")
            result[name] = raw_value
        configured_root = result.get(HFSS_AEDT_ROOT_ENVIRONMENT_NAME)
        if configured_root and ntpath.normcase(ntpath.normpath(configured_root)) != (
            ntpath.normcase(ntpath.normpath(HFSS_CANONICAL_AEDT_ROOT))
        ):
            raise ValueError(f"{HFSS_AEDT_ROOT_ENVIRONMENT_NAME} must identify the pinned AEDT 2024 R2 root")
        # PyAEDT discovers installed Electronics Desktop releases through this
        # release-specific variable. Bind it to the same canonical v242 tree
        # that the immediately-preceding license gate verifies. This is a
        # non-secret executable-location hint; arbitrary inherited releases are
        # intentionally filtered out above.
        result[HFSS_AEDT_ROOT_ENVIRONMENT_NAME] = HFSS_CANONICAL_AEDT_ROOT
        return result

    def _secret_environment_values(self) -> tuple[str, ...]:
        return tuple(
            value for name, value in self._environment.items() if name in _SENSITIVE_ENVIRONMENT_NAMES and value
        )

    def _new_run_dir(self, execution_id: str) -> Path:
        self._reports_root.mkdir(parents=True, exist_ok=True)
        if not self._reports_root.is_dir() or _is_reparse_point(self._reports_root):
            raise HfssSimirBackendError(
                "workspace_unavailable",
                f"HFSS report root must be a regular directory: {self._reports_root}",
            )
        # The execution ID is already a collision-resistant UUID and is recorded
        # in every bound evidence artifact.  Encode all 128 bits as an unpadded,
        # single-case Base32 token: unlike a truncated ID it preserves collision
        # resistance, while avoiding redundant timestamp/prefix characters in
        # AEDT's fixed Windows result-path budget.  Retained reports carry the
        # human-readable timestamps.
        try:
            execution_token = base64.b32encode(uuid.UUID(hex=execution_id).bytes).decode("ascii").rstrip("=").lower()
        except (AttributeError, TypeError, ValueError) as exc:
            raise HfssSimirBackendError("workspace_unavailable", "HFSS execution ID is invalid") from exc
        for suffix in range(100):
            extra = "" if suffix == 0 else f"-{suffix}"
            candidate = self._reports_root / f"{execution_token}{extra}"
            try:
                candidate.mkdir(parents=False, exist_ok=False)
            except FileExistsError:
                continue
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(self._reports_root):
                raise HfssSimirBackendError(
                    "workspace_unavailable",
                    "HFSS run directory escaped its configured root",
                )
            if _is_reparse_point(resolved):
                raise HfssSimirBackendError("workspace_unavailable", "HFSS run directory is a reparse point")
            return resolved
        raise HfssSimirBackendError("workspace_unavailable", "Could not allocate a unique HFSS run directory")

    @staticmethod
    def _parse_options(overrides: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(overrides, Mapping):
            raise HfssSimirBackendError("invalid_request", "overrides must be an object")
        unknown = sorted(str(key) for key in overrides if key not in _ALLOWED_TOP_LEVEL_OPTIONS)
        if unknown:
            raise HfssSimirBackendError(
                "invalid_request",
                f"Unsupported HFSS SimIR options: {', '.join(unknown)}",
            )

        input_block = overrides.get("input")
        if input_block is not None and not isinstance(input_block, Mapping):
            raise HfssSimirBackendError("invalid_request", "input must be an object")
        if isinstance(input_block, Mapping):
            unknown_input = sorted(str(key) for key in input_block if key not in _ALLOWED_INPUT_OPTIONS)
            if unknown_input:
                raise HfssSimirBackendError(
                    "invalid_request",
                    f"Unsupported HFSS SimIR input options: {', '.join(unknown_input)}",
                )

        candidates: list[tuple[str, Any]] = []
        for prefix, container in (("overrides", overrides), ("input", input_block)):
            if not isinstance(container, Mapping):
                continue
            if "simir" in container:
                candidates.append((f"{prefix}.simir", container["simir"]))
            if "simir_path" in container:
                candidates.append((f"{prefix}.simir_path", container["simir_path"]))
        if len(candidates) != 1:
            raise HfssSimirBackendError(
                "invalid_request",
                "Provide exactly one of simir or simir_path, either at the top level or under input",
            )

        if "allow_launch" in overrides and not isinstance(overrides["allow_launch"], bool):
            raise HfssSimirBackendError("invalid_request", "allow_launch must be a JSON boolean")
        if "graphical" in overrides and not isinstance(overrides["graphical"], bool):
            raise HfssSimirBackendError("invalid_request", "graphical must be a JSON boolean")
        if "allow_mesh_policy_warnings" in overrides and not isinstance(overrides["allow_mesh_policy_warnings"], bool):
            raise HfssSimirBackendError("invalid_request", "allow_mesh_policy_warnings must be a JSON boolean")
        review_note_value = overrides.get("mesh_policy_review_note", "")
        if not isinstance(review_note_value, str):
            raise HfssSimirBackendError("invalid_request", "mesh_policy_review_note must be a string")
        review_note = review_note_value.strip()
        if len(review_note) > 2_048 or any(
            ord(character) < 32 and character not in "\t\r\n" for character in review_note
        ):
            raise HfssSimirBackendError(
                "invalid_request",
                "mesh_policy_review_note must contain at most 2,048 printable characters",
            )
        allow_mesh_policy_warnings = overrides.get("allow_mesh_policy_warnings") is True
        if allow_mesh_policy_warnings and not review_note:
            raise HfssSimirBackendError(
                "invalid_request",
                "mesh_policy_review_note is required when mesh-policy warnings are allowed",
            )
        if review_note and not allow_mesh_policy_warnings:
            raise HfssSimirBackendError(
                "invalid_request",
                "mesh_policy_review_note requires allow_mesh_policy_warnings=true",
            )

        return {
            "input_name": candidates[0][0],
            "input_value": candidates[0][1],
            "allow_launch": overrides.get("allow_launch") is True,
            "allow_mesh_policy_warnings": allow_mesh_policy_warnings,
            "mesh_policy_review_note": review_note,
            "graphical": overrides.get("graphical") is True,
            "preflight_timeout_seconds": overrides.get("preflight_timeout_seconds"),
            "solve_timeout_seconds": overrides.get("timeout_seconds"),
            "max_log_bytes_per_stream": overrides.get("max_log_bytes_per_stream"),
        }

    @staticmethod
    def _load_simir(input_name: str, input_value: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
        if input_name.endswith(".simir"):
            if not isinstance(input_value, Mapping):
                raise HfssSimirBackendError("invalid_request", "simir must be a data mapping")
            canonical = _canonical_yaml_bytes(input_value)
            if len(canonical) > MAX_SIMIR_BYTES:
                raise HfssSimirBackendError("invalid_request", f"SimIR exceeds the {MAX_SIMIR_BYTES}-byte limit")
            simir = copy.deepcopy(input_value)
            return simir, {
                "kind": "nested_simir",
                "canonical_sha256": _sha256_bytes(canonical),
                "canonical_encoding": native_protocol.ENCODING,
                "canonical_size_bytes": len(canonical),
            }

        if not isinstance(input_value, (str, os.PathLike)):
            raise HfssSimirBackendError("invalid_request", "simir_path must be a path string")
        unresolved = Path(input_value).expanduser()
        if unresolved.is_symlink():
            raise HfssSimirBackendError("input_unavailable", f"SimIR path cannot be a symlink: {unresolved}")
        path = unresolved.resolve(strict=False)
        if not path.is_file():
            raise HfssSimirBackendError("input_unavailable", f"SimIR path is not a file: {path}")
        try:
            before = path.stat()
            if before.st_size > MAX_SIMIR_BYTES:
                raise HfssSimirBackendError("invalid_request", f"SimIR exceeds the {MAX_SIMIR_BYTES}-byte limit")
            raw = path.read_bytes()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ):
                raise HfssSimirBackendError(
                    "input_changed",
                    f"SimIR source changed while it was being read: {path}",
                )
            value = native_protocol.object_bytes(raw, "SimIR", max_bytes=MAX_SIMIR_BYTES)
        except (OSError, UnicodeError, ValueError) as exc:
            raise HfssSimirBackendError(
                "invalid_request",
                f"simir_path does not contain valid UTF-8 YAML: {exc}",
            ) from exc
        if not isinstance(value, dict):
            raise HfssSimirBackendError("invalid_request", "simir_path YAML must be an object")
        canonical = _canonical_yaml_bytes(value)
        return copy.deepcopy(value), {
            "kind": "simir_path",
            "path": str(path),
            "source_file_sha256": _sha256_bytes(raw),
            "source_file_size_bytes": len(raw),
            "canonical_sha256": _sha256_bytes(canonical),
                "canonical_encoding": native_protocol.ENCODING,
            "canonical_size_bytes": len(canonical),
        }

    @staticmethod
    def _resolve_artifact(path_value: str, run_dir: Path, *, label: str) -> Path:
        raw = Path(path_value)
        path = raw if raw.is_absolute() else run_dir / raw
        if path.is_symlink():
            raise HfssSimirBackendError("translation_evidence_invalid", f"{label} cannot be a symlink: {path}")
        resolved = path.resolve(strict=False)
        if not resolved.is_relative_to(run_dir):
            raise HfssSimirBackendError(
                "translation_evidence_invalid",
                f"{label} resolves outside the run directory",
            )
        if resolved.is_symlink() or not resolved.is_file():
            raise HfssSimirBackendError(
                "translation_evidence_invalid",
                f"{label} is not a regular file: {resolved}",
            )
        return resolved

    def _validate_translation(self, state: _RunState, translation_result: Any) -> None:
        state.translation = _data_copy(translation_result.to_dict())
        if translation_result.success is not True:
            raise HfssSimirBackendError("translation_rejected", "HfssPyaedtAdapter rejected the supplied SimIR")

        artifacts: Dict[str, Path] = {}
        for artifact in translation_result.artifacts:
            if artifact.kind in artifacts:
                raise HfssSimirBackendError(
                    "translation_evidence_invalid",
                    f"Adapter emitted duplicate artifact kind: {artifact.kind}",
                )
            artifacts[artifact.kind] = self._resolve_artifact(artifact.path, state.run_dir, label=artifact.kind)
        required = {"simir_input", "pyaedt_script", "manifest"}
        missing = sorted(required.difference(artifacts))
        if missing:
            raise HfssSimirBackendError(
                "translation_evidence_invalid",
                f"Adapter omitted required artifacts: {', '.join(missing)}",
            )

        manifest, manifest_evidence = _read_yaml_object_with_evidence(
            artifacts["manifest"],
            max_bytes=MAX_TRANSLATION_ARTIFACT_BYTES,
            category="translation_evidence_invalid",
        )
        if manifest.get("schema_version") != "3.0" or manifest.get("encoding") != native_protocol.ENCODING:
            raise HfssSimirBackendError("translation_evidence_invalid", "Fresh execution requires HFSS YAML generation 3")
        run_id = manifest.get("run_id")
        if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
            raise HfssSimirBackendError("translation_evidence_invalid", "HFSS manifest has an invalid run_id")
        if manifest.get("stage") != "translated" or manifest.get("solver_execution_verified") is not False:
            raise HfssSimirBackendError(
                "translation_evidence_invalid",
                "HFSS manifest contains invalid translation claims",
            )
        runtime_contract = manifest.get("runtime_contract")
        if not isinstance(runtime_contract, Mapping) or any(
            runtime_contract.get(key) != expected for key, expected in _EXPECTED_RUNTIME_CONTRACT.items()
        ):
            raise HfssSimirBackendError(
                "translation_evidence_invalid",
                "HFSS manifest does not bind the validated Python/PyAEDT/pythonnet/AEDT runtime tuple",
            )

        hashes = {
            "simir_input": _hash_regular_file(artifacts["simir_input"], max_bytes=MAX_TRANSLATION_ARTIFACT_BYTES),
            "generated_runner": _hash_regular_file(
                artifacts["pyaedt_script"], max_bytes=MAX_TRANSLATION_ARTIFACT_BYTES
            ),
            "translation_manifest": manifest_evidence,
        }
        license_policy: Dict[str, Any] = {}
        if "license_policy" in artifacts:
            license_policy, license_policy_evidence = _read_yaml_object_with_evidence(
                artifacts["license_policy"],
                max_bytes=MAX_TRANSLATION_ARTIFACT_BYTES,
                category="license_policy_invalid",
            )
            _validate_standard_license_policy(license_policy)
            hashes["license_policy"] = license_policy_evidence
        bindings = manifest.get("bindings")
        if not isinstance(bindings, Mapping):
            raise HfssSimirBackendError("translation_evidence_invalid", "HFSS manifest has no artifact bindings")
        binding_targets = [
            ("simir_input", "simir_input", artifacts["simir_input"]),
            ("generated_runner", "generated_runner", artifacts["pyaedt_script"]),
        ]
        if "license_policy" in artifacts:
            binding_targets.append(("license_policy", "license_policy", artifacts["license_policy"]))
        for binding_name, hash_name, actual_path in binding_targets:
            binding = bindings.get(binding_name)
            if not isinstance(binding, Mapping):
                raise HfssSimirBackendError(
                    "translation_evidence_invalid",
                    f"HFSS manifest has no {binding_name} binding",
                )
            expected_path = self._resolve_artifact(str(binding.get("path") or ""), state.run_dir, label=binding_name)
            if expected_path != actual_path or binding.get("sha256") != hashes[hash_name]["sha256"]:
                raise HfssSimirBackendError(
                    "translation_evidence_invalid",
                    f"HFSS manifest {binding_name} binding does not match the artifact",
                )
            if binding.get("size_bytes") != hashes[hash_name]["size_bytes"]:
                raise HfssSimirBackendError(
                    "translation_evidence_invalid",
                    f"HFSS manifest {binding_name} size does not match the artifact",
                )

        translated_simir = _read_yaml_object(
            artifacts["simir_input"],
            max_bytes=MAX_SIMIR_BYTES,
            category="translation_evidence_invalid",
        )
        if _sha256_bytes(_canonical_yaml_bytes(translated_simir)) != state.source["canonical_sha256"]:
            raise HfssSimirBackendError(
                "translation_evidence_invalid",
                "Translated SimIR differs from the accepted input",
            )

        state.run_id = run_id
        # update(): the generic request record retained before translation stays bound.
        state.paths.update({
            "simir_input": artifacts["simir_input"],
            "generated_runner": artifacts["pyaedt_script"],
            "translation_manifest": artifacts["manifest"],
            "project": state.run_dir / "metaclaw_hfss.aedt",
            "run_report": state.run_dir / "hfss_results" / "hfss_run_report.yaml",
            "preflight_report_archive": state.run_dir / "backend_evidence" / "preflight-run-report.raw.yaml",
            "license_gate_report": state.run_dir / "backend_evidence" / "hfss-license-gate.yaml",
            "output_manifest": state.run_dir / "hfss_results" / "hfss_output_manifest.yaml",
        })
        if "license_policy" in artifacts:
            state.paths["license_policy"] = artifacts["license_policy"]
            state.license_policy = license_policy
        state.hashes.update(hashes)
        if state.allow_launch and "license_policy" not in artifacts:
            raise HfssSimirBackendError(
                "license_policy_unavailable",
                "HFSS live launch requires an adapter-generated, manifest-bound "
                "standard AEDT 2024 R2 license-policy artifact",
            )

    def _runner_argv(self, state: _RunState, *, preflight: bool) -> tuple[str, ...]:
        argv = [
            str(self._python_executable),
            str(state.paths["generated_runner"]),
            "--input",
            str(state.paths["simir_input"]),
            "--project",
            str(state.paths["project"]),
            "--version",
            HFSS_AEDT_VERSION,
            "--run-id",
            state.run_id,
        ]
        if state.graphical:
            argv.append("--graphical")
        if not preflight and state.allow_mesh_policy_warnings:
            argv.extend(
                (
                    "--allow-mesh-policy-warnings",
                    "--mesh-policy-review-note",
                    state.mesh_policy_review_note,
                )
            )
        if preflight and state.allow_launch:
            argv.append("--require-launch-compatible")
        argv.append("--preflight" if preflight else "--solve")
        return tuple(argv)

    def _execute_runner(
        self,
        state: _RunState,
        *,
        label: str,
        argv: tuple[str, ...],
        timeout_seconds: float,
    ) -> Dict[str, Any]:
        current_python_identity = _hash_regular_file(self._python_executable)
        expected_python_identity = state.hashes.get("python_executable")
        if expected_python_identity is None:
            # Bind the run to the exact interpreter used for its first
            # no-launch preflight.  The retained digest is reused for solve so
            # replacing Python between the two phases cannot self-authorize.
            expected_python_identity = current_python_identity
            state.hashes["python_executable"] = current_python_identity
        elif any(
            current_python_identity[name] != expected_python_identity.get(name) for name in ("sha256", "size_bytes")
        ):
            raise HfssSimirBackendError(
                "python_executable_changed",
                "The Python executable changed after HFSS preflight; process creation is blocked",
            )

        try:
            execution = self._process_runner.run(
                argv,
                cwd=state.run_dir,
                timeout_seconds=timeout_seconds,
                environment=self._environment,
                max_log_bytes_per_stream=state.max_log_bytes_per_stream,
                expected_executable_sha256=str(expected_python_identity["sha256"]),
            )
        except Exception as exc:
            logger.exception("HFSS generated runner process boundary failed")
            raise HfssSimirBackendError(
                f"{label}_process_failed",
                f"Could not execute the generated HFSS runner ({type(exc).__name__})",
                retryable=True,
            ) from exc

        required_attributes = {
            "duration_seconds",
            "returncode",
            "stderr",
            "stderr_total_bytes",
            "stderr_truncated",
            "stdout",
            "stdout_total_bytes",
            "stdout_truncated",
            "timed_out",
        }
        if any(not hasattr(execution, name) for name in required_attributes):
            raise HfssSimirBackendError(
                f"{label}_process_failed",
                "Process runner returned an invalid execution record",
            )
        if isinstance(execution.returncode, bool) or (
            execution.returncode is not None and not isinstance(execution.returncode, int)
        ):
            raise HfssSimirBackendError(
                f"{label}_process_failed",
                "Process runner returned an invalid return code",
            )
        raw_stdout = bytes(execution.stdout or b"")
        raw_stderr = bytes(execution.stderr or b"")
        secret_values = self._secret_environment_values() + (
            (state.mesh_policy_review_note,) if state.mesh_policy_review_note else ()
        )
        durable_stdout = _redact_log_bytes(raw_stdout, secret_values)
        durable_stderr = _redact_log_bytes(raw_stderr, secret_values)
        if state.max_log_bytes_per_stream == 0:
            stdout = b""
            stderr = b""
        else:
            stdout = durable_stdout[-state.max_log_bytes_per_stream :]
            stderr = durable_stderr[-state.max_log_bytes_per_stream :]
        stdout_path = state.run_dir / f"{label}.stdout.log"
        stderr_path = state.run_dir / f"{label}.stderr.log"
        _atomic_write_bytes(stdout_path, stdout)
        _atomic_write_bytes(stderr_path, stderr)
        stdout_hash = _hash_regular_file(stdout_path, max_bytes=state.max_log_bytes_per_stream)
        stderr_hash = _hash_regular_file(stderr_path, max_bytes=state.max_log_bytes_per_stream)

        duration = float(execution.duration_seconds)
        if not math.isfinite(duration) or duration < 0:
            raise HfssSimirBackendError(f"{label}_process_failed", "Process runner returned an invalid duration")
        stdout_total = max(
            len(stdout),
            int(execution.stdout_total_bytes) if execution.stdout_total_bytes is not None else len(raw_stdout),
        )
        stderr_total = max(
            len(stderr),
            int(execution.stderr_total_bytes) if execution.stderr_total_bytes is not None else len(raw_stderr),
        )
        durable_argv = list(argv)
        if "--mesh-policy-review-note" in durable_argv:
            note_index = durable_argv.index("--mesh-policy-review-note") + 1
            if note_index < len(durable_argv):
                durable_argv[note_index] = (
                    "[REDACTED REVIEW NOTE sha256=" + _sha256_bytes(state.mesh_policy_review_note.encode("utf-8")) + "]"
                )
        record = {
            "argv": durable_argv,
            "argv_mode": True,
            "shell": False,
            "cwd": str(state.run_dir),
            "timeout_seconds": timeout_seconds,
            "returncode": execution.returncode,
            "timed_out": bool(execution.timed_out),
            "duration_seconds": duration,
            "stdout_log": {
                **stdout_hash,
                "total_bytes": stdout_total,
                "truncated": bool(execution.stdout_truncated) or stdout_total > len(stdout),
            },
            "stderr_log": {
                **stderr_hash,
                "total_bytes": stderr_total,
                "truncated": bool(execution.stderr_truncated) or stderr_total > len(stderr),
            },
            "environment_names": sorted(self._environment),
        }
        state.hashes[f"{label}_stdout"] = stdout_hash
        state.hashes[f"{label}_stderr"] = stderr_hash
        return record

    @staticmethod
    def _validate_process_success(record: Mapping[str, Any], *, label: str) -> None:
        if record.get("timed_out") is True:
            raise HfssSimirBackendError(
                f"{label}_timeout",
                f"HFSS generated runner {label} timed out",
                retryable=True,
            )
        if record.get("returncode") != 0:
            raise HfssSimirBackendError(
                f"{label}_process_failed",
                f"HFSS generated runner {label} exited with code {record.get('returncode')}",
            )

    @staticmethod
    def _validate_preflight_report(report: Mapping[str, Any], state: _RunState) -> None:
        required = {
            "schema": HFSS_GENERATED_RUN_REPORT_SCHEMA,
            "encoding": native_protocol.ENCODING,
            "success": True,
            "status": "preflight_passed",
            "preflight": True,
            "launch_compatibility_required": state.allow_launch,
            "solve": False,
            "operational_completion_observed": False,
        }
        mismatches = [name for name, expected in required.items() if report.get(name) != expected]
        release = report.get("release_desktop")
        if isinstance(release, Mapping) and release.get("attempted") is True:
            mismatches.append("release_desktop.attempted")
        runtime = report.get("runtime_contract")
        if not isinstance(runtime, Mapping) or runtime.get("valid") is not True:
            mismatches.append("runtime_contract.valid")
        else:
            expected_runtime = runtime.get("expected")
            observed_runtime = runtime.get("observed")
            if not isinstance(expected_runtime, Mapping) or any(
                expected_runtime.get(name) != value
                for name, value in {
                    "python": "3.11.7",
                    "pyaedt": "1.0.1",
                    "pythonnet": "3.1.0",
                    "aedt": HFSS_AEDT_VERSION,
                    "transport": "grpc_plaintext_loopback",
                    "transport_compatibility_policy": _STANDARD_TRANSPORT_POLICY_ID,
                    "supported_aedt_release": "2024.2",
                    "legacy_grpc_args_allowed": False,
                    "grpc_local": False,
                    "grpc_secure_mode": False,
                    "grpc_listen_all": False,
                    "machine": "127.0.0.1",
                    "server_mode": "InsecureMode",
                }.items()
            ):
                mismatches.append("runtime_contract.expected")
            if not isinstance(observed_runtime, Mapping) or any(
                observed_runtime.get(name) != value
                for name, value in {
                    "python": "3.11.7",
                    "pyaedt": "1.0.1",
                    "pythonnet": "3.1.0",
                    "requested_aedt": HFSS_AEDT_VERSION,
                }.items()
            ):
                mismatches.append("runtime_contract.observed")
        compatibility = report.get("aedt_transport_compatibility")
        policy_aedt_identity = state.license_policy.get("aedt_identity")
        if (
            not isinstance(compatibility, Mapping)
            or compatibility.get("policy_id") != _STANDARD_TRANSPORT_POLICY_ID
            or compatibility.get("supported_aedt_release") != "2024.2"
            or compatibility.get("required_transport") != "grpc_plaintext_loopback"
            or compatibility.get("exact_build_allowlist_required") is not True
            or compatibility.get("legacy_grpc_args_allowed") is not False
        ):
            mismatches.append("aedt_transport_compatibility")
        elif state.allow_launch and (
            compatibility.get("accepted") is not True
            or compatibility.get("legacy_grpc_args_present") is not False
            or compatibility.get("classification") != _STANDARD_TRANSPORT_CLASSIFICATION
            or compatibility.get("identity_metadata_matches") is not True
            or not isinstance(policy_aedt_identity, Mapping)
            or ntpath.normcase(str(compatibility.get("canonical_executable") or ""))
            != ntpath.normcase(str(policy_aedt_identity.get("path") or ""))
            or not _is_supported_aedt_file_version(compatibility.get("aedt_file_version"))
            or compatibility.get("aedt_file_version") != policy_aedt_identity.get("file_version")
            or compatibility.get("aedt_sha256") != policy_aedt_identity.get("sha256")
            or not re.fullmatch(r"[0-9a-f]{64}", str(compatibility.get("aedt_sha256") or ""))
        ):
            mismatches.append("aedt_transport_compatibility.launch")
        expected_paths = {
            "input": str(state.paths["simir_input"]),
            "project": str(state.paths["project"]),
            "version": HFSS_AEDT_VERSION,
            "graphical": state.graphical,
            "run_id": state.run_id,
        }
        mismatches.extend(name for name, expected in expected_paths.items() if report.get(name) != expected)
        if mismatches:
            raise HfssSimirBackendError(
                "preflight_evidence_rejected",
                "HFSS preflight report rejected fields: " + ", ".join(sorted(mismatches)),
            )

    @staticmethod
    def _validate_standard_license_gate_report(report: Mapping[str, Any], state: _RunState) -> None:
        """Validate the standard v242 branch and its retained policy binding."""

        validate_fresh_license_gate_report(
            report,
            run_id=state.run_id,
            input_sha256=state.hashes["simir_input"]["sha256"],
            runner_sha256=state.hashes["generated_runner"]["sha256"],
            transport_policy_id=_STANDARD_TRANSPORT_POLICY_ID,
            license_policy_sha256=state.hashes["license_policy"]["sha256"],
            transport_exception_authority_sha256="",
        )

    def _run_license_gate(self, state: _RunState) -> None:
        """Produce, persist, and validate a fresh launch authorization."""

        policy_path = state.paths.get("license_policy")
        expected_policy = state.hashes.get("license_policy")
        if not isinstance(policy_path, Path) or not isinstance(expected_policy, Mapping):
            raise HfssSimirBackendError(
                "license_policy_unavailable",
                "HFSS license checkout requires the retained, manifest-bound "
                "standard AEDT 2024 R2 license-policy artifact",
            )
        current_policy = _hash_regular_file(policy_path, max_bytes=MAX_TRANSLATION_ARTIFACT_BYTES)
        try:
            held_policy_bytes = policy_path.read_bytes()
        except OSError as exc:
            raise HfssSimirBackendError(
                "license_policy_unavailable",
                "HFSS license-policy artifact could not be held for checkout",
            ) from exc
        if any(current_policy[name] != expected_policy.get(name) for name in ("sha256", "size_bytes")) or (
            len(held_policy_bytes) != current_policy["size_bytes"]
            or _sha256_bytes(held_policy_bytes) != current_policy["sha256"]
        ):
            raise HfssSimirBackendError(
                "license_policy_changed",
                "HFSS license-policy artifact changed after preflight; checkout is blocked",
            )
        state.prelaunch_gates["windows_result_path"] = _hfss_result_path_gate(state.paths["project"], state.run_dir)
        archived_preflight = _hash_regular_file(state.paths["preflight_report_archive"], max_bytes=MAX_RUN_REPORT_BYTES)
        expected_preflight = state.hashes.get("preflight_run_report")
        if not expected_preflight or any(
            archived_preflight[name] != expected_preflight[name] for name in ("sha256", "size_bytes")
        ):
            raise HfssSimirBackendError(
                "preflight_evidence_rejected",
                "Immutable preflight report changed before license checkout",
            )
        try:
            raw_report = self._license_gate.check(
                run_id=state.run_id,
                input_sha256=state.hashes["simir_input"]["sha256"],
                runner_sha256=state.hashes["generated_runner"]["sha256"],
                work_dir=state.run_dir,
                transport_policy_id=_STANDARD_TRANSPORT_POLICY_ID,
                license_policy_path=policy_path,
                license_policy_bytes=held_policy_bytes,
                expected_license_policy_sha256=str(expected_policy["sha256"]),
            )
        except Exception as exc:
            raise HfssSimirBackendError(
                "license_gate_rejected",
                f"HFSS positive license gate failed before launch: {type(exc).__name__}",
                retryable=True,
            ) from exc
        if not isinstance(raw_report, Mapping):
            raise HfssSimirBackendError(
                "license_gate_rejected",
                "HFSS positive license gate returned an invalid evidence object",
                retryable=True,
            )
        sanitized = _redact_runner_report(raw_report, secret_values=self._secret_environment_values())
        _atomic_write_yaml(state.paths["license_gate_report"], sanitized)
        state.hashes["license_gate_report"] = _hash_regular_file(
            state.paths["license_gate_report"], max_bytes=MAX_RUN_REPORT_BYTES
        )
        state.license_gate_report = sanitized
        try:
            self._validate_standard_license_gate_report(sanitized, state)
        except (TypeError, ValueError) as exc:
            raise HfssSimirBackendError(
                "license_gate_rejected",
                "Fresh positive checkout of both required HFSS features was not verified; AEDT was not launched",
                retryable=True,
            ) from exc
        state.prelaunch_gates["license_checkout"] = {
            "schema": sanitized.get("schema"),
            "accepted": True,
            "run_binding": copy.deepcopy(sanitized.get("run_binding")),
            "required_features": copy.deepcopy(sanitized.get("required_features")),
            "launch_before_utc": sanitized.get("launch_before_utc"),
            "license_policy_sha256": expected_policy["sha256"],
            "transport_exception_authority_sha256": "",
            "report_sha256": state.hashes["license_gate_report"]["sha256"],
        }

    def _retain_failed_live_report(self, state: _RunState) -> None:
        """Retain bounded, run-bound cleanup evidence from a failed runner."""

        try:
            report, evidence = _read_yaml_object_with_evidence(
                state.paths["run_report"],
                max_bytes=MAX_RUN_REPORT_BYTES,
                category="failed_live_evidence_rejected",
            )
            expected = {
                "schema": HFSS_GENERATED_RUN_REPORT_SCHEMA,
            "encoding": native_protocol.ENCODING,
                "run_id": state.run_id,
                "input": str(state.paths["simir_input"]),
                "project": str(state.paths["project"]),
                "version": HFSS_AEDT_VERSION,
                "graphical": state.graphical,
                "solve": True,
                "success": False,
            }
            if any(report.get(name) != value for name, value in expected.items()):
                raise HfssSimirBackendError(
                    "failed_live_evidence_rejected",
                    "Failed generated-runner report is not bound to this run",
                )
            if evidence["sha256"] == state.hashes["preflight_run_report"]["sha256"]:
                raise HfssSimirBackendError(
                    "failed_live_evidence_rejected",
                    "Failed generated-runner report did not replace preflight evidence",
                )
            state.hashes["solve_run_report"] = evidence
            state.live_report = _redact_runner_report(report, secret_values=self._secret_environment_values())
        except HfssSimirBackendError as exc:
            logger.warning("Could not retain failed HFSS live report: %s", exc)
        except Exception:
            logger.exception("Unexpected failure while retaining HFSS cleanup evidence")

    @staticmethod
    def _validate_live_report(report: Mapping[str, Any], state: _RunState) -> None:
        required = {
            "schema": HFSS_GENERATED_RUN_REPORT_SCHEMA,
            "encoding": native_protocol.ENCODING,
            "success": False,
            "status": "solve_completed_unverified",
            "stage": "solve_completed_unverified",
            "operational_completion_observed": True,
            "solver_api_completion_observed": True,
            "solver_execution_verified": False,
            "artifacts_verified": False,
            "convergence_verified": False,
            "license_checkout_verified": False,
            "result_semantics_verified": False,
        }
        mismatches = [name for name, expected in required.items() if report.get(name) != expected]
        expected_identity = {
            "input": str(state.paths["simir_input"]),
            "project": str(state.paths["project"]),
            "version": HFSS_AEDT_VERSION,
            "graphical": state.graphical,
            "solve": True,
            "run_id": state.run_id,
        }
        mismatches.extend(name for name, expected in expected_identity.items() if report.get(name) != expected)
        runtime = report.get("runtime_contract")
        if not isinstance(runtime, Mapping) or runtime.get("valid") is not True:
            mismatches.append("runtime_contract.valid")
        compatibility = report.get("aedt_transport_compatibility")
        if (
            not isinstance(compatibility, Mapping)
            or compatibility.get("accepted") is not True
            or compatibility.get("policy_id") != _STANDARD_TRANSPORT_POLICY_ID
            or compatibility.get("supported_aedt_release") != "2024.2"
            or compatibility.get("required_transport") != "grpc_plaintext_loopback"
            or compatibility.get("exact_build_allowlist_required") is not True
            or compatibility.get("legacy_grpc_args_allowed") is not False
            or compatibility.get("legacy_grpc_args_present") is not False
            or compatibility.get("classification") != _STANDARD_TRANSPORT_CLASSIFICATION
            or compatibility.get("identity_metadata_matches") is not True
            or not _is_supported_aedt_file_version(compatibility.get("aedt_file_version"))
            or not re.fullmatch(r"[0-9a-f]{64}", str(compatibility.get("aedt_sha256") or ""))
        ):
            mismatches.append("aedt_transport_compatibility")
        transport = report.get("grpc_transport_policy")
        if (
            not isinstance(transport, Mapping)
            or transport.get("accepted") is not True
            or transport.get("policy_id") != "pyaedt-1.0.1-aedt-2024.2-plaintext-loopback-v3"
            or transport.get("compatibility_policy_id") != _STANDARD_TRANSPORT_POLICY_ID
            or transport.get("transport") != "grpc_plaintext_loopback"
            or transport.get("machine") != "127.0.0.1"
            or transport.get("desktop_machine") != "127.0.0.1"
            or transport.get("server_mode") != "InsecureMode"
            or transport.get("supported_aedt_release") != "2024.2"
            or transport.get("legacy_grpc_args_allowed") is not False
            or transport.get("legacy_grpc_args_present") is not False
            or transport.get("grpc_local") is not False
            or transport.get("grpc_listen_all") is not False
            or transport.get("grpc_secure_mode") is not False
            or transport.get("wildcard_listener_allowed") is not False
            or transport.get("actual_listener_proof_required") is not True
            or transport.get("launch_request_bound") is not True
        ):
            mismatches.append("grpc_transport_policy")

        release = report.get("release_desktop")
        if (
            not isinstance(release, Mapping)
            or release.get("run_id") != state.run_id
            or release.get("attempted") is not True
            or release.get("api_release_returned_true") is not True
            or release.get("success") is not True
        ):
            mismatches.append("release_desktop")
        ownership = report.get("process_ownership")
        if (
            not isinstance(ownership, Mapping)
            or ownership.get("schema") != HFSS_PROCESS_OWNERSHIP_SCHEMA
            or ownership.get("run_id") != state.run_id
            or ownership.get("accepted") is not True
            or ownership.get("new_owned_process_verified") is not True
            or ownership.get("canonical_executable_verified") is not True
            or ownership.get("requested_machine_verified") is not True
            or ownership.get("parent_process_verified") is not True
            or ownership.get("windows_session_verified") is not True
            or ownership.get("grpc_transport_verified") is not True
            or ownership.get("grpc_listener_loopback_only") is not True
            or ownership.get("grpc_listener_owned") is not True
        ):
            mismatches.append("process_ownership")

        runner_pid = ownership.get("runner_process_id") if isinstance(ownership, Mapping) else None
        runner_session = ownership.get("runner_windows_session_id") if isinstance(ownership, Mapping) else None
        launch_started = ownership.get("launch_started_epoch") if isinstance(ownership, Mapping) else None
        process = ownership.get("process") if isinstance(ownership, Mapping) else None
        owned_processes = ownership.get("owned_processes") if isinstance(ownership, Mapping) else None
        grpc_port = ownership.get("grpc_port") if isinstance(ownership, Mapping) else None
        listeners = ownership.get("grpc_listeners") if isinstance(ownership, Mapping) else None
        baseline = ownership.get("baseline_aedt_processes") if isinstance(ownership, Mapping) else None
        baseline_report = report.get("baseline_aedt_processes")
        if isinstance(transport, Mapping) and (
            transport.get("grpc_port") != grpc_port
            or transport.get("requested_server_argument") != f"127.0.0.1:{grpc_port}:InsecureMode"
            or transport.get("requested_server_argument_template") != "127.0.0.1:{port}:InsecureMode"
        ):
            mismatches.append("grpc_transport_policy.binding")
        if (
            isinstance(runner_pid, bool)
            or not isinstance(runner_pid, int)
            or runner_pid <= 0
            or isinstance(runner_session, bool)
            or not isinstance(runner_session, int)
            or runner_session < 0
            or isinstance(launch_started, bool)
            or not isinstance(launch_started, (int, float))
            or not math.isfinite(float(launch_started))
            or float(launch_started) <= 0
        ):
            mismatches.append("process_ownership.runner")

        license_binary = (
            state.license_gate_report.get("binary_identity") if isinstance(state.license_gate_report, Mapping) else None
        )
        expected_aedt_path = license_binary.get("aedt_path") if isinstance(license_binary, Mapping) else None
        expected_aedt_sha256 = license_binary.get("aedt_sha256") if isinstance(license_binary, Mapping) else None
        expected_aedt_file_version = (
            license_binary.get("aedt_file_version") if isinstance(license_binary, Mapping) else None
        )
        if (
            not isinstance(compatibility, Mapping)
            or compatibility.get("aedt_sha256") != expected_aedt_sha256
            or compatibility.get("aedt_file_version") != expected_aedt_file_version
        ):
            mismatches.append("aedt_transport_compatibility.license_identity")
        if not isinstance(process, Mapping):
            mismatches.append("process_ownership.process")
            process_id = None
        else:
            process_id = process.get("process_id")
            creation_time = process.get("creation_time")
            if (
                process.get("identity_readable") is not True
                or isinstance(process_id, bool)
                or not isinstance(process_id, int)
                or process_id <= 0
                or process.get("parent_process_id") != runner_pid
                or process.get("windows_session_id") != runner_session
                or str(process.get("name") or "").casefold() != "ansysedt.exe"
                or not isinstance(creation_time, (int, float))
                or isinstance(creation_time, bool)
                or not math.isfinite(float(creation_time))
                or not isinstance(launch_started, (int, float))
                or float(creation_time) + 2.0 < float(launch_started)
                or not isinstance(expected_aedt_path, str)
                or ntpath.normcase(str(process.get("executable") or "")) != ntpath.normcase(expected_aedt_path)
                or process.get("executable_sha256") != expected_aedt_sha256
            ):
                mismatches.append("process_ownership.process")

        owned_ids: set[int] = set()
        owned_keys: set[tuple[int, float]] = set()
        if not isinstance(owned_processes, list) or not owned_processes or len(owned_processes) > 64:
            mismatches.append("process_ownership.owned_processes")
        else:
            for item in owned_processes:
                if not isinstance(item, Mapping):
                    mismatches.append("process_ownership.owned_processes")
                    continue
                item_pid = item.get("process_id")
                item_created = item.get("creation_time")
                if (
                    item.get("identity_readable") is not True
                    or isinstance(item_pid, bool)
                    or not isinstance(item_pid, int)
                    or item_pid <= 0
                    or isinstance(item_created, bool)
                    or not isinstance(item_created, (int, float))
                    or not math.isfinite(float(item_created))
                    or item.get("windows_session_id") != runner_session
                    or not isinstance(item.get("executable"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("executable_sha256") or ""))
                ):
                    mismatches.append("process_ownership.owned_processes")
                    continue
                key = (item_pid, float(item_created))
                if key in owned_keys:
                    mismatches.append("process_ownership.owned_processes.duplicate")
                owned_keys.add(key)
                owned_ids.add(item_pid)
            if process_id not in owned_ids:
                mismatches.append("process_ownership.process_not_owned")

        if (
            isinstance(grpc_port, bool)
            or not isinstance(grpc_port, int)
            or not (1 <= grpc_port <= 65535)
            or not isinstance(listeners, list)
            or not listeners
        ):
            mismatches.append("process_ownership.grpc_listeners")
        else:
            for listener in listeners:
                try:
                    address = str(listener["address"]).split("%", 1)[0]
                    is_loopback = ipaddress.ip_address(address).is_loopback
                except (KeyError, TypeError, ValueError):
                    is_loopback = False
                if (
                    not isinstance(listener, Mapping)
                    or listener.get("port") != grpc_port
                    or listener.get("process_id") not in owned_ids
                    or listener.get("loopback") is not True
                    or not is_loopback
                ):
                    mismatches.append("process_ownership.grpc_listeners")

        if (
            not isinstance(baseline, list)
            or baseline != baseline_report
            or any(not isinstance(item, Mapping) or item.get("identity_readable") is not True for item in baseline)
        ):
            mismatches.append("process_ownership.baseline")
        if (
            not isinstance(release, Mapping)
            or release.get("owned_process_exit_verified") is not True
            or release.get("owned_processes_exit_verified") is not True
            or release.get("ownership_refresh_verified") is not True
            or release.get("grpc_listener_closed_verified") is not True
            or release.get("baseline_processes_untouched") is not True
            or release.get("unexpected_new_processes") not in ([], ())
            or release.get("grpc_listener_inventory_error") is not None
            or release.get("post_process_inventory_error") is not None
            or release.get("ownership_refresh_error") is not None
            or not isinstance(release.get("post_aedt_processes"), list)
        ):
            mismatches.append("release_desktop.cleanup")
        if isinstance(release, Mapping):
            post_processes = release.get("post_aedt_processes")
            owned_states = release.get("owned_process_states")
            pre_release_owned = release.get("pre_release_owned_processes")
            if (
                not isinstance(post_processes, list)
                or not isinstance(baseline, list)
                or any(
                    not isinstance(item, Mapping) or item.get("identity_readable") is not True
                    for item in post_processes
                )
            ):
                mismatches.append("release_desktop.post_inventory")
            else:
                baseline_keys = {(item.get("process_id"), item.get("creation_time")) for item in baseline}
                post_keys = {(item.get("process_id"), item.get("creation_time")) for item in post_processes}
                if post_keys != baseline_keys:
                    mismatches.append("release_desktop.post_inventory")
            if (
                not isinstance(owned_states, list)
                or not isinstance(pre_release_owned, list)
                or pre_release_owned != owned_processes
                or len(owned_states) != len(owned_keys)
                or {
                    (item.get("process_id"), item.get("creation_time"))
                    for item in owned_states
                    if isinstance(item, Mapping)
                }
                != owned_keys
                or any(not isinstance(item, Mapping) or item.get("state") != "exited" for item in owned_states)
            ):
                mismatches.append("release_desktop.owned_process_states")
        native_log = report.get("native_batch_log")
        if (
            not isinstance(native_log, Mapping)
            or native_log.get("schema") != HFSS_NATIVE_BATCH_LOG_SCHEMA
            or native_log.get("run_id") != state.run_id
            or native_log.get("accepted") is not True
            or native_log.get("identity_verified") is not True
            or native_log.get("external_side_effect_detected") is not False
            or native_log.get("side_effects") not in ([], ())
            or native_log.get("observed_version") != "2024.2.0"
            or not isinstance(expected_aedt_path, str)
            or ntpath.normcase(str(native_log.get("observed_location") or "")) != ntpath.normcase(expected_aedt_path)
            or native_log.get("observed_grpc_port") != grpc_port
        ):
            mismatches.append("native_batch_log")
        if isinstance(native_log, Mapping) and isinstance(native_log.get("path"), str):
            native_path = Path(native_log["path"]).resolve(strict=False)
            expected_native_path = (state.run_dir / "batch.log").resolve(strict=False)
            if native_path != expected_native_path:
                mismatches.append("native_batch_log.file_binding")
            else:
                try:
                    native_evidence = _hash_regular_file(native_path, max_bytes=4 * 1024 * 1024)
                    native_payload = native_path.read_bytes()
                    if (
                        native_evidence["sha256"] != native_log.get("sha256")
                        or native_evidence["size_bytes"] != native_log.get("size_bytes")
                        or _sha256_bytes(native_payload) != native_evidence["sha256"]
                        or re.search(
                            r"(?i)new installation of your Ansys product has been detected|library directories have been reset",
                            native_payload.decode("utf-8", errors="replace"),
                        )
                    ):
                        mismatches.append("native_batch_log.file_binding")
                except (HfssSimirBackendError, OSError, ValueError):
                    mismatches.append("native_batch_log.file_binding")
        else:
            mismatches.append("native_batch_log.path")

        mesh_review = report.get("mesh_policy_review")
        if state.allow_mesh_policy_warnings:
            if (
                not isinstance(mesh_review, Mapping)
                or mesh_review.get("checked") is not True
                or mesh_review.get("ready") is not True
                or mesh_review.get("allow_mesh_policy_warnings") is not True
                or mesh_review.get("review_note_present") is not True
            ):
                mismatches.append("mesh_policy_review")
            else:
                recommendation_count = mesh_review.get("recommendation_count")
                if (
                    isinstance(recommendation_count, bool)
                    or not isinstance(recommendation_count, int)
                    or recommendation_count < 0
                ):
                    mismatches.append("mesh_policy_review.recommendation_count")
                elif recommendation_count > 0:
                    override = mesh_review.get("review_override")
                    integrity = mesh_review.get("review_override_integrity")
                    if (
                        not isinstance(override, Mapping)
                        or override.get("accepted") is not True
                        or override.get("input_sha256") != state.hashes["simir_input"]["sha256"]
                        or override.get("review_note_sha256")
                        != _sha256_bytes(state.mesh_policy_review_note.encode("utf-8"))
                        or not isinstance(integrity, Mapping)
                        or integrity.get("checked") is not True
                        or integrity.get("valid") is not True
                    ):
                        mismatches.append("mesh_policy_review.review_override")

        setups = report.get("setups")
        if not isinstance(setups, list) or not setups:
            mismatches.append("setups")
        else:
            checkpoint_paths: set[Path] = set()
            for setup_index, setup in enumerate(setups):
                checkpoint = setup.get("pre_solve_checkpoint") if isinstance(setup, Mapping) else None
                if (
                    not isinstance(setup, Mapping)
                    or setup.get("analyze_setup_returned_true") is not True
                    or not isinstance(checkpoint, Mapping)
                    or checkpoint.get("schema") != HFSS_PRE_SOLVE_CHECKPOINT_SCHEMA
                    or checkpoint.get("accepted") is not True
                    or checkpoint.get("immutable_copy_verified") is not True
                    or checkpoint.get("run_id") != state.run_id
                    or checkpoint.get("input_sha256") != state.hashes["simir_input"]["sha256"]
                    or checkpoint.get("runner_sha256") != state.hashes["generated_runner"]["sha256"]
                    or Path(str(checkpoint.get("project_path") or "")).resolve(strict=False)
                    != state.paths["project"].resolve(strict=False)
                    or checkpoint.get("project_sha256") != checkpoint.get("checkpoint_sha256")
                    or checkpoint.get("project_size_bytes") != checkpoint.get("checkpoint_size_bytes")
                ):
                    mismatches.append(f"setups[{setup_index}].pre_solve_checkpoint")
                    continue
                checkpoint_path = Path(str(checkpoint.get("checkpoint_path") or "")).resolve(strict=False)
                expected_checkpoint_root = (state.run_dir / "checkpoints").resolve(strict=False)
                try:
                    checkpoint_path.relative_to(expected_checkpoint_root)
                    checkpoint_evidence = _hash_regular_file(checkpoint_path, max_bytes=MAX_REPORTED_ARTIFACT_BYTES)
                except (HfssSimirBackendError, OSError, ValueError):
                    mismatches.append(f"setups[{setup_index}].pre_solve_checkpoint.file")
                    continue
                if (
                    checkpoint_path in checkpoint_paths
                    or checkpoint_path.suffix.casefold() != ".aedt"
                    or checkpoint_evidence["sha256"] != checkpoint.get("checkpoint_sha256")
                    or checkpoint_evidence["size_bytes"] != checkpoint.get("checkpoint_size_bytes")
                ):
                    mismatches.append(f"setups[{setup_index}].pre_solve_checkpoint.file")
                checkpoint_paths.add(checkpoint_path)
        if mismatches:
            raise HfssSimirBackendError(
                "live_evidence_rejected",
                "HFSS live run report rejected fields: " + ", ".join(sorted(mismatches)),
            )

    @staticmethod
    def _verify_unchanged_translation(state: _RunState) -> None:
        translation_artifacts = [
            ("simir_input", "simir_input"),
            ("generated_runner", "generated_runner"),
            ("translation_manifest", "translation_manifest"),
        ]
        if "license_policy" in state.paths:
            translation_artifacts.append(("license_policy", "license_policy"))
        for name, path_name in translation_artifacts:
            current = _hash_regular_file(state.paths[path_name], max_bytes=MAX_TRANSLATION_ARTIFACT_BYTES)
            expected = state.hashes[name]
            if current["sha256"] != expected["sha256"] or current["size_bytes"] != expected["size_bytes"]:
                raise HfssSimirBackendError(
                    "translation_changed",
                    f"{name} changed after preflight; live launch is blocked",
                )

    @staticmethod
    def _collect_live_artifacts(state: _RunState) -> Dict[str, Dict[str, Any]]:
        report = state.live_report or {}
        for hash_name, path_name in (
            ("preflight_report_archive", "preflight_report_archive"),
            ("license_gate_report", "license_gate_report"),
        ):
            expected = state.hashes.get(hash_name)
            current = _hash_regular_file(state.paths[path_name], max_bytes=MAX_RUN_REPORT_BYTES)
            if not isinstance(expected, Mapping) or any(
                current[name] != expected.get(name) for name in ("sha256", "size_bytes")
            ):
                raise HfssSimirBackendError(
                    "live_evidence_rejected",
                    f"Retained {hash_name} changed after its acceptance",
                )
        exported = report.get("exported_files", [])
        if exported is None:
            exported = []
        if not isinstance(exported, list) or any(not isinstance(item, str) for item in exported):
            raise HfssSimirBackendError(
                "live_evidence_rejected",
                "exported_files must be a list of path strings",
            )
        if len(exported) > MAX_REPORTED_ARTIFACTS:
            raise HfssSimirBackendError(
                "live_evidence_rejected",
                f"Run report exceeds the {MAX_REPORTED_ARTIFACTS}-artifact limit",
            )

        candidates = list(exported)
        for optional in (
            state.paths["project"],
            state.paths["output_manifest"],
            state.paths["license_gate_report"],
            state.paths["preflight_report_archive"],
        ):
            if optional.is_file() and not optional.is_symlink():
                candidates.append(str(optional))
        native_log = report.get("native_batch_log")
        if isinstance(native_log, Mapping) and isinstance(native_log.get("path"), str):
            candidates.append(str(native_log["path"]))
        for setup in report.get("setups", []) if isinstance(report.get("setups"), list) else []:
            checkpoint = setup.get("pre_solve_checkpoint") if isinstance(setup, Mapping) else None
            if isinstance(checkpoint, Mapping) and isinstance(checkpoint.get("checkpoint_path"), str):
                candidates.append(str(checkpoint["checkpoint_path"]))

        evidence: Dict[str, Dict[str, Any]] = {}
        total_bytes = 0
        for raw in candidates:
            path = Path(raw)
            if not path.is_absolute():
                path = state.run_dir / path
            if path.is_symlink():
                raise HfssSimirBackendError(
                    "live_evidence_rejected",
                    f"Reported artifact cannot be a symlink: {raw}",
                )
            resolved = path.resolve(strict=False)
            if not resolved.is_relative_to(state.run_dir):
                raise HfssSimirBackendError(
                    "live_evidence_rejected",
                    f"Reported artifact escapes the run directory: {raw}",
                )
            item = _hash_regular_file(resolved)
            if int(item["size_bytes"]) <= 0:
                raise HfssSimirBackendError(
                    "live_evidence_rejected",
                    f"Reported artifact is empty: {raw}",
                )
            total_bytes += int(item["size_bytes"])
            if total_bytes > MAX_REPORTED_ARTIFACT_BYTES:
                raise HfssSimirBackendError(
                    "live_evidence_rejected",
                    f"Reported artifacts exceed the {MAX_REPORTED_ARTIFACT_BYTES}-byte limit",
                )
            relative = resolved.relative_to(state.run_dir).as_posix()
            if relative in evidence:
                raise HfssSimirBackendError(
                    "live_evidence_rejected",
                    f"Run report contains a duplicate artifact: {relative}",
                )
            evidence[relative] = item
        return evidence

    def _common_result(self, state: _RunState) -> Dict[str, Any]:
        paths = {name: str(path) for name, path in state.paths.items()}
        license_verified = bool(
            state.license_gate_report
            and state.license_gate_report.get("success") is True
            and state.prelaunch_gates.get("license_checkout", {}).get("accepted") is True
        )
        return {
            "schema_version": HFSS_SIMIR_RESULT_SCHEMA,
            "encoding": native_protocol.ENCODING,
            "backend_version": HFSS_SIMIR_BACKEND_VERSION,
            "engine": self.engine_name,
            "skill_key": state.skill_key,
            "execution_id": state.execution_id,
            "run_id": state.run_id or state.execution_id,
            "run_dir": str(state.run_dir),
            "execution_mode": ("authorized_live_solve" if state.allow_launch else "preflight_only"),
            "allow_launch": state.allow_launch,
            "mesh_policy_review": {
                "override_authorized": state.allow_mesh_policy_warnings,
                "review_note_present": bool(state.mesh_policy_review_note),
                "review_note_sha256": (
                    _sha256_bytes(state.mesh_policy_review_note.encode("utf-8"))
                    if state.mesh_policy_review_note
                    else None
                ),
                "review_note_length": len(state.mesh_policy_review_note),
            },
            "launch_attempted": state.launch_attempted,
            "preflight_verified": state.preflight_verified,
            "solver_api_completion_observed": False,
            "operational_completion_observed": False,
            "solver_execution_verified": False,
            "artifacts_verified": False,
            "artifact_integrity_observed": False,
            "convergence_verified": False,
            "license_checkout_verified": license_verified,
            "result_semantics_verified": False,
            "prelaunch_gates": copy.deepcopy(state.prelaunch_gates),
            "source": copy.deepcopy(state.source),
            "catalog_fixture_binding": copy.deepcopy(state.catalog_fixture_binding),
            "paths": paths,
            "hashes": copy.deepcopy(state.hashes),
            "adapter": copy.deepcopy(state.translation),
            "process": {
                "preflight": copy.deepcopy(state.preflight_process),
                "solve": copy.deepcopy(state.live_process),
            },
            "runner_report": {
                "preflight": copy.deepcopy(state.preflight_report),
                "solve": copy.deepcopy(state.live_report),
            },
            "license_gate_report": copy.deepcopy(state.license_gate_report),
            "recorded_at": _utc_now(),
        }

    def _failure_result(
        self,
        error: HfssSimirBackendError,
        *,
        state: Optional[_RunState],
        stage: Optional[str] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        if state is None:
            result: Dict[str, Any] = {
                "schema_version": HFSS_SIMIR_RESULT_SCHEMA,
            "encoding": native_protocol.ENCODING,
                "backend_version": HFSS_SIMIR_BACKEND_VERSION,
                "engine": self.engine_name,
                "success": False,
                "stage": stage or error.category,
                "launch_attempted": False,
                "preflight_verified": False,
                "solver_api_completion_observed": False,
                "operational_completion_observed": False,
                "solver_execution_verified": False,
                "artifacts_verified": False,
                "convergence_verified": False,
                "license_checkout_verified": False,
                "result_semantics_verified": False,
                "recorded_at": _utc_now(),
            }
        else:
            result = self._common_result(state)
            result.update({"success": False, "stage": stage or error.category})
        result["failure"] = {
            "category": error.category,
            "message": str(error),
            "retryable": error.retryable,
            "evidence": [],
        }
        if extra:
            # API provenance of a refused or unrecorded command; existing keys stay.
            result.update(copy.deepcopy(dict(extra)))
        return self._finish_result(result, state)

    def _finish_result(self, result: Dict[str, Any], state: Optional[_RunState]) -> Dict[str, Any]:
        detached = _data_copy(result)
        if state is not None:
            state.evidence_sequence += 1
            safe_stage = _SAFE_STAGE_RE.sub("-", str(detached.get("stage") or "unknown"))[:80]
            evidence_dir = state.run_dir / "backend_evidence"
            evidence_path = evidence_dir / (f"{state.evidence_sequence:03d}-{safe_stage or 'unknown'}.yaml")
            _atomic_write_yaml(evidence_path, detached)
            evidence_hash = _hash_regular_file(evidence_path)
            detached["evidence_file"] = evidence_hash
        self._last_result = detached
        return copy.deepcopy(detached)

    def model(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Public compatibility entrypoint: bind the request, then run the no-launch
        prepare stage exactly once through the backend-owned HFSS API session.

        Closed options, input loading, catalog binding and run-root allocation
        happen here before any API command exists; translation and the
        generated-runner preflight run inside the private prepare executor.
        """

        with self._lock:
            self._state = None
            self._last_result = None
            try:
                state = self._bind_generic_request(skill_key, overrides)
            except HfssSimirBackendError as exc:
                logger.warning("HFSS SimIR request binding rejected: %s", exc)
                _safe_callback(log, f"[hfss_simir] {exc}")
                return self._failure_result(exc, state=self._state)
            except Exception as exc:
                logger.exception("Unexpected HFSS SimIR request binding failure")
                wrapped = HfssSimirBackendError(
                    "internal_error",
                    f"Unexpected HFSS integration failure ({type(exc).__name__})",
                )
                _safe_callback(log, f"[hfss_simir] {wrapped}")
                return self._failure_result(wrapped, state=self._state)
            return self._dispatch_generic(state, "prepare", log, phase)

    def _bind_generic_request(self, skill_key: str, overrides: Mapping[str, Any]) -> _RunState:
        """Parse closed options, load the SimIR, allocate the owned run root and freeze the request.

        Routing is by content: a SimIR carrying ``metadata.canonical_design``
        (top level, nested ``input`` or ``simir_path``) is a canonical family
        request and is refused here explicitly; only ``simulate_skill`` with a
        top-level ``simir`` mapping routes it to the canonical API. Nested input
        and ``simir_path`` are equivalent generic inputs with distinct source
        identities bound into the request.
        """

        options = self._parse_options(overrides)
        simir, source = self._load_simir(options["input_name"], options["input_value"])
        metadata = simir.get("metadata")
        if isinstance(metadata, Mapping) and "canonical_design" in metadata:
            raise HfssSimirBackendError(
                "canonical_design_route_required",
                "This SimIR carries metadata.canonical_design: canonical designs run only through "
                "simulate_skill with a top-level simir mapping (design_host.run_registered_or_pinned -> "
                "client.run_compat); the staged generic compatibility route refuses them",
            )
        if not isinstance(metadata, Mapping):
            # Every later stage (catalog binding, the SimIR schema, translation, the
            # generated runner) reads metadata as a mapping; refuse a null, missing or
            # non-mapping value here, before any run root, API command or translation.
            raise HfssSimirBackendError(
                "invalid_request",
                "SimIR metadata must be a data mapping; a null, missing or non-mapping metadata is refused",
            )
        catalog_fixture_binding = _validate_catalog_fixture_binding(skill_key, simir, source)
        execution_id = uuid.uuid4().hex
        state = _RunState(
            execution_id=execution_id,
            skill_key=str(skill_key),
            run_dir=self._new_run_dir(execution_id),
            allow_launch=bool(options["allow_launch"]),
            allow_mesh_policy_warnings=bool(options["allow_mesh_policy_warnings"]),
            mesh_policy_review_note=str(options["mesh_policy_review_note"]),
            graphical=bool(options["graphical"]),
            preflight_timeout_seconds=_bounded_number(
                options["preflight_timeout_seconds"],
                name="preflight_timeout_seconds",
                default=self._default_preflight_timeout_seconds,
                minimum=1.0,
                maximum=MAX_TIMEOUT_SECONDS,
            ),
            solve_timeout_seconds=_bounded_number(
                options["solve_timeout_seconds"],
                name="timeout_seconds",
                default=self._default_solve_timeout_seconds,
                minimum=1.0,
                maximum=MAX_TIMEOUT_SECONDS,
            ),
            max_log_bytes_per_stream=_bounded_integer(
                options["max_log_bytes_per_stream"],
                name="max_log_bytes_per_stream",
                default=self._default_max_log_bytes_per_stream,
                minimum=0,
                maximum=MAX_LOG_BYTES_PER_STREAM,
            ),
            source=source,
            simir=simir,
            catalog_fixture_binding=catalog_fixture_binding,
        )
        self._state = state
        from metaclaw_solvers.hfss.client import GenericSimirRequest
        from metaclaw_solvers.hfss.errors import HfssApiError

        note = state.mesh_policy_review_note
        try:
            state.generic_request = GenericSimirRequest(
                skill_key=state.skill_key,
                execution_id=state.execution_id,
                run_root=str(state.run_dir),
                simir=state.simir,
                source=state.source,
                options={
                    "allow_launch": state.allow_launch,
                    "allow_mesh_policy_warnings": state.allow_mesh_policy_warnings,
                    "graphical": state.graphical,
                    "mesh_policy_review_note_sha256": _sha256_bytes(note.encode("utf-8")) if note else None,
                    "preflight_timeout_seconds": state.preflight_timeout_seconds,
                    "solve_timeout_seconds": state.solve_timeout_seconds,
                    "max_log_bytes_per_stream": state.max_log_bytes_per_stream,
                },
                catalog_fixture_binding=state.catalog_fixture_binding,
            )
        except HfssApiError as exc:
            raise HfssSimirBackendError(
                "invalid_request",
                f"HFSS API refused the generic request binding ({exc.code.value}): {exc.message}",
            ) from exc
        return state

    def _prepare_generic_stage(
        self,
        state: _RunState,
        request: Any,
        log: LogFn,
        phase: Optional[PhaseFn],
    ) -> Dict[str, Any]:
        """Private prepare executor: retain the request record, translate, run the no-launch preflight.

        Entered only through :meth:`_execute_generic_stage`. Every translation,
        manifest, runtime-contract, preflight-report and immutable-archive gate
        below is the proven implementation, unchanged.
        """

        with self._lock:  # re-entrant: the public wrapper holds it for the whole request
            try:
                self._retain_generic_request_record(state, request)
                _safe_callback(log, f"[hfss_simir] Translating SimIR in {state.run_dir.name}.")
                _safe_callback(phase, "HFSS Translation", "Translating validated SimIR.", 0.15)
                translation_result = self._adapter.translate(state.simir, state.run_dir)
                self._validate_translation(state, translation_result)

                _safe_callback(
                    log,
                    "[hfss_simir] Running generated-runner preflight; AEDT launch is disabled.",
                )
                _safe_callback(
                    phase,
                    "HFSS Preflight",
                    "Checking runtime and input without AEDT launch.",
                    0.45,
                )
                preflight_argv = self._runner_argv(state, preflight=True)
                state.preflight_process = self._execute_runner(
                    state,
                    label="preflight",
                    argv=preflight_argv,
                    timeout_seconds=state.preflight_timeout_seconds,
                )
                self._validate_process_success(state.preflight_process, label="preflight")
                raw_preflight_report, preflight_report_evidence = _read_yaml_object_with_evidence(
                    state.paths["run_report"],
                    max_bytes=MAX_RUN_REPORT_BYTES,
                    category="preflight_evidence_rejected",
                )
                self._validate_preflight_report(raw_preflight_report, state)
                retained_preflight = _retain_immutable_file(
                    state.paths["run_report"],
                    state.paths["preflight_report_archive"],
                    max_bytes=MAX_RUN_REPORT_BYTES,
                )
                if retained_preflight["sha256"] != preflight_report_evidence["sha256"]:
                    raise HfssSimirBackendError(
                        "preflight_evidence_rejected",
                        "Retained raw preflight report hash does not match the verified report",
                    )
                state.preflight_report = _redact_runner_report(
                    raw_preflight_report,
                    secret_values=self._secret_environment_values(),
                )
                state.hashes["preflight_run_report"] = preflight_report_evidence
                state.hashes["preflight_report_archive"] = retained_preflight
                state.preflight_verified = True

                result = self._common_result(state)
                result.update(
                    {
                        "success": True,
                        "stage": "preflight_verified",
                        "outcome_contract": preparation_outcome("preflight_verified"),
                        "message": (
                            "HFSS generated runner preflight verified; live solve is authorized."
                            if state.allow_launch
                            else "HFSS generated runner preflight verified; live launch was not authorized."
                        ),
                    }
                )
                _safe_callback(phase, "HFSS Preflight", "Preflight evidence verified.", 0.6)
                return self._finish_result(result, state)
            except HfssSimirBackendError as exc:
                logger.warning("HFSS SimIR model/preflight rejected: %s", exc)
                _safe_callback(log, f"[hfss_simir] {exc}")
                return self._failure_result(exc, state=state)
            except Exception as exc:
                logger.exception("Unexpected HFSS SimIR model/preflight failure")
                wrapped = HfssSimirBackendError(
                    "internal_error",
                    f"Unexpected HFSS integration failure ({type(exc).__name__})",
                )
                _safe_callback(log, f"[hfss_simir] {wrapped}")
                return self._failure_result(wrapped, state=state)

    def solve(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Public compatibility entrypoint: one authorized native solve of exactly the
        prepared state, dispatched once through the backend-owned HFSS API session.

        The solve reuses the prepared run root (no reallocation, no repeated
        preflight); a second ``solve()`` on the same prepared state replays the
        recorded API reply and runs nothing.
        """

        with self._lock:
            state = self._state
            if state is None:
                return self._failure_result(
                    HfssSimirBackendError("not_prepared", "Call model() successfully before solve()"),
                    state=None,
                )
            if state.generic_request is None:
                return self._failure_result(
                    HfssSimirBackendError(
                        "not_prepared",
                        "Prepared run state carries no bound generic request; call model() again",
                    ),
                    state=state,
                )
            return self._dispatch_generic(state, "solve", log, phase)

    def _solve_generic_stage(
        self,
        state: _RunState,
        request: Any,
        log: LogFn,
        phase: Optional[PhaseFn],
    ) -> Dict[str, Any]:
        """Private solve executor: run ``--solve`` after authorization and retain fail-closed evidence.

        Entered only through :meth:`_execute_generic_stage`. The translation
        recheck, fresh dual-feature license checkout, repeated unchanged-input
        check, argv-only runner, live-report validation and artifact collection
        below are the proven implementation, unchanged; the generic request
        binding is additionally re-verified against its retained record.
        """

        with self._lock:  # re-entrant: the public wrapper holds it for the whole request
            try:
                if not state.preflight_verified:
                    raise HfssSimirBackendError(
                        "preflight_required",
                        "A verified preflight is required before live launch",
                    )
                if state.allow_launch is not True:
                    raise HfssSimirBackendError(
                        "launch_not_authorized",
                        "Live HFSS launch requires explicit allow_launch=true",
                    )
                self._verify_generic_binding(state, request)
                self._verify_unchanged_translation(state)
                _safe_callback(
                    log,
                    "[hfss_simir] Running the input/runner-bound AEDT 2024 R2 license gate.",
                )
                _safe_callback(
                    phase,
                    "HFSS License Gate",
                    "Checking both required HFSS features without launching AEDT.",
                    0.66,
                )
                self._run_license_gate(state)
                _safe_callback(
                    log,
                    "[hfss_simir] Fresh dual-feature checkout accepted; running --solve.",
                )
                _safe_callback(phase, "HFSS Solve", "Executing authorized HFSS solve.", 0.7)
                live_argv = self._runner_argv(state, preflight=False)
                # Close the mutation/freshness race between checkout and the
                # process construction that may launch AEDT.
                self._verify_unchanged_translation(state)
                if state.license_gate_report is None:
                    raise HfssSimirBackendError("license_gate_rejected", "HFSS launch authorization is missing")
                self._validate_standard_license_gate_report(state.license_gate_report, state)
                state.launch_attempted = True
                state.live_process = self._execute_runner(
                    state,
                    label="solve",
                    argv=live_argv,
                    timeout_seconds=state.solve_timeout_seconds,
                )
                try:
                    self._validate_process_success(state.live_process, label="solve")
                except HfssSimirBackendError:
                    self._retain_failed_live_report(state)
                    raise
                raw_live_report, live_report_hash = _read_yaml_object_with_evidence(
                    state.paths["run_report"],
                    max_bytes=MAX_RUN_REPORT_BYTES,
                    category="live_evidence_rejected",
                )
                if live_report_hash["sha256"] == state.hashes["preflight_run_report"]["sha256"]:
                    raise HfssSimirBackendError(
                        "live_evidence_rejected",
                        "Live solve did not replace the preflight run report",
                    )
                state.hashes["solve_run_report"] = live_report_hash
                self._validate_live_report(raw_live_report, state)
                state.live_report = _redact_runner_report(
                    raw_live_report,
                    secret_values=self._secret_environment_values(),
                )
                live_artifacts = self._collect_live_artifacts(state)

                result = self._common_result(state)
                result.update(
                    {
                        "success": False,
                        "stage": "solve_completed_unverified",
                        "operational_completion_observed": True,
                        "solver_api_completion_observed": True,
                        "solver_execution_verified": False,
                        "artifacts_verified": False,
                        "artifact_integrity_observed": True,
                        "convergence_verified": False,
                        "license_checkout_verified": True,
                        "result_semantics_verified": False,
                        "outcome_contract": evidence_only_outcome(
                            "hfss_api_completion_and_artifact_integrity_without_verified_convergence"
                        ),
                        "artifact_evidence": live_artifacts,
                        "message": (
                            "HFSS API execution completed and evidence was retained, but the "
                            "run is not accepted because convergence remains unverified."
                        ),
                        "failure": {
                            "category": "convergence_unverified",
                            "message": (
                                "HFSS analysis/API completion is operational evidence only; "
                                "verified convergence is required for a successful result."
                            ),
                            "retryable": False,
                            "evidence": ["runner_report.solve", "artifact_evidence"],
                        },
                    }
                )
                _safe_callback(
                    phase,
                    "HFSS Solve Unverified",
                    "Operational evidence retained; convergence verification failed closed.",
                    0.95,
                )
                return self._finish_result(result, state)
            except HfssSimirBackendError as exc:
                logger.warning("HFSS SimIR solve rejected: %s", exc)
                _safe_callback(log, f"[hfss_simir] {exc}")
                return self._failure_result(exc, state=state)
            except Exception as exc:
                logger.exception("Unexpected HFSS SimIR solve failure")
                wrapped = HfssSimirBackendError(
                    "internal_error",
                    f"Unexpected HFSS solve failure ({type(exc).__name__})",
                )
                _safe_callback(log, f"[hfss_simir] {wrapped}")
                return self._failure_result(wrapped, state=state)

    # -- backend-owned HFSS API session ------------------------------------
    def _api(self) -> Any:
        """The backend-owned canonical client session; it outlives every ``_RunState`` reset.

        It is created lazily under the request lock with a durable operation
        ledger below the reports root, so a new ``model()`` can never erase an
        unresolved prior operation, and it is bound once to the private generic
        executor. No wire request can select another executor.
        """

        if self._api_session is None:
            from metaclaw_solvers.hfss import client as hfss_client

            self._api_session = hfss_client.HfssSession(
                session_id=hfss_client.new_identifier("hfss-simir-backend"),
                ledger_root=self._api_ledger_root,
                generic_executor=self._execute_generic_stage,
            )
        return self._api_session

    @staticmethod
    def _api_operation_key(state: _RunState, stage: str) -> str:
        # One key per prepared execution and stage: repeating a stage on the same
        # prepared state replays the recorded reply instead of dispatching again.
        return f"generic-{state.execution_id}-{stage}"

    def _api_provenance(
        self,
        state: _RunState,
        stage: str,
        session: Any,
        reply: Optional[Mapping[str, Any]],
        *,
        replayed: bool,
    ) -> Dict[str, Any]:
        from metaclaw_solvers.hfss import API_VERSION

        request = state.generic_request
        return {
            "schema": HFSS_API_PROVENANCE_SCHEMA,
            "api_version": API_VERSION,
            "owner": "metaclaw_solvers.hfss.client.HfssSession.run_generic",
            "executor": "hfss_simir_integration private generic executor (in-process, constructor-bound)",
            "session_id": session.session_id,
            "operation_key": self._api_operation_key(state, stage),
            "stage": stage,
            "request_sha256": request.identity() if request is not None else None,
            "request_id": reply.get("request_id") if reply else None,
            "operation": reply.get("operation") if reply else None,
            "execution_kind": reply.get("execution_kind") if reply else None,
            "native_status": reply.get("native_status") if reply else None,
            "replayed": replayed,
            "durable_record": "ledger",
            "recovery": "unsupported",
            "cancellation": "pre_dispatch_only",
        }

    def _dispatch_generic(
        self,
        state: _RunState,
        stage: str,
        log: LogFn,
        phase: Optional[PhaseFn],
    ) -> Dict[str, Any]:
        """Dispatch one generic stage through the shared HFSS API session exactly once and bind its reply."""

        from metaclaw_solvers.hfss.errors import HfssApiError

        session = self._api()
        try:
            outcome = session.run_generic(
                state.generic_request,
                stage=stage,
                run_root=state.run_dir,
                operation_key=self._api_operation_key(state, stage),
                log=log,
                progress=phase,
            )
        except HfssApiError as exc:
            return self._api_refusal(exc, state, stage, log)
        except Exception as exc:
            logger.exception("Unexpected HFSS API dispatch failure")
            wrapped = HfssSimirBackendError(
                "internal_error",
                f"Unexpected HFSS API dispatch failure ({type(exc).__name__})",
            )
            _safe_callback(log, f"[hfss_simir] {wrapped}")
            return self._failure_result(wrapped, state=state)
        reply = outcome.reply.to_mapping()
        if outcome.replayed:
            retained = self._last_result
            if not isinstance(retained, Mapping) or retained.get("execution_id") != state.execution_id:
                refused = HfssSimirBackendError(
                    "hfss_api_replay_evidence_unavailable",
                    "The HFSS API replayed a completed operation, but this backend holds no retained "
                    "evidence for that execution",
                )
                _safe_callback(log, f"[hfss_simir] {refused}")
                return self._failure_result(refused, state=state)
            _safe_callback(log, "[hfss_simir] HFSS API replayed the recorded operation; no native work was performed.")
            return self._attach_api_provenance(state, stage, copy.deepcopy(retained), reply, session, replayed=True)
        result = outcome.result
        if not isinstance(result, Mapping):
            wrapped = HfssSimirBackendError("internal_error", "The private generic executor returned no result mapping")
            _safe_callback(log, f"[hfss_simir] {wrapped}")
            return self._failure_result(wrapped, state=state)
        return self._attach_api_provenance(state, stage, dict(result), reply, session, replayed=False)

    def _api_refusal(self, exc: Any, state: _RunState, stage: str, log: LogFn) -> Dict[str, Any]:
        """A typed HFSS API refusal, or a failed durable record, returned as a legacy failure result."""

        session = self._api()
        key = self._api_operation_key(state, stage)
        category = "hfss_api_" + exc.code.value
        reply = getattr(exc, "reply", None)
        if reply is not None:
            # The stage executed and its reply was observed, but the terminal
            # ledger record was not persisted: the key is unknown completion.
            # Fail closed; an unrecorded preparation cannot authorize a solve.
            if stage == "prepare":
                self._state = None
            retained = getattr(exc, "result", None)
            error = HfssSimirBackendError(
                category, f"{exc.message}; operation {key} stays blocked as unknown completion"
            )
            logger.warning("HFSS API terminal record not persisted: %s", exc)
            _safe_callback(log, f"[hfss_simir] {error}")
            reply_mapping = reply.to_mapping()
            provenance = self._api_provenance(state, stage, session, reply_mapping, replayed=False)
            provenance.update(
                ledger_state="unknown",
                durable_record="not_persisted",
                retained_result_evidence_file=(
                    copy.deepcopy(retained.get("evidence_file")) if isinstance(retained, Mapping) else None
                ),
            )
            return self._failure_result(
                error,
                state=state,
                stage="api_record_not_persisted",
                extra={HFSS_API_REPLY_KEY: reply_mapping, HFSS_API_PROVENANCE_KEY: provenance},
            )
        error = HfssSimirBackendError(category, exc.message)
        logger.warning("HFSS API refused the generic %s command: %s", stage, exc)
        _safe_callback(log, f"[hfss_simir] {error}")
        provenance = self._api_provenance(state, stage, session, None, replayed=False)
        provenance["refused"] = exc.code.value
        return self._failure_result(error, state=state, extra={HFSS_API_PROVENANCE_KEY: provenance})

    def _attach_api_provenance(
        self,
        state: _RunState,
        stage: str,
        result: Dict[str, Any],
        reply: Mapping[str, Any],
        session: Any,
        *,
        replayed: bool,
    ) -> Dict[str, Any]:
        """Bind the API reply and compact provenance into the legacy result; existing keys are untouched.

        A fresh operation also retains a compact API record beside the legacy
        evidence file it annotates (``NNN-api-<stage>.yaml``); the record names
        that legacy file and never its own identity. A replay re-addresses the
        retained evidence without writing a new record or replacing the
        backend's last result.
        """

        provenance = self._api_provenance(state, stage, session, reply, replayed=replayed)
        if not replayed:
            record = {
                "schema": HFSS_API_RECORD_SCHEMA,
                "encoding": native_protocol.ENCODING,
                "stage": stage,
                "execution_id": state.execution_id,
                "legacy_evidence_file": copy.deepcopy(result.get("evidence_file")),
                HFSS_API_REPLY_KEY: copy.deepcopy(dict(reply)),
                HFSS_API_PROVENANCE_KEY: copy.deepcopy(provenance),
                "recorded_at": _utc_now(),
            }
            path = state.run_dir / "backend_evidence" / f"{state.evidence_sequence:03d}-api-{stage}.yaml"
            try:
                payload = native_protocol.document_bytes(record)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                provenance["api_record"] = _hash_regular_file(path, max_bytes=MAX_RUN_REPORT_BYTES)
            except (OSError, TypeError, ValueError, HfssSimirBackendError) as exc:
                # The ledger already holds the reply durably; the record is derived evidence.
                logger.warning("Could not retain the HFSS API record: %s", exc)
                provenance["api_record"] = None
                provenance["api_record_error"] = type(exc).__name__
        result[HFSS_API_REPLY_KEY] = copy.deepcopy(dict(reply))
        result[HFSS_API_PROVENANCE_KEY] = provenance
        detached = _data_copy(result)
        if not replayed:
            self._last_result = detached
        return copy.deepcopy(detached)

    def _execute_generic_stage(
        self,
        request: Any,
        *,
        stage: str,
        run_root: Path,
        allow_launch: bool,
        timeout_seconds: float,
        log: LogFn,
        progress: Any,
    ) -> Dict[str, Any]:
        """Pinned private generic executor; entered only by the backend-owned HFSS API session.

        It runs the proven translation/preflight (``prepare``) or
        license/runner/readback (``solve``) implementation on exactly the
        prepared ``_RunState`` bound to ``request`` and returns the legacy result
        mapping. It never calls the public wrappers, ``simulate_skill``,
        ``design_host.run_registered_or_pinned`` or ``run_compat``. A request
        that names another execution, request identity, run root, stage or
        option set is refused without touching the held state. ``progress`` is
        the facade phase callback passed through by the session.
        """

        phase = progress
        state = self._state
        try:
            bound = (
                state is not None
                and state.generic_request is not None
                and stage in ("prepare", "solve")
                and getattr(request, "execution_id", None) == state.execution_id
                and getattr(request, "identity", None) is not None
                and request.identity() == state.generic_request.identity()
                and Path(run_root).resolve(strict=False) == state.run_dir.resolve(strict=False)
            )
            if bound and stage == "prepare":
                bound = allow_launch is False and float(timeout_seconds) == state.preflight_timeout_seconds
            if bound and stage == "solve":
                bound = allow_launch is state.allow_launch and float(timeout_seconds) == state.solve_timeout_seconds
            if not bound:
                raise HfssSimirBackendError(
                    "prepared_state_mismatch",
                    "The HFSS API command names a prepared run, request, stage or option set that this "
                    "backend does not hold",
                )
        except HfssSimirBackendError as exc:
            logger.warning("HFSS API generic command refused by the private executor: %s", exc)
            _safe_callback(log, f"[hfss_simir] {exc}")
            return self._failure_result(exc, state=None)
        if stage == "prepare":
            return self._prepare_generic_stage(state, request, log, phase)
        return self._solve_generic_stage(state, request, log, phase)

    def _retain_generic_request_record(self, state: _RunState, request: Any) -> None:
        """Create-only record of the frozen generic request beside the run (identities and options only)."""

        path = state.run_dir / "backend_evidence" / HFSS_GENERIC_REQUEST_RECORD
        try:
            payload = native_protocol.document_bytes(request.record())
        except (TypeError, ValueError) as exc:
            raise HfssSimirBackendError("evidence_invalid", f"Generic request record is not YAML data: {exc}") from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as exc:
            raise HfssSimirBackendError(
                "evidence_invalid", f"Generic request record already exists: {path}"
            ) from exc
        state.paths["generic_request_record"] = path
        state.hashes["generic_request_record"] = _hash_regular_file(path, max_bytes=MAX_RUN_REPORT_BYTES)

    @staticmethod
    def _verify_generic_binding(state: _RunState, request: Any) -> None:
        """Solve reuses exactly the prepared request: same bound request, unchanged retained record."""

        path = state.paths.get("generic_request_record")
        expected = state.hashes.get("generic_request_record")
        if (
            state.generic_request is None
            or request.identity() != state.generic_request.identity()
            or not isinstance(path, Path)
            or not isinstance(expected, Mapping)
        ):
            raise HfssSimirBackendError(
                "generic_request_binding_changed",
                "Prepared run is not bound to this generic request; live launch is blocked",
            )
        current = _hash_regular_file(path, max_bytes=MAX_RUN_REPORT_BYTES)
        if any(current[name] != expected.get(name) for name in ("sha256", "size_bytes")):
            raise HfssSimirBackendError(
                "generic_request_binding_changed",
                "Generic request record changed after preflight; live launch is blocked",
            )
        record = _read_yaml_object(path, max_bytes=MAX_RUN_REPORT_BYTES, category="generic_request_binding_changed")
        if record != request.record():
            raise HfssSimirBackendError(
                "generic_request_binding_changed",
                "Generic request record differs from the bound request; live launch is blocked",
            )

    def close_api_session(self, *, wait: bool = False) -> Dict[str, Any]:
        """Explicit close of the backend-owned HFSS API session (mapping of the close reply).

        Each recorded operation is judged only from the release facts bound into
        its reply. Generic runs have no private Job receipt, so even an accepted
        live report whose native release contract verified reports a missing
        owned-process-tree release; unknown operations stay unresolved. Later
        commands are refused until a new backend is constructed.
        """

        with self._lock:
            return self._api().close(wait=wait).to_mapping()

    def report(
        self,
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Return a detached snapshot of the most recent durable evidence (read-only).

        The snapshot carries the HFSS API reply and provenance bound by the last
        fresh operation; it dispatches nothing.
        """

        with self._lock:
            if self._last_result is None:
                return self._failure_result(
                    HfssSimirBackendError("not_executed", "No HFSS SimIR run evidence exists"),
                    state=None,
                )
            _safe_callback(log, "[hfss_simir] Returning hash-bound run evidence.")
            _safe_callback(phase, "HFSS Report", "Evidence snapshot ready.", 1.0)
            return copy.deepcopy(self._last_result)

    def simulate_skill(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Serialize the full request so mutable run state cannot interleave.

        Routing: a top-level ``simir`` mapping carrying ``metadata.canonical_design``
        enters the canonical managed host (``design_host.run_registered_or_pinned``
        -> ``client.run_compat``). Every other request (top-level or nested
        ``simir``, ``simir_path``) is a generic compatibility request: ``model``
        dispatches one prepare command, and only an authorized request then
        dispatches one solve command, each through the backend-owned API session.
        A canonical-marked SimIR reaching the generic route is refused explicitly.
        """

        with self._lock:
            merged_overrides = self.merge_skill_overrides(skill_key, overrides)
            supplied = merged_overrides.get("simir")
            # Route by mapping type and key presence, as the generic binding does: a present
            # (even null or malformed) canonical marker is a canonical request, while a null
            # or non-mapping metadata is not and must never raise out of this public entry.
            supplied_metadata = supplied.get("metadata") if isinstance(supplied, dict) else None
            if isinstance(supplied_metadata, Mapping) and "canonical_design" in supplied_metadata:
                from metaclaw_hfss.runtime import design_host
                self._state = None
                self._last_result = None
                try:
                    options = self._parse_options(merged_overrides)
                    if options["graphical"] or options["allow_mesh_policy_warnings"]:
                        raise ValueError("Canonical design scope requires non-graphical execution with no mesh-warning waiver")
                    _safe_callback(phase, "Verifying HFSS runtime",
                        "Checking the registered Python profile and exact design input before any license checkout or native launch.", 0.0)
                    run_root = self._new_run_dir(uuid.uuid4().hex) / "n"
                    def canonical_log(message):
                        _safe_callback(log, "[hfss_simir] " + message)
                        if message.startswith("Qualified HFSS host started;"):
                            _safe_callback(phase, "Managed HFSS workflow",
                                "The owned host is validating the case and running its gated build, solve, export and cleanup workflow. Native completion is not yet verified.", 0.0)
                    def canonical_progress(event):
                        # Fixed-label diagnostics only. Existing terminal/result admission is unchanged.
                        # This UI reads phase text; 0.0 means no estimated fraction is supplied.
                        if event.get("diagnosticOnly") is True:
                            _safe_callback(phase, event["label"], event["detail"], 0.0)
                    result = design_host.run_registered_or_pinned(supplied, run_root,
                        allow_launch=options["allow_launch"],
                        timeout_seconds=_bounded_number(options["solve_timeout_seconds"], name="timeout_seconds", default=self._default_solve_timeout_seconds, minimum=60, maximum=7200),
                        log=canonical_log, progress=canonical_progress)
                    result = _canonical_control_result(result, allow_launch=options["allow_launch"])
                    self._last_result = copy.deepcopy(result)
                    return result
                except Exception as exc:
                    return self._failure_result(HfssSimirBackendError("canonical_design_failed", str(exc)), state=None)
            prepared = self.model(skill_key, merged_overrides, log, phase)
            if prepared.get("success") is not True:
                return prepared
            state = self._state
            if state is None:  # Defensive invariant; model success must establish state.
                return self._failure_result(
                    HfssSimirBackendError("internal_error", "Prepared run state is missing"),
                    state=None,
                )
            if state.allow_launch is not True:
                return prepared
            solved = self.solve(log, phase)
            if solved.get("success") is not True:
                return solved
            return self.report(log, phase)


__all__ = [
    "HFSS_SIMIR_BACKEND_VERSION",
    "HFSS_SIMIR_RESULT_SCHEMA",
    "HfssSimirBackendError",
    "HfssSimirEngineBackend",
]
