"""Fail-closed execution foundation for Remcom Wireless InSite.

This module intentionally supports only execution of an *existing* Wireless
InSite project XML.  It does not generate project XML, infer solver settings,
or interpret a zero process exit code as proof that a licensed electromagnetic
solve completed.  Its evidence covers the process invocation and files that
were observable after the process stopped.

MetaClaw registers this foundation through an evidence-only engine adapter.
The adapter preserves these limitations instead of upgrading process/file
evidence into license, solver, or scientific-result verification.
"""

from __future__ import annotations

import hashlib
import io
from metaclaw_core import yaml_io
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Mapping, Protocol, Sequence


_INSTALLATION_NAME = re.compile(
    r"^Wireless InSite(?:\s+(?P<version>\d+(?:\.\d+)*))?$",
    re.IGNORECASE,
)
_CANONICAL_EXECUTABLE_PARTS = ("bin", "calc", "wibatch.exe")
_DEFAULT_TIMEOUT_SECONDS = 3_600.0
_MAX_TIMEOUT_SECONDS = 7 * 24 * 60 * 60.0
_DEFAULT_LOG_LIMIT_BYTES = 1_048_576
_MAX_LOG_LIMIT_BYTES = 16 * 1_048_576
_DEFAULT_MAX_INPUT_BYTES = 256 * 1_048_576
_DEFAULT_MAX_PROJECT_FILES = 20_000
_DEFAULT_MAX_PROJECT_BYTES = 2 * 1024 * 1024 * 1024
_DEFAULT_MAX_OUTPUT_FILES = 10_000
_DEFAULT_MAX_TOTAL_OUTPUT_BYTES = 20 * 1024 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
MAX_EXPECTED_OUTPUTS = 256
MAX_EXPECTED_OUTPUT_PATH_CHARS = 512
MAX_EXPECTED_OUTPUT_SEGMENT_CHARS = 255
MAX_EXPECTED_OUTPUTS_TOTAL_CHARS = 32_768
MAX_NATIVE_PATH_CHARS = 240
_WORKSPACE_RANDOM_SUFFIX_CHARS = 8
_MANIFEST_SCHEMA = "metaclaw.remcom-wireless-insite.evidence/v2"
_PREFLIGHT_SCHEMA = "metaclaw.remcom-wireless-insite.preflight/v2"
_CERTIFICATION_SCHEMA = "metaclaw.remcom-wireless-insite.certification/v2"
_WINDOWS_LICENSE_REGISTRY_VALUE = "LicensePath"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_RESERVED_FILE_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }
)

# Pass only environment variables that a native Windows application normally
# needs plus the license reference documented by Wireless InSite.  Values are
# never copied into the evidence manifest.
_ALLOWED_ENVIRONMENT_NAMES = frozenset(
    {
        "APPDATA",
        "COMSPEC",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROGRAMDATA",
        "REMCOMINC_LICENSE_FILE",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "WINDIR",
    }
)


class WirelessInSiteError(RuntimeError):
    """Base exception for Wireless InSite foundation errors."""


class WirelessInSiteNotFoundError(WirelessInSiteError):
    """Raised when no canonical ``wibatch.exe`` can be discovered."""


class WirelessInSiteValidationError(WirelessInSiteError, ValueError):
    """Raised before execution when a request violates the safety contract."""


class WirelessInSiteEvidenceError(WirelessInSiteError):
    """Raised when durable evidence cannot be written after an execution."""


class RunClassification(str, Enum):
    """Observable execution outcomes; none assert solver correctness."""

    COMPLETED_WITH_OUTPUTS = "completed_with_outputs"
    TIMED_OUT = "timed_out"
    NONZERO_EXIT = "nonzero_exit"
    SOLVER_REJECTED = "solver_rejected"
    MISSING_OUTPUT = "missing_output"
    LAUNCH_ERROR = "launch_error"
    INPUT_CHANGED = "input_changed_during_run"
    EVIDENCE_ERROR = "output_evidence_error"


@dataclass(frozen=True)
class WirelessInSiteInstallation:
    """A validated installation discovered from a bounded set of roots."""

    installation_dir: Path
    executable: Path
    version_hint: str | None


@dataclass(frozen=True)
class WirelessInSiteRunRequest:
    """Validated-at-use request for an existing project XML execution.

    ``expected_outputs`` entries are paths relative to the unique ``results``
    directory.  If the tuple is empty, at least one regular result file must be
    observed for ``COMPLETED_WITH_OUTPUTS`` classification.
    """

    project_xml: Path
    output_root: Path
    project_root: Path | None = None
    expected_outputs: tuple[str, ...] = ()
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS
    max_log_bytes_per_stream: int = _DEFAULT_LOG_LIMIT_BYTES
    max_input_bytes: int = _DEFAULT_MAX_INPUT_BYTES
    max_project_files: int = _DEFAULT_MAX_PROJECT_FILES
    max_project_bytes: int = _DEFAULT_MAX_PROJECT_BYTES
    max_output_files: int = _DEFAULT_MAX_OUTPUT_FILES
    max_total_output_bytes: int = _DEFAULT_MAX_TOTAL_OUTPUT_BYTES
    # A native solver process is never launched from a default-constructed
    # request.  Callers must opt in with the literal boolean ``True``.
    allow_launch: bool = False


@dataclass(frozen=True)
class ProcessExecution:
    """Bounded observation returned by a process runner."""

    returncode: int | None
    stdout: bytes = b""
    stderr: bytes = b""
    duration_seconds: float = 0.0
    timed_out: bool = False
    stdout_total_bytes: int | None = None
    stderr_total_bytes: int | None = None
    stdout_truncated: bool = False
    stderr_truncated: bool = False


class ProcessRunner(Protocol):
    """Injectable process boundary used to keep tests solver-independent."""

    def run(
        self,
        argv: tuple[str, ...],
        *,
        cwd: Path,
        timeout_seconds: float,
        environment: Mapping[str, str],
        max_log_bytes_per_stream: int,
        expected_executable_sha256: str,
    ) -> ProcessExecution:
        """Execute one process without invoking a command shell."""


@dataclass(frozen=True)
class OutputEvidence:
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ProjectFileEvidence:
    relative_path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class WirelessInSiteRunResult:
    """Durable process-and-filesystem evidence for one isolated attempt."""

    job_id: str
    classification: RunClassification
    workspace: Path
    results_dir: Path
    command: tuple[str, ...]
    returncode: int | None
    outputs: tuple[OutputEvidence, ...]
    missing_expected_outputs: tuple[str, ...]
    manifest_path: Path
    manifest_sha256_path: Path
    manifest_sha256: str
    stdout_log_path: Path
    stderr_log_path: Path
    duration_seconds: float
    certification: WirelessInSiteCertificationReport | None = None
    project_snapshot_sha256: str | None = None
    project_file_count: int = 0


@dataclass(frozen=True)
class WirelessInSiteDoctorReport:
    """Non-executing installation/readiness inspection."""

    status: str
    executable_discovered: bool
    executable: Path | None
    installation_dir: Path | None
    version_hint: str | None
    license_environment_reference_present: bool
    license_reference_configured: bool = False
    license_reference_sources: tuple[str, ...] = field(default_factory=tuple)
    executable_sha256: str | None = None
    executable_launch_attempted: bool = False
    license_checkout_verified: bool = False
    solve_verified: bool = False
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe report without exposing environment values."""

        return {
            "schema": _PREFLIGHT_SCHEMA,
            "status": self.status,
            "executable_discovered": self.executable_discovered,
            "executable": str(self.executable) if self.executable else None,
            "installation_dir": (
                str(self.installation_dir) if self.installation_dir else None
            ),
            "version_hint": self.version_hint,
            "license_environment_reference_present": (
                self.license_environment_reference_present
            ),
            "license_reference_configured": self.license_reference_configured,
            "license_reference_sources": list(self.license_reference_sources),
            "executable_sha256": self.executable_sha256,
            "executable_launch_attempted": self.executable_launch_attempted,
            "license_checkout_verified": self.license_checkout_verified,
            "solve_verified": self.solve_verified,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True)
class WirelessInSiteCertificationReport:
    """Machine-readable scientific-certification gate state.

    Process/file evidence is useful operational evidence, but it is not a
    license checkout, solver-completion, or result-semantics attestation.  The
    three scientific gates therefore remain independently represented and
    fail closed until a future, version-specific verifier can prove them.
    """

    canonical_executable_bound: bool
    input_installation_version_compatible: bool
    input_hash_bound: bool
    explicit_expected_outputs_declared: bool
    explicit_expected_outputs_observed: bool
    native_process_exit_zero: bool
    license_reference_configured: bool
    license_checkout_verified: bool = False
    electromagnetic_solve_verified: bool = False
    result_semantics_verified: bool = False
    blockers: tuple[str, ...] = field(default_factory=tuple)

    @property
    def certified(self) -> bool:
        return all(
            (
                self.canonical_executable_bound,
                self.input_installation_version_compatible,
                self.input_hash_bound,
                self.explicit_expected_outputs_declared,
                self.explicit_expected_outputs_observed,
                self.native_process_exit_zero,
                self.license_checkout_verified,
                self.electromagnetic_solve_verified,
                self.result_semantics_verified,
            )
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _CERTIFICATION_SCHEMA,
            "status": "certified" if self.certified else "uncertified",
            "certified": self.certified,
            "gates": {
                "canonical_executable_bound": self.canonical_executable_bound,
                "input_installation_version_compatible": (
                    self.input_installation_version_compatible
                ),
                "input_hash_bound": self.input_hash_bound,
                "explicit_expected_outputs_declared": (
                    self.explicit_expected_outputs_declared
                ),
                "explicit_expected_outputs_observed": (
                    self.explicit_expected_outputs_observed
                ),
                "native_process_exit_zero": self.native_process_exit_zero,
                "license_reference_configured": self.license_reference_configured,
                "license_checkout_verified": self.license_checkout_verified,
                "electromagnetic_solve_verified": (self.electromagnetic_solve_verified),
                "result_semantics_verified": self.result_semantics_verified,
            },
            "blocking_reasons": list(self.blockers),
        }


@dataclass(frozen=True)
class WirelessInSitePreflightReport:
    """Non-launching, hash-bound readiness report for one concrete request."""

    status: str
    ready_for_native_execution: bool
    launch_authorized: bool
    input_validated: bool
    canonical_executable_verified: bool
    expected_outputs_declared: bool
    input_version: str | None
    input_installation_version_compatible: bool
    license_reference_configured: bool
    license_reference_sources: tuple[str, ...]
    project_xml: Path | None
    project_xml_sha256: str | None
    executable: Path | None
    executable_sha256: str | None
    output_root: Path | None
    blockers: tuple[str, ...]
    diagnostics: tuple[str, ...]
    certification: WirelessInSiteCertificationReport

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": _PREFLIGHT_SCHEMA,
            "status": self.status,
            "ready_for_native_execution": self.ready_for_native_execution,
            "launch_authorized": self.launch_authorized,
            "input_validated": self.input_validated,
            "canonical_executable_verified": self.canonical_executable_verified,
            "expected_outputs_declared": self.expected_outputs_declared,
            "input_version": self.input_version,
            "input_installation_version_compatible": (
                self.input_installation_version_compatible
            ),
            "license_reference_configured": self.license_reference_configured,
            "license_reference_sources": list(self.license_reference_sources),
            "project_xml": str(self.project_xml) if self.project_xml else None,
            "project_xml_sha256": self.project_xml_sha256,
            "executable": str(self.executable) if self.executable else None,
            "executable_sha256": self.executable_sha256,
            "output_root": str(self.output_root) if self.output_root else None,
            "blocking_reasons": list(self.blockers),
            "diagnostics": list(self.diagnostics),
            "certification": self.certification.to_dict(),
        }


@dataclass(frozen=True)
class WirelessInSiteProjectInspection:
    """Read-only identity and compatibility result for one candidate XML."""

    path: Path
    native_input_valid: bool
    declared_version: str | None
    installation_version_hint: str | None
    input_installation_version_compatible: bool
    size_bytes: int | None
    sha256: str | None
    rejection_code: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "native_input_valid": self.native_input_valid,
            "declared_version": self.declared_version,
            "installation_version_hint": self.installation_version_hint,
            "input_installation_version_compatible": (
                self.input_installation_version_compatible
            ),
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "rejection_code": self.rejection_code,
        }


class _BoundedTailBuffer:
    """Thread-safe enough for one writer; retains only the final byte window."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._data = bytearray()
        self.total_bytes = 0

    def append(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        if self._limit == 0:
            return
        if len(chunk) >= self._limit:
            self._data[:] = chunk[-self._limit :]
            return
        overflow = len(self._data) + len(chunk) - self._limit
        if overflow > 0:
            del self._data[:overflow]
        self._data.extend(chunk)

    @property
    def value(self) -> bytes:
        return bytes(self._data)

    @property
    def truncated(self) -> bool:
        return self.total_bytes > len(self._data)


class SubprocessProcessRunner:
    """Native bounded-log subprocess runner with no shell interpretation."""

    def run(
        self,
        argv: tuple[str, ...],
        *,
        cwd: Path,
        timeout_seconds: float,
        environment: Mapping[str, str],
        max_log_bytes_per_stream: int,
        expected_executable_sha256: str,
    ) -> ProcessExecution:
        started = time.monotonic()
        popen_kwargs: dict[str, object] = {
            "args": list(argv),
            "cwd": str(cwd),
            "env": dict(environment),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "shell": False,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        expected_digest = _validate_expected_sha256(
            expected_executable_sha256,
            label="expected wibatch SHA-256",
        )
        if not argv:
            raise WirelessInSiteValidationError("wibatch command must not be empty")
        try:
            current_digest = _sha256_file(Path(argv[0]))
        except OSError as exc:
            raise WirelessInSiteValidationError(
                "wibatch executable could not be rehashed immediately before launch"
            ) from exc
        if current_digest != expected_digest:
            raise WirelessInSiteValidationError(
                "wibatch executable SHA-256 changed before process creation"
            )

        process = subprocess.Popen(**popen_kwargs)  # type: ignore[arg-type]
        stdout_buffer = _BoundedTailBuffer(max_log_bytes_per_stream)
        stderr_buffer = _BoundedTailBuffer(max_log_bytes_per_stream)

        def drain(stream: io.BufferedReader | None, sink: _BoundedTailBuffer) -> None:
            if stream is None:
                return
            try:
                while True:
                    chunk = stream.read(_READ_CHUNK_BYTES)
                    if not chunk:
                        return
                    sink.append(chunk)
            finally:
                stream.close()

        stdout_thread = threading.Thread(
            target=drain,
            args=(process.stdout, stdout_buffer),
            name="wireless-insite-stdout",
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=drain,
            args=(process.stderr, stderr_buffer),
            name="wireless-insite-stderr",
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        timed_out = False
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_owned_process(process)
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            # Once the process has stopped, its pipe writers should close.  A
            # finite join guards against a malformed injected runner handle.
            stdout_thread.join(timeout=10.0)
            stderr_thread.join(timeout=10.0)

        return ProcessExecution(
            returncode=process.returncode,
            stdout=stdout_buffer.value,
            stderr=stderr_buffer.value,
            duration_seconds=max(0.0, time.monotonic() - started),
            timed_out=timed_out,
            stdout_total_bytes=stdout_buffer.total_bytes,
            stderr_total_bytes=stderr_buffer.total_bytes,
            stdout_truncated=stdout_buffer.truncated,
            stderr_truncated=stderr_buffer.truncated,
        )


def _terminate_owned_process(process: subprocess.Popen[bytes]) -> None:
    """Best-effort termination of the process group created by this module."""

    if process.poll() is not None:
        return
    if os.name == "nt":
        # ``taskkill`` is invoked with a fixed argv array and no shell so the
        # PID cannot be interpreted as command text.  Fall back to the direct
        # process handle if taskkill is unavailable.
        try:
            subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
                check=False,
                timeout=10.0,
            )
        except (OSError, subprocess.SubprocessError):
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            process.kill()


def _default_install_roots(environ: Mapping[str, str]) -> tuple[Path, ...]:
    roots: list[Path] = []
    for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        value = environ.get(name)
        if value:
            roots.append(Path(value) / "Remcom")
    deduplicated: dict[str, Path] = {}
    for root in roots:
        deduplicated.setdefault(os.path.normcase(str(root)), root)
    return tuple(deduplicated.values())


def _version_key(version: str | None) -> tuple[int, ...]:
    if not version:
        return ()
    values = tuple(int(part) for part in version.split("."))
    return values + (0,) * max(0, 8 - len(values))


def _major_minor_version(version: str | None) -> tuple[int, int] | None:
    if not version:
        return None
    try:
        parts = tuple(int(part) for part in version.split("."))
    except ValueError:
        return None
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def _installation_from_executable(executable: Path) -> WirelessInSiteInstallation:
    try:
        requested = Path(executable)
        _reject_path_control_characters(requested, "wibatch executable")
        if not requested.is_absolute():
            raise WirelessInSiteValidationError(
                "wibatch executable path must be absolute"
            )
        if requested.is_symlink():
            raise WirelessInSiteValidationError(
                "wibatch executable must not be a symbolic link"
            )
        resolved = requested.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise WirelessInSiteValidationError(
            f"wibatch executable is not a resolvable file: {executable}"
        ) from exc

    try:
        mode = resolved.stat().st_mode
    except OSError as exc:
        raise WirelessInSiteValidationError(
            f"cannot inspect wibatch executable: {resolved}"
        ) from exc
    if not stat.S_ISREG(mode):
        raise WirelessInSiteValidationError(
            f"wibatch executable is not a regular file: {resolved}"
        )

    actual_tail = tuple(part.casefold() for part in resolved.parts[-3:])
    if actual_tail != _CANONICAL_EXECUTABLE_PARTS:
        raise WirelessInSiteValidationError(
            "wibatch executable must use the canonical "
            "<Wireless InSite>/bin/calc/wibatch.exe layout"
        )
    installation_dir = resolved.parents[2]
    match = _INSTALLATION_NAME.fullmatch(installation_dir.name)
    if match is None:
        raise WirelessInSiteValidationError(
            "canonical wibatch parent directory must be named 'Wireless InSite' "
            "with an optional numeric version"
        )
    return WirelessInSiteInstallation(
        installation_dir=installation_dir,
        executable=resolved,
        version_hint=match.group("version"),
    )


def discover_wireless_insite(
    install_roots: Sequence[Path] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> WirelessInSiteInstallation:
    """Discover the newest canonical installation without recursive scanning.

    Search roots are either explicitly supplied or derived from Windows
    ``ProgramFiles`` variables.  Only a root itself and its immediate child
    installation directories are inspected.  Highest numeric version wins;
    normalized path order deterministically breaks version ties.
    """

    source_environment = os.environ if environ is None else environ
    roots = (
        tuple(Path(root) for root in install_roots)
        if install_roots is not None
        else _default_install_roots(source_environment)
    )
    if not roots:
        raise WirelessInSiteNotFoundError(
            "no Wireless InSite installation roots were configured"
        )

    candidates: dict[str, WirelessInSiteInstallation] = {}
    inspected: list[str] = []
    for root in roots:
        _reject_path_control_characters(root, "installation search root")
        if not root.is_absolute():
            raise WirelessInSiteValidationError(
                f"installation search root must be absolute: {root}"
            )
        try:
            resolved_root = root.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            inspected.append(str(root))
            continue
        if not resolved_root.is_dir() or resolved_root.is_symlink():
            inspected.append(str(resolved_root))
            continue
        inspected.append(str(resolved_root))

        installation_dirs: list[Path] = []
        if _INSTALLATION_NAME.fullmatch(resolved_root.name):
            installation_dirs.append(resolved_root)
        else:
            try:
                children = sorted(
                    resolved_root.iterdir(), key=lambda item: item.name.casefold()
                )
            except OSError:
                continue
            installation_dirs.extend(
                child
                for child in children
                if child.is_dir()
                and not child.is_symlink()
                and _INSTALLATION_NAME.fullmatch(child.name)
            )

        for installation_dir in installation_dirs:
            executable = installation_dir.joinpath(*_CANONICAL_EXECUTABLE_PARTS)
            try:
                installation = _installation_from_executable(executable)
            except WirelessInSiteValidationError:
                continue
            candidates.setdefault(
                os.path.normcase(str(installation.executable)), installation
            )

    if not candidates:
        roots_text = ", ".join(inspected) if inspected else "<none>"
        raise WirelessInSiteNotFoundError(
            f"canonical wibatch.exe was not found under: {roots_text}"
        )

    ordered = sorted(
        candidates.values(), key=lambda item: os.path.normcase(str(item.executable))
    )
    ordered.sort(key=lambda item: _version_key(item.version_hint), reverse=True)
    return ordered[0]


def _windows_registry_license_reference_present(version_hint: str | None) -> bool:
    """Return only whether the per-user GUI license path is configured.

    The registry value itself may contain a private server or file path and is
    intentionally never returned or logged.  This is configuration evidence,
    not a license checkout.  Registry inspection is best-effort and never
    launches a Remcom executable.
    """

    if os.name != "nt":
        return False
    try:
        import winreg  # type: ignore[import-not-found]

        version_parts = (version_hint or "4.0").split(".")
        version_key = ".".join(version_parts[:2]) if version_parts else "4.0"
        registry_path = rf"Software\Remcom\InSite\{version_key}\Licensing Options"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, registry_path) as key:
            value, _kind = winreg.QueryValueEx(key, _WINDOWS_LICENSE_REGISTRY_VALUE)
        return bool(str(value).strip())
    except (ImportError, OSError, ValueError):
        return False


def _license_reference_sources(
    environ: Mapping[str, str],
    *,
    version_hint: str | None,
    inspect_windows_registry: bool,
) -> tuple[str, ...]:
    sources: list[str] = []
    if str(environ.get("REMCOMINC_LICENSE_FILE", "")).strip():
        sources.append("environment:REMCOMINC_LICENSE_FILE")
    if inspect_windows_registry and _windows_registry_license_reference_present(
        version_hint
    ):
        sources.append("windows_registry:LicensePath")
    return tuple(sources)


def doctor_wireless_insite(
    install_roots: Sequence[Path] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    inspect_windows_registry: bool | None = None,
) -> WirelessInSiteDoctorReport:
    """Inspect discovery and license-reference presence without execution."""

    source_environment = os.environ if environ is None else environ
    has_environment_license_reference = bool(
        str(source_environment.get("REMCOMINC_LICENSE_FILE", "")).strip()
    )
    inspect_registry = (
        environ is None
        if inspect_windows_registry is None
        else bool(inspect_windows_registry)
    )
    try:
        installation = discover_wireless_insite(
            install_roots, environ=source_environment
        )
    except WirelessInSiteError as exc:
        return WirelessInSiteDoctorReport(
            status="unavailable",
            executable_discovered=False,
            executable=None,
            installation_dir=None,
            version_hint=None,
            license_environment_reference_present=has_environment_license_reference,
            license_reference_configured=has_environment_license_reference,
            license_reference_sources=(
                ("environment:REMCOMINC_LICENSE_FILE",)
                if has_environment_license_reference
                else ()
            ),
            diagnostics=(
                str(exc),
                "No executable was launched and no license checkout was attempted.",
            ),
        )

    sources = _license_reference_sources(
        source_environment,
        version_hint=installation.version_hint,
        inspect_windows_registry=inspect_registry,
    )
    try:
        executable_sha256 = _sha256_file(installation.executable)
    except OSError:
        executable_sha256 = None
    return WirelessInSiteDoctorReport(
        status="executable_discovered",
        executable_discovered=True,
        executable=installation.executable,
        installation_dir=installation.installation_dir,
        version_hint=installation.version_hint,
        license_environment_reference_present=has_environment_license_reference,
        license_reference_configured=bool(sources),
        license_reference_sources=sources,
        executable_sha256=executable_sha256,
        diagnostics=(
            "Version is inferred only from the installation directory name.",
            "License-reference configuration does not verify a checkout.",
            "Executable discovery does not verify license availability or a solve.",
        ),
    )


def _validate_number(name: str, value: object, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WirelessInSiteValidationError(f"{name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric) or not minimum <= numeric <= maximum:
        raise WirelessInSiteValidationError(
            f"{name} must be finite and between {minimum} and {maximum}"
        )
    return numeric


def _validate_positive_integer(name: str, value: object, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WirelessInSiteValidationError(f"{name} must be an integer")
    if value < 1 or value > maximum:
        raise WirelessInSiteValidationError(f"{name} must be between 1 and {maximum}")
    return value


def _reject_path_control_characters(path: Path, label: str) -> None:
    value = os.fspath(path)
    if any(ord(character) < 32 for character in value):
        raise WirelessInSiteValidationError(
            f"{label} path must not contain control characters"
        )


def _validate_existing_absolute_file(path: Path, *, suffix: str, label: str) -> Path:
    try:
        requested = Path(path)
        _reject_path_control_characters(requested, label)
    except (TypeError, ValueError) as exc:
        raise WirelessInSiteValidationError(f"invalid {label} path") from exc
    if not requested.is_absolute():
        raise WirelessInSiteValidationError(f"{label} path must be absolute")
    if requested.is_symlink():
        raise WirelessInSiteValidationError(f"{label} must not be a symbolic link")
    try:
        resolved = requested.resolve(strict=True)
        mode = resolved.stat().st_mode
    except (OSError, RuntimeError, ValueError) as exc:
        raise WirelessInSiteValidationError(
            f"{label} is not a resolvable regular file: {requested}"
        ) from exc
    if not stat.S_ISREG(mode):
        raise WirelessInSiteValidationError(f"{label} is not a regular file")
    if resolved.suffix.casefold() != suffix.casefold():
        raise WirelessInSiteValidationError(f"{label} must have the {suffix} extension")
    return resolved


def _validate_output_root(path: Path) -> Path:
    try:
        requested = Path(path)
        _reject_path_control_characters(requested, "output_root")
    except (TypeError, ValueError) as exc:
        raise WirelessInSiteValidationError("invalid output_root path") from exc
    if not requested.is_absolute():
        raise WirelessInSiteValidationError("output_root path must be absolute")
    if requested.is_symlink():
        raise WirelessInSiteValidationError("output_root must not be a symbolic link")
    try:
        resolved = requested.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise WirelessInSiteValidationError(
            f"output_root must already exist: {requested}"
        ) from exc
    if not resolved.is_dir():
        raise WirelessInSiteValidationError("output_root must be a directory")
    return resolved


def _validate_project_root(path: Path, project_xml: Path) -> tuple[Path, Path]:
    try:
        requested = Path(path)
        _reject_path_control_characters(requested, "project_root")
    except (TypeError, ValueError) as exc:
        raise WirelessInSiteValidationError("invalid project_root path") from exc
    if not requested.is_absolute():
        raise WirelessInSiteValidationError("project_root path must be absolute")
    if requested.is_symlink():
        raise WirelessInSiteValidationError("project_root must not be a symbolic link")
    try:
        resolved = requested.resolve(strict=True)
        root_stat = resolved.stat(follow_symlinks=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise WirelessInSiteValidationError(
            f"project_root is not a resolvable directory: {requested}"
        ) from exc
    if not resolved.is_dir() or bool(
        getattr(root_stat, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    ):
        raise WirelessInSiteValidationError(
            "project_root must be a regular directory, not a reparse point"
        )
    try:
        relative_xml = project_xml.relative_to(resolved)
    except ValueError as exc:
        raise WirelessInSiteValidationError(
            "project_xml must be contained by project_root"
        ) from exc
    if not relative_xml.parts:
        raise WirelessInSiteValidationError("project_xml relative path is invalid")
    return resolved, relative_xml


def _validate_relative_output_path(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WirelessInSiteValidationError(
            "expected output paths must be non-empty strings"
        )
    if any(ord(character) < 32 for character in value):
        raise WirelessInSiteValidationError(
            "expected output paths must not contain control characters"
        )
    if len(value) > MAX_EXPECTED_OUTPUT_PATH_CHARS:
        raise WirelessInSiteValidationError(
            "expected output path exceeds MAX_EXPECTED_OUTPUT_PATH_CHARS "
            f"({len(value)} > {MAX_EXPECTED_OUTPUT_PATH_CHARS})"
        )
    windows_path = PureWindowsPath(value)
    posix_path = PurePosixPath(value)
    if windows_path.is_absolute() or windows_path.drive or posix_path.is_absolute():
        raise WirelessInSiteValidationError(
            f"expected output path must be relative: {value}"
        )
    normalized = value.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise WirelessInSiteValidationError(
            f"expected output path contains an unsafe segment: {value}"
        )
    if any(any(character in part for character in ':*?"<>|') for part in parts):
        raise WirelessInSiteValidationError(
            f"expected output path contains a reserved character: {value}"
        )
    for part in parts:
        if len(part) > MAX_EXPECTED_OUTPUT_SEGMENT_CHARS:
            raise WirelessInSiteValidationError(
                "expected output path segment exceeds "
                "MAX_EXPECTED_OUTPUT_SEGMENT_CHARS "
                f"({len(part)} > {MAX_EXPECTED_OUTPUT_SEGMENT_CHARS})"
            )
        if part != part.strip() or part.endswith("."):
            raise WirelessInSiteValidationError(
                f"expected output path has a non-portable segment: {value}"
            )
        device_stem = part.split(".", 1)[0].upper()
        if device_stem in _WINDOWS_RESERVED_FILE_NAMES:
            raise WirelessInSiteValidationError(
                f"expected output path uses a reserved device name: {value}"
            )
    return "/".join(parts)


def _validate_project_xml(project_xml: Path, max_input_bytes: int) -> str:
    size = project_xml.stat().st_size
    if size < 1:
        raise WirelessInSiteValidationError("project XML must not be empty")
    if size > max_input_bytes:
        raise WirelessInSiteValidationError(
            f"project XML exceeds max_input_bytes ({size} > {max_input_bytes})"
        )

    # Wireless InSite calls this format XML, but its native API element names
    # contain double colons (for example ``remcom::rxapi::Job``), which are not
    # accepted by standards-compliant XML parsers.  Validate the vendor
    # envelope without interpreting entities or normalizing the content.
    header_limit = min(size, 64 * 1024)
    with project_xml.open("rb") as stream:
        header = stream.read(header_limit)
        tail_start = max(0, size - 64 * 1024)
        stream.seek(tail_start)
        tail = stream.read()
        stream.seek(0)
        carry = b""
        offset = 0
        doctype_offsets: set[int] = set()
        while True:
            chunk = stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            if b"\x00" in chunk or any(
                byte < 32 and byte not in (9, 10, 13) for byte in chunk
            ):
                raise WirelessInSiteValidationError(
                    "project XML contains forbidden control bytes"
                )
            scan = carry + chunk
            scan_upper = scan.upper()
            base_offset = offset - len(carry)
            cursor = 0
            while True:
                index = scan_upper.find(b"<!DOCTYPE", cursor)
                if index < 0:
                    break
                doctype_offsets.add(base_offset + index)
                cursor = index + 1
            if b"<!ENTITY" in scan_upper:
                raise WirelessInSiteValidationError(
                    "project XML must not declare entities or external identifiers"
                )
            carry = scan[-32:]
            offset += len(chunk)
    upper_header = header.upper()
    if (
        b"<!ENTITY" in upper_header
        or b" SYSTEM " in upper_header
        or b" PUBLIC " in upper_header
    ):
        raise WirelessInSiteValidationError(
            "project XML must not declare entities or external identifiers"
        )
    doctype_matches = re.findall(rb"<!DOCTYPE\s+[^>]+>", header, flags=re.IGNORECASE)
    if len(doctype_matches) != 1 or not re.fullmatch(
        rb"<!DOCTYPE\s+InSite\s*>", doctype_matches[0], flags=re.IGNORECASE
    ):
        raise WirelessInSiteValidationError(
            "project XML must contain exactly the native '<!DOCTYPE InSite>' declaration"
        )
    if len(doctype_offsets) != 1:
        raise WirelessInSiteValidationError(
            "project XML must contain exactly one DOCTYPE declaration"
        )
    root_match = re.search(rb"<InSite(?:\s|>)", header, flags=re.IGNORECASE)
    if root_match is None or header.find(doctype_matches[0]) > root_match.start():
        raise WirelessInSiteValidationError(
            "project XML must contain the native InSite root after its DOCTYPE"
        )
    if re.search(rb"</InSite\s*>", tail, flags=re.IGNORECASE) is None:
        raise WirelessInSiteValidationError(
            "project XML does not contain a closing InSite root element"
        )
    version_match = re.search(
        rb'<InSite\b[^>]*\bversion\s*=\s*"([0-9]+(?:\.[0-9]+)+)"',
        header,
        flags=re.IGNORECASE,
    )
    if version_match is None:
        raise WirelessInSiteValidationError(
            "project XML must declare a numeric InSite version"
        )
    return version_match.group(1).decode("ascii")


@dataclass(frozen=True)
class _ValidatedRequest:
    project_xml: Path
    project_version: str
    project_root: Path
    project_xml_relative: Path
    output_root: Path
    expected_outputs: tuple[str, ...]
    timeout_seconds: float
    max_log_bytes_per_stream: int
    max_input_bytes: int
    max_project_files: int
    max_project_bytes: int
    max_output_files: int
    max_total_output_bytes: int


def _expected_output_path_budget(output_root: Path) -> int:
    """Return the relative-path budget for the future native results tree."""

    workspace_name_chars = (
        len("wireless-insite-") + 32 + 1 + _WORKSPACE_RANDOM_SUFFIX_CHARS
    )
    absolute_prefix_chars = (
        len(str(output_root))
        + 1
        + workspace_name_chars
        + len(os.sep + "results" + os.sep)
    )
    return min(
        MAX_EXPECTED_OUTPUT_PATH_CHARS,
        MAX_NATIVE_PATH_CHARS - absolute_prefix_chars,
    )


def _validate_request(request: WirelessInSiteRunRequest) -> _ValidatedRequest:
    if not isinstance(request, WirelessInSiteRunRequest):
        raise WirelessInSiteValidationError(
            "request must be a WirelessInSiteRunRequest"
        )
    max_input_bytes = _validate_positive_integer(
        "max_input_bytes", request.max_input_bytes, 2 * 1024 * 1024 * 1024
    )
    project_xml = _validate_existing_absolute_file(
        request.project_xml, suffix=".xml", label="project_xml"
    )
    project_version = _validate_project_xml(project_xml, max_input_bytes)
    project_root, project_xml_relative = _validate_project_root(
        request.project_root
        if request.project_root is not None
        else project_xml.parent,
        project_xml,
    )
    output_root = _validate_output_root(request.output_root)
    try:
        output_root.relative_to(project_root)
    except ValueError:
        pass
    else:
        raise WirelessInSiteValidationError(
            "output_root must not be inside project_root"
        )
    timeout_seconds = _validate_number(
        "timeout_seconds", request.timeout_seconds, 0.001, _MAX_TIMEOUT_SECONDS
    )
    max_log_bytes = _validate_positive_integer(
        "max_log_bytes_per_stream",
        request.max_log_bytes_per_stream,
        _MAX_LOG_LIMIT_BYTES,
    )
    max_output_files = _validate_positive_integer(
        "max_output_files", request.max_output_files, 1_000_000
    )
    max_total_output_bytes = _validate_positive_integer(
        "max_total_output_bytes",
        request.max_total_output_bytes,
        10 * 1024 * 1024 * 1024 * 1024,
    )
    max_project_files = _validate_positive_integer(
        "max_project_files", request.max_project_files, 1_000_000
    )
    max_project_bytes = _validate_positive_integer(
        "max_project_bytes",
        request.max_project_bytes,
        10 * 1024 * 1024 * 1024 * 1024,
    )
    if not isinstance(request.expected_outputs, (list, tuple)):
        raise WirelessInSiteValidationError(
            "expected_outputs must be a list or tuple of relative paths"
        )
    if len(request.expected_outputs) > MAX_EXPECTED_OUTPUTS:
        raise WirelessInSiteValidationError(
            "expected_outputs exceeds MAX_EXPECTED_OUTPUTS "
            f"({len(request.expected_outputs)} > {MAX_EXPECTED_OUTPUTS})"
        )
    total_expected_chars = sum(
        len(value) if isinstance(value, str) else 0
        for value in request.expected_outputs
    )
    if total_expected_chars > MAX_EXPECTED_OUTPUTS_TOTAL_CHARS:
        raise WirelessInSiteValidationError(
            "expected_outputs exceeds MAX_EXPECTED_OUTPUTS_TOTAL_CHARS "
            f"({total_expected_chars} > {MAX_EXPECTED_OUTPUTS_TOTAL_CHARS})"
        )
    expected = tuple(
        _validate_relative_output_path(value) for value in request.expected_outputs
    )
    native_relative_budget = _expected_output_path_budget(output_root)
    if native_relative_budget < 1:
        raise WirelessInSiteValidationError(
            "output_root leaves no native Wireless InSite result path budget"
        )
    over_budget = [path for path in expected if len(path) > native_relative_budget]
    if over_budget:
        raise WirelessInSiteValidationError(
            "expected output path exceeds the native absolute path budget "
            f"({len(over_budget[0])} > {native_relative_budget})"
        )
    if len(expected) != len(set(path.casefold() for path in expected)):
        raise WirelessInSiteValidationError(
            "expected_outputs must not contain duplicate paths"
        )
    return _ValidatedRequest(
        project_xml=project_xml,
        project_version=project_version,
        project_root=project_root,
        project_xml_relative=project_xml_relative,
        output_root=output_root,
        expected_outputs=expected,
        timeout_seconds=timeout_seconds,
        max_log_bytes_per_stream=max_log_bytes,
        max_input_bytes=max_input_bytes,
        max_project_files=max_project_files,
        max_project_bytes=max_project_bytes,
        max_output_files=max_output_files,
        max_total_output_bytes=max_total_output_bytes,
    )


def build_wibatch_command(
    executable: Path,
    project_xml: Path,
    output_dir: Path,
) -> tuple[str, ...]:
    """Build the documented fixed argv vector; no command shell is involved."""

    installation = _installation_from_executable(executable)
    project = _validate_existing_absolute_file(
        project_xml, suffix=".xml", label="project_xml"
    )
    output = _validate_output_root(output_dir)
    return (
        str(installation.executable),
        "-file",
        str(project),
        "-outdir",
        str(output),
    )


def build_subprocess_environment(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a minimal environment, omitting unrelated application secrets."""

    source = os.environ if environ is None else environ
    allowed = {name.casefold() for name in _ALLOWED_ENVIRONMENT_NAMES}
    sanitized: dict[str, str] = {}
    for raw_name, raw_value in source.items():
        name = str(raw_name)
        value = str(raw_value)
        if name.casefold() not in allowed:
            continue
        if "\x00" in name or "\x00" in value or "=" in name:
            raise WirelessInSiteValidationError(
                f"invalid subprocess environment entry: {name!r}"
            )
        sanitized[name] = value
    return sanitized


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_expected_sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
        raise WirelessInSiteValidationError(
            f"{label} must be a lowercase 64-character hexadecimal digest"
        )
    return value


def inspect_wireless_insite_project(
    project_xml: Path,
    *,
    installation_version_hint: str | None,
    max_input_bytes: int = _DEFAULT_MAX_INPUT_BYTES,
) -> WirelessInSiteProjectInspection:
    """Inspect one candidate without creating a workspace or launching Remcom."""

    candidate = Path(project_xml)
    try:
        resolved = _validate_existing_absolute_file(
            candidate,
            suffix=".xml",
            label="project_xml",
        )
        declared_version = _validate_project_xml(resolved, max_input_bytes)
        stat_before = resolved.stat(follow_symlinks=False)
        digest = _sha256_file(resolved)
        stat_after = resolved.stat(follow_symlinks=False)
        if (
            stat_before.st_size != stat_after.st_size
            or stat_before.st_mtime_ns != stat_after.st_mtime_ns
        ):
            raise WirelessInSiteValidationError(
                "project XML changed during read-only inspection"
            )
        size = stat_after.st_size
    except (OSError, WirelessInSiteValidationError, TypeError, ValueError):
        return WirelessInSiteProjectInspection(
            path=candidate,
            native_input_valid=False,
            declared_version=None,
            installation_version_hint=installation_version_hint,
            input_installation_version_compatible=False,
            size_bytes=None,
            sha256=None,
            rejection_code="not_native_insite_input",
        )

    compatible = bool(
        _major_minor_version(declared_version) is not None
        and _major_minor_version(declared_version)
        == _major_minor_version(installation_version_hint)
    )
    return WirelessInSiteProjectInspection(
        path=resolved,
        native_input_valid=True,
        declared_version=declared_version,
        installation_version_hint=installation_version_hint,
        input_installation_version_compatible=compatible,
        size_bytes=size,
        sha256=digest,
        rejection_code=None if compatible else "input_installation_version_mismatch",
    )


def _snapshot_project_tree(
    source_root: Path,
    destination_root: Path,
    *,
    max_files: int,
    max_bytes: int,
) -> tuple[ProjectFileEvidence, ...]:
    """Copy and hash a complete project tree without following links."""

    records: list[ProjectFileEvidence] = []
    total_bytes = 0
    visited_entries = 0
    max_entries = max(1_024, max_files * 4)
    pending: list[tuple[Path, Path]] = [(source_root, destination_root)]
    while pending:
        source_directory, destination_directory = pending.pop()
        destination_directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        entries: list[os.DirEntry[str]] = []
        with os.scandir(source_directory) as scan:
            for entry in scan:
                entries.append(entry)
                visited_entries += 1
                if visited_entries > max_entries:
                    raise WirelessInSiteValidationError(
                        f"project entry count exceeds bounded traversal ({max_entries})"
                    )
        entries.sort(key=lambda entry: entry.name.casefold())
        child_directories: list[tuple[Path, Path]] = []
        for entry in entries:
            source_path = Path(entry.path)
            destination_path = destination_directory / entry.name
            entry_stat = entry.stat(follow_symlinks=False)
            is_reparse_point = bool(
                getattr(entry_stat, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            )
            relative_path = source_path.relative_to(source_root)
            if entry.is_symlink() or is_reparse_point:
                raise WirelessInSiteValidationError(
                    f"project contains a link or reparse point: {relative_path}"
                )
            if entry.is_dir(follow_symlinks=False):
                child_directories.append((source_path, destination_path))
                continue
            if not entry.is_file(follow_symlinks=False):
                raise WirelessInSiteValidationError(
                    f"project contains a special file: {relative_path}"
                )
            if len(records) >= max_files:
                raise WirelessInSiteValidationError(
                    f"project file count exceeds max_project_files ({max_files})"
                )
            total_bytes += entry_stat.st_size
            if total_bytes > max_bytes:
                raise WirelessInSiteValidationError(
                    "project bytes exceed max_project_bytes "
                    f"({total_bytes} > {max_bytes})"
                )
            source_hash_before = _sha256_file(source_path)
            shutil.copyfile(source_path, destination_path)
            source_hash_after = _sha256_file(source_path)
            destination_hash = _sha256_file(destination_path)
            source_stat_after = source_path.stat(follow_symlinks=False)
            if (
                source_hash_before != source_hash_after
                or source_hash_before != destination_hash
                or source_stat_after.st_size != entry_stat.st_size
                or source_stat_after.st_mtime_ns != entry_stat.st_mtime_ns
            ):
                raise WirelessInSiteValidationError(
                    f"project file changed while staging: {relative_path}"
                )
            try:
                destination_path.chmod(stat.S_IREAD)
            except OSError as exc:
                raise WirelessInSiteValidationError(
                    f"staged project file could not be made read-only: {relative_path}"
                ) from exc
            records.append(
                ProjectFileEvidence(
                    relative_path=relative_path.as_posix(),
                    size_bytes=entry_stat.st_size,
                    sha256=destination_hash,
                )
            )
        pending.extend(reversed(child_directories))
    records.sort(key=lambda record: record.relative_path.casefold())
    return tuple(records)


def _collect_project_snapshot_evidence(
    root: Path,
    *,
    max_files: int,
    max_bytes: int,
) -> tuple[ProjectFileEvidence, ...]:
    """Re-hash a staged project tree to detect solver-side input mutation."""

    output_records = _collect_output_evidence(
        root,
        max_files=max_files,
        max_total_bytes=max_bytes,
    )
    records = [
        ProjectFileEvidence(item.relative_path, item.size_bytes, item.sha256)
        for item in output_records
    ]
    records.sort(key=lambda record: record.relative_path.casefold())
    return tuple(records)


def _project_snapshot_digest(records: tuple[ProjectFileEvidence, ...]) -> str:
    payload = yaml_io.dumps([
            {
                "relative_path": item.relative_path,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
            }
            for item in records
        ], sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _make_certification_report(
    *,
    canonical_executable_bound: bool,
    input_installation_version_compatible: bool,
    input_hash_bound: bool,
    explicit_expected_outputs_declared: bool,
    explicit_expected_outputs_observed: bool,
    native_process_exit_zero: bool,
    license_reference_configured: bool,
) -> WirelessInSiteCertificationReport:
    gates = (
        (canonical_executable_bound, "canonical_executable_not_hash_bound"),
        (
            input_installation_version_compatible,
            "input_installation_version_mismatch",
        ),
        (input_hash_bound, "input_not_hash_bound"),
        (
            explicit_expected_outputs_declared,
            "explicit_expected_outputs_not_declared",
        ),
        (
            explicit_expected_outputs_observed,
            "explicit_expected_outputs_not_observed",
        ),
        (native_process_exit_zero, "native_zero_exit_not_observed"),
        (license_reference_configured, "license_reference_not_configured"),
        (False, "license_checkout_not_verified"),
        (False, "electromagnetic_solve_not_verified"),
        (False, "result_semantics_not_verified"),
    )
    return WirelessInSiteCertificationReport(
        canonical_executable_bound=canonical_executable_bound,
        input_installation_version_compatible=(input_installation_version_compatible),
        input_hash_bound=input_hash_bound,
        explicit_expected_outputs_declared=explicit_expected_outputs_declared,
        explicit_expected_outputs_observed=explicit_expected_outputs_observed,
        native_process_exit_zero=native_process_exit_zero,
        license_reference_configured=license_reference_configured,
        blockers=tuple(code for passed, code in gates if not passed),
    )


def preflight_wireless_insite(
    request: WirelessInSiteRunRequest,
    *,
    executable: Path | None = None,
    install_roots: Sequence[Path] | None = None,
    environ: Mapping[str, str] | None = None,
    inspect_windows_registry: bool | None = None,
) -> WirelessInSitePreflightReport:
    """Validate and hash-bind one request without launching any executable.

    A passing report authorizes only the process boundary.  It deliberately
    does not certify license checkout, solver completion, or output semantics.
    """

    source_environment = os.environ if environ is None else environ
    inspect_registry = (
        environ is None
        if inspect_windows_registry is None
        else bool(inspect_windows_registry)
    )
    blockers: list[str] = []
    diagnostics: list[str] = []
    validated: _ValidatedRequest | None = None
    installation: WirelessInSiteInstallation | None = None
    project_hash: str | None = None
    executable_hash: str | None = None

    try:
        validated = _validate_request(request)
        project_hash = _sha256_file(validated.project_xml)
    except (OSError, WirelessInSiteError, TypeError, ValueError) as exc:
        blockers.append("input_validation_failed")
        diagnostics.append(f"{type(exc).__name__}: {exc}")

    try:
        installation = (
            _installation_from_executable(Path(executable))
            if executable is not None
            else discover_wireless_insite(install_roots, environ=source_environment)
        )
        executable_hash = _sha256_file(installation.executable)
    except (OSError, WirelessInSiteError, TypeError, ValueError) as exc:
        blockers.append("canonical_executable_unavailable")
        diagnostics.append(f"{type(exc).__name__}: {exc}")

    sources = _license_reference_sources(
        source_environment,
        version_hint=installation.version_hint if installation else None,
        inspect_windows_registry=inspect_registry,
    )
    launch_authorized = isinstance(request, WirelessInSiteRunRequest) and (
        request.allow_launch is True
    )
    expected_outputs_declared = bool(
        validated is not None and validated.expected_outputs
    )
    input_validated = validated is not None and project_hash is not None
    executable_verified = installation is not None and executable_hash is not None
    version_compatible = bool(
        validated is not None
        and installation is not None
        and _major_minor_version(validated.project_version)
        == _major_minor_version(installation.version_hint)
        and _major_minor_version(validated.project_version) is not None
    )
    if not launch_authorized:
        blockers.append("explicit_launch_authorization_required")
    if not expected_outputs_declared:
        blockers.append("explicit_expected_outputs_required")
    if not sources:
        blockers.append("license_reference_not_configured")
    if not version_compatible:
        blockers.append("input_installation_version_mismatch")

    ready = all(
        (
            input_validated,
            executable_verified,
            launch_authorized,
            expected_outputs_declared,
            bool(sources),
            version_compatible,
        )
    )
    certification = _make_certification_report(
        canonical_executable_bound=executable_verified,
        input_installation_version_compatible=version_compatible,
        # The concrete tree is hash-bound only after it has been copied into
        # an isolated workspace.  Preflight hashes the selected XML but does
        # not pretend the complete project snapshot already exists.
        input_hash_bound=False,
        explicit_expected_outputs_declared=expected_outputs_declared,
        explicit_expected_outputs_observed=False,
        native_process_exit_zero=False,
        license_reference_configured=bool(sources),
    )
    diagnostics.extend(
        (
            "No executable was launched by preflight.",
            "A configured license reference is not evidence of checkout.",
            "Wireless InSite XML schema and scientific result semantics remain unverified.",
        )
    )
    return WirelessInSitePreflightReport(
        status="ready_for_native_execution" if ready else "blocked",
        ready_for_native_execution=ready,
        launch_authorized=launch_authorized,
        input_validated=input_validated,
        canonical_executable_verified=executable_verified,
        expected_outputs_declared=expected_outputs_declared,
        input_version=validated.project_version if validated else None,
        input_installation_version_compatible=version_compatible,
        license_reference_configured=bool(sources),
        license_reference_sources=sources,
        project_xml=validated.project_xml if validated else None,
        project_xml_sha256=project_hash,
        executable=installation.executable if installation else None,
        executable_sha256=executable_hash,
        output_root=validated.output_root if validated else None,
        blockers=tuple(dict.fromkeys(blockers)),
        diagnostics=tuple(diagnostics),
        certification=certification,
    )


def _tail_bytes(value: bytes, limit: int) -> tuple[bytes, int, bool]:
    raw = bytes(value)
    total = len(raw)
    if total <= limit:
        return raw, total, False
    return raw[-limit:], total, True


def _normalize_process_execution(
    execution: ProcessExecution, limit: int
) -> ProcessExecution:
    if execution.returncode is not None and (
        isinstance(execution.returncode, bool)
        or not isinstance(execution.returncode, int)
    ):
        raise WirelessInSiteValidationError(
            "process runner returncode must be an integer or None"
        )
    try:
        duration = float(execution.duration_seconds)
    except (TypeError, ValueError) as exc:
        raise WirelessInSiteValidationError(
            "process runner duration must be numeric"
        ) from exc
    if not math.isfinite(duration) or duration < 0:
        raise WirelessInSiteValidationError(
            "process runner duration must be finite and non-negative"
        )
    if not isinstance(execution.stdout, bytes) or not isinstance(
        execution.stderr, bytes
    ):
        raise WirelessInSiteValidationError(
            "process runner stdout and stderr must be bytes"
        )
    stdout, observed_stdout_total, stdout_cut = _tail_bytes(execution.stdout, limit)
    stderr, observed_stderr_total, stderr_cut = _tail_bytes(execution.stderr, limit)
    stdout_total = max(execution.stdout_total_bytes or 0, observed_stdout_total)
    stderr_total = max(execution.stderr_total_bytes or 0, observed_stderr_total)
    return ProcessExecution(
        returncode=execution.returncode,
        stdout=stdout,
        stderr=stderr,
        duration_seconds=duration,
        timed_out=bool(execution.timed_out),
        stdout_total_bytes=stdout_total,
        stderr_total_bytes=stderr_total,
        stdout_truncated=(
            execution.stdout_truncated or stdout_cut or stdout_total > len(stdout)
        ),
        stderr_truncated=(
            execution.stderr_truncated or stderr_cut or stderr_total > len(stderr)
        ),
    )


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _collect_output_evidence(
    results_dir: Path,
    *,
    max_files: int,
    max_total_bytes: int,
) -> tuple[OutputEvidence, ...]:
    records: list[OutputEvidence] = []
    total_bytes = 0
    # Bound directory traversal as well as retained evidence.  Sorting one
    # directory at a time gives deterministic output without materializing the
    # entire result tree in memory.
    max_entries = max(1_024, max_files * 4)
    visited_entries = 0
    pending_directories = [results_dir]
    while pending_directories:
        directory = pending_directories.pop()
        entries: list[os.DirEntry[str]] = []
        with os.scandir(directory) as scan:
            for entry in scan:
                entries.append(entry)
                visited_entries += 1
                if visited_entries > max_entries:
                    raise WirelessInSiteEvidenceError(
                        f"result entry count exceeds bounded traversal ({max_entries})"
                    )
        entries.sort(key=lambda entry: entry.name.casefold())
        child_directories: list[Path] = []
        for entry in entries:
            path = Path(entry.path)
            entry_stat = entry.stat(follow_symlinks=False)
            is_reparse_point = bool(
                getattr(entry_stat, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            )
            if entry.is_symlink() or is_reparse_point:
                raise WirelessInSiteEvidenceError(
                    "result contains a link or reparse point: "
                    f"{path.relative_to(results_dir)}"
                )
            if entry.is_dir(follow_symlinks=False):
                child_directories.append(path)
                continue
            if not entry.is_file(follow_symlinks=False):
                raise WirelessInSiteEvidenceError(
                    f"result contains a special file: {path.relative_to(results_dir)}"
                )
            if len(records) >= max_files:
                raise WirelessInSiteEvidenceError(
                    f"result file count exceeds max_output_files ({max_files})"
                )
            size = entry_stat.st_size
            total_bytes += size
            if total_bytes > max_total_bytes:
                raise WirelessInSiteEvidenceError(
                    "result bytes exceed max_total_output_bytes "
                    f"({total_bytes} > {max_total_bytes})"
                )
            digest = _sha256_file(path)
            after_stat = path.stat(follow_symlinks=False)
            if (
                after_stat.st_size != entry_stat.st_size
                or after_stat.st_mtime_ns != entry_stat.st_mtime_ns
            ):
                raise WirelessInSiteEvidenceError(
                    f"result changed while hashing: {path.relative_to(results_dir)}"
                )
            relative = path.relative_to(results_dir).as_posix()
            records.append(
                OutputEvidence(
                    relative_path=relative,
                    size_bytes=size,
                    sha256=digest,
                )
            )
        # Stack reversal preserves ascending depth-first traversal.
        pending_directories.extend(reversed(child_directories))
    return tuple(records)


def _missing_expected_outputs(
    outputs: tuple[OutputEvidence, ...], expected: tuple[str, ...]
) -> tuple[str, ...]:
    # Keep zero-byte files in the evidence manifest, but do not let an empty
    # placeholder promote a process exit into output success.  Wireless InSite
    # can create/truncate a target before a failed solve, so existence alone is
    # not sufficient evidence that the requested result was produced.
    observed = {
        record.relative_path.casefold() for record in outputs if record.size_bytes > 0
    }
    if not expected:
        return ("<any non-empty regular result file>",) if not observed else ()
    return tuple(path for path in expected if path.casefold() not in observed)


def _solver_error_diagnostics(
    execution: ProcessExecution,
    *,
    results_dir: Path,
    outputs: tuple[OutputEvidence, ...],
) -> tuple[str, ...]:
    """Return conservative error codes from bounded native diagnostics."""

    payloads: list[bytes] = [execution.stdout, execution.stderr]
    diagnostic_names = {"simulation.log", "errorlog.txt", "error.log"}
    for output in outputs:
        if PurePosixPath(output.relative_path).name.casefold() not in diagnostic_names:
            continue
        path = results_dir.joinpath(*PurePosixPath(output.relative_path).parts)
        try:
            with path.open("rb") as stream:
                if output.size_bytes > _MAX_LOG_LIMIT_BYTES:
                    stream.seek(output.size_bytes - _MAX_LOG_LIMIT_BYTES)
                payloads.append(stream.read(_MAX_LOG_LIMIT_BYTES))
        except OSError:
            continue

    combined = b"\n".join(payloads)
    codes: list[str] = []
    if re.search(rb"(?im)^\s*(?:ERROR|FATAL)\s*:", combined):
        codes.append("error_marker_observed")
    if re.search(rb"(?i)incompatible\s+with\s+this\s+version", combined):
        codes.append("input_version_incompatible")
    if re.search(
        rb"(?i)(?:license|checkout).{0,120}(?:denied|failed|unavailable|expired|error)",
        combined,
    ):
        codes.append("license_error_marker_observed")
    return tuple(dict.fromkeys(codes))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run_wireless_insite(
    request: WirelessInSiteRunRequest,
    *,
    executable: Path | None = None,
    install_roots: Sequence[Path] | None = None,
    runner: ProcessRunner | None = None,
    environ: Mapping[str, str] | None = None,
    expected_project_sha256: str | None = None,
    expected_executable_sha256: str | None = None,
) -> WirelessInSiteRunResult:
    """Run one existing-project attempt and atomically persist bounded evidence.

    Validation and installation discovery complete before a workspace is
    created.  Once execution is attempted, all ordinary process outcomes get a
    durable manifest plus its SHA-256 sidecar.  Failure to persist that evidence
    raises :class:`WirelessInSiteEvidenceError` rather than returning an
    unverifiable result.
    """

    validated = _validate_request(request)
    installation = (
        _installation_from_executable(Path(executable))
        if executable is not None
        else discover_wireless_insite(install_roots, environ=environ)
    )
    process_runner = runner if runner is not None else SubprocessProcessRunner()
    native_process_runner = isinstance(process_runner, SubprocessProcessRunner)
    preflight = preflight_wireless_insite(
        request,
        executable=installation.executable,
        environ=environ,
    )
    if request.allow_launch is not True:
        raise WirelessInSiteValidationError(
            "native/injected execution requires allow_launch=true"
        )
    if native_process_runner and not preflight.ready_for_native_execution:
        raise WirelessInSiteValidationError(
            "native execution blocked by preflight: " + ", ".join(preflight.blockers)
        )
    expected_project_digest = (
        _validate_expected_sha256(
            expected_project_sha256,
            label="expected project SHA-256",
        )
        if expected_project_sha256 is not None
        else preflight.project_xml_sha256
    )
    expected_executable_digest = (
        _validate_expected_sha256(
            expected_executable_sha256,
            label="expected wibatch SHA-256",
        )
        if expected_executable_sha256 is not None
        else preflight.executable_sha256
    )
    if native_process_runner and (
        expected_project_sha256 is None or expected_executable_sha256 is None
    ):
        raise WirelessInSiteValidationError(
            "native execution requires qualification-bound expected project and "
            "wibatch SHA-256 digests"
        )
    if (
        expected_project_digest is None
        or preflight.project_xml_sha256 != expected_project_digest
    ):
        raise WirelessInSiteValidationError(
            "requested project SHA-256 does not match the qualified digest"
        )
    if (
        expected_executable_digest is None
        or preflight.executable_sha256 != expected_executable_digest
    ):
        raise WirelessInSiteValidationError(
            "wibatch executable SHA-256 does not match the qualified digest"
        )
    process_environment = build_subprocess_environment(environ)
    job_id = uuid.uuid4().hex
    workspace = Path(
        tempfile.mkdtemp(prefix=f"wireless-insite-{job_id}-", dir=validated.output_root)
    ).resolve(strict=True)
    try:
        workspace.relative_to(validated.output_root)
    except ValueError as exc:
        raise WirelessInSiteEvidenceError(
            "created workspace escaped the validated output root"
        ) from exc
    results_dir = workspace / "results"
    results_dir.mkdir(mode=0o700)
    staged_input_dir = workspace / "input"
    staged_input_dir.mkdir(mode=0o700)
    staged_project_root = staged_input_dir / "project"
    try:
        source_input_hash_before = _sha256_file(validated.project_xml)
        project_snapshot = _snapshot_project_tree(
            validated.project_root,
            staged_project_root,
            max_files=validated.max_project_files,
            max_bytes=validated.max_project_bytes,
        )
        project_snapshot_sha256 = _project_snapshot_digest(project_snapshot)
        staged_project_xml = staged_project_root / validated.project_xml_relative
        source_input_hash_after_staging = _sha256_file(validated.project_xml)
        staged_input_hash = _sha256_file(staged_project_xml)
    except (OSError, WirelessInSiteValidationError) as exc:
        raise WirelessInSiteValidationError(
            "Wireless InSite project could not be snapshotted into the isolated run workspace: "
            f"{exc}"
        ) from exc
    if not (
        source_input_hash_before == source_input_hash_after_staging == staged_input_hash
    ):
        raise WirelessInSiteValidationError(
            "project XML changed while the isolated run input was staged"
        )
    if staged_input_hash != expected_project_digest:
        raise WirelessInSiteValidationError(
            "staged project SHA-256 does not match the qualified digest"
        )
    _validate_project_xml(staged_project_xml, validated.max_input_bytes)
    command = build_wibatch_command(
        installation.executable, staged_project_xml, results_dir
    )

    started_at = _utc_now()
    input_size_before = staged_project_xml.stat().st_size
    input_hash_before = staged_input_hash
    executable_hash = _sha256_file(installation.executable)
    if executable_hash != expected_executable_digest:
        raise WirelessInSiteValidationError(
            "wibatch executable SHA-256 changed before the process runner boundary"
        )
    launch_error: str | None = None
    try:
        execution = process_runner.run(
            command,
            cwd=staged_project_root,
            timeout_seconds=validated.timeout_seconds,
            environment=process_environment,
            max_log_bytes_per_stream=validated.max_log_bytes_per_stream,
            expected_executable_sha256=expected_executable_digest,
        )
        if not isinstance(execution, ProcessExecution):
            raise TypeError("process runner returned an invalid result type")
    except subprocess.TimeoutExpired as exc:
        execution = ProcessExecution(
            returncode=None,
            stderr=str(exc).encode("utf-8", errors="replace"),
            timed_out=True,
        )
    except WirelessInSiteValidationError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        launch_error = f"{type(exc).__name__}: {exc}"
        execution = ProcessExecution(
            returncode=None,
            stderr=launch_error.encode("utf-8", errors="replace"),
        )
    try:
        execution = _normalize_process_execution(
            execution, validated.max_log_bytes_per_stream
        )
    except WirelessInSiteValidationError as exc:
        launch_error = f"{type(exc).__name__}: {exc}"
        execution = _normalize_process_execution(
            ProcessExecution(
                returncode=None,
                stderr=launch_error.encode("utf-8", errors="replace"),
            ),
            validated.max_log_bytes_per_stream,
        )

    stdout_log = workspace / "stdout.log"
    stderr_log = workspace / "stderr.log"
    _atomic_write_bytes(stdout_log, execution.stdout)
    _atomic_write_bytes(stderr_log, execution.stderr)

    evidence_error: str | None = None
    try:
        outputs = _collect_output_evidence(
            results_dir,
            max_files=validated.max_output_files,
            max_total_bytes=validated.max_total_output_bytes,
        )
    except (OSError, WirelessInSiteEvidenceError) as exc:
        outputs = ()
        evidence_error = f"{type(exc).__name__}: {exc}"
    missing_outputs = _missing_expected_outputs(outputs, validated.expected_outputs)
    solver_diagnostics = _solver_error_diagnostics(
        execution,
        results_dir=results_dir,
        outputs=outputs,
    )

    try:
        input_hash_after = _sha256_file(staged_project_xml)
        source_input_hash_after_run = _sha256_file(validated.project_xml)
        executable_hash_after = _sha256_file(installation.executable)
        project_snapshot_after = _collect_project_snapshot_evidence(
            staged_project_root,
            max_files=validated.max_project_files,
            max_bytes=validated.max_project_bytes,
        )
        project_snapshot_sha256_after = _project_snapshot_digest(project_snapshot_after)
    except (OSError, WirelessInSiteEvidenceError) as exc:
        input_hash_after = None
        source_input_hash_after_run = None
        executable_hash_after = None
        project_snapshot_after = ()
        project_snapshot_sha256_after = None
        evidence_error = evidence_error or f"{type(exc).__name__}: {exc}"
    if executable_hash_after != executable_hash:
        evidence_error = evidence_error or "wibatch executable changed during execution"

    if launch_error is not None:
        classification = RunClassification.LAUNCH_ERROR
    elif execution.timed_out:
        classification = RunClassification.TIMED_OUT
    elif execution.returncode is None:
        classification = RunClassification.LAUNCH_ERROR
    elif execution.returncode != 0:
        classification = RunClassification.NONZERO_EXIT
    elif solver_diagnostics:
        classification = RunClassification.SOLVER_REJECTED
    elif (
        input_hash_after != input_hash_before
        or project_snapshot_sha256_after != project_snapshot_sha256
        or project_snapshot_after != project_snapshot
    ):
        classification = RunClassification.INPUT_CHANGED
    elif evidence_error is not None:
        classification = RunClassification.EVIDENCE_ERROR
    elif missing_outputs:
        classification = RunClassification.MISSING_OUTPUT
    else:
        classification = RunClassification.COMPLETED_WITH_OUTPUTS

    certification = _make_certification_report(
        canonical_executable_bound=(
            executable_hash_after is not None
            and executable_hash_after == executable_hash
        ),
        input_installation_version_compatible=(
            preflight.input_installation_version_compatible
        ),
        input_hash_bound=(
            input_hash_after is not None
            and project_snapshot_sha256_after is not None
            and source_input_hash_after_run is not None
            and input_hash_before
            == input_hash_after
            == source_input_hash_before
            == source_input_hash_after_staging
            == source_input_hash_after_run
            and project_snapshot_sha256_after == project_snapshot_sha256
            and project_snapshot_after == project_snapshot
        ),
        explicit_expected_outputs_declared=bool(validated.expected_outputs),
        explicit_expected_outputs_observed=(
            bool(validated.expected_outputs) and not missing_outputs
        ),
        native_process_exit_zero=(
            native_process_runner
            and execution.returncode == 0
            and not execution.timed_out
            and launch_error is None
        ),
        license_reference_configured=preflight.license_reference_configured,
    )

    finished_at = _utc_now()
    manifest = {
        "schema": _MANIFEST_SCHEMA,
        "job_id": job_id,
        "classification": classification.value,
        "verification_scope": "process_and_filesystem_evidence_only",
        "claims": {
            "process_exit_observed": execution.returncode is not None,
            "native_process_execution": native_process_runner,
            "native_process_exit_observed": (
                native_process_runner and execution.returncode is not None
            ),
            "output_files_observed": any(record.size_bytes > 0 for record in outputs),
            "license_checkout_verified": certification.license_checkout_verified,
            "electromagnetic_solve_verified": (
                certification.electromagnetic_solve_verified
            ),
            "result_semantics_verified": certification.result_semantics_verified,
        },
        "preflight": preflight.to_dict(),
        "certification": certification.to_dict(),
        "timestamps": {"started_at": started_at, "finished_at": finished_at},
        "duration_seconds": execution.duration_seconds,
        "installation": {
            "directory": str(installation.installation_dir),
            "executable": str(installation.executable),
            "version_hint_from_directory": installation.version_hint,
            "executable_sha256": executable_hash,
            "executable_sha256_after": executable_hash_after,
        },
        "command": {
            "argv": list(command),
            "shell": False,
            "cwd": str(staged_project_root),
            "timeout_seconds": validated.timeout_seconds,
        },
        "input": {
            "source_project_xml": str(validated.project_xml),
            "wireless_insite_input_version": validated.project_version,
            "source_project_root": str(validated.project_root),
            "staged_project_xml": str(staged_project_xml),
            "staged_project_root": str(staged_project_root),
            "size_bytes": input_size_before,
            "sha256_before": input_hash_before,
            "sha256_after": input_hash_after,
            "source_sha256_before_staging": source_input_hash_before,
            "source_sha256_after_staging": source_input_hash_after_staging,
            "source_sha256_after_run": source_input_hash_after_run,
            "project_snapshot_sha256": project_snapshot_sha256,
            "project_snapshot_sha256_after": project_snapshot_sha256_after,
            "project_snapshot_file_count": len(project_snapshot),
            "project_snapshot_total_bytes": sum(
                item.size_bytes for item in project_snapshot
            ),
            "project_snapshot_files": [
                {
                    "relative_path": item.relative_path,
                    "size_bytes": item.size_bytes,
                    "sha256": item.sha256,
                }
                for item in project_snapshot
            ],
            "wireless_insite_input_envelope_validated": True,
            "standards_xml_well_formed": False,
            "wireless_insite_schema_validated": False,
        },
        "process": {
            "execution_backend": (
                "native_subprocess" if native_process_runner else "injected_runner"
            ),
            "runner_type": f"{type(process_runner).__module__}.{type(process_runner).__qualname__}",
            "returncode": execution.returncode,
            "timed_out": execution.timed_out,
            "launch_error": launch_error,
            "solver_error_diagnostics": list(solver_diagnostics),
        },
        "logs": {
            "stdout": {
                "path": stdout_log.name,
                "retained_bytes": len(execution.stdout),
                "total_bytes": execution.stdout_total_bytes,
                "truncated": execution.stdout_truncated,
                "sha256": _sha256_file(stdout_log),
            },
            "stderr": {
                "path": stderr_log.name,
                "retained_bytes": len(execution.stderr),
                "total_bytes": execution.stderr_total_bytes,
                "truncated": execution.stderr_truncated,
                "sha256": _sha256_file(stderr_log),
            },
        },
        "results": {
            "directory": str(results_dir),
            "expected_relative_paths": list(validated.expected_outputs),
            "missing_expected_paths": list(missing_outputs),
            "evidence_error": evidence_error,
            "files": [
                {
                    "relative_path": record.relative_path,
                    "size_bytes": record.size_bytes,
                    "sha256": record.sha256,
                }
                for record in outputs
            ],
        },
        "environment": {
            "passed_variable_names": sorted(process_environment),
            "values_recorded": False,
            "license_reference_present": any(
                name.casefold() == "remcominc_license_file" and bool(value.strip())
                for name, value in process_environment.items()
            ),
            "license_reference_configured": (preflight.license_reference_configured),
            "license_reference_sources": list(preflight.license_reference_sources),
        },
    }
    manifest_payload = (
        yaml_io.dumps(manifest, sort_keys=True) + "\n"
    ).encode("utf-8")
    manifest_path = workspace / "evidence-manifest.yaml"
    digest_path = workspace / "evidence-manifest.yaml.sha256"
    try:
        _atomic_write_bytes(manifest_path, manifest_payload)
        manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
        _atomic_write_bytes(
            digest_path,
            f"{manifest_sha256}  {manifest_path.name}\n".encode("ascii"),
        )
    except OSError as exc:
        raise WirelessInSiteEvidenceError(
            f"failed to atomically persist execution evidence in {workspace}"
        ) from exc

    return WirelessInSiteRunResult(
        job_id=job_id,
        classification=classification,
        workspace=workspace,
        results_dir=results_dir,
        command=command,
        returncode=execution.returncode,
        outputs=outputs,
        missing_expected_outputs=missing_outputs,
        manifest_path=manifest_path,
        manifest_sha256_path=digest_path,
        manifest_sha256=manifest_sha256,
        stdout_log_path=stdout_log,
        stderr_log_path=stderr_log,
        duration_seconds=execution.duration_seconds,
        certification=certification,
        project_snapshot_sha256=project_snapshot_sha256,
        project_file_count=len(project_snapshot),
    )


__all__ = [
    "MAX_EXPECTED_OUTPUTS",
    "MAX_EXPECTED_OUTPUT_PATH_CHARS",
    "MAX_EXPECTED_OUTPUT_SEGMENT_CHARS",
    "MAX_EXPECTED_OUTPUTS_TOTAL_CHARS",
    "MAX_NATIVE_PATH_CHARS",
    "OutputEvidence",
    "ProcessExecution",
    "ProcessRunner",
    "RunClassification",
    "SubprocessProcessRunner",
    "WirelessInSiteDoctorReport",
    "WirelessInSiteCertificationReport",
    "WirelessInSiteError",
    "WirelessInSiteEvidenceError",
    "WirelessInSiteInstallation",
    "WirelessInSiteNotFoundError",
    "WirelessInSitePreflightReport",
    "WirelessInSiteProjectInspection",
    "WirelessInSiteRunRequest",
    "WirelessInSiteRunResult",
    "WirelessInSiteValidationError",
    "build_subprocess_environment",
    "build_wibatch_command",
    "discover_wireless_insite",
    "doctor_wireless_insite",
    "inspect_wireless_insite_project",
    "preflight_wireless_insite",
    "run_wireless_insite",
]
