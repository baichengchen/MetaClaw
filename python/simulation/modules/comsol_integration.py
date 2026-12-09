"""Strict local COMSOL Multiphysics discovery and batch execution.

The integration uses COMSOL's documented command-line entry points and never
substitutes analytical, synthetic, or mock results.  Batch completion and
requested artifacts are retained as operational evidence, but top-level
scientific success remains false until solver execution and result semantics
are independently verified.

Official command references (COMSOL 6.4):
  * ``comsolbatch -inputfile ... -outputfile ... -batchlog ...``
  * ``comsolbatch -checklicense model.mph``
  * ``comsolcompile model.java``
  * cuDSS is available starting in COMSOL 6.4 on Windows and Linux.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from metaclaw_core.yaml_io import loads as yaml_loads
from metaclaw_core.canonical_yaml import canonical_data_sha256
from metaclaw_core.source_literal import java_string_literal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # Imported as simulation.modules.comsol_integration.
    from ..multiphysics_ir import (
        MULTIPHYSICS_SCHEMA_VERSION,
        CouplingTemplateUnavailable,
        migrate_multiphysics_problem,
        normalize_module_id,
        select_coupling_template,
        validate_multiphysics_problem,
    )
except ImportError:  # Imported with python/simulation on sys.path (Flask app style).
    from multiphysics_ir import (  # type: ignore
        MULTIPHYSICS_SCHEMA_VERSION,
        CouplingTemplateUnavailable,
        migrate_multiphysics_problem,
        normalize_module_id,
        select_coupling_template,
        validate_multiphysics_problem,
    )

try:
    from .engine_registry import EngineBackend, LogFn, PhaseFn, REPORTS_DIR
    from .comsol_project_builder import (
        COMSOL_PROJECT_SCHEMA_VERSION,
        COMSOL_PROJECT_TARGET_VERSION,
        ComsolProjectContract,
        normalize_comsol_project_payload,
        render_comsol_project_java,
        write_comsol_project_java,
    )
    from .comsol_canonical_projector import (
        COMSOL_CANONICAL_CAPABILITIES,
        COMSOL_CANONICAL_CONSTRAINTS,
        COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION,
        CanonicalComsolProjectionError,
        canonical_model_jcs,
        canonical_model_jcs_sha256,
        project_canonical_to_comsol,
        write_canonical_comsol_project,
    )
    from .simulation_outcome import (
        evidence_only_outcome,
        is_completed_evidence_outcome,
        preparation_outcome,
    )
except ImportError:  # pragma: no cover - defensive for direct file execution
    from engine_registry import EngineBackend, LogFn, PhaseFn, REPORTS_DIR  # type: ignore
    from comsol_project_builder import (  # type: ignore
        COMSOL_PROJECT_SCHEMA_VERSION,
        COMSOL_PROJECT_TARGET_VERSION,
        ComsolProjectContract,
        normalize_comsol_project_payload,
        render_comsol_project_java,
        write_comsol_project_java,
    )
    from comsol_canonical_projector import (  # type: ignore
        COMSOL_CANONICAL_CAPABILITIES,
        COMSOL_CANONICAL_CONSTRAINTS,
        COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION,
        CanonicalComsolProjectionError,
        canonical_model_jcs,
        canonical_model_jcs_sha256,
        project_canonical_to_comsol,
        write_canonical_comsol_project,
    )
    from simulation_outcome import (  # type: ignore
        evidence_only_outcome,
        is_completed_evidence_outcome,
        preparation_outcome,
    )


COMSOL_BACKEND_VERSION = "0.2.0"
COMSOL_REQUEST_BINDING = "metaclaw.comsol-request-binding/2"
MAX_MULTIPHYSICS_PROBLEM_BYTES = 4 * 1024 * 1024
DEFAULT_COMSOL_TIMEOUT_SECONDS = 6 * 60 * 60
MAX_COMSOL_TIMEOUT_SECONDS = 7 * 24 * 60 * 60
MAX_COMSOL_LOG_BYTES_PER_STREAM = 16 * 1024 * 1024
MAX_COMSOL_CORES = max(1, min(256, os.cpu_count() or 1))
MAX_COMSOL_EXPORT_FILE_BYTES = 256 * 1024 * 1024
MAX_COMSOL_EXPORT_TOTAL_BYTES = 256 * 1024 * 1024
MAX_COMSOL_EXPORT_ROWS = 1_000_001
MAX_COMSOL_FAR_FIELD_CSV_BYTES = 16 * 1024 * 1024
MAX_COMSOL_FAR_FIELD_SAMPLES = 1_000_000
MAX_COMSOL_PARAMETERS = 256
MAX_COMSOL_PARAMETER_VALUE_CHARS = 2_048
MAX_COMSOL_PARAMETER_TOTAL_CHARS = 16_384
MAX_COMSOL_EXPECTED_OUTPUTS = 256
MAX_COMSOL_EXPECTED_OUTPUT_PATH_CHARS = 512
MAX_COMSOL_EXPECTED_OUTPUT_TOTAL_CHARS = 32_768
MAX_COMSOL_CANCELLATION_GRACE_SECONDS = 300.0

# Native COMSOL execution is a server-owned capability, not a request flag.
# A caller must bind one reviewed profile, problem, template, and both COMSOL
# executables to exact SHA-256 values, while the service environment approves
# the same tuple independently.  These variables are deliberately excluded
# from the child-process environment below.
COMSOL_NATIVE_EXECUTION_POLICY_ENV = "METACLAW_COMSOL_NATIVE_EXECUTION"
COMSOL_APPROVED_PROFILE_ID_ENV = "METACLAW_COMSOL_APPROVED_PROFILE_ID"
COMSOL_APPROVED_PROBLEM_SHA256_ENV = "METACLAW_COMSOL_APPROVED_PROBLEM_SHA256"
COMSOL_APPROVED_TEMPLATE_SHA256_ENV = "METACLAW_COMSOL_APPROVED_TEMPLATE_SHA256"
COMSOL_APPROVED_BATCH_SHA256_ENV = "METACLAW_COMSOL_APPROVED_BATCH_SHA256"
COMSOL_APPROVED_COMPILE_SHA256_ENV = "METACLAW_COMSOL_APPROVED_COMPILE_SHA256"
COMSOL_REVIEWED_NATIVE_PROFILE_ID = "comsol_reviewed_mph_template_v1"

# This profile is an operational, existing-template lifecycle.  It does not
# certify arbitrary customer physics or result semantics.  Exact template and
# problem hashes are still required for every run.
_COMSOL_REVIEWED_NATIVE_PROFILES: Mapping[str, Mapping[str, Any]] = {
    COMSOL_REVIEWED_NATIVE_PROFILE_ID: {
        "version_major_minor": (6, 2),
    }
}


_COMSOL_TAG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_ARTIFACT_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_JAVA_RESERVED_WORDS = frozenset(
    {
        "abstract",
        "assert",
        "boolean",
        "break",
        "byte",
        "case",
        "catch",
        "char",
        "class",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extends",
        "false",
        "final",
        "finally",
        "float",
        "for",
        "goto",
        "if",
        "implements",
        "import",
        "instanceof",
        "int",
        "interface",
        "long",
        "native",
        "new",
        "null",
        "package",
        "private",
        "protected",
        "public",
        "return",
        "short",
        "static",
        "strictfp",
        "super",
        "switch",
        "synchronized",
        "this",
        "throw",
        "throws",
        "transient",
        "true",
        "try",
        "void",
        "volatile",
        "while",
    }
)
_RUN_CLAIM_FILENAME = ".metaclaw-comsol-run-claimed"
_RESERVED_ARTIFACT_NAMES = frozenset(
    {
        "model",
        "combined_log",
        "batch_log",
        "field_export_source",
        "field_export_class",
        "field_export_batch_log",
    }
)
_ALLOWED_COMSOL_ENVIRONMENT_NAMES = frozenset(
    {
        "APPDATA",
        "COMMONPROGRAMFILES",
        "COMSOL_HOME",
        "COMSOL_INSTALL_DIR",
        "COMSOL_ROOT",
        "HOMEDRIVE",
        "HOMEPATH",
        "KMP_AFFINITY",
        "LMCOMSOL_LICENSE_FILE",
        "LM_LICENSE_FILE",
        "LOCALAPPDATA",
        "OMP_NUM_THREADS",
        "PATH",
        "PATHEXT",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMW6432",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "WINDIR",
    }
)


_OPTION_MISSING = object()


@dataclass(frozen=True)
class ComsolFarFieldGridContract:
    """Exact angular sampling contract for a COMSOL radiation-pattern export."""

    theta_start_deg: float = 0.0
    theta_stop_deg: float = 180.0
    theta_count: int = 37
    phi_start_deg: float = 0.0
    phi_stop_deg: float = 355.0
    phi_count: int = 72
    angle_tolerance_deg: float = 1.0e-7
    row_order: str = "theta_major_phi_minor"

    def __post_init__(self) -> None:
        numeric = (
            self.theta_start_deg,
            self.theta_stop_deg,
            self.phi_start_deg,
            self.phi_stop_deg,
            self.angle_tolerance_deg,
        )
        if any(isinstance(value, bool) or not math.isfinite(float(value)) for value in numeric):
            raise ValueError("far-field grid angles and tolerance must be finite numbers")
        if isinstance(self.theta_count, bool) or not isinstance(self.theta_count, int):
            raise ValueError("theta_count must be an integer")
        if isinstance(self.phi_count, bool) or not isinstance(self.phi_count, int):
            raise ValueError("phi_count must be an integer")
        if self.theta_count < 2 or self.phi_count < 2:
            raise ValueError("theta_count and phi_count must each be at least two")
        if self.theta_count * self.phi_count > MAX_COMSOL_FAR_FIELD_SAMPLES:
            raise ValueError(
                f"far-field grid may contain at most {MAX_COMSOL_FAR_FIELD_SAMPLES} samples"
            )
        if not (0.0 <= self.theta_start_deg < self.theta_stop_deg <= 180.0):
            raise ValueError("theta bounds must increase within [0, 180] degrees")
        if not (0.0 <= self.phi_start_deg < self.phi_stop_deg < 360.0):
            raise ValueError("phi bounds must increase within [0, 360) degrees")
        if self.row_order not in {
            "theta_major_phi_minor",
            "phi_major_theta_minor",
        }:
            raise ValueError("unsupported far-field row_order")
        if not 0.0 < self.angle_tolerance_deg < min(
            self.theta_step_deg, self.phi_step_deg
        ) / 2.0:
            raise ValueError("angle_tolerance_deg must be positive and below half a grid step")

    @property
    def theta_step_deg(self) -> float:
        return (self.theta_stop_deg - self.theta_start_deg) / (self.theta_count - 1)

    @property
    def phi_step_deg(self) -> float:
        return (self.phi_stop_deg - self.phi_start_deg) / (self.phi_count - 1)

    @property
    def point_count(self) -> int:
        return self.theta_count * self.phi_count


def _execution_option(
    resources: Mapping[str, Any],
    execution: Mapping[str, Any],
    name: str,
    *,
    default: Any = None,
) -> Any:
    """Resolve an execution option without treating explicit false/zero as missing."""

    value = resources.get(name, _OPTION_MISSING)
    if value is _OPTION_MISSING:
        value = execution.get(name, _OPTION_MISSING)
    return default if value is _OPTION_MISSING else value


def _boolean_execution_option(
    resources: Mapping[str, Any],
    execution: Mapping[str, Any],
    name: str,
    *,
    default: bool = False,
) -> bool:
    """Return a literal boolean option or reject ambiguous string truthiness."""

    value = _execution_option(resources, execution, name, default=default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a JSON boolean")
    return value


def _integer_execution_option(
    resources: Mapping[str, Any],
    execution: Mapping[str, Any],
    name: str,
    *,
    default: Optional[int] = None,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> Optional[int]:
    """Return an exact integer option and reject booleans or lossy coercion."""

    value = _execution_option(resources, execution, name, default=default)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        parsed = int(value.strip())
    else:
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return parsed


def _finite_float_execution_option(
    resources: Mapping[str, Any],
    execution: Mapping[str, Any],
    name: str,
    *,
    default: Optional[float] = None,
    minimum_exclusive: Optional[float] = None,
    maximum: Optional[float] = None,
) -> Optional[float]:
    """Return one finite numeric option with explicit range validation."""

    value = _execution_option(resources, execution, name, default=default)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number")
    if minimum_exclusive is not None and parsed <= minimum_exclusive:
        raise ValueError(f"{name} must be greater than {minimum_exclusive}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return parsed


_VERSION_RE = re.compile(
    r"(?:COMSOL(?:\s+Multiphysics)?(?:\(R\))?\s*)?(?<!\d)(\d{1,2}\.\d+(?:\.\d+)?)(?!\d)",
    re.IGNORECASE,
)
_PARAMETER_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_LICENSE_LINE_RE = re.compile(
    r"^\s*(FEATURE|INCREMENT)\s+([A-Za-z0-9_.-]+)\s+\S+\s+(\S+)\s+(\S+)\s+(\S+)",
    re.IGNORECASE,
)

_LICENSE_MODULE_FEATURES = {
    "RF": "rf",
    "RFBATCH": "rf",
    "HEATTRANSFER": "heat_transfer",
    "HEATTRANSFERBATCH": "heat_transfer",
    "STRUCTURALMECHANICS": "structural_mechanics",
    "STRUCTURALMECHANICSBATCH": "structural_mechanics",
    "ACDC": "acdc",
    "ACDCBATCH": "acdc",
    "ACOUSTICS": "acoustics",
    "ACOUSTICSBATCH": "acoustics",
}


@dataclass(frozen=True)
class ComsolInstallation:
    """A discovered COMSOL command set with explicit evidence."""

    root: Path
    version: Optional[str]
    launcher_command: Tuple[str, ...]
    batch_command: Tuple[str, ...]
    compile_command: Tuple[str, ...]
    source: str
    evidence: Tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "root": str(self.root),
            "version": self.version,
            "launcher_command": list(self.launcher_command),
            "batch_command": list(self.batch_command),
            "compile_command": list(self.compile_command),
            "source": self.source,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class ComsolBatchRequest:
    """Validated inputs for a documented COMSOL batch invocation."""

    input_file: Path
    output_file: Path
    batch_log: Path
    output_directory: Path
    study: Optional[str] = None
    parameters: Mapping[str, str] = field(default_factory=dict)
    cores: Optional[int] = None
    use_batch_license: bool = False
    continue_run: bool = False
    recover: bool = False
    stop_time_seconds: Optional[int] = None
    preferences_directory: Optional[Path] = None


@dataclass(frozen=True)
class ComsolNativeLaunchAuthorization:
    """Immutable identity tuple required by every COMSOL process helper."""

    profile_id: str
    problem_sha256: str
    template_sha256: str
    batch_executable_sha256: str
    compile_executable_sha256: str
    template_id: str
    problem_binding_format: str = COMSOL_REQUEST_BINDING

    def __post_init__(self) -> None:
        if self.problem_binding_format != COMSOL_REQUEST_BINDING:
            raise ValueError("unsupported COMSOL execution problem binding")
        if self.profile_id not in _COMSOL_REVIEWED_NATIVE_PROFILES:
            raise ValueError("unreviewed COMSOL native execution profile")
        if not isinstance(self.template_id, str) or not self.template_id.strip():
            raise ValueError("COMSOL native authorization requires a template id")
        for name in (
            "problem_sha256",
            "template_sha256",
            "batch_executable_sha256",
            "compile_executable_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
                raise ValueError(f"{name} must be a SHA-256 digest")


def _parse_version(text: str) -> Optional[str]:
    """Extract a COMSOL-like version while preferring version-labelled lines."""

    if not text:
        return None
    labelled = [line for line in text.splitlines() if "comsol" in line.lower() or "version" in line.lower()]
    for candidate in labelled:
        match = _VERSION_RE.search(candidate)
        if match:
            return match.group(1)
    return None


def _version_tuple(version: Optional[str]) -> Tuple[int, ...]:
    if not version:
        return ()
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return ()


def _version_from_installation_path(path: Path | str) -> Optional[str]:
    text = str(path)
    regular = _parse_version(text)
    if regular:
        return regular
    match = re.search(r"COMSOL(\d{1,2})(\d)(?:\b|[/\\])", text, re.IGNORECASE)
    if match:
        return f"{int(match.group(1))}.{int(match.group(2))}"
    return None


def supports_cudss(version: Optional[str], system_name: Optional[str] = None) -> bool:
    """Return whether the COMSOL version/OS combination can support cuDSS.

    This is a compatibility gate only.  It does not claim a GPU is present or
    that a particular solve actually activated cuDSS.
    """

    system = (system_name or platform.system()).lower()
    return _version_tuple(version) >= (6, 4) and system in {"windows", "linux"}


def _candidate_roots(environ: Mapping[str, str], system_name: str) -> List[Tuple[Path, str]]:
    candidates: List[Tuple[Path, str]] = []
    for key in ("COMSOL_ROOT", "COMSOL_HOME", "COMSOL_INSTALL_DIR"):
        value = environ.get(key)
        if value:
            candidates.append((Path(value).expanduser(), f"environment:{key}"))

    system = system_name.lower()
    if system == "windows":
        for key in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
            base = environ.get(key)
            if not base:
                continue
            vendor = Path(base) / "COMSOL"
            candidates.append((vendor / "COMSOL64" / "Multiphysics", f"standard:{key}"))
            if vendor.is_dir():
                for path in sorted(vendor.glob("COMSOL*/Multiphysics"), reverse=True):
                    candidates.append((path, f"standard:{key}"))
    elif system == "darwin":
        applications = Path("/Applications")
        if applications.is_dir():
            for bundle in sorted(applications.glob("COMSOL*.app"), reverse=True):
                candidates.append((bundle / "Contents" / "Resources", "standard:/Applications"))
    else:
        for base in (Path("/usr/local"), Path("/opt")):
            if base.is_dir():
                for path in sorted(base.glob("comsol*"), reverse=True):
                    candidates.append((path, f"standard:{base}"))

    seen: set[str] = set()
    deduplicated: List[Tuple[Path, str]] = []
    for path, source in candidates:
        key = os.path.normcase(str(path.resolve(strict=False)))
        if key not in seen:
            seen.add(key)
            deduplicated.append((path, source))
    return deduplicated


def _commands_for_root(root: Path, system_name: str) -> Optional[Tuple[Tuple[str, ...], ...]]:
    system = system_name.lower()
    if system == "windows":
        directory = root / "bin" / "win64"
        launcher = directory / "comsol.exe"
        batch = directory / "comsolbatch.exe"
        compiler = directory / "comsolcompile.exe"
        if not batch.is_file():
            return None
        launcher_cmd = (str(launcher if launcher.is_file() else batch),)
        compile_cmd = (str(compiler),) if compiler.is_file() else ()
        return launcher_cmd, (str(batch),), compile_cmd
    launcher = root / "bin" / "comsol"
    if not launcher.is_file():
        return None
    return (str(launcher),), (str(launcher), "batch"), (str(launcher), "compile")


def _root_from_path_command(command: Path, system_name: str) -> Path:
    system = system_name.lower()
    if system == "windows" and command.parent.name.lower() == "win64":
        return command.parent.parent.parent
    if command.parent.name.lower() == "bin":
        return command.parent.parent
    return command.parent


def _probe_version(
    command: Sequence[str],
    runner: Callable[..., Any],
    timeout_seconds: float,
) -> Tuple[Optional[str], str]:
    try:
        completed = runner(
            [*command, "-version"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            shell=False,
            env=build_comsol_subprocess_environment(),
        )
        text = f"{getattr(completed, 'stdout', '')}\n{getattr(completed, 'stderr', '')}"
        version = _parse_version(text)
        return version, f"version probe exited {getattr(completed, 'returncode', 'unknown')}"
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"version probe failed: {type(exc).__name__}: {exc}"


def discover_comsol(
    *,
    search_roots: Optional[Sequence[Path | str]] = None,
    environ: Optional[Mapping[str, str]] = None,
    system_name: Optional[str] = None,
    which: Callable[[str], Optional[str]] = shutil.which,
    command_runner: Callable[..., Any] = subprocess.run,
    probe_version: bool = True,
    timeout_seconds: float = 10.0,
) -> Optional[ComsolInstallation]:
    """Discover a local COMSOL installation without scanning unrelated disks."""

    # Keep os._Environ on Windows because its key lookup is case-insensitive;
    # converting it to a plain dict would lose ProgramFiles discovery.
    env: Mapping[str, str] = os.environ if environ is None else environ
    system = system_name or platform.system()
    candidates: List[Tuple[Path, str]] = []
    if search_roots is not None:
        candidates.extend((Path(item), "explicit") for item in search_roots)
    else:
        candidates.extend(_candidate_roots(env, system))

    path_names = ["comsolbatch", "comsol"] if system.lower() != "windows" else ["comsolbatch.exe", "comsol.exe"]
    for name in path_names:
        found = which(name)
        if found:
            candidates.insert(0, (_root_from_path_command(Path(found), system), f"PATH:{name}"))

    for root, source in candidates:
        root = root.expanduser().resolve(strict=False)
        commands = _commands_for_root(root, system)
        if commands is None:
            continue
        launcher, batch, compiler = commands
        evidence: List[str] = [f"batch command exists: {batch[0]}"]
        version: Optional[str] = None
        if probe_version:
            version, probe_evidence = _probe_version(launcher, command_runner, timeout_seconds)
            evidence.append(probe_evidence)
        if version is None:
            version = _version_from_installation_path(root)
            if version:
                evidence.append("version inferred from installation path")
        if not compiler:
            evidence.append("COMSOL Java compiler command was not found")
        return ComsolInstallation(
            root=root,
            version=version,
            launcher_command=launcher,
            batch_command=batch,
            compile_command=compiler,
            source=source,
            evidence=tuple(evidence),
        )
    return None


def parse_license_features(text: str) -> List[Dict[str, Any]]:
    """Parse non-secret FlexNet feature metadata from a COMSOL license file.

    Signatures, server host IDs, and raw lines are intentionally never returned.
    A parsed license file is declaration evidence, not proof that a concurrent
    seat can be checked out at the time of a solve.
    """

    logical_lines: List[str] = []
    pending = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pending = f"{pending} {line}".strip()
        if pending.endswith("\\"):
            pending = pending[:-1].rstrip()
            continue
        logical_lines.append(pending)
        pending = ""
    if pending:
        logical_lines.append(pending)

    features: Dict[str, Dict[str, Any]] = {}
    for line in logical_lines:
        match = _LICENSE_LINE_RE.match(line)
        if not match:
            continue
        feature = match.group(2).upper()
        count_token = match.group(5)
        count: Optional[int]
        try:
            count = int(count_token)
        except ValueError:
            count = None
        features[feature] = {
            "feature": feature,
            "version": match.group(3),
            "expiration": match.group(4),
            "count": count,
            "count_token": count_token if count is None else None,
            "declaration": match.group(1).upper(),
        }
    return [features[key] for key in sorted(features)]


def _local_license_paths(
    installation: Optional[ComsolInstallation], environ: Mapping[str, str]
) -> List[Path]:
    candidates: List[Path] = []
    for key in ("LMCOMSOL_LICENSE_FILE", "LM_LICENSE_FILE"):
        value = environ.get(key, "")
        if not value:
            continue
        # Both ';' and os.pathsep occur in real cross-platform configurations.
        parts = value.split(";") if ";" in value else [value]
        for item in parts:
            item = item.strip()
            if not item or "@" in item:
                continue
            path = Path(item).expanduser()
            if path.is_file():
                candidates.append(path)
    if installation:
        license_dir = installation.root / "license"
        candidates.append(license_dir / "license.dat")
        if license_dir.is_dir():
            candidates.extend(sorted(license_dir.glob("*.dat")))

    seen: set[str] = set()
    result: List[Path] = []
    for candidate in candidates:
        key = os.path.normcase(str(candidate.resolve(strict=False)))
        if key not in seen and candidate.is_file():
            seen.add(key)
            result.append(candidate)
    return result


def inspect_license_evidence(
    installation: Optional[ComsolInstallation],
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Inspect readable local declarations without claiming live seat status."""

    env = dict(os.environ if environ is None else environ)
    paths = _local_license_paths(installation, env)
    parsed: List[Dict[str, Any]] = []
    evidence: List[Dict[str, Any]] = []
    errors: List[str] = []
    for path in paths:
        try:
            features = parse_license_features(path.read_text(encoding="utf-8", errors="replace"))
            parsed.extend(features)
            evidence.append(
                {
                    "source": str(path),
                    "kind": "local_license_declaration",
                    "feature_count": len(features),
                }
            )
        except OSError as exc:
            errors.append(f"could not read {path}: {type(exc).__name__}")

    unique = {item["feature"]: item for item in parsed}
    feature_names = sorted(unique)
    modules = sorted(
        {
            _LICENSE_MODULE_FEATURES[name]
            for name in feature_names
            if name in _LICENSE_MODULE_FEATURES
        }
    )
    if feature_names:
        status = "declared_in_local_license_file"
    elif paths:
        status = "local_license_file_found_no_features_parsed"
    elif any("@" in env.get(key, "") for key in ("LMCOMSOL_LICENSE_FILE", "LM_LICENSE_FILE")):
        status = "network_license_configured_not_queried"
    else:
        status = "unknown"
    return {
        "status": status,
        "live_checkout_verified": False,
        "feature_names": feature_names,
        "features": [unique[key] for key in feature_names],
        "declared_modules": modules,
        "evidence": evidence,
        "errors": errors,
    }


def inspect_installed_modules(installation: Optional[ComsolInstallation]) -> Dict[str, Any]:
    """Report installed module content separately from license entitlement."""

    if installation is None:
        return {"modules": [], "evidence": [], "status": "installation_unavailable"}
    applications = installation.root / "applications"
    directory_map = {
        "RF_Module": "rf",
        "Heat_Transfer_Module": "heat_transfer",
        "Structural_Mechanics_Module": "structural_mechanics",
        "ACDC_Module": "acdc",
        "Acoustics_Module": "acoustics",
    }
    modules: List[str] = []
    evidence: List[Dict[str, str]] = []
    for directory, module in directory_map.items():
        path = applications / directory
        if path.is_dir():
            modules.append(module)
            evidence.append(
                {
                    "module": module,
                    "kind": "installed_application_library",
                    "path": str(path),
                }
            )
    return {
        "modules": sorted(modules),
        "evidence": evidence,
        "status": "filesystem_evidence" if modules else "no_module_content_detected",
    }


def probe_gpu_hardware(
    *,
    which: Callable[[str], Optional[str]] = shutil.which,
    command_runner: Callable[..., Any] = subprocess.run,
    timeout_seconds: float = 5.0,
) -> Dict[str, Any]:
    """Probe NVIDIA hardware; never infer solver activation from this probe."""

    executable = which("nvidia-smi")
    if not executable:
        return {"detected": False, "devices": [], "evidence": "nvidia-smi not found"}
    try:
        completed = command_runner(
            [
                executable,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            shell=False,
            env=build_comsol_subprocess_environment(),
        )
        devices: List[Dict[str, Any]] = []
        if getattr(completed, "returncode", 1) == 0:
            for row in csv.reader(io.StringIO(getattr(completed, "stdout", ""))):
                if len(row) >= 3:
                    try:
                        memory_mib: Optional[int] = int(row[2].strip())
                    except ValueError:
                        memory_mib = None
                    devices.append(
                        {
                            "name": row[0].strip(),
                            "driver_version": row[1].strip(),
                            "memory_mib": memory_mib,
                        }
                    )
        return {
            "detected": bool(devices),
            "devices": devices,
            "evidence": f"nvidia-smi exited {getattr(completed, 'returncode', 'unknown')}",
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "detected": False,
            "devices": [],
            "evidence": f"nvidia-smi probe failed: {type(exc).__name__}: {exc}",
        }


def comsol_doctor(
    *,
    installation: Optional[ComsolInstallation] = None,
    environ: Optional[Mapping[str, str]] = None,
    probe_gpu: bool = True,
) -> Dict[str, Any]:
    """Return machine-readable installation/module/license/GPU evidence."""

    discovered = installation or discover_comsol(environ=environ)
    license_info = inspect_license_evidence(discovered, environ=environ)
    installed_info = inspect_installed_modules(discovered)
    gpu = probe_gpu_hardware() if probe_gpu else {
        "detected": None,
        "devices": [],
        "evidence": "hardware probe disabled",
    }
    errors: List[str] = []
    warnings: List[str] = []
    if discovered is None:
        errors.append("COMSOL batch executable was not discovered")
    if license_info["status"] == "unknown":
        warnings.append("COMSOL license/module availability is unknown until a real model checkout")
    if discovered and discovered.version is None:
        warnings.append("COMSOL version could not be established")
    cudss_compatible = supports_cudss(discovered.version if discovered else None)
    if gpu.get("detected") and not cudss_compatible:
        warnings.append("NVIDIA hardware is present, but detected COMSOL is not cuDSS-compatible")

    return {
        "backend": "comsol",
        "backend_version": COMSOL_BACKEND_VERSION,
        "available": discovered is not None,
        "installation": discovered.as_dict() if discovered else None,
        "modules": {
            "installed": list(installed_info["modules"]),
            "installed_status": installed_info["status"],
            "installed_evidence": installed_info["evidence"],
            "license_declared": list(license_info["declared_modules"]),
            "usable": list(license_info["declared_modules"]),
            "usable_evidence": "local license declaration; live checkout not verified",
        },
        "license": license_info,
        "gpu": {
            **gpu,
            "cudss_version_supported": cudss_compatible,
            "activation_verified": False,
        },
        "warnings": warnings,
        "errors": errors,
    }


def _safe_path(value: Path | str, field_name: str) -> Path:
    if isinstance(value, bool) or not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{field_name} must be a path string")
    text = str(value)
    if not text or any(ord(character) < 32 for character in text):
        raise ValueError(
            f"{field_name} must be a non-empty path without control characters"
        )
    return Path(text).expanduser().resolve(strict=False)


def _validate_parameter_values(parameters: Mapping[str, Any]) -> List[Tuple[str, str]]:
    if not isinstance(parameters, Mapping):
        raise ValueError("parameters must be an object")
    if len(parameters) > MAX_COMSOL_PARAMETERS:
        raise ValueError(f"parameters may contain at most {MAX_COMSOL_PARAMETERS} entries")
    normalized: List[Tuple[str, str]] = []
    total_chars = 0
    for raw_name in sorted(parameters, key=lambda item: str(item)):
        if not isinstance(raw_name, str):
            raise ValueError("COMSOL parameter names must be strings")
        name = raw_name
        if not _PARAMETER_NAME_RE.match(name):
            raise ValueError(f"invalid COMSOL parameter name {name!r}")
        raw_value = parameters[raw_name]
        if not isinstance(raw_value, str):
            raise ValueError(f"COMSOL parameter {name!r} must be a string expression")
        value = raw_value.strip()
        if not value or "\x00" in value or "," in value:
            raise ValueError(
                f"COMSOL parameter {name!r} must be non-empty and cannot contain NUL or comma"
            )
        if any(ord(character) < 32 for character in value):
            raise ValueError(
                f"COMSOL parameter {name!r} cannot contain control characters"
            )
        if len(value) > MAX_COMSOL_PARAMETER_VALUE_CHARS:
            raise ValueError(
                f"COMSOL parameter {name!r} exceeds {MAX_COMSOL_PARAMETER_VALUE_CHARS} characters"
            )
        total_chars += len(name) + len(value)
        if total_chars > MAX_COMSOL_PARAMETER_TOTAL_CHARS:
            raise ValueError(
                "COMSOL parameter names and values exceed the aggregate "
                f"{MAX_COMSOL_PARAMETER_TOTAL_CHARS}-character limit"
            )
        normalized.append((name, value))
    return normalized


def build_batch_command(
    installation: ComsolInstallation, request: ComsolBatchRequest
) -> List[str]:
    """Build an argv list for documented COMSOL batch options (never a shell string)."""

    if not installation.batch_command or any(
        not isinstance(item, str)
        or not item
        or any(ord(character) < 32 for character in item)
        for item in installation.batch_command
    ):
        raise ValueError("installation.batch_command must contain safe argv strings")
    if not Path(installation.batch_command[0]).is_absolute():
        raise ValueError("installation.batch_command executable must be an absolute path")
    input_file = _safe_path(request.input_file, "input_file")
    output_file = _safe_path(request.output_file, "output_file")
    batch_log = _safe_path(request.batch_log, "batch_log")
    output_directory = _safe_path(request.output_directory, "output_directory")
    if request.cores is not None and (
        not isinstance(request.cores, int)
        or isinstance(request.cores, bool)
        or request.cores < 1
        or request.cores > MAX_COMSOL_CORES
    ):
        raise ValueError(f"cores must be an integer between 1 and {MAX_COMSOL_CORES}")
    if request.stop_time_seconds is not None and (
        not isinstance(request.stop_time_seconds, int)
        or isinstance(request.stop_time_seconds, bool)
        or request.stop_time_seconds < 1
        or request.stop_time_seconds > MAX_COMSOL_TIMEOUT_SECONDS
    ):
        raise ValueError(
            "stop_time_seconds must be an integer between 1 and "
            f"{MAX_COMSOL_TIMEOUT_SECONDS}"
        )
    if request.study is not None and (
        not isinstance(request.study, str) or not _COMSOL_TAG_RE.fullmatch(request.study)
    ):
        raise ValueError("study must be a valid COMSOL study tag")
    for field_name in ("use_batch_license", "continue_run", "recover"):
        if not isinstance(getattr(request, field_name), bool):
            raise ValueError(f"{field_name} must be a JSON boolean")

    parameters = _validate_parameter_values(request.parameters)
    argv = list(installation.batch_command)
    if request.cores is not None:
        argv.extend(["-np", str(request.cores)])
    if request.preferences_directory is not None:
        argv.extend(
            ["-prefsdir", str(_safe_path(request.preferences_directory, "preferences_directory"))]
        )
    argv.extend(
        [
            "-inputfile",
            str(input_file),
            "-outputfile",
            str(output_file),
            "-batchlog",
            str(batch_log),
            "-outputdir",
            str(output_directory),
        ]
    )
    if request.study:
        argv.extend(["-study", request.study])
    if parameters:
        argv.extend(["-pname", ",".join(name for name, _ in parameters)])
        argv.extend(["-plist", ",".join(value for _, value in parameters)])
    if request.use_batch_license:
        argv.append("-usebatchlic")
    if request.continue_run:
        argv.append("-continue")
    if request.recover:
        argv.append("-recover")
    if request.stop_time_seconds is not None:
        argv.extend(["-stoptime", str(request.stop_time_seconds)])
    return argv


def create_run_scoped_preferences(
    output_directory: Path | str,
    *,
    allow_external_file_access: bool = False,
) -> Path:
    """Create a run-local COMSOL preferences directory.

    COMSOL Java model exports can require ``security.external.filepermission``.
    Setting it to ``full`` is a meaningful permission elevation, so this helper
    does so only after an explicit caller decision and only in a preferences
    directory nested under the current run output.  Global COMSOL preferences
    are never modified.
    """

    output = _safe_path(output_directory, "output_directory")
    preferences = (output / "comsol-prefs").resolve(strict=False)
    if not preferences.is_relative_to(output):
        raise ValueError("preferences directory must remain inside the run output directory")
    preferences.mkdir(parents=True, exist_ok=True)
    lines = ["# MetaClaw run-scoped COMSOL preferences"]
    if allow_external_file_access:
        lines.append("security.external.filepermission=full")
    contents = "\n".join(lines) + "\n"
    target = preferences / "comsol.prefs"
    temporary = preferences / "comsol.prefs.tmp"
    temporary.write_text(contents, encoding="utf-8", newline="\n")
    temporary.replace(target)
    return preferences


def build_cancel_command(
    installation: ComsolInstallation,
    input_file: Path | str,
    *,
    stop_level: int = 100,
) -> List[str]:
    """Build COMSOL's documented stop request for a matching input model."""

    if not isinstance(stop_level, int) or not 1 <= stop_level <= 100:
        raise ValueError("stop_level must be an integer in [1, 100]")
    return [
        *installation.batch_command,
        "-stop",
        str(stop_level),
        "-inputfile",
        str(_safe_path(input_file, "input_file")),
    ]


def build_compile_command(
    installation: ComsolInstallation,
    java_file: Path | str,
    *,
    classpath: Optional[Sequence[Path | str]] = None,
) -> List[str]:
    """Build ``comsolcompile``/``comsol compile`` argv for a Java model file."""

    if not installation.compile_command:
        raise RuntimeError("COMSOL Java compiler command is unavailable")
    argv = list(installation.compile_command)
    for item in classpath or ():
        argv.extend(["-classpathadd", str(_safe_path(item, "classpath"))])
    argv.append(str(_safe_path(java_file, "java_file")))
    return argv


def build_comsol_subprocess_environment(
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Return the minimal inherited environment for licensed COMSOL helpers.

    COMSOL models and generated Java execute in a separate process and must not
    inherit unrelated MetaClaw/API credentials.  License references and ordinary
    Windows runtime paths are retained, but their values are never logged.
    """

    source = os.environ if environ is None else environ
    allowed = {name.casefold() for name in _ALLOWED_COMSOL_ENVIRONMENT_NAMES}
    sanitized: Dict[str, str] = {}
    for raw_name, raw_value in source.items():
        name = str(raw_name)
        value = str(raw_value)
        if name.casefold() not in allowed:
            continue
        if not name or "=" in name or "\x00" in name or "\x00" in value:
            raise ValueError(f"invalid COMSOL subprocess environment entry: {name!r}")
        sanitized[name] = value
    return sanitized


_FAILURE_PATTERNS: Tuple[Tuple[str, re.Pattern[str], bool], ...] = (
    (
        "security_permission_denied",
        re.compile(
            r"(java\.security\.AccessControlException|access denied.*java\.io\.FilePermission|"
            r"security\.external\.filepermission)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "license_unavailable",
        re.compile(
            r"(license (?:checkout|error|manager|server).*(?:failed|unavailable|denied|error)|"
            r"no valid license|licensed number of users already reached|flexnet licensing error)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "missing_module",
        re.compile(
            r"(requires? (?:the )?.* module|not licensed for|feature .* not available in the license)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "nonconvergence",
        re.compile(
            r"(failed to find a solution|did not converge|no convergence|nonconvergen|"
            r"maximum number of (?:newton|nonlinear) iterations)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "out_of_memory",
        re.compile(
            r"(out of memory|insufficient memory|cannot allocate memory|java heap space|std::bad_alloc)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "gpu_unavailable",
        re.compile(
            r"(cudss|cuda|nvidia).*(not available|not found|unsupported|incompatible|failed|error)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "invalid_model",
        re.compile(
            r"(failed to load model|invalid model|unknown physics interface|unknown feature|"
            r"file .* is not a valid.*mph|the following feature has encountered a problem)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "solver_error",
        re.compile(
            r"(^|\n)\s*(?:/\s*)?\*{3,}\s*Error\s*\*{3,}|Exception in thread|"
            r"com\.comsol\.util\.exceptions\.|Cannot evaluate expression|"
            r"Failed to evaluate expression",
            re.IGNORECASE,
        ),
        False,
    ),
)

_LICENSE_CHECKOUT_SUCCESS_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:license\s+)?feature\s+[A-Za-z0-9_.:-]+\s+"
        r"(?:was\s+)?checked\s+out\s+successfully[.!]?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*license\s+checkout(?:\s+for\s+[A-Za-z0-9_.:-]+)?\s+"
        r"(?:was\s+)?(?:successful|succeeded)[.!]?\s*$",
        re.IGNORECASE,
    ),
)

_LICENSE_CHECKOUT_NEGATIVE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:not|never)\s+(?:been\s+)?checked out\b", re.IGNORECASE),
    re.compile(
        r"\b(?:license|feature|checkout)\b.{0,120}"
        r"\b(?:failed|denied|refused|unavailable|not available|not granted)\b",
        re.IGNORECASE,
    ),
)


def _positive_license_checkout_evidence(text: str) -> List[str]:
    """Extract bounded, explicit positive checkout lines; inference is insufficient."""

    evidence: List[str] = []
    for raw_line in str(text or "").splitlines():
        line = " ".join(raw_line.split())[:500]
        explicitly_negative = any(
            pattern.search(line) for pattern in _LICENSE_CHECKOUT_NEGATIVE_PATTERNS
        )
        if (
            line
            and not explicitly_negative
            and any(pattern.search(line) for pattern in _LICENSE_CHECKOUT_SUCCESS_PATTERNS)
        ):
            evidence.append(line)
        if len(evidence) >= 20:
            break
    return evidence

_SUCCESS_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsolver (?:terminated|completed|finished) successfully\b", re.IGNORECASE),
    re.compile(r"\bsolution (?:completed|converged)\b", re.IGNORECASE),
    re.compile(r"\bstationary solver\b.*\bconverged\b", re.IGNORECASE),
    re.compile(r"\btime-dependent solver\b.*\bdone\b", re.IGNORECASE),
    re.compile(r"Current Progress\s*:\s*100\s*%\s*-\s*Done", re.IGNORECASE),
)


def _sanitize_evidence_line(line: str) -> str:
    value = re.sub(r"\b\d{1,5}@[A-Za-z0-9_.-]+\b", "<license-server>", line.strip())
    value = re.sub(r"\s+", " ", value)
    return value[:500]


def _matching_evidence(text: str, pattern: re.Pattern[str], limit: int = 5) -> List[str]:
    evidence: List[str] = []
    for line in text.splitlines():
        if pattern.search(line):
            sanitized = _sanitize_evidence_line(line)
            if sanitized and sanitized not in evidence:
                evidence.append(sanitized)
            if len(evidence) >= limit:
                break
    return evidence


def classify_comsol_failure(
    *,
    returncode: Optional[int],
    log_text: str,
    timed_out: bool = False,
    cancelled: bool = False,
    output_exists: Optional[bool] = None,
    launch_error: bool = False,
    process_stopped: bool = True,
) -> Optional[Dict[str, Any]]:
    """Classify a COMSOL failure from process state and solver log evidence."""

    if timed_out:
        return {
            "category": "timeout",
            "message": (
                "COMSOL execution exceeded its wall-clock timeout"
                if process_stopped
                else "COMSOL execution timed out and owned-process cleanup could not be verified"
            ),
            "retryable": True,
            "evidence": [] if process_stopped else ["process_stopped=false"],
        }
    if cancelled:
        return {
            "category": "cancelled",
            "message": "COMSOL execution was cancelled",
            "retryable": True,
            "evidence": [],
        }
    if launch_error or returncode is None:
        return {
            "category": "process_launch_error",
            "message": "COMSOL batch process did not start or expose an exit status",
            "retryable": False,
            "evidence": [],
        }
    if not process_stopped:
        return {
            "category": "process_cleanup_unverified",
            "message": "COMSOL process cleanup could not be verified",
            "retryable": False,
            "evidence": ["process_stopped=false"],
        }
    for category, pattern, retryable in _FAILURE_PATTERNS:
        evidence = _matching_evidence(log_text, pattern)
        if evidence:
            return {
                "category": category,
                "message": evidence[0],
                "retryable": retryable,
                "evidence": evidence,
            }
    if returncode not in (None, 0):
        return {
            "category": "process_error",
            "message": f"COMSOL batch process exited with code {returncode}",
            "retryable": False,
            "evidence": [],
        }
    if output_exists is False:
        return {
            "category": "output_missing",
            "message": "COMSOL reported completion but did not create the requested output model",
            "retryable": False,
            "evidence": [],
        }
    return None


def _last_number(text: str, patterns: Iterable[re.Pattern[str]]) -> Optional[float]:
    value: Optional[float] = None
    for pattern in patterns:
        for match in pattern.finditer(text):
            try:
                value = float(match.group(1).replace(",", ""))
            except (ValueError, IndexError):
                continue
    return value


def _maximum_number(text: str, pattern: re.Pattern[str]) -> Optional[float]:
    values: List[float] = []
    for match in pattern.finditer(text):
        try:
            values.append(float(match.group(1).replace(",", "")))
        except (ValueError, IndexError):
            continue
    return max(values) if values else None


def _last_integer(text: str, pattern: re.Pattern[str]) -> Optional[int]:
    value: Optional[int] = None
    for match in pattern.finditer(text):
        try:
            value = int(match.group(1).replace(",", ""))
        except (ValueError, IndexError):
            continue
    return value


def _last_estimate_vector(text: str, label: str) -> List[float]:
    pattern = re.compile(
        rf"{re.escape(label)} error estimates for segregated groups\s*\r?\n\s*([^\r\n]+)",
        re.IGNORECASE,
    )
    result: List[float] = []
    for match in pattern.finditer(text):
        try:
            values = [float(item.strip()) for item in match.group(1).split(",") if item.strip()]
        except ValueError:
            continue
        if values:
            result = values
    return result


def parse_comsol_log(text: str) -> Dict[str, Any]:
    """Extract conservative solver/fidelity metadata from a COMSOL batch log."""

    failure = classify_comsol_failure(returncode=0, log_text=text)
    success_evidence: List[str] = []
    for pattern in _SUCCESS_PATTERNS:
        success_evidence.extend(_matching_evidence(text, pattern, limit=3))
    if re.search(r"^\s*Saving model\s*:", text, re.IGNORECASE | re.MULTILINE) and re.search(
        r"^\s*Total time\s*:", text, re.IGNORECASE | re.MULTILINE
    ):
        success_evidence.extend(
            _matching_evidence(
                text, re.compile(r"^\s*(?:Saving model|Total time)\s*:", re.IGNORECASE), limit=3
            )
        )
    success_evidence = list(dict.fromkeys(success_evidence))[:5]
    if failure and failure["category"] == "nonconvergence":
        convergence_state = "not_converged"
        convergence_evidence = failure["evidence"]
    elif success_evidence:
        convergence_state = "completed"
        convergence_evidence = success_evidence
    else:
        convergence_state = "unknown"
        convergence_evidence = []

    solver_name: Optional[str] = None
    solver_patterns = (
        ("cuDSS", re.compile(r"\bcudss\b", re.IGNORECASE)),
        ("PARDISO", re.compile(r"\bpardiso\b", re.IGNORECASE)),
        ("MUMPS", re.compile(r"\bmumps\b", re.IGNORECASE)),
        ("SPOOLES", re.compile(r"\bspooles\b", re.IGNORECASE)),
        ("FGMRES", re.compile(r"\bfgmres\b", re.IGNORECASE)),
        ("GMRES", re.compile(r"\bgmres\b", re.IGNORECASE)),
        ("geometric multigrid", re.compile(r"geometric multigrid", re.IGNORECASE)),
    )
    for name, pattern in solver_patterns:
        if pattern.search(text):
            solver_name = name
            break
    if solver_name is None and re.search(r"\bstationary solver\b", text, re.IGNORECASE):
        solver_name = (
            "COMSOL Stationary Segregated"
            if re.search(r"\bsegregated solver\b", text, re.IGNORECASE)
            else "COMSOL Stationary"
        )

    activation_patterns = (
        re.compile(r"(?:using|started|selected|running).{0,80}\bcudss\b", re.IGNORECASE),
        re.compile(r"\bcudss\b.{0,80}(?:using|on)\s+(?:an?\s+)?(?:nvidia\s+)?gpu", re.IGNORECASE),
        re.compile(r"\bgpu-accelerated\b.{0,80}\bcudss\b", re.IGNORECASE),
    )
    gpu_evidence: List[str] = []
    if not failure or failure["category"] != "gpu_unavailable":
        for pattern in activation_patterns:
            gpu_evidence.extend(_matching_evidence(text, pattern, limit=3))
    gpu_evidence = list(dict.fromkeys(gpu_evidence))[:5]
    gpu_activated = bool(gpu_evidence)

    precision: Optional[str] = None
    if re.search(r"\bdouble precision\b|\bfp64\b", text, re.IGNORECASE):
        precision = "double"
    elif re.search(r"\bsingle precision\b|\bfp32\b", text, re.IGNORECASE):
        precision = "single"

    mesh = {
        "vertices": _last_integer(
            text, re.compile(r"number of mesh vertices\s*[:=]\s*([\d,]+)", re.IGNORECASE)
        ),
        "elements": _last_integer(
            text,
            re.compile(r"(?:number of (?:domain )?elements|mesh elements)\s*[:=]\s*([\d,]+)", re.IGNORECASE),
        ),
        "degrees_of_freedom": _last_integer(
            text, re.compile(r"degrees of freedom(?: solved for)?\s*[:=]\s*([\d,]+)", re.IGNORECASE)
        ),
    }
    residual = _last_number(
        text,
        (
            re.compile(r"relative residual\s*[:=]\s*([0-9.eE+-]+)", re.IGNORECASE),
            re.compile(r"estimated relative error\s*[:=]\s*([0-9.eE+-]+)", re.IGNORECASE),
        ),
    )
    runtime_seconds = _last_number(
        text,
        (
            re.compile(r"solution time\s*[:=]\s*([0-9.eE+-]+)\s*s(?:ec(?:ond)?s?)?\b", re.IGNORECASE),
            re.compile(r"computation time\s*[:=]\s*([0-9.eE+-]+)\s*s(?:ec(?:ond)?s?)?\b", re.IGNORECASE),
            re.compile(r"total time\s*[:=]\s*([0-9.eE+-]+)\s*s(?:ec(?:ond)?s?)?\b", re.IGNORECASE),
        ),
    )
    if runtime_seconds is None:
        minutes = _last_number(
            text,
            (re.compile(r"solution time\s*[:=]\s*([0-9.eE+-]+)\s*min", re.IGNORECASE),),
        )
        if minutes is not None:
            runtime_seconds = minutes * 60.0

    method: Optional[str] = None
    for label, pattern in (
        (
            "finite_element",
            re.compile(
                r"\bfinite element (?:method|formulation|discretization|shape functions?)\b|\bFEM\b",
                re.IGNORECASE,
            ),
        ),
        (
            "boundary_element",
            re.compile(r"\bboundary element (?:method|formulation|solver)\b|\bBEM\b", re.IGNORECASE),
        ),
        (
            "finite_volume",
            re.compile(r"\bfinite volume (?:method|formulation|discretization)\b|\bFVM\b", re.IGNORECASE),
        ),
    ):
        if pattern.search(text):
            method = label
            break

    solution_error_vectors = _last_estimate_vector(text, "Solution")
    residual_error_vectors = _last_estimate_vector(text, "Residual")
    if residual is None and residual_error_vectors:
        residual = max(abs(value) for value in residual_error_vectors)
    segregated_iterations = _last_integer(
        text, re.compile(r"Segregated solver iteration\s+(\d+)\s*\.", re.IGNORECASE)
    )
    peak_memory_mb = _maximum_number(
        text, re.compile(r"Physical memory\s*[:=]\s*([0-9.eE+-]+)\s*MB", re.IGNORECASE)
    )

    return {
        "comsol_version": _parse_version(text),
        "numerical_method": method,
        "solver_name": solver_name,
        "precision": precision,
        "mesh_statistics": mesh,
        "residual_or_error_estimate": residual,
        "solution_error_estimates": solution_error_vectors,
        "residual_error_estimates": residual_error_vectors,
        "segregated_iterations": segregated_iterations,
        "runtime_seconds": runtime_seconds,
        "peak_memory_bytes": int(peak_memory_mb * 1024**2) if peak_memory_mb is not None else None,
        "convergence": {
            "state": convergence_state,
            "evidence": convergence_evidence,
        },
        "gpu": {
            "activated": gpu_activated,
            "activation_verified_from_log": gpu_activated,
            "evidence": gpu_evidence,
        },
        "failure": failure,
    }


def _read_text_bounded(path: Path, maximum_bytes: int = 16 * 1024 * 1024) -> str:
    if not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > maximum_bytes:
                handle.seek(-maximum_bytes, os.SEEK_END)
            data = handle.read(maximum_bytes)
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _drain_stream_tail(
    stream: Any,
    tail: bytearray,
    totals: Dict[str, int],
    key: str,
    *,
    maximum_bytes: int,
) -> None:
    """Drain a subprocess pipe continuously while retaining only a bounded tail."""

    try:
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                break
            payload = chunk.encode("utf-8", errors="replace") if isinstance(chunk, str) else bytes(chunk)
            totals[key] += len(payload)
            if maximum_bytes <= 0:
                continue
            tail.extend(payload)
            excess = len(tail) - maximum_bytes
            if excess > 0:
                del tail[:excess]
    except (OSError, ValueError):
        return
    finally:
        try:
            stream.close()
        except (AttributeError, OSError):
            pass


def _decode_log_tail(payload: bytearray) -> str:
    return bytes(payload).decode("utf-8", errors="replace")


def _normalize_comsol_timeout(timeout_seconds: Optional[float]) -> float:
    effective_timeout = (
        DEFAULT_COMSOL_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds)
    )
    if (
        not math.isfinite(effective_timeout)
        or effective_timeout <= 0
        or effective_timeout > MAX_COMSOL_TIMEOUT_SECONDS
    ):
        raise ValueError(
            "timeout_seconds must be greater than 0 and at most "
            f"{MAX_COMSOL_TIMEOUT_SECONDS}"
        )
    return effective_timeout


def _normalize_cancellation_grace(value: float) -> float:
    if isinstance(value, bool):
        raise ValueError("cancellation_grace_seconds must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("cancellation_grace_seconds must be a finite number") from exc
    if (
        not math.isfinite(parsed)
        or parsed <= 0
        or parsed > MAX_COMSOL_CANCELLATION_GRACE_SECONDS
    ):
        raise ValueError(
            "cancellation_grace_seconds must be greater than 0 and at most "
            f"{MAX_COMSOL_CANCELLATION_GRACE_SECONDS}"
        )
    return parsed


def _isolated_popen_options() -> Dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _process_has_stopped(process: Any) -> bool:
    try:
        return process.poll() is not None
    except (AttributeError, OSError):
        return getattr(process, "returncode", None) is not None


def _force_kill_owned_process_tree(
    process: Any,
    *,
    environment: Mapping[str, str],
    command_runner: Callable[..., Any],
) -> None:
    """Best-effort hard stop for the process group created by this module."""

    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        try:
            process.kill()
        except (AttributeError, OSError):
            pass
        return
    if os.name == "nt":
        try:
            system_root = next(
                (
                    value
                    for name, value in environment.items()
                    if name.casefold() == "systemroot" and value
                ),
                "",
            )
            taskkill = (
                str(Path(system_root) / "System32" / "taskkill.exe")
                if system_root
                else "taskkill.exe"
            )
            completed = command_runner(
                [taskkill, "/PID", str(pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
                check=False,
                timeout=30.0,
                env=dict(environment),
            )
            if getattr(completed, "returncode", 1) == 0:
                return
        except (OSError, subprocess.SubprocessError, TypeError):
            pass
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
            return
        except (OSError, ProcessLookupError):
            pass
    try:
        process.kill()
    except (AttributeError, OSError):
        pass


def _run_bounded_subprocess(
    command: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: Optional[float],
    installation: ComsolInstallation,
    authorization: ComsolNativeLaunchAuthorization,
    expected_input_file: Path,
    expected_input_sha256: str,
    cancellation_grace_seconds: float = 10.0,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    command_runner: Callable[..., Any] = subprocess.run,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run one authorization-bound COMSOL compiler helper."""

    effective_timeout = _normalize_comsol_timeout(timeout_seconds)
    grace = _normalize_cancellation_grace(cancellation_grace_seconds)
    if not command or any(
        not isinstance(item, str)
        or not item
        or any(ord(character) < 32 for character in item)
        for item in command
    ):
        raise ValueError("helper command must contain safe argv strings")
    working_directory = _safe_path(cwd, "cwd")
    if not working_directory.is_dir():
        raise ValueError("cwd must be an existing directory")
    launch_identity = _require_comsol_native_authorization(
        installation,
        authorization,
        input_file=expected_input_file,
        expected_input_sha256=expected_input_sha256,
        environ=environ,
        executable_kind="compile",
    )
    requested_executable = _command_executable_path(command, "COMSOL compile")
    if os.path.normcase(str(requested_executable)) != os.path.normcase(
        str(launch_identity["executable"])
    ):
        raise ValueError("COMSOL compile command escaped the authorized executable")
    process_environment = build_comsol_subprocess_environment(environ)
    process = popen_factory(
        list(command),
        cwd=str(working_directory),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        shell=False,
        env=process_environment,
        **_isolated_popen_options(),
    )
    tails = {"stdout": bytearray(), "stderr": bytearray()}
    totals = {"stdout": 0, "stderr": 0}
    drain_threads: List[threading.Thread] = []
    for name in ("stdout", "stderr"):
        stream = getattr(process, name, None)
        if stream is None:
            continue
        thread = threading.Thread(
            target=_drain_stream_tail,
            args=(stream, tails[name], totals, name),
            kwargs={"maximum_bytes": MAX_COMSOL_LOG_BYTES_PER_STREAM},
            daemon=True,
            name=f"comsol-helper-{name}-drain",
        )
        thread.start()
        drain_threads.append(thread)

    timed_out = False
    try:
        process.wait(timeout=effective_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _force_kill_owned_process_tree(
            process,
            environment=process_environment,
            command_runner=command_runner,
        )
        try:
            process.wait(timeout=grace)
        except (AttributeError, OSError, subprocess.SubprocessError):
            pass
    finally:
        if not _process_has_stopped(process):
            _force_kill_owned_process_tree(
                process,
                environment=process_environment,
                command_runner=command_runner,
            )
            try:
                process.wait(timeout=grace)
            except (AttributeError, OSError, subprocess.SubprocessError):
                pass
        for thread in drain_threads:
            thread.join(timeout=max(1.0, grace))
    executable_sha256_after = _hash_file(requested_executable)
    input_sha256_after = _hash_file(expected_input_file)
    return {
        "returncode": getattr(process, "returncode", None),
        "timed_out": timed_out,
        "stdout": _decode_log_tail(tails["stdout"]),
        "stderr": _decode_log_tail(tails["stderr"]),
        "stdout_total_bytes": totals["stdout"],
        "stderr_total_bytes": totals["stderr"],
        "stdout_truncated": totals["stdout"] > len(tails["stdout"]),
        "stderr_truncated": totals["stderr"] > len(tails["stderr"]),
        "process_stopped": _process_has_stopped(process),
        "native_launch_identity": launch_identity,
        "runtime_identity_verified": bool(
            executable_sha256_after == launch_identity["executable_sha256"]
            and input_sha256_after == launch_identity["input_sha256"]
        ),
        "compile_executable_sha256_after": executable_sha256_after,
        "input_sha256_after": input_sha256_after,
    }


def execute_comsol_batch(
    installation: ComsolInstallation,
    request: ComsolBatchRequest,
    *,
    authorization: ComsolNativeLaunchAuthorization | None = None,
    expected_input_sha256: str | None = None,
    timeout_seconds: Optional[float] = DEFAULT_COMSOL_TIMEOUT_SECONDS,
    cancellation_grace_seconds: float = 10.0,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    command_runner: Callable[..., Any] = subprocess.run,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Execute one authorized COMSOL batch process with bounded log tails.

    The helper is deliberately unusable as a generic subprocess primitive:
    both the caller and the server must bind the reviewed profile, problem,
    template, executable, and this exact process input before ``Popen``.
    """

    effective_timeout = _normalize_comsol_timeout(timeout_seconds)
    grace = _normalize_cancellation_grace(cancellation_grace_seconds)
    process_environment = build_comsol_subprocess_environment(environ)

    command = build_batch_command(installation, request)
    input_file = _safe_path(request.input_file, "input_file")
    output_directory = _safe_path(request.output_directory, "output_directory")
    output_file = _safe_path(request.output_file, "output_file")
    batch_log = _safe_path(request.batch_log, "batch_log")
    if not input_file.is_file():
        raise ValueError("input_file must be an existing regular file")
    if not isinstance(expected_input_sha256, str):
        raise ValueError("expected_input_sha256 is required for COMSOL execution")
    launch_identity = _require_comsol_native_authorization(
        installation,
        authorization,
        input_file=input_file,
        expected_input_sha256=expected_input_sha256,
        environ=environ,
        executable_kind="batch",
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    batch_log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    cancelled = False
    stdout_tail = bytearray()
    stderr_tail = bytearray()
    stream_totals = {"stdout": 0, "stderr": 0}
    returncode: Optional[int] = None
    process: Any = None
    launch_error = False
    drain_threads: List[threading.Thread] = []
    try:
        process = popen_factory(
            command,
            cwd=str(output_directory),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            shell=False,
            env=process_environment,
            **_isolated_popen_options(),
        )
        for stream_name, stream, tail in (
            ("stdout", getattr(process, "stdout", None), stdout_tail),
            ("stderr", getattr(process, "stderr", None), stderr_tail),
        ):
            if stream is None:
                continue
            thread = threading.Thread(
                target=_drain_stream_tail,
                args=(stream, tail, stream_totals, stream_name),
                kwargs={"maximum_bytes": MAX_COMSOL_LOG_BYTES_PER_STREAM},
                daemon=True,
                name=f"comsol-{stream_name}-drain",
            )
            thread.start()
            drain_threads.append(thread)
        try:
            process.wait(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            cancelled = True
            try:
                command_runner(
                    build_cancel_command(installation, request.input_file),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=grace,
                    check=False,
                    shell=False,
                    env=process_environment,
                )
            except (OSError, subprocess.SubprocessError, TypeError):
                pass
            try:
                process.wait(timeout=grace)
            except (AttributeError, OSError, subprocess.TimeoutExpired):
                _force_kill_owned_process_tree(
                    process,
                    environment=process_environment,
                    command_runner=command_runner,
                )
                try:
                    process.wait(timeout=grace)
                except (AttributeError, OSError, subprocess.SubprocessError):
                    cancelled = True
        returncode = getattr(process, "returncode", None)
    except OSError as exc:
        launch_error = True
        payload = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")
        stderr_tail.extend(payload[-MAX_COMSOL_LOG_BYTES_PER_STREAM:])
        stream_totals["stderr"] += len(payload)
    finally:
        if process is not None and not _process_has_stopped(process):
            _force_kill_owned_process_tree(
                process,
                environment=process_environment,
                command_runner=command_runner,
            )
            try:
                process.wait(timeout=grace)
            except (AttributeError, OSError, subprocess.SubprocessError):
                pass
        for thread in drain_threads:
            thread.join(timeout=max(1.0, grace))
        if process is not None:
            returncode = getattr(process, "returncode", returncode)

    elapsed = time.monotonic() - started
    executable_sha256_after = _hash_file(Path(str(launch_identity["executable"])))
    input_sha256_after = _hash_file(input_file)
    runtime_identity_verified = bool(
        executable_sha256_after == launch_identity["executable_sha256"]
        and input_sha256_after == launch_identity["input_sha256"]
    )
    batch_text = _read_text_bounded(batch_log)
    stdout = _decode_log_tail(stdout_tail)
    stderr = _decode_log_tail(stderr_tail)
    combined = "\n".join(part for part in (batch_text, stdout or "", stderr or "") if part)
    return {
        "command": command,
        "returncode": returncode,
        "timed_out": timed_out,
        "cancelled": cancelled,
        "launch_error": launch_error,
        "process_stopped": process is None or _process_has_stopped(process),
        "stdout": stdout or "",
        "stderr": stderr or "",
        "stdout_total_bytes": stream_totals["stdout"],
        "stderr_total_bytes": stream_totals["stderr"],
        "stdout_truncated": stream_totals["stdout"] > len(stdout_tail),
        "stderr_truncated": stream_totals["stderr"] > len(stderr_tail),
        "batch_log_text": batch_text,
        "combined_log_text": combined,
        "wall_clock_seconds": elapsed,
        "native_launch_identity": launch_identity,
        "runtime_identity_verified": runtime_identity_verified,
        "batch_executable_sha256_after": executable_sha256_after,
        "input_sha256_after": input_sha256_after,
    }


_DEFAULT_FIELD_EXPORTS: Dict[str, Tuple[str, str, str]] = {
    "electric_potential": ("V", "Electric potential", "V"),
    "temperature": ("T", "Temperature", "K"),
    "displacement_x": ("u", "Displacement x", "m"),
    "displacement_y": ("v", "Displacement y", "m"),
    "displacement_z": ("w", "Displacement z", "m"),
    "von_mises_stress": ("solid.mises", "von Mises stress", "Pa"),
    "electric_field_norm": ("ec.normE", "Electric field norm", "V/m"),
    "resistive_power_loss_density": ("ec.Qh", "Joule heat source", "W/m^3"),
    "electromagnetic_power_loss_density": ("emw.Qh", "Electromagnetic heat source", "W/m^3"),
    "electric_field_x": ("emw.Ex", "Electric field x", "V/m"),
    "electric_field_y": ("emw.Ey", "Electric field y", "V/m"),
    "electric_field_z": ("emw.Ez", "Electric field z", "V/m"),
    "magnetic_field_x": ("emw.Hx", "Magnetic field x", "A/m"),
    "magnetic_field_y": ("emw.Hy", "Magnetic field y", "A/m"),
    "magnetic_field_z": ("emw.Hz", "Magnetic field z", "A/m"),
    "current_density_x": ("ec.Jx", "Current density x", "A/m^2"),
    "current_density_y": ("ec.Jy", "Current density y", "A/m^2"),
    "current_density_z": ("ec.Jz", "Current density z", "A/m^2"),
}


def resolve_far_field_output_contracts(
    problem: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Lower a validated RF far-field request to a deterministic no-launch plan.

    COMSOL far-field operators are angular functions and must not be evaluated
    by the physical mesh-vertex ``Interp`` exporter used for near fields.  This
    function records the exact reviewed feature, dataset, source-normalization,
    and angular-grid binding while deliberately keeping live export disabled.
    The packaged generator/parser are inert primitives; template binding and
    live result certification remain separate fail-closed gates.
    """

    template = problem.get("template")
    template_id = template.get("id") if isinstance(template, Mapping) else None
    if template_id != "rf_farfield_probe":
        return []
    validation_errors = validate_multiphysics_problem(problem)
    if validation_errors:
        raise ValueError("; ".join(validation_errors))
    outputs = problem.get("far_field_outputs")
    if not isinstance(outputs, list):  # Defensive; semantic validation is authoritative.
        raise ValueError("far_field_outputs must be a list")

    contracts: List[Dict[str, Any]] = []
    for output in outputs:
        theta = output["theta"]
        phi = output["phi"]
        theta_count = int(round((float(theta["stop"]) - float(theta["start"])) / float(theta["step"]))) + 1
        phi_count = int(round((float(phi["stop"]) - float(phi["start"])) / float(phi["step"]))) + 1
        operator = str(output["comsol_expression"])
        contracts.append(
            {
                "kind": "far_field_csv",
                "output_id": str(output["id"]),
                "quantity": str(output["quantity"]),
                "unit": str(output["unit"]),
                "operator": operator,
                "operator_call": (
                    f"{operator}(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta))"
                ),
                "far_field_variable": str(output["far_field_variable"]),
                "source_normalization": str(output["source_normalization"]),
                "coordinate_system": str(output["coordinate_system"]),
                "theta": copy.deepcopy(theta),
                "phi": copy.deepcopy(phi),
                "grid_samples": [theta_count, phi_count],
                "point_count": theta_count * phi_count,
                "feature_bindings": {
                    key: str(output[key])
                    for key in (
                        "component_tag",
                        "geometry_tag",
                        "mesh_tag",
                        "study_tag",
                        "dataset_tag",
                        "source_feature_tag",
                        "far_field_domain_feature_tag",
                        "far_field_calculation_feature_tag",
                    )
                },
                "geometry_material_excitation_setup_mutation": "forbidden",
                "near_field_mesh_vertex_interp_reuse": False,
                "angular_export_primitive_packaged": True,
                "readback_parser_packaged": True,
                "primitive_scope": "java_generation_and_csv_validation_only",
                "live_export_supported": False,
                "launch_permitted": False,
                "blocking_reason": (
                    "template_binding_and_live_far_field_result_certification_not_packaged"
                ),
            }
        )
    return contracts


def resolve_field_exports(problem: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Resolve solver-independent requested fields to explicit COMSOL expressions.

    Unknown fields are rejected unless the request includes a reviewed
    ``comsol_expression``.  Vector requests expand to components so that
    mesh-vertex alignment remains unambiguous; RF vectors may bind an explicit,
    validated COMSOL physics-interface tag.
    """

    resolved: List[Dict[str, str]] = []
    for index, item in enumerate(problem.get("requested_fields", [])):
        if not isinstance(item, Mapping):
            raise ValueError(f"requested_fields[{index}] must be an object")
        name = str(item.get("name") or item.get("id") or "").strip()
        if not name:
            raise ValueError(f"requested_fields[{index}] requires name")
        if name == "displacement":
            for component in ("displacement_x", "displacement_y", "displacement_z"):
                expression, description, unit = _DEFAULT_FIELD_EXPORTS[component]
                resolved.append(
                    {"name": component, "expression": expression, "description": description, "unit": unit}
                )
            continue
        if name in {"electric_field", "magnetic_field"}:
            if item.get("comsol_expression") or item.get("expression"):
                raise ValueError(
                    f"requested vector field {name!r} cannot use one scalar COMSOL expression; "
                    "use comsol_interface_tag or request its x/y/z components explicitly"
                )
            raw_interface_tag = item.get("comsol_interface_tag", "emw")
            if not isinstance(raw_interface_tag, str) or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_]*", raw_interface_tag
            ):
                raise ValueError(
                    f"requested vector field {name!r} has an invalid comsol_interface_tag"
                )
            prefix = "electric_field" if name == "electric_field" else "magnetic_field"
            variable_prefix = "E" if name == "electric_field" else "H"
            for axis in ("x", "y", "z"):
                component = f"{prefix}_{axis}"
                _, description, unit = _DEFAULT_FIELD_EXPORTS[component]
                resolved.append(
                    {
                        "name": component,
                        "expression": f"{raw_interface_tag}.{variable_prefix}{axis}",
                        "description": description,
                        "unit": unit,
                    }
                )
            continue
        if name == "current_density":
            for component in ("current_density_x", "current_density_y", "current_density_z"):
                expression, description, unit = _DEFAULT_FIELD_EXPORTS[component]
                resolved.append(
                    {"name": component, "expression": expression, "description": description, "unit": unit}
                )
            continue
        default = _DEFAULT_FIELD_EXPORTS.get(name)
        explicit = item.get("comsol_expression") or item.get("expression")
        if explicit:
            expression = str(explicit).strip()
            description = str(item.get("description") or name.replace("_", " "))
            unit = str(item.get("unit") or "1")
        elif default:
            expression, description, unit = default
        else:
            raise ValueError(
                f"requested field {name!r} has no built-in COMSOL expression; "
                "provide comsol_expression explicitly"
            )
        if not expression or any(char in expression for char in ("\x00", "\r", "\n")):
            raise ValueError(f"requested field {name!r} has an invalid COMSOL expression")
        resolved.append(
            {"name": name, "expression": expression, "description": description, "unit": unit}
        )

    deduplicated: Dict[Tuple[str, str], Dict[str, str]] = {}
    for item in resolved:
        deduplicated[(item["name"], item["expression"])] = item
    return list(deduplicated.values())


def _java_string(value: Any) -> str:
    return java_string_literal(str(value))


def _java_string_array(values: Iterable[Any]) -> str:
    return "new String[] {" + ", ".join(_java_string(item) for item in values) + "}"


def _validated_comsol_text(value: Any, field_name: str, *, limit: int = 512) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    text = value.strip()
    if not text or len(text) > limit or any(ord(character) < 32 for character in text):
        raise ValueError(
            f"{field_name} must be non-empty, at most {limit} characters, and contain no controls"
        )
    return text


def render_far_field_angular_export_java(
    *,
    input_model: Path | str,
    output_directory: Path | str,
    expected_input_sha256: str,
    grid: ComsolFarFieldGridContract = ComsolFarFieldGridContract(),
    dataset_tag: str = "dset1",
    expression: str = "emw.rGaindBEfar",
    unit: str = "1",
    solution_number: int = 1,
    outer_solution_number: int = 1,
    plot_group_tag: Optional[str] = None,
    radiation_pattern_tag: Optional[str] = None,
    angle_attribute_tag: Optional[str] = None,
    plot_export_tag: Optional[str] = None,
    csv_name: str = "far_field_realized_gain.csv",
    class_name: str = "MetaClawFarFieldExport",
) -> Tuple[str, Dict[str, Path]]:
    """Render, but never execute, a COMSOL 6.2 angular far-field exporter.

    The generated Model Java class loads an existing model, creates a process-local
    3D ``RadiationPattern`` and Plot export, and writes one bounded CSV target.
    It deliberately never saves or mutates the source MPH container.  Calling
    COMSOL remains outside this primitive and is not authorized here.
    """

    if not isinstance(grid, ComsolFarFieldGridContract):
        raise ValueError("grid must be a ComsolFarFieldGridContract")
    if not _COMSOL_TAG_RE.fullmatch(class_name) or class_name in _JAVA_RESERVED_WORDS:
        raise ValueError("class_name must be a valid simple Java identifier")
    if not isinstance(expected_input_sha256, str) or not _SHA256_RE.fullmatch(
        expected_input_sha256
    ):
        raise ValueError("expected_input_sha256 must be exactly 64 hexadecimal characters")
    expected_input_sha256 = expected_input_sha256.lower()
    if (
        isinstance(solution_number, bool)
        or not isinstance(solution_number, int)
        or solution_number < 1
    ):
        raise ValueError("solution_number must be a positive integer")
    if (
        isinstance(outer_solution_number, bool)
        or not isinstance(outer_solution_number, int)
        or outer_solution_number < 1
    ):
        raise ValueError("outer_solution_number must be a positive integer")
    tag_suffix = expected_input_sha256[:12]
    tags = {
        "dataset_tag": dataset_tag,
        "plot_group_tag": (
            plot_group_tag
            if plot_group_tag is not None
            else f"metaclaw_ff_pg_{tag_suffix}"
        ),
        "radiation_pattern_tag": (
            radiation_pattern_tag
            if radiation_pattern_tag is not None
            else f"metaclaw_ff_rp_{tag_suffix}"
        ),
        "angle_attribute_tag": (
            angle_attribute_tag
            if angle_attribute_tag is not None
            else f"metaclaw_ff_angles_{tag_suffix}"
        ),
        "plot_export_tag": (
            plot_export_tag
            if plot_export_tag is not None
            else f"metaclaw_ff_export_{tag_suffix}"
        ),
    }
    for field_name, tag in tags.items():
        if not isinstance(tag, str) or not _COMSOL_TAG_RE.fullmatch(tag):
            raise ValueError(f"{field_name} must be a valid COMSOL tag")
    dataset_tag = tags["dataset_tag"]
    plot_group_tag = tags["plot_group_tag"]
    radiation_pattern_tag = tags["radiation_pattern_tag"]
    angle_attribute_tag = tags["angle_attribute_tag"]
    plot_export_tag = tags["plot_export_tag"]
    expression = _validated_comsol_text(expression, "expression")
    unit = _validated_comsol_text(unit, "unit", limit=64)
    if not isinstance(csv_name, str) or not _ARTIFACT_NAME_RE.fullmatch(csv_name):
        raise ValueError("csv_name must be a safe artifact filename")
    if Path(csv_name).name != csv_name or Path(csv_name).suffix.lower() != ".csv":
        raise ValueError("csv_name must be a simple .csv filename")

    model_path = _safe_path(input_model, "input_model")
    output = _safe_path(output_directory, "output_directory")
    output.mkdir(parents=True, exist_ok=True)
    csv_path = (output / csv_name).resolve(strict=False)
    if csv_path.parent != output:
        raise ValueError("far-field CSV must stay inside output_directory")

    theta_range = grid.theta_stop_deg - grid.theta_start_deg
    phi_range = grid.phi_stop_deg - grid.phi_start_deg
    source = f'''import com.comsol.model.Model;
 import com.comsol.model.util.ModelUtil;
 import java.io.FileInputStream;
 import java.security.MessageDigest;

/** MetaClaw generated COMSOL 6.2 radiation-pattern CSV exporter.
 *  Generation is inert: COMSOL runs only when an operator separately compiles
 *  and invokes this class. The input MPH is loaded but never saved.
 */
 public final class {class_name} {{
   private static final String INPUT_MODEL = {_java_string(model_path.as_posix())};
   private static final String EXPECTED_INPUT_SHA256 = {_java_string(expected_input_sha256)};
   private static final String OUTPUT_CSV = {_java_string(csv_path.as_posix())};

  private {class_name}() {{}}

  private static String sha256File(String path) throws Exception {{
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    FileInputStream input = new FileInputStream(path);
    try {{
      byte[] buffer = new byte[1024 * 1024];
      int count;
      while ((count = input.read(buffer)) != -1) {{
        digest.update(buffer, 0, count);
      }}
    }} finally {{
      input.close();
    }}
    byte[] bytes = digest.digest();
    StringBuilder value = new StringBuilder(bytes.length * 2);
    for (int index = 0; index < bytes.length; index++) {{
      value.append(String.format("%02x", Integer.valueOf(bytes[index] & 0xff)));
    }}
    return value.toString();
  }}

  public static Model run() throws Exception {{
    String observedInputSha256 = sha256File(INPUT_MODEL);
    if (!EXPECTED_INPUT_SHA256.equals(observedInputSha256)) {{
      throw new SecurityException("Input MPH SHA-256 does not match the reviewed contract");
    }}
    Model model = ModelUtil.load({_java_string(f"MetaClawFarFieldExportModel_{tag_suffix}")}, INPUT_MODEL);
    boolean plotGroupCreated = false;
    boolean plotExportCreated = false;
    Exception primaryFailure = null;
    try {{
      model.result().create({_java_string(plot_group_tag)}, "PlotGroup3D");
      plotGroupCreated = true;
      model.result({_java_string(plot_group_tag)}).set("data", {_java_string(dataset_tag)});
      model.result({_java_string(plot_group_tag)}).create({_java_string(radiation_pattern_tag)}, "RadiationPattern");
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("data", {_java_string(dataset_tag)});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("expr", {_java_string_array([expression])});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("descr", {_java_string_array([expression])});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("unit", {_java_string(unit)});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("innerinput", "manual");
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("solnum", new int[] {{{solution_number}}});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("outerinput", "manual");
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("outersolnum", new int[] {{{outer_solution_number}}});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("anglerestr", "manual");
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("thetamin", {grid.theta_start_deg!r});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("thetarange", {theta_range!r});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("thetadisc", {grid.theta_count});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("phimin", {grid.phi_start_deg!r});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("phirange", {phi_range!r});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).set("phidisc", {grid.phi_count});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).create({_java_string(angle_attribute_tag)}, "Export");
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).feature({_java_string(angle_attribute_tag)}).set("expr", {_java_string_array(["theta", "phi"])});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).feature({_java_string(angle_attribute_tag)}).set("descr", {_java_string_array(["theta", "phi"])});
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).feature({_java_string(angle_attribute_tag)}).set("unit", "deg");
      model.result({_java_string(plot_group_tag)}).feature({_java_string(radiation_pattern_tag)}).run();
      model.result().export().create({_java_string(plot_export_tag)}, {_java_string(plot_group_tag)}, {_java_string(radiation_pattern_tag)}, "Plot");
      plotExportCreated = true;
      model.result().export({_java_string(plot_export_tag)}).set("plotgroup", {_java_string(plot_group_tag)});
      model.result().export({_java_string(plot_export_tag)}).set("plot", {_java_string(radiation_pattern_tag)});
      model.result().export({_java_string(plot_export_tag)}).set("exporttype", "text");
      model.result().export({_java_string(plot_export_tag)}).set("filename", OUTPUT_CSV);
      model.result().export({_java_string(plot_export_tag)}).set("fullprec", "on");
      model.result().export({_java_string(plot_export_tag)}).set("header", "on");
      model.result().export({_java_string(plot_export_tag)}).set("ifexists", "overwrite");
      model.result().export({_java_string(plot_export_tag)}).set("separator", ",");
      model.result().export({_java_string(plot_export_tag)}).set("struct", "spreadsheet");
      model.result().export({_java_string(plot_export_tag)}).set("sort", "off");
      model.result().export({_java_string(plot_export_tag)}).run();
      return model;
    }} catch (Exception failure) {{
      primaryFailure = failure;
      throw failure;
    }} finally {{
      Exception cleanupFailure = null;
      try {{
        if (plotExportCreated) {{
          model.result().export().remove({_java_string(plot_export_tag)});
        }}
      }} catch (Exception exportCleanupFailure) {{
        cleanupFailure = exportCleanupFailure;
      }}
      try {{
        if (plotGroupCreated) {{
          model.result().remove({_java_string(plot_group_tag)});
        }}
      }} catch (Exception plotCleanupFailure) {{
        if (cleanupFailure == null) {{
          cleanupFailure = plotCleanupFailure;
        }}
      }}
      if (primaryFailure == null && cleanupFailure != null) {{
        throw cleanupFailure;
      }}
    }}
  }}

  public static void main(String[] args) throws Exception {{ run(); }}
}}
'''
    return source, {"far_field_csv": csv_path}


def write_far_field_angular_export_java(
    **kwargs: Any,
) -> Tuple[Path, Dict[str, Path]]:
    """Atomically write the inert far-field exporter Java source."""

    source, paths = render_far_field_angular_export_java(**kwargs)
    output = _safe_path(kwargs["output_directory"], "output_directory")
    class_name = str(kwargs.get("class_name", "MetaClawFarFieldExport"))
    source_path = output / f"{class_name}.java"
    temporary = output / f"{class_name}.java.tmp"
    temporary.write_text(source, encoding="utf-8", newline="\n")
    temporary.replace(source_path)
    return source_path, paths


def render_field_export_java(
    *,
    input_model: Path | str,
    output_directory: Path | str,
    fields: Sequence[Mapping[str, str]],
    dataset_tag: str = "dset1",
    component_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    class_name: str = "MetaClawFieldExport",
) -> Tuple[str, Dict[str, Path]]:
    """Render a reviewed COMSOL Java field/mesh/parameter exporter.

    The API pattern is verified against COMSOL 6.2 and uses Data export,
    ``mesh.getVertex()/getElem()``, and Interp evaluation at mesh vertices.  All
    destinations are fixed inside ``output_directory`` and are represented as
    Java string literals rather than interpolated Java statements.
    """

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", class_name):
        raise ValueError("class_name must be a valid simple Java identifier")
    for tag_name, tag in (
        ("dataset_tag", dataset_tag),
        ("component_tag", component_tag),
        ("mesh_tag", mesh_tag),
    ):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", tag):
            raise ValueError(f"{tag_name} must be a valid COMSOL tag")
    if not fields:
        raise ValueError("at least one field expression is required")

    model_path = _safe_path(input_model, "input_model")
    output = _safe_path(output_directory, "output_directory")
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "mesh_vertices": output / "mesh_vertices.csv",
        "mesh_elements": output / "mesh_elements.csv",
        "mesh_vertex_fields": output / "mesh_vertex_fields.csv",
        "parameters": output / "model_parameters.csv",
    }
    expressions = [str(item["expression"]) for item in fields]
    units = [str(item.get("unit") or "1") for item in fields]
    names = [re.sub(r"[^A-Za-z0-9_]+", "_", str(item.get("name") or f"field_{i}")) for i, item in enumerate(fields)]
    value_headers: List[str] = []
    for name, unit in zip(names, units):
        suffix = re.sub(r"[^A-Za-z0-9]+", "_", unit).strip("_") or "unitless"
        value_headers.extend([f"{name}_{suffix}_real", f"{name}_{suffix}_imag"])
    value_header = ",".join(value_headers)

    source = f'''import com.comsol.model.Model;
import com.comsol.model.util.ModelUtil;
import java.io.PrintWriter;
import java.util.Locale;

/** MetaClaw generated COMSOL field exporter. */
public final class {class_name} {{
  private static final String INPUT_MODEL = {_java_string(model_path.as_posix())};
  private static final String OUTPUT_VERTICES = {_java_string(paths['mesh_vertices'].as_posix())};
  private static final String OUTPUT_ELEMENTS = {_java_string(paths['mesh_elements'].as_posix())};
  private static final String OUTPUT_MESH_FIELDS = {_java_string(paths['mesh_vertex_fields'].as_posix())};
  private static final String OUTPUT_PARAMETERS = {_java_string(paths['parameters'].as_posix())};
  private static final String[] EXPRESSIONS = {_java_string_array(expressions)};

  private {class_name}() {{}}

  public static Model run() throws Exception {{
    Model model = ModelUtil.load("MetaClawExportModel", INPUT_MODEL);
    exportMesh(model);
    exportParameters(model);
    return model;
  }}

  private static void exportParameters(Model model) throws Exception {{
    PrintWriter out = new PrintWriter(OUTPUT_PARAMETERS, "UTF-8");
    try {{
      out.println("name,expression,description");
      String[] names = model.param().varnames();
      for (String name : names) {{
        String expression = model.param().get(name).replace("\\\"", "\\\"\\\"");
        String description = model.param().descr(name).replace("\\\"", "\\\"\\\"");
        out.println(name + ",\\\"" + expression + "\\\",\\\"" + description + "\\\"");
      }}
    }} finally {{ out.close(); }}
  }}

  private static void exportMesh(Model model) throws Exception {{
    double[][] vertices = model.component({_java_string(component_tag)}).mesh({_java_string(mesh_tag)}).getVertex();
    PrintWriter vertexOut = new PrintWriter(OUTPUT_VERTICES, "UTF-8");
    try {{
      vertexOut.println("vertex_id,x_m,y_m,z_m");
      for (int column = 0; column < vertices[0].length; column++) {{
        double x = vertices.length > 0 ? vertices[0][column] : 0.0;
        double y = vertices.length > 1 ? vertices[1][column] : 0.0;
        double z = vertices.length > 2 ? vertices[2][column] : 0.0;
        vertexOut.printf(Locale.ROOT, "%d,%.17g,%.17g,%.17g%n", column, x, y, z);
      }}
    }} finally {{ vertexOut.close(); }}

    String[] types = model.component({_java_string(component_tag)}).mesh({_java_string(mesh_tag)}).getTypes();
    PrintWriter elementOut = new PrintWriter(OUTPUT_ELEMENTS, "UTF-8");
    try {{
      elementOut.println("element_type,element_id,node_ids_zero_based");
      for (String type : types) {{
        int[][] elements = model.component({_java_string(component_tag)}).mesh({_java_string(mesh_tag)}).getElem(type);
        if (elements.length == 0) continue;
        for (int column = 0; column < elements[0].length; column++) {{
          elementOut.print(type); elementOut.print(','); elementOut.print(column); elementOut.print(',');
          for (int row = 0; row < elements.length; row++) {{
            if (row > 0) elementOut.print(';');
            elementOut.print(elements[row][column]);
          }}
          elementOut.println();
        }}
      }}
    }} finally {{ elementOut.close(); }}

    model.result().numerical().create("metaclaw_interp", "Interp");
    model.result().numerical("metaclaw_interp").set("data", {_java_string(dataset_tag)});
    model.result().numerical("metaclaw_interp").set("expr", EXPRESSIONS);
    model.result().numerical("metaclaw_interp").setInterpolationCoordinates(vertices);
    double[][][] realValues = model.result().numerical("metaclaw_interp").getData();
    boolean hasComplexValues = model.result().numerical("metaclaw_interp").isComplex();
    double[][][] imagValues = hasComplexValues
        ? model.result().numerical("metaclaw_interp").getImagData()
        : null;
    PrintWriter fieldOut = new PrintWriter(OUTPUT_MESH_FIELDS, "UTF-8");
    try {{
      fieldOut.println({_java_string('vertex_id,x_m,y_m,z_m,' + value_header)});
      for (int vertex = 0; vertex < vertices[0].length; vertex++) {{
        double x = vertices.length > 0 ? vertices[0][vertex] : 0.0;
        double y = vertices.length > 1 ? vertices[1][vertex] : 0.0;
        double z = vertices.length > 2 ? vertices[2][vertex] : 0.0;
        fieldOut.printf(Locale.ROOT, "%d,%.17g,%.17g,%.17g", vertex, x, y, z);
        for (int expression = 0; expression < realValues.length; expression++) {{
          double realValue = realValues[expression][0][vertex];
          double imagValue = hasComplexValues ? imagValues[expression][0][vertex] : 0.0;
          fieldOut.printf(Locale.ROOT, ",%.17g,%.17g", realValue, imagValue);
        }}
        fieldOut.println();
      }}
    }} finally {{ fieldOut.close(); }}
  }}

  public static void main(String[] args) throws Exception {{ run(); }}
}}
'''
    return source, paths


def write_field_export_java(
    *,
    input_model: Path | str,
    output_directory: Path | str,
    fields: Sequence[Mapping[str, str]],
    dataset_tag: str = "dset1",
    component_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    class_name: str = "MetaClawFieldExport",
) -> Tuple[Path, Dict[str, Path]]:
    """Write a generated exporter source file inside its output directory."""

    source, paths = render_field_export_java(
        input_model=input_model,
        output_directory=output_directory,
        fields=fields,
        dataset_tag=dataset_tag,
        component_tag=component_tag,
        mesh_tag=mesh_tag,
        class_name=class_name,
    )
    directory = _safe_path(output_directory, "output_directory")
    source_path = directory / f"{class_name}.java"
    temporary = directory / f"{class_name}.java.tmp"
    temporary.write_text(source, encoding="utf-8", newline="\n")
    temporary.replace(source_path)
    return source_path, paths


def _parse_float(value: str, *, source: str) -> float:
    try:
        return float(value.strip())
    except ValueError as exc:
        raise ValueError(f"invalid floating-point value {value!r} in {source}") from exc


def _csv_rows(path: Path) -> List[List[str]]:
    """Read one solver export within explicit file and row-count limits."""

    try:
        size = path.stat().st_size
        if size > MAX_COMSOL_EXPORT_FILE_BYTES:
            raise ValueError(
                f"COMSOL export {path} exceeds the {MAX_COMSOL_EXPORT_FILE_BYTES}-byte limit"
            )
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows: List[List[str]] = []
            for row in csv.reader(handle):
                if not row:
                    continue
                rows.append(row)
                if len(rows) > MAX_COMSOL_EXPORT_ROWS:
                    raise ValueError(
                        f"COMSOL export {path} exceeds the {MAX_COMSOL_EXPORT_ROWS}-row limit"
                    )
            return rows
    except OSError as exc:
        raise ValueError(f"could not read COMSOL export {path}: {exc}") from exc


def _csv_rows_from_snapshot(snapshot: bytes, *, source: Path) -> List[List[str]]:
    """Parse one immutable UTF-8 CSV byte snapshot within the row-count bound."""

    try:
        text = snapshot.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"COMSOL export {source} is not valid UTF-8 text") from exc
    rows: List[List[str]] = []
    for row in csv.reader(io.StringIO(text, newline="")):
        if not row:
            continue
        rows.append(row)
        if len(rows) > MAX_COMSOL_EXPORT_ROWS:
            raise ValueError(
                f"COMSOL export {source} exceeds the {MAX_COMSOL_EXPORT_ROWS}-row limit"
            )
    return rows


def _normalized_comsol_header(value: str) -> str:
    text = value.strip()
    if text.startswith("%"):
        text = text[1:].strip()
    return " ".join(text.casefold().split())


def parse_comsol_far_field_csv(
    path: Path | str,
    *,
    grid: ComsolFarFieldGridContract = ComsolFarFieldGridContract(),
    expression: str = "emw.rGaindBEfar",
    unit: str = "1",
    enforce_raw_row_order: bool = False,
) -> Dict[str, Any]:
    """Strictly validate one COMSOL 6.2 angular radiation-pattern CSV.

    Header matching is deliberately allow-list based.  Extra solver columns
    such as Cartesian coordinates are permitted, but theta, phi, and the
    requested gain expression must each resolve to exactly one column.
    """

    if not isinstance(grid, ComsolFarFieldGridContract):
        raise ValueError("grid must be a ComsolFarFieldGridContract")
    if not isinstance(enforce_raw_row_order, bool):
        raise ValueError("enforce_raw_row_order must be a boolean")
    expression = _validated_comsol_text(expression, "expression")
    unit = _validated_comsol_text(unit, "unit", limit=64)
    csv_path = _safe_path(path, "path")
    try:
        with csv_path.open("rb") as handle:
            snapshot = handle.read(MAX_COMSOL_FAR_FIELD_CSV_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"could not read COMSOL far-field CSV {csv_path}: {exc}") from exc
    if len(snapshot) > MAX_COMSOL_FAR_FIELD_CSV_BYTES:
        raise ValueError(
            f"COMSOL far-field CSV exceeds the {MAX_COMSOL_FAR_FIELD_CSV_BYTES}-byte limit"
        )
    size = len(snapshot)
    digest = hashlib.sha256(snapshot).hexdigest()
    rows = _csv_rows_from_snapshot(snapshot, source=csv_path)
    if not rows:
        raise ValueError("COMSOL far-field CSV is empty")

    theta_aliases = {
        "theta",
        "theta (deg)",
        "theta [deg]",
        "theta_deg",
    }
    phi_aliases = {
        "phi",
        "phi (deg)",
        "phi [deg]",
        "phi_deg",
    }
    expression_key = _normalized_comsol_header(expression)
    unit_key = _normalized_comsol_header(unit)
    gain_aliases = {
        expression_key,
        f"{expression_key} ({unit_key})",
        f"{expression_key} [{unit_key}]",
    }
    alias_groups = {
        "theta": theta_aliases,
        "phi": phi_aliases,
        "gain": gain_aliases,
    }
    header_index: Optional[int] = None
    columns: Dict[str, int] = {}
    for candidate_index, row in enumerate(rows[:64]):
        normalized = [_normalized_comsol_header(value) for value in row]
        candidate: Dict[str, int] = {}
        ambiguous = False
        for logical_name, aliases in alias_groups.items():
            matches = [index for index, value in enumerate(normalized) if value in aliases]
            if len(matches) > 1:
                ambiguous = True
                break
            if len(matches) == 1:
                candidate[logical_name] = matches[0]
        if ambiguous:
            raise ValueError("COMSOL far-field CSV header has ambiguous required columns")
        if len(candidate) == len(alias_groups):
            header_index = candidate_index
            columns = candidate
            break
        if not row[0].lstrip().startswith("%"):
            raise ValueError("COMSOL far-field CSV has data before its reviewed header")
    if header_index is None:
        raise ValueError(
            "COMSOL far-field CSV is missing explicit theta, phi, or requested expression headers"
        )

    header_width = len(rows[header_index])
    data_rows = rows[header_index + 1 :]
    if not data_rows:
        raise ValueError("COMSOL far-field CSV contains no samples")
    observed_indices: List[Tuple[int, int]] = []
    observed_set: set[Tuple[int, int]] = set()
    values_by_index: Dict[Tuple[int, int], Tuple[float, float, float]] = {}

    for row_number, row in enumerate(data_rows, start=header_index + 2):
        if len(row) != header_width:
            raise ValueError(
                f"COMSOL far-field CSV row {row_number} has {len(row)} columns; "
                f"expected {header_width}"
            )
        theta_value = _parse_float(row[columns["theta"]], source=f"row {row_number} theta")
        phi_value = _parse_float(row[columns["phi"]], source=f"row {row_number} phi")
        gain_value = _parse_float(row[columns["gain"]], source=f"row {row_number} gain")
        if not all(math.isfinite(value) for value in (theta_value, phi_value, gain_value)):
            raise ValueError(f"COMSOL far-field CSV row {row_number} contains a non-finite value")
        tolerance = grid.angle_tolerance_deg
        if not grid.theta_start_deg - tolerance <= theta_value <= grid.theta_stop_deg + tolerance:
            raise ValueError(f"theta is outside the requested grid at row {row_number}")
        if not grid.phi_start_deg - tolerance <= phi_value <= grid.phi_stop_deg + tolerance:
            raise ValueError(f"phi is outside the requested grid at row {row_number}")
        theta_index = int(round((theta_value - grid.theta_start_deg) / grid.theta_step_deg))
        phi_index = int(round((phi_value - grid.phi_start_deg) / grid.phi_step_deg))
        expected_theta = grid.theta_start_deg + theta_index * grid.theta_step_deg
        expected_phi = grid.phi_start_deg + phi_index * grid.phi_step_deg
        if (
            theta_index < 0
            or theta_index >= grid.theta_count
            or abs(theta_value - expected_theta) > tolerance
        ):
            raise ValueError(f"theta is off the requested grid step at row {row_number}")
        if (
            phi_index < 0
            or phi_index >= grid.phi_count
            or abs(phi_value - expected_phi) > tolerance
        ):
            raise ValueError(f"phi is off the requested grid step at row {row_number}")
        angular_index = (theta_index, phi_index)
        if angular_index in observed_set:
            raise ValueError(f"duplicate angular sample at row {row_number}")
        observed_set.add(angular_index)
        observed_indices.append(angular_index)
        values_by_index[angular_index] = (theta_value, phi_value, gain_value)

    expected_set = {
        (theta_index, phi_index)
        for theta_index in range(grid.theta_count)
        for phi_index in range(grid.phi_count)
    }
    missing = expected_set - observed_set
    if missing:
        raise ValueError(
            f"COMSOL far-field CSV is missing {len(missing)} requested angular samples"
        )
    if len(observed_set) != grid.point_count:
        raise ValueError(
            f"COMSOL far-field CSV has {len(observed_set)} samples; expected {grid.point_count}"
        )
    if grid.row_order == "theta_major_phi_minor":
        canonical_order = [
            (theta_index, phi_index)
            for theta_index in range(grid.theta_count)
            for phi_index in range(grid.phi_count)
        ]
    else:
        canonical_order = [
            (theta_index, phi_index)
            for phi_index in range(grid.phi_count)
            for theta_index in range(grid.theta_count)
        ]
    theta_major_order = [
        (theta_index, phi_index)
        for theta_index in range(grid.theta_count)
        for phi_index in range(grid.phi_count)
    ]
    phi_major_order = [
        (theta_index, phi_index)
        for phi_index in range(grid.phi_count)
        for theta_index in range(grid.theta_count)
    ]
    if observed_indices == theta_major_order:
        observed_raw_row_order = "theta_major_phi_minor"
    elif observed_indices == phi_major_order:
        observed_raw_row_order = "phi_major_theta_minor"
    else:
        observed_raw_row_order = "arbitrary_complete_grid"
    if enforce_raw_row_order and observed_indices != canonical_order:
        raise ValueError(f"COMSOL far-field CSV does not follow {grid.row_order} order")
    canonical_values = [values_by_index[index] for index in canonical_order]
    theta_values = [value[0] for value in canonical_values]
    phi_values = [value[1] for value in canonical_values]
    gain_values = [value[2] for value in canonical_values]
    return {
        "schema": "metaclaw.comsol_far_field_csv/1.0",
        "path": str(csv_path),
        "sha256": digest,
        "size_bytes": size,
        "expression": expression,
        "unit": unit,
        "point_count": grid.point_count,
        "grid": {
            "theta": {
                "start_deg": grid.theta_start_deg,
                "stop_deg": grid.theta_stop_deg,
                "count": grid.theta_count,
                "step_deg": grid.theta_step_deg,
            },
            "phi": {
                "start_deg": grid.phi_start_deg,
                "stop_deg": grid.phi_stop_deg,
                "count": grid.phi_count,
                "step_deg": grid.phi_step_deg,
            },
            "row_order": grid.row_order,
            "canonical_row_order": grid.row_order,
            "observed_raw_row_order": observed_raw_row_order,
            "raw_row_order_enforced": enforce_raw_row_order,
            "angle_tolerance_deg": grid.angle_tolerance_deg,
        },
        "theta_deg": theta_values,
        "phi_deg": phi_values,
        "gain": gain_values,
        "solver_execution_verified": False,
        "result_semantics_verified": False,
    }


def parse_comsol_field_exports(
    artifact_paths: Mapping[str, Path | str],
    fields: Sequence[Mapping[str, str]],
) -> Dict[str, Any]:
    """Parse reviewed Java exports into HDF5-ready numerical structures.

    Non-finite COMSOL values are retained as IEEE floats and accompanied by an
    explicit Boolean mask.  This is essential for mesh vertices that lie
    outside a field's active physics domains.  Complex fields are represented
    as separate real/imaginary arrays and masks.
    """

    required = ("mesh_vertices", "mesh_elements", "mesh_vertex_fields", "parameters")
    paths = {name: Path(artifact_paths[name]) for name in required if name in artifact_paths}
    missing = [name for name in required if name not in paths]
    if missing:
        raise ValueError("missing structured COMSOL exports: " + ", ".join(missing))

    vertex_rows = _csv_rows(paths["mesh_vertices"])
    if len(vertex_rows) < 2 or vertex_rows[0][:4] != ["vertex_id", "x_m", "y_m", "z_m"]:
        raise ValueError("mesh_vertices.csv has an unexpected header or no data")
    vertex_ids: List[int] = []
    coordinates: List[List[float]] = []
    coordinate_masks: List[List[bool]] = []
    for row_index, row in enumerate(vertex_rows[1:], start=2):
        if len(row) < 4:
            raise ValueError(f"mesh_vertices.csv row {row_index} has fewer than four columns")
        try:
            vertex_id = int(row[0])
        except ValueError as exc:
            raise ValueError(f"invalid vertex ID at mesh_vertices.csv row {row_index}") from exc
        xyz = [_parse_float(item, source=f"mesh_vertices.csv row {row_index}") for item in row[1:4]]
        vertex_ids.append(vertex_id)
        coordinates.append(xyz)
        coordinate_masks.append([math.isfinite(value) for value in xyz])
    if vertex_ids != list(range(len(vertex_ids))):
        raise ValueError("mesh vertex IDs must be contiguous and zero-based")

    element_rows = _csv_rows(paths["mesh_elements"])
    if not element_rows or element_rows[0][:3] != [
        "element_type",
        "element_id",
        "node_ids_zero_based",
    ]:
        raise ValueError("mesh_elements.csv has an unexpected header")
    element_groups: Dict[str, Dict[str, Any]] = {}
    for row_index, row in enumerate(element_rows[1:], start=2):
        if len(row) < 3:
            raise ValueError(f"mesh_elements.csv row {row_index} has fewer than three columns")
        element_type = row[0].strip()
        if not element_type:
            raise ValueError(f"mesh_elements.csv row {row_index} has an empty element type")
        try:
            element_id = int(row[1])
            connectivity = [int(value) for value in row[2].split(";") if value != ""]
        except ValueError as exc:
            raise ValueError(f"invalid element connectivity at mesh_elements.csv row {row_index}") from exc
        if not connectivity:
            raise ValueError(f"mesh_elements.csv row {row_index} has empty connectivity")
        if any(node < 0 or node >= len(vertex_ids) for node in connectivity):
            raise ValueError(f"mesh_elements.csv row {row_index} references an unknown vertex")
        group = element_groups.setdefault(
            element_type,
            {"element_ids": [], "connectivity": [], "nodes_per_element": len(connectivity)},
        )
        if group["nodes_per_element"] != len(connectivity):
            raise ValueError(f"element type {element_type!r} has inconsistent connectivity width")
        if element_id in group["element_ids"]:
            raise ValueError(f"element type {element_type!r} contains duplicate ID {element_id}")
        group["element_ids"].append(element_id)
        group["connectivity"].append(connectivity)

    field_rows = _csv_rows(paths["mesh_vertex_fields"])
    if len(field_rows) < 2:
        raise ValueError("mesh_vertex_fields.csv contains no field data")
    complex_columns = 4 + 2 * len(fields)
    legacy_columns = 4 + len(fields)
    if len(field_rows[0]) == complex_columns:
        field_layout = "complex_real_imag_v2"
        columns_per_field = 2
    elif len(field_rows[0]) == legacy_columns:
        field_layout = "legacy_real_only_v1"
        columns_per_field = 1
    else:
        raise ValueError(
            "mesh_vertex_fields.csv column count does not match complex-v2 or legacy-real-v1 fields"
        )
    expected_columns = len(field_rows[0])
    if field_rows[0][:4] != ["vertex_id", "x_m", "y_m", "z_m"]:
        raise ValueError("mesh_vertex_fields.csv has an unexpected coordinate header")
    if len(field_rows) - 1 != len(vertex_ids):
        raise ValueError("mesh vertex field row count does not match mesh vertex count")
    data_headers = field_rows[0][4:]
    if len(set(data_headers)) != len(data_headers) or any(not item.strip() for item in data_headers):
        raise ValueError("mesh_vertex_fields.csv field headers must be non-empty and unique")

    output_fields: Dict[str, Dict[str, Any]] = {}
    names_seen: Dict[str, int] = {}
    for field_index, field_spec in enumerate(fields):
        base_name = str(field_spec.get("name") or f"field_{field_index}")
        occurrence = names_seen.get(base_name, 0)
        names_seen[base_name] = occurrence + 1
        name = base_name if occurrence == 0 else f"{base_name}_{occurrence + 1}"
        header_start = 4 + columns_per_field * field_index
        csv_columns = field_rows[0][header_start : header_start + columns_per_field]
        normalized_name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        normalized_expression = re.sub(
            r"[^a-z0-9]+", "_", str(field_spec.get("expression") or "").lower()
        ).strip("_")
        normalized_headers = [
            re.sub(r"[^a-z0-9]+", "_", header.lower()).strip("_") for header in csv_columns
        ]
        if field_layout == "complex_real_imag_v2":
            unit_suffix = re.sub(
                r"[^A-Za-z0-9]+", "_", str(field_spec.get("unit") or "1")
            ).strip("_") or "unitless"
            generated_name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
            expected_prefix = f"{generated_name}_{unit_suffix}"
            if csv_columns != [f"{expected_prefix}_real", f"{expected_prefix}_imag"]:
                raise ValueError(
                    f"mesh_vertex_fields.csv headers for field {name!r} do not match generated v2 contract"
                )
        elif not all(
            header.startswith(normalized_name)
            or (normalized_expression and header.startswith(normalized_expression))
            for header in normalized_headers
        ):
            raise ValueError(
                f"legacy mesh_vertex_fields.csv header does not identify requested field {name!r}"
            )
        output_fields[name] = {
            "expression": str(field_spec.get("expression") or ""),
            "unit": str(field_spec.get("unit") or "1"),
            "unit_source": "requested_field_contract",
            "solver_unit_binding_verified": False,
            "real": [],
            "imag": [],
            "real_finite_mask": [],
            "imag_finite_mask": [],
            "csv_columns": csv_columns,
            "export_layout": field_layout,
            "imaginary_exported": field_layout == "complex_real_imag_v2",
        }

    for row_index, row in enumerate(field_rows[1:], start=2):
        if len(row) != expected_columns:
            raise ValueError(f"mesh_vertex_fields.csv row {row_index} has inconsistent width")
        try:
            field_vertex_id = int(row[0])
        except ValueError as exc:
            raise ValueError(f"invalid vertex ID at mesh_vertex_fields.csv row {row_index}") from exc
        if field_vertex_id != vertex_ids[row_index - 2]:
            raise ValueError("mesh vertex field IDs are not aligned with mesh_vertices.csv")
        field_xyz = [
            _parse_float(item, source=f"mesh_vertex_fields.csv row {row_index}")
            for item in row[1:4]
        ]
        for axis, (field_value, mesh_value) in enumerate(
            zip(field_xyz, coordinates[row_index - 2])
        ):
            if math.isfinite(field_value) != math.isfinite(mesh_value) or (
                math.isfinite(field_value)
                and not math.isclose(field_value, mesh_value, rel_tol=1e-12, abs_tol=1e-15)
            ):
                raise ValueError(
                    f"mesh vertex field coordinate axis {axis} is not aligned at vertex {field_vertex_id}"
                )
        for field_index, name in enumerate(output_fields):
            value_start = 4 + columns_per_field * field_index
            real_value = _parse_float(
                row[value_start], source=f"mesh_vertex_fields.csv row {row_index}"
            )
            imag_value = (
                _parse_float(
                    row[value_start + 1], source=f"mesh_vertex_fields.csv row {row_index}"
                )
                if field_layout == "complex_real_imag_v2"
                else float("nan")
            )
            record = output_fields[name]
            record["real"].append(real_value)
            record["imag"].append(imag_value)
            record["real_finite_mask"].append(math.isfinite(real_value))
            record["imag_finite_mask"].append(math.isfinite(imag_value))

    for record in output_fields.values():
        record["is_complex"] = any(
            finite and value != 0.0
            for value, finite in zip(record["imag"], record["imag_finite_mask"])
        )
        record["nonfinite_real_count"] = sum(not item for item in record["real_finite_mask"])
        record["nonfinite_imag_count"] = sum(not item for item in record["imag_finite_mask"])

    parameter_rows = _csv_rows(paths["parameters"])
    if not parameter_rows or parameter_rows[0][:3] != ["name", "expression", "description"]:
        raise ValueError("model_parameters.csv has an unexpected header")
    parameters = [
        {
            "name": row[0],
            "expression": row[1] if len(row) > 1 else "",
            "description": row[2] if len(row) > 2 else "",
        }
        for row in parameter_rows[1:]
        if row and row[0]
    ]

    return {
        "inputs": {
            "parameters": parameters,
            "mesh": {
                "vertex_ids": vertex_ids,
                "coordinates_m": coordinates,
                "coordinate_finite_mask": coordinate_masks,
                "vertex_count": len(vertex_ids),
                "elements": element_groups,
                "element_count": sum(
                    len(group["element_ids"]) for group in element_groups.values()
                ),
                "connectivity_index_base": 0,
            },
        },
        "outputs": {
            "fields": output_fields,
            "vertex_count": len(vertex_ids),
            "alignment": "mesh_vertex_id",
            "export_layout": field_layout,
        },
    }


def _summarize_comsol_field_payload(
    inputs: Mapping[str, Any], outputs: Mapping[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build a bounded API/job payload while keeping numerical arrays in artifacts.

    The full mesh-aligned arrays are needed transiently for validation and scalar
    reductions, but retaining them in Flask's job history multiplies memory use
    and produces unbounded JSON responses.  CSV artifacts remain the canonical,
    hash-bound data plane.
    """

    mesh = inputs.get("mesh") if isinstance(inputs.get("mesh"), Mapping) else {}
    element_groups = mesh.get("elements") if isinstance(mesh, Mapping) else {}
    element_type_counts: Dict[str, int] = {}
    if isinstance(element_groups, Mapping):
        for name, group in element_groups.items():
            if not isinstance(group, Mapping):
                continue
            element_ids = group.get("element_ids")
            connectivity = group.get("connectivity")
            count_source = element_ids if isinstance(element_ids, Sequence) else connectivity
            element_type_counts[str(name)] = (
                len(count_source) if isinstance(count_source, Sequence) else 0
            )

    parameters = inputs.get("parameters")
    summarized_inputs = {
        "parameter_count": len(parameters) if isinstance(parameters, Sequence) else 0,
        "mesh": {
            "vertex_count": mesh.get("vertex_count") if isinstance(mesh, Mapping) else None,
            "element_count": mesh.get("element_count") if isinstance(mesh, Mapping) else None,
            "connectivity_index_base": (
                mesh.get("connectivity_index_base") if isinstance(mesh, Mapping) else None
            ),
            "element_type_counts": element_type_counts,
            "arrays_retained_in_artifacts": True,
        },
    }

    summarized_fields: Dict[str, Dict[str, Any]] = {}
    fields = outputs.get("fields")
    if isinstance(fields, Mapping):
        for name, record in fields.items():
            if not isinstance(record, Mapping):
                continue
            real_values = record.get("real")
            summarized_fields[str(name)] = {
                "expression": record.get("expression"),
                "unit": record.get("unit"),
                "unit_source": record.get("unit_source"),
                "solver_unit_binding_verified": bool(
                    record.get("solver_unit_binding_verified")
                ),
                "value_count": len(real_values) if isinstance(real_values, Sequence) else 0,
                "is_complex": bool(record.get("is_complex")),
                "imaginary_exported": bool(record.get("imaginary_exported")),
                "nonfinite_real_count": record.get("nonfinite_real_count"),
                "nonfinite_imag_count": record.get("nonfinite_imag_count"),
                "csv_columns": copy.deepcopy(record.get("csv_columns", [])),
                "export_layout": record.get("export_layout"),
                "arrays_retained_in_artifacts": True,
            }
    summarized_outputs = {
        "fields": summarized_fields,
        "vertex_count": outputs.get("vertex_count"),
        "alignment": outputs.get("alignment"),
        "export_layout": outputs.get("export_layout"),
        "arrays_retained_in_artifacts": True,
    }
    return summarized_inputs, summarized_outputs


def _exported_parameter_binding_errors(
    expected: Mapping[str, str], observed: Any
) -> List[str]:
    """Return deterministic evidence errors for missing or stale model parameters."""

    if not expected:
        return []
    if not isinstance(observed, Sequence) or isinstance(observed, (str, bytes)):
        return ["model_parameters.csv did not contain a parameter sequence"]
    observed_by_name = {
        str(item.get("name") or ""): str(item.get("expression") or "")
        for item in observed
        if isinstance(item, Mapping) and item.get("name")
    }

    def normalized(value: str) -> str:
        return re.sub(r"\s+", "", str(value or ""))

    errors: List[str] = []
    for name, expression in sorted(expected.items()):
        if name not in observed_by_name:
            errors.append(f"requested parameter {name!r} is absent from the solved model")
            continue
        if normalized(observed_by_name[name]) != normalized(expression):
            errors.append(
                f"requested parameter {name!r} was not persisted with the requested expression"
            )
    return errors


def _field_export_mode(record: Mapping[str, Any]) -> Optional[str]:
    """Return a consistent parsed field layout, or ``None`` when metadata conflicts.

    Parser-produced records always carry both fields.  Treat metadata-free
    historical records as real-only, but reject an explicit disagreement so a
    corrupt payload cannot weaken complex-sample validation.
    """

    layout = record.get("export_layout")
    imaginary_exported = record.get("imaginary_exported")
    if layout is None and imaginary_exported is None:
        return "legacy_real_only_v1"
    if layout not in (None, "complex_real_imag_v2", "legacy_real_only_v1"):
        return None
    if imaginary_exported is not None and not isinstance(imaginary_exported, bool):
        return None
    inferred = (
        "complex_real_imag_v2"
        if imaginary_exported is True
        else "legacy_real_only_v1"
        if imaginary_exported is False
        else layout
    )
    if layout is not None and inferred != layout:
        return None
    return inferred


def _is_finite_numeric_sample(value: Any, mask: Any) -> bool:
    if mask is not True or isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _all_nonfinite_output_fields(outputs: Mapping[str, Any]) -> List[str]:
    """Identify fields for which COMSOL exported no complete finite sample."""

    fields = outputs.get("fields")
    if not isinstance(fields, Mapping):
        return ["<missing-fields-object>"]
    unusable: List[str] = []
    for name, record in fields.items():
        if not isinstance(record, Mapping):
            unusable.append(str(name))
            continue
        mode = _field_export_mode(record)
        real = record.get("real")
        real_mask = record.get("real_finite_mask")
        if (
            mode is None
            or not isinstance(real, Sequence)
            or isinstance(real, (str, bytes))
            or not isinstance(real_mask, Sequence)
            or isinstance(real_mask, (str, bytes))
            or len(real) != len(real_mask)
        ):
            unusable.append(str(name))
            continue
        if mode == "complex_real_imag_v2":
            imag = record.get("imag")
            imag_mask = record.get("imag_finite_mask")
            if (
                not isinstance(imag, Sequence)
                or isinstance(imag, (str, bytes))
                or not isinstance(imag_mask, Sequence)
                or isinstance(imag_mask, (str, bytes))
                or len(imag) != len(real)
                or len(imag_mask) != len(real)
            ):
                unusable.append(str(name))
                continue
            has_complete_sample = any(
                _is_finite_numeric_sample(real_value, real_valid)
                and _is_finite_numeric_sample(imag_value, imag_valid)
                for real_value, real_valid, imag_value, imag_valid in zip(
                    real, real_mask, imag, imag_mask
                )
            )
        else:
            has_complete_sample = any(
                _is_finite_numeric_sample(value, valid)
                for value, valid in zip(real, real_mask)
            )
        if not has_complete_sample:
            unusable.append(str(name))
    return sorted(unusable)


def _derive_scalar_qois(
    problem: Mapping[str, Any], outputs: Mapping[str, Any]
) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[str]]:
    """Derive declared scalar QoIs only from parsed, mesh-aligned solver fields."""

    fields = outputs.get("fields")
    if not isinstance(fields, Mapping):
        return {}, {}, [
            str(item.get("name"))
            for item in problem.get("quantities_of_interest", [])
            if isinstance(item, Mapping) and item.get("name")
        ]

    def finite_real(name: str) -> List[float]:
        record = fields.get(name)
        if not isinstance(record, Mapping):
            return []
        values = record.get("real")
        masks = record.get("real_finite_mask")
        if not isinstance(values, Sequence) or not isinstance(masks, Sequence):
            return []
        return [
            float(value)
            for value, valid in zip(values, masks)
            if bool(valid) and isinstance(value, (int, float)) and math.isfinite(float(value))
        ]

    def finite_complex_vector_norms(names: Sequence[str]) -> List[float]:
        """Return mesh-row vector magnitudes from real/imaginary components.

        A complex-v2 component is usable only when both halves of its phasor
        sample are finite.  Legacy real-only exports contribute zero imaginary
        parts.  Mixed layouts, inconsistent lengths, and partial complex
        samples fail closed instead of silently substituting zero.
        """

        records = [fields.get(name) for name in names]
        if not all(isinstance(record, Mapping) for record in records):
            return []
        normalized: List[
            Tuple[str, Sequence[Any], Sequence[Any], Sequence[Any], Sequence[Any]]
        ] = []
        for record in records:
            assert isinstance(record, Mapping)
            mode = _field_export_mode(record)
            if mode is None:
                return []
            real = record.get("real")
            real_mask = record.get("real_finite_mask")
            imag = record.get("imag")
            imag_mask = record.get("imag_finite_mask")
            if not all(
                isinstance(value, Sequence) and not isinstance(value, (str, bytes))
                for value in (real, real_mask, imag, imag_mask)
            ):
                return []
            lengths = {len(real), len(real_mask), len(imag), len(imag_mask)}
            if len(lengths) != 1:
                return []
            normalized.append((mode, real, real_mask, imag, imag_mask))
        modes = {record[0] for record in normalized}
        row_counts = {len(record[1]) for record in normalized}
        if len(modes) != 1 or len(row_counts) != 1:
            return []
        row_count = next(iter(row_counts))
        magnitudes: List[float] = []
        for index in range(row_count):
            magnitude_parts: List[float] = []
            valid_row = True
            for mode, real, real_mask, imag, imag_mask in normalized:
                real_valid = _is_finite_numeric_sample(real[index], real_mask[index])
                imag_valid = _is_finite_numeric_sample(imag[index], imag_mask[index])
                if not real_valid or (
                    mode == "complex_real_imag_v2" and not imag_valid
                ):
                    valid_row = False
                    break
                magnitude_parts.append(float(real[index]))
                if mode == "complex_real_imag_v2":
                    magnitude_parts.append(float(imag[index]))
            if valid_row:
                magnitude = math.hypot(*magnitude_parts)
                if math.isfinite(magnitude):
                    magnitudes.append(magnitude)
        return magnitudes

    derived: Dict[str, Tuple[float, str, List[str]]] = {}
    temperatures = finite_real("temperature")
    if temperatures:
        derived["maximum_temperature"] = (
            max(temperatures),
            "K",
            ["temperature"],
        )
    stresses = finite_real("von_mises_stress")
    if stresses:
        derived["maximum_von_mises_stress"] = (
            max(stresses),
            "Pa",
            ["von_mises_stress"],
        )
    displacement_names = ("displacement_x", "displacement_y", "displacement_z")
    displacement_records = [fields.get(name) for name in displacement_names]
    if all(isinstance(record, Mapping) for record in displacement_records):
        component_values = [record.get("real") for record in displacement_records]  # type: ignore[union-attr]
        component_masks = [record.get("real_finite_mask") for record in displacement_records]  # type: ignore[union-attr]
        if all(isinstance(value, Sequence) for value in component_values + component_masks):
            row_count = min(len(value) for value in component_values + component_masks)  # type: ignore[arg-type]
            norms: List[float] = []
            for index in range(row_count):
                row = [float(value[index]) for value in component_values]  # type: ignore[index]
                valid = all(bool(mask[index]) for mask in component_masks) and all(  # type: ignore[index]
                    math.isfinite(value) for value in row
                )
                if valid:
                    norms.append(math.sqrt(sum(value**2 for value in row)))
            if norms:
                derived["maximum_displacement"] = (
                    max(norms),
                    "m",
                    list(displacement_names),
                )

    electric_field_names = ("electric_field_x", "electric_field_y", "electric_field_z")
    electric_field_norms = finite_complex_vector_norms(electric_field_names)
    if electric_field_norms:
        derived["maximum_electric_field"] = (
            max(electric_field_norms),
            "V/m",
            list(electric_field_names),
        )
    magnetic_field_names = ("magnetic_field_x", "magnetic_field_y", "magnetic_field_z")
    magnetic_field_norms = finite_complex_vector_norms(magnetic_field_names)
    if magnetic_field_norms:
        derived["maximum_magnetic_field"] = (
            max(magnetic_field_norms),
            "A/m",
            list(magnetic_field_names),
        )

    requested = [
        str(item.get("name"))
        for item in problem.get("quantities_of_interest", [])
        if isinstance(item, Mapping) and item.get("name")
    ]
    scalars = {name: derived[name][0] for name in requested if name in derived}
    metadata = {
        name: {
            "unit": derived[name][1],
            "reduction": "mesh_vertex_l2_maximum"
            if name
            in {
                "maximum_displacement",
                "maximum_electric_field",
                "maximum_magnetic_field",
            }
            else "mesh_vertex_maximum",
            "source_fields": derived[name][2],
            "artifact_backed": True,
            "sampling_scope": "configured_component_mesh_vertices",
            "continuous_domain_maximum": False,
            "unit_source": "requested_field_contract",
            "solver_unit_binding_verified": False,
        }
        for name in requested
        if name in derived
    }
    missing = [name for name in requested if name not in derived]
    return scalars, metadata, missing


def _hash_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _hash_mapping(value: Mapping[str, Any]) -> str:
    return canonical_data_sha256({"format": COMSOL_REQUEST_BINDING, "payload": dict(value)}, "comsol-request")


def _required_sha256_option(
    resources: Mapping[str, Any],
    execution: Mapping[str, Any],
    name: str,
) -> str:
    value = _execution_option(resources, execution, name, default=None)
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value.strip()) is None:
        raise ValueError(f"{name} must be an explicit SHA-256 digest")
    return value.strip().lower()


def _command_executable_path(command: Sequence[str], label: str) -> Path:
    if not command or not isinstance(command[0], str) or not command[0].strip():
        raise ValueError(f"{label} command has no executable")
    try:
        path = Path(command[0]).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{label} executable is unavailable") from exc
    if not path.is_file():
        raise ValueError(f"{label} executable is not a regular file")
    return path


def _require_comsol_native_authorization(
    installation: ComsolInstallation,
    authorization: ComsolNativeLaunchAuthorization | None,
    *,
    input_file: Path,
    expected_input_sha256: str,
    environ: Optional[Mapping[str, str]] = None,
    executable_kind: str = "batch",
) -> Dict[str, Any]:
    """Revalidate one process boundary against caller and server identities."""

    if not isinstance(authorization, ComsolNativeLaunchAuthorization):
        raise ValueError("COMSOL native launch authorization is required")
    profile = _COMSOL_REVIEWED_NATIVE_PROFILES.get(authorization.profile_id)
    if profile is None:
        raise ValueError("COMSOL native execution profile is not reviewed")
    required_version = tuple(profile["version_major_minor"])
    if _version_tuple(installation.version)[:2] != required_version:
        raise ValueError(
            "COMSOL installation version does not match the reviewed native profile"
        )
    if _SHA256_RE.fullmatch(str(expected_input_sha256)) is None:
        raise ValueError("expected_input_sha256 must be a SHA-256 digest")
    actual_input_sha256 = _hash_file(input_file)
    if actual_input_sha256 != str(expected_input_sha256).lower():
        raise ValueError("COMSOL process input changed before process creation")

    if executable_kind == "batch":
        command = installation.batch_command
        authorized_executable_sha256 = authorization.batch_executable_sha256
        approved_hash_env = COMSOL_APPROVED_BATCH_SHA256_ENV
    elif executable_kind == "compile":
        command = installation.compile_command
        authorized_executable_sha256 = authorization.compile_executable_sha256
        approved_hash_env = COMSOL_APPROVED_COMPILE_SHA256_ENV
    else:
        raise ValueError("unsupported COMSOL executable authorization kind")
    executable = _command_executable_path(command, f"COMSOL {executable_kind}")
    executable_sha256 = _hash_file(executable)
    if executable_sha256 != authorized_executable_sha256:
        raise ValueError(f"COMSOL {executable_kind} executable SHA-256 mismatch")

    environment = os.environ if environ is None else environ
    approvals = {
        COMSOL_NATIVE_EXECUTION_POLICY_ENV: "1",
        COMSOL_APPROVED_PROFILE_ID_ENV: authorization.profile_id,
        COMSOL_APPROVED_PROBLEM_SHA256_ENV: authorization.problem_sha256,
        COMSOL_APPROVED_TEMPLATE_SHA256_ENV: authorization.template_sha256,
        approved_hash_env: authorized_executable_sha256,
    }
    mismatches = [
        name
        for name, expected in approvals.items()
        if str(environment.get(name) or "").strip() != expected
    ]
    if mismatches:
        raise ValueError(
            "COMSOL server native-execution policy rejected: " + ", ".join(mismatches)
        )
    return {
        "profile_id": authorization.profile_id,
        "problem_sha256": authorization.problem_sha256,
        "problem_binding_format": authorization.problem_binding_format,
        "template_sha256": authorization.template_sha256,
        "input_sha256": actual_input_sha256,
        "executable_kind": executable_kind,
        "executable": str(executable),
        "executable_sha256": executable_sha256,
    }


def _parameter_expression(value: Any) -> str:
    def scalar_text(raw: Any, field_name: str) -> str:
        if isinstance(raw, bool) or raw is None:
            raise ValueError(f"{field_name} cannot be boolean or null")
        if isinstance(raw, str):
            return raw
        if isinstance(raw, (int, float)):
            if isinstance(raw, float) and not math.isfinite(raw):
                raise ValueError(f"{field_name} must be finite")
            return str(raw)
        raise ValueError(f"{field_name} must be a string or finite number")

    if isinstance(value, Mapping):
        raw = value.get("value")
        if raw is None:
            raise ValueError("parameter object requires value")
        raw_unit = value.get("unit", "")
        if not isinstance(raw_unit, str):
            raise ValueError("parameter unit must be a string")
        unit = raw_unit.strip()
        result = scalar_text(raw, "parameter value")
        if unit:
            result = f"{result}[{unit}]"
        return result
    return scalar_text(value, "COMSOL parameter value")


def _artifact_path(output_directory: Path, value: Path | str, field_name: str) -> Path:
    if isinstance(value, bool) or not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{field_name} must be a path string")
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = output_directory / candidate
    candidate = candidate.resolve(strict=False)
    if not candidate.is_relative_to(output_directory):
        raise ValueError(f"{field_name} must remain inside output_directory")
    return candidate


def _path_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve(strict=False)))


def _claim_single_use_output_directory(output_directory: Path) -> Path:
    """Atomically reserve one empty output directory and retain the claim marker."""

    output_directory.mkdir(parents=True, exist_ok=True)
    if not output_directory.is_dir():
        raise ValueError("output_dir must be a directory")
    try:
        existing = list(output_directory.iterdir())
    except OSError as exc:
        raise ValueError(f"output_dir cannot be inspected: {exc}") from exc
    if existing:
        raise ValueError("output_dir must be empty and is single-use per COMSOL attempt")
    claim = output_directory / _RUN_CLAIM_FILENAME
    try:
        with claim.open("x", encoding="ascii", newline="\n") as handle:
            handle.write(f"claim_id={uuid.uuid4().hex}\n")
    except FileExistsError as exc:
        raise ValueError("output_dir is already claimed by another COMSOL attempt") from exc
    unexpected = [
        item for item in output_directory.iterdir() if _path_key(item) != _path_key(claim)
    ]
    if unexpected:
        raise ValueError(
            "output_dir changed while it was being claimed and cannot be used safely"
        )
    return claim


def _normalize_expected_output_specs(
    output_directory: Path,
    resources: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> List[Tuple[str, Path]]:
    raw_specs = _execution_option(resources, execution, "expected_outputs", default=[])
    if not isinstance(raw_specs, list):
        raise ValueError("expected_outputs must be a list")
    if len(raw_specs) > MAX_COMSOL_EXPECTED_OUTPUTS:
        raise ValueError(
            f"expected_outputs may contain at most {MAX_COMSOL_EXPECTED_OUTPUTS} entries"
        )
    normalized: List[Tuple[str, Path]] = []
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    total_path_chars = 0
    for index, spec in enumerate(raw_specs):
        if isinstance(spec, Mapping):
            unknown = set(spec) - {"name", "path"}
            if unknown:
                raise ValueError(
                    f"expected_outputs[{index}] has unsupported keys: "
                    + ", ".join(sorted(str(item) for item in unknown))
                )
            raw_path = spec.get("path")
            raw_name = spec.get("name")
        else:
            raw_path = spec
            raw_name = None
        if isinstance(raw_path, bool) or not isinstance(raw_path, (str, os.PathLike)):
            raise ValueError(f"expected_outputs[{index}].path must be a path string")
        path_text = str(raw_path)
        if (
            not path_text
            or len(path_text) > MAX_COMSOL_EXPECTED_OUTPUT_PATH_CHARS
            or any(ord(character) < 32 for character in path_text)
        ):
            raise ValueError(
                f"expected_outputs[{index}].path is empty, unsafe, or exceeds "
                f"{MAX_COMSOL_EXPECTED_OUTPUT_PATH_CHARS} characters"
            )
        total_path_chars += len(path_text)
        if total_path_chars > MAX_COMSOL_EXPECTED_OUTPUT_TOTAL_CHARS:
            raise ValueError(
                "expected output paths exceed the aggregate "
                f"{MAX_COMSOL_EXPECTED_OUTPUT_TOTAL_CHARS}-character limit"
            )
        path = _artifact_path(
            output_directory, raw_path, f"expected_outputs[{index}].path"
        )
        if raw_name is None:
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("._-")
            if not name or not name[0].isalpha():
                name = f"result_{index}"
        elif isinstance(raw_name, str):
            name = raw_name.strip()
        else:
            raise ValueError(f"expected_outputs[{index}].name must be a string")
        if not _ARTIFACT_NAME_RE.fullmatch(name):
            raise ValueError(f"expected_outputs[{index}].name is not a safe artifact name")
        name_key = name.casefold()
        path_key = _path_key(path)
        if name_key in {item.casefold() for item in _RESERVED_ARTIFACT_NAMES}:
            raise ValueError(f"expected_outputs[{index}].name is reserved")
        if name_key in seen_names or path_key in seen_paths:
            raise ValueError("expected_outputs names and paths must be unique")
        seen_names.add(name_key)
        seen_paths.add(path_key)
        normalized.append((name, path))
    return normalized


def _hardware_summary(gpu: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "gpu_devices": copy.deepcopy(list(gpu.get("devices", []))),
    }


def _base_result(
    problem: Mapping[str, Any],
    installation: Optional[ComsolInstallation],
    doctor: Mapping[str, Any],
) -> Dict[str, Any]:
    template = problem.get("template", {}) if isinstance(problem, Mapping) else {}
    version = installation.version if installation else None
    return {
        "success": False,
        "backend": "comsol",
        "stage": "not_run",
        "execution_mode": "comsol_batch_existing_template",
        "result_semantics_verified": False,
        "scientific_certification": {
            "adapter_benchmark_certified": False,
            "adapter_benchmark_applies_to_this_run": False,
            "arbitrary_customer_model_scientific_validity": False,
        },
        "inputs": {},
        "outputs": {},
        "scalars": {},
        "artifacts": {},
        "solver": {
            "name": None,
            "returncode": None,
            "convergence": {"state": "not_run", "evidence": []},
        },
        "fidelity": {
            "source": "comsol",
            "comsol_version": version,
            "numerical_method": None,
            "mesh_statistics": {"vertices": None, "elements": None, "degrees_of_freedom": None},
            "solver_name": None,
            "compute_mode": {
                "requested": "cpu",
                "actual": "not_run",
                "gpu_activation_verified": False,
            },
            "precision": None,
            "convergence": {"state": "not_run", "evidence": []},
            "residual_or_error_estimate": None,
            "runtime_seconds": None,
            "peak_memory_bytes": None,
            "hardware": _hardware_summary(doctor.get("gpu", {})),
        },
        "provenance": {
            "backend": "comsol",
            "backend_version": COMSOL_BACKEND_VERSION,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "adapter_benchmark_applies_to_this_run": False,
            "arbitrary_customer_model_scientific_validity": False,
            "comsol_version": version,
            "problem_id": problem.get("problem_id") if isinstance(problem, Mapping) else None,
            "multiphysics_schema_version": problem.get("schema_version") if isinstance(problem, Mapping) else None,
            "coupling_template": copy.deepcopy(template) if isinstance(template, Mapping) else template,
            "model_sha256": None,
            "result_sha256": None,
            "log_sha256": None,
            "parameter_binding_format": COMSOL_REQUEST_BINDING,
            "parameter_hash": _hash_mapping(problem.get("parameters", {})) if isinstance(problem, Mapping) else None,
            "installation_source": installation.source if installation else None,
            "license_status": doctor.get("license", {}).get("status"),
            "license_live_checkout_verified": False,
            "licensed_modules_declared": copy.deepcopy(
                doctor.get("modules", {}).get("license_declared", [])
            ),
            "external_file_permission_elevated": False,
        },
    }


def _failed_result(
    base: Dict[str, Any],
    category: str,
    message: str,
    *,
    retryable: bool = False,
    evidence: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    base["success"] = False
    base["failure"] = {
        "category": category,
        "message": message,
        "retryable": bool(retryable),
        "evidence": list(evidence or []),
    }
    return base


def _write_combined_log(output_directory: Path, text: str) -> Path:
    path = output_directory / "comsol_combined.log"
    temporary = output_directory / "comsol_combined.log.tmp"
    temporary.write_text(text, encoding="utf-8", errors="replace", newline="\n")
    temporary.replace(path)
    return path


def _run_field_export(
    *,
    installation: ComsolInstallation,
    authorization: ComsolNativeLaunchAuthorization,
    environ: Optional[Mapping[str, str]],
    solved_model: Path,
    output_directory: Path,
    fields: Sequence[Mapping[str, str]],
    dataset_tag: str,
    component_tag: str,
    mesh_tag: str,
    timeout_seconds: Optional[float],
) -> Dict[str, Any]:
    export_directory = output_directory / "field-export"
    export_directory.mkdir(parents=True, exist_ok=True)
    try:
        source_path, artifact_paths = write_field_export_java(
            input_model=solved_model,
            output_directory=export_directory,
            fields=fields,
            dataset_tag=dataset_tag,
            component_tag=component_tag,
            mesh_tag=mesh_tag,
        )
        compile_command = build_compile_command(installation, source_path)
    except (OSError, RuntimeError, ValueError) as exc:
        return {
            "success": False,
            "failure": {
                "category": "field_export_setup_error",
                "message": f"could not prepare COMSOL Java field exporter: {exc}",
                "retryable": False,
                "evidence": [],
            },
        }

    try:
        compiled = _run_bounded_subprocess(
            compile_command,
            cwd=export_directory,
            timeout_seconds=timeout_seconds,
            installation=installation,
            authorization=authorization,
            expected_input_file=source_path,
            expected_input_sha256=str(_hash_file(source_path) or ""),
            environ=environ,
        )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {
            "success": False,
            "failure": {
                "category": "field_export_compile_error",
                "message": f"COMSOL Java compilation failed to start: {type(exc).__name__}: {exc}",
                "retryable": False,
                "evidence": [],
            },
        }
    if compiled["timed_out"]:
        return {
            "success": False,
            "failure": {
                "category": "field_export_compile_timeout",
                "message": "COMSOL Java compilation exceeded its bounded timeout",
                "retryable": True,
                "evidence": [],
            },
        }
    if compiled.get("runtime_identity_verified") is not True:
        return {
            "success": False,
            "failure": {
                "category": "field_export_runtime_identity_changed",
                "message": "COMSOL compiler or generated source changed during execution",
                "retryable": False,
                "evidence": [],
            },
        }
    compile_text = "\n".join(
        part for part in (compiled["stdout"], compiled["stderr"]) if part
    )
    compile_failure = classify_comsol_failure(
        returncode=compiled["returncode"], log_text=compile_text
    )
    class_path = export_directory / "MetaClawFieldExport.class"
    if compile_failure or not class_path.is_file() or class_path.stat().st_size == 0:
        failure = compile_failure or {
            "category": "field_export_compile_error",
            "message": "COMSOL compiler did not create MetaClawFieldExport.class",
            "retryable": False,
            "evidence": [],
        }
        return {"success": False, "failure": failure}

    preferences = create_run_scoped_preferences(
        output_directory, allow_external_file_access=True
    )
    export_model = export_directory / "exported_model.mph"
    export_log = export_directory / "field_export_batch.log"
    request = ComsolBatchRequest(
        input_file=class_path,
        output_file=export_model,
        batch_log=export_log,
        output_directory=export_directory,
        preferences_directory=preferences,
    )
    raw = execute_comsol_batch(
        installation,
        request,
        authorization=authorization,
        expected_input_sha256=str(_hash_file(class_path) or ""),
        timeout_seconds=timeout_seconds,
        environ=environ,
    )
    if raw.get("runtime_identity_verified") is not True:
        return {
            "success": False,
            "failure": {
                "category": "field_export_runtime_identity_changed",
                "message": "COMSOL batch executable or field-export class changed during execution",
                "retryable": False,
                "evidence": [],
            },
            "raw": raw,
        }
    exported_model_candidates = [export_model, *sorted(export_directory.glob("exported_model_*.mph"))]
    actual_export_model = next(
        (
            path
            for path in exported_model_candidates
            if path.is_file() and path.stat().st_size > 0
        ),
        None,
    )
    failure = classify_comsol_failure(
        returncode=raw["returncode"],
        log_text=raw["combined_log_text"],
        timed_out=raw["timed_out"],
        cancelled=raw["cancelled"],
        output_exists=actual_export_model is not None,
        launch_error=bool(raw.get("launch_error")),
        process_stopped=bool(raw.get("process_stopped", True)),
    )
    missing = [
        name for name, path in artifact_paths.items() if not path.is_file() or path.stat().st_size == 0
    ]
    if failure:
        return {"success": False, "failure": failure, "raw": raw}
    if missing:
        return {
            "success": False,
            "failure": {
                "category": "field_export_output_missing",
                "message": "COMSOL field exporter omitted requested artifacts: " + ", ".join(missing),
                "retryable": False,
                "evidence": [],
            },
            "raw": raw,
        }
    total_export_bytes = sum(path.stat().st_size for path in artifact_paths.values())
    if total_export_bytes > MAX_COMSOL_EXPORT_TOTAL_BYTES:
        return {
            "success": False,
            "failure": {
                "category": "field_export_too_large",
                "message": (
                    "COMSOL field exports exceed the aggregate "
                    f"{MAX_COMSOL_EXPORT_TOTAL_BYTES}-byte limit"
                ),
                "retryable": False,
                "evidence": [f"observed_bytes={total_export_bytes}"],
            },
            "raw": raw,
        }
    try:
        structured = parse_comsol_field_exports(artifact_paths, fields)
    except ValueError as exc:
        return {
            "success": False,
            "failure": {
                "category": "field_export_parse_error",
                "message": str(exc),
                "retryable": False,
                "evidence": [],
            },
            "raw": raw,
        }
    return {
        "success": True,
        "artifacts": {
            **{name: str(path) for name, path in artifact_paths.items()},
            "exported_model": str(actual_export_model),
        },
        "inputs": structured["inputs"],
        "outputs": structured["outputs"],
        "source": str(source_path),
        "class": str(class_path),
        "batch_log": str(export_log),
        "external_file_permission_elevated": True,
        "raw": raw,
    }


def run_comsol_problem(
    problem: Mapping[str, Any],
    output_dir: Path | str,
    *,
    resource_assignment: Optional[Mapping[str, Any]] = None,
    installation: Optional[ComsolInstallation] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run a real local COMSOL model variant and return strict provenance.

    The caller supplies a reviewed MPH template through
    ``resource_assignment['template_path']`` (or ``problem.execution``).  Model
    parameters are injected using COMSOL's documented ``-pname/-plist`` batch
    options.  A requested GPU mode is accepted only for COMSOL 6.4+ on
    Windows/Linux and is reported as GPU execution only when the solver log
    explicitly proves cuDSS activation.
    """

    if not isinstance(problem, Mapping):
        return _failed_result(
            _base_result({}, None, {"gpu": {"devices": []}}),
            "invalid_problem",
            "problem must be a mapping",
        )
    try:
        _hash_mapping(problem)
        if not isinstance(problem.get("parameters", {}), Mapping):
            raise ValueError("problem.parameters must be a mapping")
    except (TypeError, ValueError) as exc:
        return _failed_result(
            _base_result({}, None, {"gpu": {"devices": []}}),
            "invalid_problem",
            f"problem cannot be represented by the current COMSOL binding: {exc}",
        )
    if resource_assignment is not None and not isinstance(
        resource_assignment, Mapping
    ):
        return _failed_result(
            _base_result(problem, None, {"gpu": {"devices": []}}),
            "invalid_resource_assignment",
            "resource_assignment must be a mapping",
        )
    resources = dict(resource_assignment or {})
    if "parameters" in resources and not isinstance(resources["parameters"], Mapping):
        return _failed_result(
            _base_result(problem, None, {"gpu": {"devices": []}}),
            "invalid_parameters",
            "resource_assignment.parameters must be a mapping",
        )
    source_problem: Mapping[str, Any] = problem
    canonical_execution: Mapping[str, Any] = {}
    if isinstance(problem, Mapping) and isinstance(problem.get("multiphysics"), Mapping):
        source_problem = problem["multiphysics"]
        if isinstance(problem.get("execution"), Mapping):
            canonical_execution = problem["execution"]
    execution_preview: Dict[str, Any] = dict(canonical_execution)
    if isinstance(source_problem.get("execution"), Mapping):
        execution_preview.update(source_problem["execution"])
    no_launch_doctor: Dict[str, Any] = {"gpu": {"devices": []}}
    no_launch_base = _base_result(dict(source_problem), None, no_launch_doctor)
    try:
        allow_launch = _boolean_execution_option(
            resources, execution_preview, "allow_launch", default=False
        )
    except ValueError as exc:
        return _failed_result(no_launch_base, "invalid_execution_options", str(exc))
    if not allow_launch:
        no_launch_base["execution_mode"] = "preparation_only"
        no_launch_base["allow_launch"] = False
        no_launch_base["launch_attempted"] = False
        return _failed_result(
            no_launch_base,
            "native_launch_not_authorized",
            (
                "COMSOL execution requires literal allow_launch=true plus an exact "
                "reviewed profile/problem/template/executable authorization tuple"
            ),
        )
    try:
        reviewed_profile_id = _execution_option(
            resources, execution_preview, "reviewed_profile_id", default=None
        )
        if (
            not isinstance(reviewed_profile_id, str)
            or reviewed_profile_id not in _COMSOL_REVIEWED_NATIVE_PROFILES
        ):
            raise ValueError("reviewed_profile_id is missing or not code-reviewed")
        expected_problem_sha256 = _required_sha256_option(
            resources, execution_preview, "expected_problem_sha256"
        )
        expected_template_sha256 = _required_sha256_option(
            resources, execution_preview, "expected_template_sha256"
        )
        expected_batch_sha256 = _required_sha256_option(
            resources, execution_preview, "expected_batch_sha256"
        )
        expected_compile_sha256 = _required_sha256_option(
            resources, execution_preview, "expected_compile_sha256"
        )
    except ValueError as exc:
        return _failed_result(
            no_launch_base, "native_launch_authorization_invalid", str(exc)
        )
    policy_environment = os.environ if environ is None else environ
    policy_tuple = {
        COMSOL_NATIVE_EXECUTION_POLICY_ENV: "1",
        COMSOL_APPROVED_PROFILE_ID_ENV: reviewed_profile_id,
        COMSOL_APPROVED_PROBLEM_SHA256_ENV: expected_problem_sha256,
        COMSOL_APPROVED_TEMPLATE_SHA256_ENV: expected_template_sha256,
        COMSOL_APPROVED_BATCH_SHA256_ENV: expected_batch_sha256,
        COMSOL_APPROVED_COMPILE_SHA256_ENV: expected_compile_sha256,
    }
    policy_mismatches = [
        name
        for name, expected in policy_tuple.items()
        if str(policy_environment.get(name) or "").strip() != expected
    ]
    if policy_mismatches:
        return _failed_result(
            no_launch_base,
            "server_native_execution_policy_rejected",
            "COMSOL server approval tuple mismatch: " + ", ".join(policy_mismatches),
        )
    try:
        migrated = migrate_multiphysics_problem(source_problem)
    except Exception as exc:
        return _failed_result(
            no_launch_base,
            "invalid_problem",
            f"multiphysics problem migration/validation failed: {exc}",
        )

    validation_errors = validate_multiphysics_problem(migrated)
    if not validation_errors and (
        isinstance(migrated.get("template"), Mapping)
        and migrated["template"].get("id") == "rf_farfield_probe"
    ):
        contracts = resolve_far_field_output_contracts(migrated)
        base = _base_result(
            migrated,
            installation,
            {"gpu": {"devices": []}},
        )
        base["output_lowering_contracts"] = contracts
        return _failed_result(
            base,
            "far_field_live_export_not_implemented",
            (
                "COMSOL RF far-field execution is blocked before discovery or batch launch: "
                "the reviewed angular exporter and result readback gate are not packaged"
            ),
            evidence=[contract["blocking_reason"] for contract in contracts],
        )
    if validation_errors:
        return _failed_result(
            _base_result(migrated, None, no_launch_doctor),
            "invalid_problem",
            "; ".join(validation_errors),
        )
    active_installation = installation or discover_comsol()
    doctor = comsol_doctor(installation=active_installation)
    base = _base_result(migrated, active_installation, doctor)
    if active_installation is None:
        return _failed_result(
            base,
            "not_installed",
            "COMSOL batch executable was not discovered",
            evidence=doctor.get("errors", []),
        )

    execution: Dict[str, Any] = {}
    if isinstance(canonical_execution, Mapping):
        execution.update(canonical_execution)
    if isinstance(migrated.get("execution"), Mapping):
        execution.update(migrated["execution"])
    template_value = _execution_option(resources, execution, "template_path", default=None)
    if template_value is None or template_value == "":
        return _failed_result(
            base,
            "template_missing",
            "a reviewed COMSOL .mph template_path is required; no generated or mock model is substituted",
        )
    try:
        template_path = _safe_path(template_value, "template_path")
    except ValueError as exc:
        return _failed_result(base, "invalid_template", str(exc))
    if template_path.suffix.lower() != ".mph" or not template_path.is_file():
        return _failed_result(
            base,
            "invalid_template",
            f"COMSOL template does not exist or is not an .mph file: {template_path}",
        )
    if template_path.stat().st_size == 0:
        return _failed_result(base, "invalid_template", "COMSOL template is empty")
    template_lock = template_path.with_name(f"{template_path.name}.lock")
    if template_lock.exists():
        return _failed_result(
            base,
            "template_locked",
            "COMSOL template has an adjacent .mph.lock; use an unlocked reviewed copy",
            evidence=[str(template_lock)],
        )

    actual_problem_sha256 = _hash_mapping(migrated)
    actual_template_sha256 = _hash_file(template_path)
    try:
        batch_executable = _command_executable_path(
            active_installation.batch_command, "COMSOL batch"
        )
        compile_executable = _command_executable_path(
            active_installation.compile_command, "COMSOL compile"
        )
        actual_batch_sha256 = _hash_file(batch_executable)
        actual_compile_sha256 = _hash_file(compile_executable)
        if actual_problem_sha256 != expected_problem_sha256:
            raise ValueError("multiphysics problem SHA-256 does not match authorization")
        if actual_template_sha256 != expected_template_sha256:
            raise ValueError("reviewed MPH template SHA-256 does not match authorization")
        if actual_batch_sha256 != expected_batch_sha256:
            raise ValueError("COMSOL batch executable SHA-256 does not match authorization")
        if actual_compile_sha256 != expected_compile_sha256:
            raise ValueError("COMSOL compile executable SHA-256 does not match authorization")
        template_id = str(migrated.get("template", {}).get("id") or "").strip()
        authorization = ComsolNativeLaunchAuthorization(
            profile_id=reviewed_profile_id,
            problem_sha256=expected_problem_sha256,
            template_sha256=expected_template_sha256,
            batch_executable_sha256=expected_batch_sha256,
            compile_executable_sha256=expected_compile_sha256,
            template_id=template_id,
        )
        # Re-run the server/executable/profile check through the same primitive
        # used immediately before each later process creation.
        _require_comsol_native_authorization(
            active_installation,
            authorization,
            input_file=template_path,
            expected_input_sha256=expected_template_sha256,
            environ=policy_environment,
            executable_kind="batch",
        )
        _require_comsol_native_authorization(
            active_installation,
            authorization,
            input_file=template_path,
            expected_input_sha256=expected_template_sha256,
            environ=policy_environment,
            executable_kind="compile",
        )
    except ValueError as exc:
        return _failed_result(
            base, "native_launch_authorization_rejected", str(exc)
        )
    base["allow_launch"] = True
    base["launch_attempted"] = False
    base["provenance"]["native_execution_profile_id"] = reviewed_profile_id
    base["provenance"]["problem_sha256"] = actual_problem_sha256
    base["provenance"]["problem_binding_format"] = COMSOL_REQUEST_BINDING
    base["provenance"]["source_template_sha256"] = actual_template_sha256
    base["provenance"]["batch_executable_sha256"] = actual_batch_sha256
    base["provenance"]["compile_executable_sha256"] = actual_compile_sha256

    declared_modules = doctor.get("modules", {}).get("license_declared", [])
    if declared_modules:
        preferred = str(migrated.get("template", {}).get("id") or "")
        try:
            select_coupling_template(declared_modules, preferred=preferred)
        except CouplingTemplateUnavailable as exc:
            return _failed_result(
                base,
                "missing_module",
                str(exc),
                evidence=["local license declarations do not satisfy the selected coupling template"],
            )

    try:
        requested_compute_value = _execution_option(
            resources, execution, "compute_mode", default=None
        )
        solver_fidelity = migrated.get("solver_fidelity", {})
        if requested_compute_value is None and isinstance(solver_fidelity, Mapping):
            requested_compute_value = solver_fidelity.get("compute_mode")
        legacy_gpu_requested = _boolean_execution_option(
            resources, execution, "gpu", default=False
        ) or _boolean_execution_option(
            resources, execution, "use_gpu", default=False
        )
        if requested_compute_value is None or requested_compute_value == "":
            requested_compute_mode = "gpu" if legacy_gpu_requested else "cpu"
        elif not isinstance(requested_compute_value, str):
            raise ValueError("compute_mode must be a string")
        else:
            requested_compute_mode = requested_compute_value.strip().lower()
        if requested_compute_mode not in {"cpu", "gpu", "cudss", "cuda"}:
            raise ValueError("compute_mode must be one of: cpu, gpu, cudss, cuda")
        if legacy_gpu_requested and requested_compute_mode == "cpu":
            raise ValueError("compute_mode=cpu conflicts with gpu/use_gpu=true")
    except ValueError as exc:
        return _failed_result(base, "invalid_execution_options", str(exc))
    gpu_requested = requested_compute_mode in {"gpu", "cudss", "cuda"}
    base["fidelity"]["compute_mode"]["requested"] = "gpu" if gpu_requested else "cpu"
    if gpu_requested and not supports_cudss(active_installation.version):
        return _failed_result(
            base,
            "unsupported_gpu_configuration",
            "cuDSS GPU execution requires COMSOL 6.4 or newer on Windows or Linux",
            evidence=[f"detected COMSOL version: {active_installation.version or 'unknown'}"],
        )
    if gpu_requested and doctor.get("gpu", {}).get("detected") is not True:
        return _failed_result(
            base,
            "gpu_unavailable",
            "GPU execution was requested but NVIDIA hardware was not detected",
            evidence=[str(doctor.get("gpu", {}).get("evidence") or "no GPU evidence")],
        )

    try:
        output_directory = _safe_path(output_dir, "output_dir")
    except ValueError as exc:
        return _failed_result(base, "invalid_output_path", str(exc))
    staged_input = output_directory / "input_template.mph"
    try:
        output_model = _artifact_path(
            output_directory,
            _execution_option(
                resources, execution, "output_model", default="solution.mph"
            ),
            "output_model",
        )
        batch_log = _artifact_path(
            output_directory,
            _execution_option(
                resources, execution, "batch_log", default="comsol_batch.log"
            ),
            "batch_log",
        )
    except ValueError as exc:
        return _failed_result(base, "invalid_output_path", str(exc))
    if output_model.suffix.casefold() != ".mph":
        return _failed_result(
            base, "invalid_output_path", "output_model must use the .mph suffix"
        )
    if batch_log.suffix.casefold() != ".log":
        return _failed_result(
            base, "invalid_output_path", "batch_log must use the .log suffix"
        )
    planned_paths = (staged_input, output_model, batch_log)
    if len({_path_key(path) for path in planned_paths}) != len(planned_paths):
        return _failed_result(
            base,
            "invalid_output_path",
            "input_template.mph, output_model, and batch_log must be distinct paths",
        )
    reserved_directories = (
        output_directory / "field-export",
        output_directory / "comsol-prefs",
    )
    if any(
        path.is_relative_to(directory)
        for path in (output_model, batch_log)
        for directory in reserved_directories
    ) or _path_key(batch_log) == _path_key(output_directory / "comsol_combined.log"):
        return _failed_result(
            base,
            "invalid_output_path",
            "output_model and batch_log must not collide with reserved COMSOL evidence paths",
        )
    try:
        expected_artifacts = _normalize_expected_output_specs(
            output_directory, resources, execution
        )
        reserved_file_keys = {
            _path_key(path)
            for path in (
                staged_input,
                output_model,
                batch_log,
                output_directory / "comsol_combined.log",
                output_directory / _RUN_CLAIM_FILENAME,
            )
        }
        for _name, expected_path in expected_artifacts:
            if any(expected_path.is_relative_to(directory) for directory in reserved_directories):
                raise ValueError(
                    "expected_outputs must not use reserved field-export or preferences paths"
                )
            if _path_key(expected_path) in reserved_file_keys:
                raise ValueError(
                    "expected_outputs must not collide with model, log, input, or run-claim artifacts"
                )
        claim_path = _claim_single_use_output_directory(output_directory)
    except (OSError, ValueError) as exc:
        return _failed_result(base, "invalid_output_path", str(exc))
    base["provenance"]["run_claim"] = str(claim_path)
    collisions = [
        str(path) for path in (staged_input, output_model, batch_log) if path.exists()
    ]
    if collisions:
        return _failed_result(
            base,
            "output_collision",
            "refusing to reuse pre-existing COMSOL output artifacts",
            evidence=collisions,
        )

    raw_parameters = dict(migrated.get("parameters", {}))
    if isinstance(migrated.get("parameter_overrides"), Mapping):
        raw_parameters.update(migrated["parameter_overrides"])
    distillation_inputs = migrated.get("distillation_inputs")
    if isinstance(distillation_inputs, Mapping):
        for alias in ("geometry_parameters", "parameters", "parameter_overrides"):
            values = distillation_inputs.get(alias)
            if isinstance(values, Mapping):
                raw_parameters.update(values)
    if isinstance(resources.get("parameters"), Mapping):
        raw_parameters.update(resources["parameters"])
    try:
        parameters = {name: _parameter_expression(value) for name, value in raw_parameters.items()}
        _validate_parameter_values(parameters)
        parameter_identity = _hash_mapping(raw_parameters)
    except ValueError as exc:
        return _failed_result(base, "invalid_parameters", str(exc))
    base["provenance"]["parameter_hash"] = parameter_identity
    source_hash_before = _hash_file(template_path)
    try:
        shutil.copy2(template_path, staged_input)
        staged_input_hash = _hash_file(staged_input)
        source_hash_after = _hash_file(template_path)
    except OSError as exc:
        return _failed_result(base, "input_staging_error", str(exc))
    if not (
        source_hash_before == staged_input_hash == source_hash_after
    ):
        return _failed_result(
            base,
            "input_changed_during_staging",
            "COMSOL template changed while the run-scoped input was being staged",
            evidence=[str(template_path), str(staged_input)],
        )
    base["provenance"]["model_sha256"] = staged_input_hash
    base["provenance"]["source_template_sha256"] = source_hash_before
    base["provenance"]["staged_input"] = str(staged_input)

    try:
        allow_external = _boolean_execution_option(
            resources, execution, "allow_external_file_access"
        )
        use_batch_license = _boolean_execution_option(
            resources, execution, "use_batch_license"
        )
        continue_run = _boolean_execution_option(resources, execution, "continue")
        recover = _boolean_execution_option(resources, execution, "recover")
        export_fields = _boolean_execution_option(
            resources, execution, "export_fields", default=True
        )
    except ValueError as exc:
        return _failed_result(base, "invalid_execution_options", str(exc))
    preferences: Optional[Path] = None
    if allow_external:
        preferences = create_run_scoped_preferences(
            output_directory, allow_external_file_access=True
        )
        base["provenance"]["external_file_permission_elevated"] = True

    try:
        cores = _integer_execution_option(
            resources,
            execution,
            "cores",
            minimum=1,
            maximum=MAX_COMSOL_CORES,
        )
        stop_time = _integer_execution_option(
            resources,
            execution,
            "stop_time_seconds",
            minimum=1,
            maximum=MAX_COMSOL_TIMEOUT_SECONDS,
        )
        timeout_seconds = _finite_float_execution_option(
            resources,
            execution,
            "timeout_seconds",
            default=float(DEFAULT_COMSOL_TIMEOUT_SECONDS),
            minimum_exclusive=0.0,
            maximum=float(MAX_COMSOL_TIMEOUT_SECONDS),
        )
        study_value = _execution_option(resources, execution, "study", default=None)
        if study_value in (None, ""):
            study = None
        elif isinstance(study_value, str) and _COMSOL_TAG_RE.fullmatch(study_value):
            study = study_value
        else:
            raise ValueError("study must be a valid COMSOL study tag")
        request = ComsolBatchRequest(
            input_file=staged_input,
            output_file=output_model,
            batch_log=batch_log,
            output_directory=output_directory,
            study=study,
            parameters=parameters,
            cores=cores,
            use_batch_license=use_batch_license,
            continue_run=continue_run,
            recover=recover,
            stop_time_seconds=stop_time,
            preferences_directory=preferences,
        )
        raw = execute_comsol_batch(
            active_installation,
            request,
            authorization=authorization,
            expected_input_sha256=str(staged_input_hash),
            timeout_seconds=timeout_seconds,
            environ=policy_environment,
        )
    except (OSError, TypeError, ValueError) as exc:
        return _failed_result(base, "execution_setup_error", str(exc))

    if _hash_file(staged_input) != staged_input_hash:
        return _failed_result(
            base,
            "input_changed_during_run",
            "the run-scoped COMSOL input changed during solver execution",
            evidence=[str(staged_input)],
        )
    if raw.get("runtime_identity_verified") is not True:
        return _failed_result(
            base,
            "runtime_identity_changed",
            "COMSOL executable or staged input changed during batch execution",
        )

    combined_log = _write_combined_log(output_directory, raw["combined_log_text"])
    output_exists = output_model.is_file() and output_model.stat().st_size > 0
    failure = classify_comsol_failure(
        returncode=raw["returncode"],
        log_text=raw["combined_log_text"],
        timed_out=raw["timed_out"],
        cancelled=raw["cancelled"],
        output_exists=output_exists,
        launch_error=bool(raw.get("launch_error")),
        process_stopped=bool(raw.get("process_stopped", True)),
    )
    parsed = parse_comsol_log(raw["combined_log_text"])
    base["solver"] = {
        "name": parsed["solver_name"],
        "returncode": raw["returncode"],
        "convergence": copy.deepcopy(parsed["convergence"]),
        "batch_command": raw["command"],
    }
    detected_version = parsed.get("comsol_version") or active_installation.version
    base["fidelity"].update(
        {
            "comsol_version": detected_version,
            "numerical_method": parsed["numerical_method"]
            or migrated.get("solver_fidelity", {}).get("numerical_method"),
            "mesh_statistics": parsed["mesh_statistics"],
            "solver_name": parsed["solver_name"],
            "precision": parsed["precision"] or "unspecified_in_solver_log",
            "convergence": copy.deepcopy(parsed["convergence"]),
            "residual_or_error_estimate": parsed["residual_or_error_estimate"],
            "solution_error_estimates": parsed["solution_error_estimates"],
            "residual_error_estimates": parsed["residual_error_estimates"],
            "segregated_iterations": parsed["segregated_iterations"],
            "runtime_seconds": parsed["runtime_seconds"] or raw["wall_clock_seconds"],
            "peak_memory_bytes": parsed["peak_memory_bytes"],
        }
    )
    base["fidelity"]["compute_mode"] = {
        "requested": "gpu" if gpu_requested else "cpu",
        "actual": "gpu" if parsed["gpu"]["activated"] else "cpu",
        "gpu_activation_verified": parsed["gpu"]["activation_verified_from_log"],
        "evidence": parsed["gpu"]["evidence"],
    }
    base["provenance"].update(
        {
            "comsol_version": detected_version,
            "result_sha256": _hash_file(output_model),
            "log_sha256": _hash_file(combined_log),
        }
    )
    base["artifacts"] = {
        "model": str(output_model),
        "combined_log": str(combined_log),
    }
    if batch_log.is_file() and batch_log.stat().st_size > 0:
        base["artifacts"]["batch_log"] = str(batch_log)

    if failure:
        return _failed_result(
            base,
            failure["category"],
            failure["message"],
            retryable=failure["retryable"],
            evidence=failure["evidence"],
        )
    if parsed["convergence"]["state"] != "completed":
        return _failed_result(
            base,
            "unverified_execution",
            "COMSOL created an output model but its log did not prove solver completion",
        )
    if gpu_requested and not parsed["gpu"]["activation_verified_from_log"]:
        return _failed_result(
            base,
            "gpu_not_activated",
            "GPU execution was requested, but the COMSOL log did not prove cuDSS activation",
            evidence=parsed["gpu"]["evidence"],
        )

    if export_fields:
        try:
            fields = resolve_field_exports(migrated)
        except ValueError as exc:
            return _failed_result(base, "field_export_setup_error", str(exc))
        export_result = _run_field_export(
            installation=active_installation,
            authorization=authorization,
            environ=policy_environment,
            solved_model=output_model,
            output_directory=output_directory,
            fields=fields,
            dataset_tag=str(resources.get("dataset_tag") or execution.get("dataset_tag") or "dset1"),
            component_tag=str(resources.get("component_tag") or execution.get("component_tag") or "comp1"),
            mesh_tag=str(resources.get("mesh_tag") or execution.get("mesh_tag") or "mesh1"),
            timeout_seconds=timeout_seconds,
        )
        if not export_result.get("success"):
            export_failure = export_result["failure"]
            return _failed_result(
                base,
                export_failure["category"],
                export_failure["message"],
                retryable=export_failure.get("retryable", False),
                evidence=export_failure.get("evidence", []),
            )
        structured_inputs = export_result["inputs"]
        structured_outputs = export_result["outputs"]
        parameter_binding_errors = _exported_parameter_binding_errors(
            parameters, structured_inputs.get("parameters")
        )
        if parameter_binding_errors:
            return _failed_result(
                base,
                "parameter_binding_mismatch",
                "COMSOL output model does not preserve the requested parameter binding",
                evidence=parameter_binding_errors,
            )
        all_nonfinite_fields = _all_nonfinite_output_fields(structured_outputs)
        if all_nonfinite_fields:
            return _failed_result(
                base,
                "numerical_output_nonfinite",
                "COMSOL exported fields with no finite numerical samples",
                evidence=all_nonfinite_fields,
            )
        base["provenance"]["parameter_binding_verified"] = True
        exported_mesh = structured_inputs.get("mesh", {})
        if isinstance(exported_mesh, Mapping):
            mesh_statistics = base["fidelity"].setdefault("mesh_statistics", {})
            if isinstance(mesh_statistics, dict):
                mesh_statistics["vertices"] = exported_mesh.get("vertex_count")
                mesh_statistics["elements"] = exported_mesh.get("element_count")
                groups = exported_mesh.get("elements", {})
                if isinstance(groups, Mapping):
                    mesh_statistics["element_type_counts"] = {
                        str(name): len(group.get("connectivity", []))
                        for name, group in groups.items()
                        if isinstance(group, Mapping)
                    }
        scalars, scalar_metadata, missing_scalars = _derive_scalar_qois(
            migrated, structured_outputs
        )
        base["scalars"] = scalars
        base["provenance"]["scalar_qoi_derivations"] = scalar_metadata
        if missing_scalars:
            return _failed_result(
                base,
                "scalar_output_missing",
                "COMSOL output cannot substantiate requested scalar QoIs: "
                + ", ".join(missing_scalars),
                evidence=missing_scalars,
            )
        base["inputs"], base["outputs"] = _summarize_comsol_field_payload(
            structured_inputs, structured_outputs
        )
        base["artifacts"].update(export_result["artifacts"])
        base["artifacts"].update(
            {
                "field_export_source": export_result["source"],
                "field_export_class": export_result["class"],
                "field_export_batch_log": export_result["batch_log"],
            }
        )
        base["provenance"]["external_file_permission_elevated"] = True

    missing_expected: List[str] = []
    for name, path in expected_artifacts:
        if not path.is_file() or path.stat().st_size == 0:
            missing_expected.append(str(path))
        else:
            base["artifacts"][name] = str(path)
    if missing_expected:
        return _failed_result(
            base,
            "output_missing",
            "COMSOL omitted explicitly requested result artifacts",
            evidence=missing_expected,
        )

    fields_payload = base.get("outputs", {}).get("fields") if isinstance(base.get("outputs"), Mapping) else None
    if not isinstance(fields_payload, Mapping) or not fields_payload or not output_exists:
        return _failed_result(
            base,
            "numerical_output_missing",
            "COMSOL produced no parsed mesh-aligned numerical field arrays",
        )
    base["provenance"]["artifact_hashes"] = {
        name: _hash_file(Path(path))
        for name, path in base["artifacts"].items()
        if isinstance(path, str) and Path(path).is_file()
    }
    base["success"] = False
    base["stage"] = "batch_and_output_evidence_retained"
    # The output schema, requested parameter binding, and solver completion are
    # evidenced here.  Scientific semantics require an independently audited
    # template/problem binding and remain deliberately unverified.
    base["result_semantics_verified"] = False
    base["solver_execution_verified"] = False
    base["provenance"]["solver_batch_completion_observed"] = True
    base["provenance"]["solver_execution_verified"] = False
    base["provenance"]["output_schema_verified"] = True
    base["provenance"]["result_semantics_verified"] = False
    license_checkout_evidence = _positive_license_checkout_evidence(raw["combined_log_text"])
    # A batch log is useful operational evidence but is not an independent
    # attestation: a model method can emit arbitrary text.  Preserve the lines
    # as observed claims without promoting them to verified checkout state.
    base["license_checkout_verified"] = False
    base["provenance"]["license_checkout_verified"] = False
    base["provenance"]["license_live_checkout_verified"] = False
    base["provenance"]["license_checkout_inferred_from_execution"] = False
    base["provenance"]["license_checkout_log_claim_observed"] = bool(
        license_checkout_evidence
    )
    base["provenance"]["module_checkout_log_evidence"] = license_checkout_evidence
    base["outcome_contract"] = evidence_only_outcome(
        "comsol_batch_completion_and_parsed_output_schema"
    )
    return base


class ComsolEngineBackend(EngineBackend):
    """Engine-registry adapter around :func:`run_comsol_problem`."""

    engine_name = "comsol"

    def __init__(
        self,
        installation: Optional[ComsolInstallation] = None,
        *,
        environ: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.installation = installation
        self._environ = environ
        self._problem: Optional[Dict[str, Any]] = None
        self._resources: Dict[str, Any] = {}
        self._output_directory: Optional[Path] = None
        self._last_result: Optional[Dict[str, Any]] = None
        self._problem_document_sha256: Optional[str] = None
        self._problem_document_encoding: Optional[str] = None
        self._lock = threading.RLock()

    def simulate_skill(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        """Serialize the stateful model/solve/report transaction per backend."""

        with self._lock:
            try:
                merged = self.merge_skill_overrides(skill_key, overrides)
            except (TypeError, ValueError) as exc:
                return {
                    "success": False,
                    "engine": self.engine_name,
                    "failure": {
                        "category": "invalid_request",
                        "message": str(exc),
                        "retryable": False,
                        "evidence": [],
                    },
                }
            allow_launch = merged.get("allow_launch", False)
            if type(allow_launch) is not bool:
                return {
                    "success": False,
                    "engine": self.engine_name,
                    "failure": {
                        "category": "invalid_request",
                        "message": "allow_launch must be a JSON boolean",
                        "retryable": False,
                        "evidence": [],
                    },
                }
            if not allow_launch:
                prepared = self.model(skill_key, merged, log, phase)
                if not prepared.get("success"):
                    return prepared
                return {
                    **prepared,
                    "execution_mode": "preflight_only",
                    "allow_launch": False,
                    "launch_attempted": False,
                    "live_process_launched": False,
                }
            return super().simulate_skill(skill_key, merged, log, phase)

    def start(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        doctor = comsol_doctor(installation=self.installation)
        if doctor["available"]:
            log(
                "[comsol] Batch executable discovered; license checkout remains unverified "
                "until a real solve."
            )
        else:
            log("[comsol] COMSOL batch executable was not discovered.")
        if phase:
            phase("COMSOL Doctor", "COMSOL discovery completed.", 1.0)
        return {
            "success": bool(doctor["available"]),
            "engine": self.engine_name,
            "doctor": doctor,
            "message": "COMSOL is discoverable." if doctor["available"] else "COMSOL is unavailable.",
        }

    def model(
        self,
        skill_key: str,
        overrides: Dict[str, Any],
        log: LogFn,
        phase: Optional[PhaseFn] = None,
    ) -> Dict[str, Any]:
        # A rejected preparation must never leave a previously valid model
        # executable through a later direct solve() call.
        self._problem = None
        self._resources = {}
        self._output_directory = None
        self._last_result = None
        self._problem_document_sha256 = None
        self._problem_document_encoding = None
        candidate = overrides.get("multiphysics_problem")
        if candidate is None:
            candidate = overrides.get("problem")
        file_keys = [key for key in ("problem_yaml_path", "problem_json_path")
                     if overrides.get(key) not in (None, "")]
        if len(file_keys) > 1 or (candidate is not None and file_keys):
            return {
                "success": False, "engine": self.engine_name,
                "failure": {"category": "ambiguous_problem",
                    "message": "Provide one nested multiphysics_problem or one problem_yaml_path (original problem_json_path is read-only compatibility).",
                    "retryable": False, "evidence": []},
            }
        if file_keys:
            file_key = file_keys[0]
            try:
                problem_path = _safe_path(overrides[file_key], file_key)
                suffixes = (".yaml", ".yml") if file_key == "problem_yaml_path" else (".json",)
                if problem_path.suffix.lower() not in suffixes or not problem_path.is_file():
                    raise ValueError(f"{file_key} must reference an existing {suffixes} file")
                if problem_path.stat().st_size > MAX_MULTIPHYSICS_PROBLEM_BYTES:
                    raise ValueError(f"{file_key} exceeds {MAX_MULTIPHYSICS_PROBLEM_BYTES} bytes")
                with problem_path.open("rb") as stream:
                    raw_problem = stream.read(MAX_MULTIPHYSICS_PROBLEM_BYTES + 1)
                decoded = yaml_loads(raw_problem, max_bytes=MAX_MULTIPHYSICS_PROBLEM_BYTES)
                if not isinstance(decoded, Mapping):
                    raise ValueError(f"{file_key} must contain one mapping")
                candidate = decoded
                self._problem_document_sha256 = hashlib.sha256(raw_problem).hexdigest()
                self._problem_document_encoding = "yaml-v2" if file_key == "problem_yaml_path" else "legacy-json-v1"
                log(f"[comsol] Loaded bound multiphysics problem ({self._problem_document_encoding}) sha256={self._problem_document_sha256}.")
            except (OSError, UnicodeError, ValueError) as exc:
                return {
                    "success": False, "engine": self.engine_name,
                    "failure": {"category": "invalid_problem_file", "message": str(exc),
                                "retryable": False, "evidence": []},
                }
        if not isinstance(candidate, Mapping):
            return {
                "success": False,
                "engine": self.engine_name,
                "failure": {
                    "category": "invalid_problem",
                    "message": (
                        "COMSOL requires overrides.multiphysics_problem or problem_yaml_path; "
                        "legacy skill geometry is not silently converted"
                    ),
                    "retryable": False,
                    "evidence": [],
                },
            }
        try:
            if isinstance(candidate.get("multiphysics"), Mapping):
                migrated_candidate = migrate_multiphysics_problem(candidate)["multiphysics"]
            else:
                migrated_candidate = migrate_multiphysics_problem(candidate)
        except Exception as exc:
            return {
                "success": False,
                "engine": self.engine_name,
                "failure": {
                    "category": "invalid_problem",
                    "message": str(exc),
                    "retryable": False,
                    "evidence": [],
                },
            }
        errors = validate_multiphysics_problem(migrated_candidate)
        if errors:
            return {
                "success": False,
                "engine": self.engine_name,
                "failure": {
                    "category": "invalid_problem",
                    "message": "; ".join(errors),
                    "retryable": False,
                    "evidence": [],
                },
            }
        try:
            far_field_contracts = resolve_far_field_output_contracts(migrated_candidate)
        except ValueError as exc:
            return {
                "success": False,
                "engine": self.engine_name,
                "failure": {
                    "category": "invalid_far_field_contract",
                    "message": str(exc),
                    "retryable": False,
                    "evidence": [],
                },
            }
        self._problem = migrated_candidate
        resources = overrides.get("resource_assignment")
        if resources is not None and not isinstance(resources, Mapping):
            self._problem = None
            return {
                "success": False,
                "engine": self.engine_name,
                "failure": {
                    "category": "invalid_resource_assignment",
                    "message": "resource_assignment must be a JSON object",
                    "retryable": False,
                    "evidence": [],
                },
            }
        self._resources = dict(resources or {})
        for key in (
            "allow_launch",
            "reviewed_profile_id",
            "expected_problem_sha256",
            "expected_template_sha256",
            "expected_batch_sha256",
            "expected_compile_sha256",
            "template_path",
            "study",
            "parameters",
            "cores",
            "timeout_seconds",
            "compute_mode",
            "export_fields",
            "expected_outputs",
            "dataset_tag",
            "component_tag",
            "mesh_tag",
        ):
            if key in overrides and key not in self._resources:
                self._resources[key] = overrides[key]
        requested_output = overrides.get("output_dir")
        if requested_output:
            try:
                self._output_directory = _safe_path(requested_output, "output_dir")
            except ValueError as exc:
                self._problem = None
                self._resources = {}
                return {
                    "success": False,
                    "engine": self.engine_name,
                    "failure": {
                        "category": "invalid_output_path",
                        "message": str(exc),
                        "retryable": False,
                        "evidence": [],
                    },
                }
        else:
            stamp = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:12]}"
            self._output_directory = (
                REPORTS_DIR / "comsol" / f"{migrated_candidate['problem_id']}-{stamp}"
            ).resolve(strict=False)
        log(f"[comsol] Validated multiphysics problem {migrated_candidate['problem_id']}.")
        if phase:
            phase("COMSOL Model", "Multiphysics IR and batch inputs validated.", 0.25)
        return {
            "success": True,
            "engine": self.engine_name,
            "problem_id": migrated_candidate["problem_id"],
            "schema_version": MULTIPHYSICS_SCHEMA_VERSION,
            "model_prepared": True,
            "solver_execution_verified": False,
            "output_dir": str(self._output_directory),
            "problem_document_sha256": self._problem_document_sha256,
            "problem_document_encoding": self._problem_document_encoding,
            "output_lowering_contracts": far_field_contracts,
            "outcome_contract": preparation_outcome("input_prepared"),
        }

    def solve(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        if self._problem is None or self._output_directory is None:
            return {
                "success": False,
                "engine": self.engine_name,
                "failure": {
                    "category": "not_prepared",
                    "message": "model() must validate a multiphysics problem before solve()",
                    "retryable": False,
                    "evidence": [],
                },
            }
        if phase:
            phase("COMSOL Solve", "Running COMSOL batch process.", 0.5)
        log("[comsol] Starting strict local COMSOL batch solve.")
        try:
            result = run_comsol_problem(
                self._problem,
                self._output_directory,
                resource_assignment=self._resources,
                installation=self.installation,
                environ=self._environ,
            )
        except Exception as exc:
            result = {
                "success": False,
                "engine": self.engine_name,
                "solver_execution_verified": False,
                "result_semantics_verified": False,
                "failure": {
                    "category": "execution_boundary_error",
                    "message": f"{type(exc).__name__}: {exc}",
                    "retryable": False,
                    "evidence": [],
                },
            }
        if result.get("success") is True:
            # The generic COMSOL path has no per-model scientific verifier.  A
            # future certified route must be separate and explicit rather than
            # promoting an unexpected backend boolean here.
            result = {
                **result,
                "success": False,
                "solver_execution_verified": False,
                "result_semantics_verified": False,
                "failure": {
                    "category": "unsupported_scientific_success_claim",
                    "message": (
                        "Generic COMSOL models are evidence-only; no supported "
                        "per-model certification authorized scientific success"
                    ),
                    "retryable": False,
                    "evidence": [],
                },
            }
            result.pop("outcome_contract", None)
        self._last_result = result
        if is_completed_evidence_outcome(result):
            log(
                "[comsol] Batch and output evidence retained; scientific success "
                "remains unverified."
            )
            if phase:
                phase("COMSOL Evidence", "Batch and output evidence retained.", 0.9)
        else:
            log(f"[comsol] Solve failed: {result.get('failure', {}).get('message', 'unknown error')}")
        return result

    def report(self, log: LogFn, phase: Optional[PhaseFn] = None) -> Dict[str, Any]:
        if self._last_result is None:
            return {
                "success": False,
                "engine": self.engine_name,
                "failure": {
                    "category": "not_solved",
                    "message": "solve() must complete before report()",
                    "retryable": False,
                    "evidence": [],
                },
            }
        if not self._last_result.get("success") and not is_completed_evidence_outcome(
            self._last_result
        ):
            return self._last_result
        log("[comsol] Returning retained artifacts and fidelity provenance.")
        if phase:
            phase("COMSOL Report", "COMSOL evidence artifacts ready.", 1.0)
        return self._last_result


__all__ = [
    "COMSOL_BACKEND_VERSION",
    "COMSOL_NATIVE_EXECUTION_POLICY_ENV",
    "COMSOL_APPROVED_PROFILE_ID_ENV",
    "COMSOL_APPROVED_PROBLEM_SHA256_ENV",
    "COMSOL_APPROVED_TEMPLATE_SHA256_ENV",
    "COMSOL_APPROVED_BATCH_SHA256_ENV",
    "COMSOL_APPROVED_COMPILE_SHA256_ENV",
    "COMSOL_REVIEWED_NATIVE_PROFILE_ID",
    "COMSOL_CANONICAL_CAPABILITIES",
    "COMSOL_CANONICAL_CONSTRAINTS",
    "COMSOL_CANONICAL_PROJECTION_SCHEMA_VERSION",
    "COMSOL_PROJECT_SCHEMA_VERSION",
    "COMSOL_PROJECT_TARGET_VERSION",
    "ComsolBatchRequest",
    "ComsolEngineBackend",
    "ComsolFarFieldGridContract",
    "ComsolInstallation",
    "ComsolNativeLaunchAuthorization",
    "ComsolProjectContract",
    "CanonicalComsolProjectionError",
    "build_batch_command",
    "build_cancel_command",
    "build_compile_command",
    "build_comsol_subprocess_environment",
    "classify_comsol_failure",
    "canonical_model_jcs",
    "canonical_model_jcs_sha256",
    "comsol_doctor",
    "create_run_scoped_preferences",
    "discover_comsol",
    "execute_comsol_batch",
    "inspect_license_evidence",
    "inspect_installed_modules",
    "normalize_comsol_project_payload",
    "parse_comsol_log",
    "parse_comsol_far_field_csv",
    "parse_comsol_field_exports",
    "parse_license_features",
    "probe_gpu_hardware",
    "project_canonical_to_comsol",
    "render_field_export_java",
    "render_far_field_angular_export_java",
    "render_comsol_project_java",
    "resolve_far_field_output_contracts",
    "resolve_field_exports",
    "run_comsol_problem",
    "supports_cudss",
    "write_field_export_java",
    "write_far_field_angular_export_java",
    "write_comsol_project_java",
    "write_canonical_comsol_project",
]
