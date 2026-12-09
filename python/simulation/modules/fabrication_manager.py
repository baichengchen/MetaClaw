from __future__ import annotations

from metaclaw_core import external_json, yaml_io
from metaclaw_core import yaml_io
import math
import os
import re
import signal
import shutil
import string
import subprocess
import threading
import time
import uuid
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

try:
    from stl import mesh as stl_mesh
except Exception:  # pragma: no cover - runtime fallback when numpy-stl is absent
    stl_mesh = None


MODULE_DIR = Path(__file__).resolve().parent
SIM_ROOT = MODULE_DIR.parent
PROJECT_ROOT = SIM_ROOT.parent.parent
SKILLS_DIR = SIM_ROOT / "skills"
RESULTS_DIR = SIM_ROOT / "results" / "fabrication"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NON_PRINTABLE_LAYER_NAMES = {"biofluid", "water", "skin", "dry skin"}
DEFAULT_FOOTPRINT_MM = (25.0, 25.0)
DEFAULT_SEGMENTS = 72
MAX_BAMBU_COMMAND_ARGUMENTS = 64
MAX_BAMBU_COMMAND_ARGUMENT_CHARS = 4_096
MAX_BAMBU_COMMAND_TOTAL_CHARS = 32_768
MAX_BAMBU_LOG_BYTES_PER_STREAM = 128 * 1024
MAX_BAMBU_TIMEOUT_SECONDS = 300.0
BAMBU_PROCESS_CLEANUP_GRACE_SECONDS = 5.0
FABRICATION_SKILL_KEY_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,127}\Z")

_ALLOWED_BAMBU_ENVIRONMENT_NAMES = frozenset(
    {
        "APPDATA",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "LANG",
        "LC_ALL",
        "LOCALAPPDATA",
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
        "TMPDIR",
        "USERPROFILE",
        "WINDIR",
    }
)


class BambuCommandConfigurationError(ValueError):
    """Raised when an environment-configured Bambu argv contract is unsafe."""


def _build_bambu_subprocess_environment(
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Return the small OS environment required by Bambu desktop helpers.

    Printer and slicer helpers must not inherit MetaClaw control tokens, API
    keys, cloud credentials, or unrelated solver-license variables. Bambu
    Studio reads its own user configuration from the retained profile paths.
    """

    source = os.environ if environ is None else environ
    allowed = {name.casefold() for name in _ALLOWED_BAMBU_ENVIRONMENT_NAMES}
    sanitized: Dict[str, str] = {}
    for raw_name, raw_value in source.items():
        name = str(raw_name)
        value = str(raw_value)
        if name.casefold() not in allowed:
            continue
        if not name or "=" in name or "\x00" in name or "\x00" in value:
            raise ValueError(f"invalid Bambu subprocess environment entry: {name!r}")
        sanitized[name] = value
    return sanitized


def _validate_bambu_command_argv(command: Sequence[str]) -> List[str]:
    if (
        not isinstance(command, Sequence)
        or isinstance(command, (str, bytes, bytearray))
        or not command
        or len(command) > MAX_BAMBU_COMMAND_ARGUMENTS
    ):
        raise BambuCommandConfigurationError(
            f"Bambu command must contain 1-{MAX_BAMBU_COMMAND_ARGUMENTS} argv strings."
        )

    argv: List[str] = []
    total_characters = 0
    for raw_argument in command:
        if not isinstance(raw_argument, str):
            raise BambuCommandConfigurationError("Every Bambu command argument must be a string.")
        if "\x00" in raw_argument or any(ord(character) < 32 for character in raw_argument):
            raise BambuCommandConfigurationError("Bambu command arguments cannot contain control characters.")
        if len(raw_argument) > MAX_BAMBU_COMMAND_ARGUMENT_CHARS:
            raise BambuCommandConfigurationError(
                "A Bambu command argument exceeds the configured size limit."
            )
        total_characters += len(raw_argument)
        if total_characters > MAX_BAMBU_COMMAND_TOTAL_CHARS:
            raise BambuCommandConfigurationError("The Bambu command exceeds the total size limit.")
        argv.append(raw_argument)

    executable_text = argv[0].strip()
    if not executable_text:
        raise BambuCommandConfigurationError("The Bambu command executable cannot be empty.")
    executable_path = Path(executable_text).expanduser()
    if executable_path.is_absolute():
        if not executable_path.is_file():
            raise BambuCommandConfigurationError("The configured Bambu executable does not exist.")
        resolved_executable = executable_path.resolve(strict=True)
    else:
        discovered = shutil.which(executable_text)
        if not discovered:
            raise BambuCommandConfigurationError("The configured Bambu executable is not available on PATH.")
        resolved_executable = Path(discovered).resolve(strict=True)
    if not resolved_executable.is_file():
        raise BambuCommandConfigurationError("The configured Bambu executable is not a regular file.")
    argv[0] = str(resolved_executable)
    return argv


def _render_bambu_argv_template(
    environment_name: str,
    substitutions: Mapping[str, str],
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Render a bounded YAML argv template without invoking a command shell.

    The existing environment variable names are retained for compatibility,
    but their values must be YAML string sequences (legacy flow arrays remain readable), for example
    ``["{cli}", "print", "--file", "{file}"]``. Shell command strings are
    deliberately rejected instead of heuristically split.
    """

    source = os.environ if environ is None else environ
    raw_template = str(source.get(environment_name, "") or "").strip()
    if not raw_template:
        raise BambuCommandConfigurationError(f"{environment_name} is not configured.")
    if len(raw_template) > MAX_BAMBU_COMMAND_TOTAL_CHARS:
        raise BambuCommandConfigurationError(f"{environment_name} exceeds the size limit.")
    try:
        parsed = yaml_io.loads(raw_template, max_bytes=MAX_BAMBU_COMMAND_TOTAL_CHARS * 4, max_depth=8)
    except ValueError as exc:
        raise BambuCommandConfigurationError(
            f"{environment_name} must be a YAML sequence of argv strings; shell command strings are not supported."
        ) from exc
    if not isinstance(parsed, list):
        raise BambuCommandConfigurationError(
            f"{environment_name} must be a YAML sequence of argv strings."
        )

    formatter = string.Formatter()
    rendered: List[str] = []
    allowed_fields = set(substitutions)
    for template_argument in parsed:
        if not isinstance(template_argument, str):
            raise BambuCommandConfigurationError(
                f"Every {environment_name} array entry must be a string."
            )
        try:
            for _literal, field_name, format_spec, conversion in formatter.parse(template_argument):
                if field_name is None:
                    continue
                if field_name not in allowed_fields or format_spec or conversion:
                    raise BambuCommandConfigurationError(
                        f"{environment_name} contains an unsupported placeholder."
                    )
            rendered.append(template_argument.format_map(dict(substitutions)))
        except (KeyError, ValueError) as exc:
            if isinstance(exc, BambuCommandConfigurationError):
                raise
            raise BambuCommandConfigurationError(
                f"{environment_name} contains an invalid placeholder."
            ) from exc
    return _validate_bambu_command_argv(rendered)


def _drain_bambu_stream_tail(
    stream: Any,
    tail: bytearray,
    totals: Dict[str, int],
    key: str,
) -> None:
    """Drain a child pipe while retaining only a bounded diagnostic tail."""

    try:
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                break
            payload = chunk.encode("utf-8", errors="replace") if isinstance(chunk, str) else bytes(chunk)
            totals[key] += len(payload)
            tail.extend(payload)
            excess = len(tail) - MAX_BAMBU_LOG_BYTES_PER_STREAM
            if excess > 0:
                del tail[:excess]
    except (OSError, ValueError):
        return
    finally:
        try:
            stream.close()
        except (AttributeError, OSError):
            pass


def _bambu_process_has_stopped(process: Any) -> bool:
    try:
        return process.poll() is not None
    except (AttributeError, OSError):
        return getattr(process, "returncode", None) is not None


def _force_kill_owned_bambu_process_tree(
    process: Any,
    *,
    environment: Mapping[str, str],
    command_runner: Callable[..., Any] = subprocess.run,
) -> None:
    """Hard-stop only the process group created for this Bambu invocation."""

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


def _run_bambu_command(
    command: Sequence[str],
    *,
    timeout_seconds: float,
    cwd: Optional[Path] = None,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    command_runner: Callable[..., Any] = subprocess.run,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Execute one argv-only Bambu helper with bounded output and cleanup."""

    try:
        timeout = float(timeout_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bambu command timeout must be a finite number.") from exc
    if not math.isfinite(timeout) or timeout <= 0 or timeout > MAX_BAMBU_TIMEOUT_SECONDS:
        raise ValueError(
            f"Bambu command timeout must be greater than 0 and at most {MAX_BAMBU_TIMEOUT_SECONDS:g} seconds."
        )
    argv = _validate_bambu_command_argv(command)
    working_directory = Path(cwd).resolve(strict=True) if cwd is not None else Path(argv[0]).parent
    if not working_directory.is_dir():
        raise ValueError("Bambu command working directory must be an existing directory.")
    process_environment = _build_bambu_subprocess_environment(environ)
    isolation_options: Dict[str, Any]
    if os.name == "nt":
        isolation_options = {
            "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        }
    else:
        isolation_options = {"start_new_session": True}

    process = popen_factory(
        argv,
        cwd=str(working_directory),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        shell=False,
        env=process_environment,
        **isolation_options,
    )
    tails = {"stdout": bytearray(), "stderr": bytearray()}
    totals = {"stdout": 0, "stderr": 0}
    drain_threads: List[threading.Thread] = []
    for stream_name in ("stdout", "stderr"):
        stream = getattr(process, stream_name, None)
        if stream is None:
            continue
        thread = threading.Thread(
            target=_drain_bambu_stream_tail,
            args=(stream, tails[stream_name], totals, stream_name),
            daemon=True,
            name=f"metaclaw-bambu-{stream_name}-drain",
        )
        thread.start()
        drain_threads.append(thread)

    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _force_kill_owned_bambu_process_tree(
            process,
            environment=process_environment,
            command_runner=command_runner,
        )
        try:
            process.wait(timeout=BAMBU_PROCESS_CLEANUP_GRACE_SECONDS)
        except (AttributeError, OSError, subprocess.SubprocessError):
            pass
    finally:
        if not _bambu_process_has_stopped(process):
            _force_kill_owned_bambu_process_tree(
                process,
                environment=process_environment,
                command_runner=command_runner,
            )
            try:
                process.wait(timeout=BAMBU_PROCESS_CLEANUP_GRACE_SECONDS)
            except (AttributeError, OSError, subprocess.SubprocessError):
                pass
        for thread in drain_threads:
            thread.join(timeout=BAMBU_PROCESS_CLEANUP_GRACE_SECONDS)

    return {
        "returncode": getattr(process, "returncode", None),
        "timed_out": timed_out,
        "process_stopped": _bambu_process_has_stopped(process),
        "stdout": bytes(tails["stdout"]).decode("utf-8", errors="replace"),
        "stderr": bytes(tails["stderr"]).decode("utf-8", errors="replace"),
        "stdout_total_bytes": totals["stdout"],
        "stderr_total_bytes": totals["stderr"],
        "stdout_truncated": totals["stdout"] > len(tails["stdout"]),
        "stderr_truncated": totals["stderr"] > len(tails["stderr"]),
    }


def _bambu_command_evidence(command: Sequence[str]) -> Dict[str, Any]:
    """Describe a command without returning configured arguments or secrets."""

    return {
        "command_executable": Path(str(command[0])).name if command else None,
        "command_argument_count": max(0, len(command) - 1),
    }


def _windows_drive_root() -> Path:
    windir = os.environ.get("WINDIR", "").strip() or f"{os.environ.get('SYSTEMDRIVE', 'C:')}\\Windows"
    drive, _tail = os.path.splitdrive(windir)
    return Path(f"{drive}\\") if drive else Path("C:\\")


def _default_program_files_dir(x86: bool = False) -> Path:
    if x86:
        value = os.environ.get("PROGRAMFILES(X86)", "").strip()
        return Path(value) if value else _windows_drive_root() / "Program Files (x86)"
    value = os.environ.get("PROGRAMFILES", "").strip() or os.environ.get("ProgramW6432", "").strip()
    return Path(value) if value else _windows_drive_root() / "Program Files"


def _default_appdata_dir(*, roaming: bool) -> Path:
    env_key = "APPDATA" if roaming else "LOCALAPPDATA"
    value = os.environ.get(env_key, "").strip()
    if value:
        return Path(value)
    home = Path.home()
    return home / "AppData" / ("Roaming" if roaming else "Local")


def _json_load(path: Path) -> Dict[str, Any]:
    return yaml_io.read_yaml(path)


def _json_load_loose(path: Path) -> Dict[str, Any]:
    # Bambu Studio's own .conf format is externally specified JSON with comments.
    with path.open('rb') as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError('Bambu configuration exceeds its size limit')
    lines = []
    for raw_line in raw.decode('utf-8').splitlines():
        if raw_line.lstrip().startswith("#"):
            continue
        lines.append(raw_line)
    return external_json.loads("\n".join(lines))


def _stringify_path(value: Optional[Path]) -> Optional[str]:
    if value is None:
        return None
    return str(value)


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


def _box_triangles(origin: Sequence[float], size: Sequence[float]) -> np.ndarray:
    x0, y0, z0 = [float(value) for value in origin]
    dx, dy, dz = [float(value) for value in size]
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz

    vertices = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 3, 1], [1, 3, 2],
            [4, 5, 7], [5, 6, 7],
            [0, 1, 4], [1, 5, 4],
            [1, 2, 5], [2, 6, 5],
            [2, 3, 6], [3, 7, 6],
            [3, 0, 7], [0, 4, 7],
        ],
        dtype=int,
    )
    return vertices[faces]


def _ring_triangles(
    center_x: float,
    center_y: float,
    bottom_z: float,
    *,
    outer_radius: float,
    inner_radius: float,
    height: float,
    gap_width: float,
    segments: int = DEFAULT_SEGMENTS,
) -> np.ndarray:
    outer_radius = max(outer_radius, 0.1)
    inner_radius = max(min(inner_radius, outer_radius * 0.95), 0.05)
    height = max(height, 0.1)
    gap_angle = min(math.pi * 0.75, max(gap_width / max(outer_radius, 0.1), 0.08))
    start_angle = (math.pi / 2.0) + (gap_angle / 2.0)
    end_angle = start_angle + (2.0 * math.pi) - gap_angle
    angles = np.linspace(start_angle, end_angle, num=max(segments, 24) + 1)
    z_top = bottom_z + height

    triangles: List[np.ndarray] = []

    def point(radius: float, angle: float, z_value: float) -> np.ndarray:
        return np.array(
            [
                center_x + (radius * math.cos(angle)),
                center_y + (radius * math.sin(angle)),
                z_value,
            ],
            dtype=float,
        )

    for idx in range(len(angles) - 1):
        a0 = float(angles[idx])
        a1 = float(angles[idx + 1])

        ob0 = point(outer_radius, a0, bottom_z)
        ob1 = point(outer_radius, a1, bottom_z)
        ot0 = point(outer_radius, a0, z_top)
        ot1 = point(outer_radius, a1, z_top)
        ib0 = point(inner_radius, a0, bottom_z)
        ib1 = point(inner_radius, a1, bottom_z)
        it0 = point(inner_radius, a0, z_top)
        it1 = point(inner_radius, a1, z_top)

        triangles.extend(
            [
                np.array([ob0, ob1, ib1], dtype=float),
                np.array([ob0, ib1, ib0], dtype=float),
                np.array([ot0, it1, ot1], dtype=float),
                np.array([ot0, it0, it1], dtype=float),
                np.array([ob0, ot1, ob1], dtype=float),
                np.array([ob0, ot0, ot1], dtype=float),
                np.array([ib0, ib1, it1], dtype=float),
                np.array([ib0, it1, it0], dtype=float),
            ]
        )

    start_outer_bottom = point(outer_radius, start_angle, bottom_z)
    start_outer_top = point(outer_radius, start_angle, z_top)
    start_inner_bottom = point(inner_radius, start_angle, bottom_z)
    start_inner_top = point(inner_radius, start_angle, z_top)
    end_outer_bottom = point(outer_radius, end_angle, bottom_z)
    end_outer_top = point(outer_radius, end_angle, z_top)
    end_inner_bottom = point(inner_radius, end_angle, bottom_z)
    end_inner_top = point(inner_radius, end_angle, z_top)

    triangles.extend(
        [
            np.array([start_outer_bottom, start_inner_top, start_outer_top], dtype=float),
            np.array([start_outer_bottom, start_inner_bottom, start_inner_top], dtype=float),
            np.array([end_outer_bottom, end_outer_top, end_inner_top], dtype=float),
            np.array([end_outer_bottom, end_inner_top, end_inner_bottom], dtype=float),
        ]
    )
    return np.array(triangles, dtype=float)


def _write_ascii_stl(triangles: np.ndarray, output_path: Path) -> None:
    lines = ["solid metaclaw"]
    for triangle in triangles:
        p0, p1, p2 = triangle
        normal = np.cross(p1 - p0, p2 - p0)
        magnitude = float(np.linalg.norm(normal))
        if magnitude > 0:
            normal = normal / magnitude
        else:
            normal = np.array([0.0, 0.0, 0.0], dtype=float)
        lines.append(f"  facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}")
        lines.append("    outer loop")
        for point in triangle:
            lines.append(f"      vertex {point[0]:.6e} {point[1]:.6e} {point[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid metaclaw")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_stl_mesh(triangles: np.ndarray, output_path: Path) -> None:
    if stl_mesh is None:
        _write_ascii_stl(triangles, output_path)
        return

    model = stl_mesh.Mesh(np.zeros(len(triangles), dtype=stl_mesh.Mesh.dtype))
    model.vectors[:] = triangles
    model.save(str(output_path))


def _serialized_fabrication_operation(method: Any) -> Any:
    """Keep stateful export/slice/print calls mutually exclusive per manager.

    Print and slice may recursively request an export, so the manager uses an
    ``RLock`` rather than a plain lock.  The control plane additionally places
    these calls behind its process-wide solver/fabrication gate.
    """

    @wraps(method)
    def _wrapped(self: "FabricationManager", *args: Any, **kwargs: Any) -> Any:
        with self._operation_lock:
            return method(self, *args, **kwargs)

    return _wrapped


class FabricationManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._operation_lock = threading.RLock()
        self._last_export: Optional[Dict[str, Any]] = None
        self._last_export_signature: Optional[str] = None
        self._bambu_cache: Optional[Dict[str, Any]] = None
        self._bambu_cache_ts: float = 0.0
        self._printer_cache: List[Dict[str, Any]] = []
        self._printer_cache_ts: float = 0.0

    def state(
        self,
        *,
        current_skill: Optional[str],
        current_params: Mapping[str, Any],
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        bambu = self._detect_bambu(force_refresh=force_refresh)
        printers = self._discover_printers(force_refresh=force_refresh, bambu=bambu)
        with self._lock:
            last_export = dict(self._last_export) if self._last_export else None
        return {
            "available": True,
            "current_skill": str(current_skill or current_params.get("pattern_type") or "").strip() or None,
            "bambu": bambu,
            "printers": printers,
            "printer_count": len(printers),
            "default_printer": os.environ.get("BAMBU_PRINTER", "").strip() or None,
            "last_export": last_export,
            "can_slice": bool(bambu.get("supports_slicing")),
            "can_print": bool(bambu.get("supports_printing")) and bool(printers or os.environ.get("BAMBU_PRINTER")),
        }

    @_serialized_fabrication_operation
    def export_current_model(
        self,
        *,
        skill_key: Optional[str],
        params: Mapping[str, Any],
        modeler: Any,
        log: Optional[Any] = None,
        phase: Optional[Any] = None,
    ) -> Dict[str, Any]:
        skill = self._resolve_skill(skill_key or params.get("pattern_type"))
        if not skill:
            return {"success": False, "error": "No skill is selected for fabrication export."}

        normalized_params = self._merge_skill_params(skill, params)
        export_signature = yaml_io.dumps(
            {"skill_key": skill["key"], "params": normalized_params},
            sort_keys=True,
        )

        if callable(phase):
            phase("Fabrication", "Preparing fabrication export.", 0.08)

        # Whole-second names collide under concurrent requests and can merge
        # unrelated artifacts.  A UUID also remains safe if the wall clock
        # moves backwards or multiple processes share the results directory.
        results_root = RESULTS_DIR.resolve(strict=False)
        output_dir = (results_root / f"{skill['key']}_{uuid.uuid4().hex}").resolve(
            strict=False
        )
        if not output_dir.is_relative_to(results_root):
            return {
                "success": False,
                "error": "The fabrication artifact path escaped its configured root.",
            }
        output_dir.mkdir(parents=True, exist_ok=True)

        hfss_export_path: Optional[Path] = None
        if str(skill.get("engine") or "hfss").lower() == "hfss":
            if callable(phase):
                phase("Fabrication", "Attempting direct HFSS CAD export.", 0.22)
            hfss_export_path = self._try_export_from_hfss(skill, modeler, output_dir, log=log)

        if callable(phase):
            phase("Fabrication", "Generating printable STL geometry.", 0.58)
        geometry = self._build_geometry(skill, normalized_params)
        stl_path = output_dir / f"{skill['key']}.stl"
        _write_stl_mesh(geometry["triangles"], stl_path)

        metadata = {
            "skill_key": skill["key"],
            "skill_label": str(skill.get("label") or skill["key"]),
            "engine": str(skill.get("engine") or "hfss"),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "artifact_dir": str(output_dir),
            "stl_file": str(stl_path),
            "hfss_export_file": _stringify_path(hfss_export_path),
            "export_method": "hfss_plus_numpy_stl" if hfss_export_path else "numpy_stl",
            "params": normalized_params,
            "geometry": geometry["metadata"],
        }
        metadata_path = output_dir / "fabrication.yaml"
        yaml_io.write_yaml(metadata_path, metadata)
        metadata["metadata_file"] = str(metadata_path)

        with self._lock:
            self._last_export = dict(metadata)
            self._last_export_signature = export_signature

        if callable(log):
            log(f"Fabrication STL exported to {stl_path}")
            if hfss_export_path is not None:
                log(f"HFSS CAD export saved to {hfss_export_path}")
        if callable(phase):
            phase("Fabrication", "Fabrication export completed.", 1.0)

        return {
            "success": True,
            "message": f"Fabrication export ready: {stl_path}",
            "export": metadata,
        }

    @_serialized_fabrication_operation
    def print_current_model(
        self,
        *,
        skill_key: Optional[str],
        params: Mapping[str, Any],
        modeler: Any,
        printer_name: Optional[str] = None,
        log: Optional[Any] = None,
        phase: Optional[Any] = None,
    ) -> Dict[str, Any]:
        skill = self._resolve_skill(skill_key or params.get("pattern_type"))
        if not skill:
            return {"success": False, "error": "No skill is selected for fabrication printing."}

        normalized_params = self._merge_skill_params(skill, params)
        export_signature = yaml_io.dumps(
            {"skill_key": skill["key"], "params": normalized_params},
            sort_keys=True,
        )

        with self._lock:
            last_export = dict(self._last_export) if self._last_export else None
            last_signature = self._last_export_signature

        if not last_export or last_signature != export_signature or not Path(str(last_export.get("stl_file") or "")).is_file():
            export_result = self.export_current_model(
                skill_key=skill["key"],
                params=normalized_params,
                modeler=modeler,
                log=log,
                phase=phase,
            )
            if not export_result.get("success"):
                return export_result
            last_export = dict(export_result.get("export") or {})

        bambu = self._detect_bambu(force_refresh=True)
        if not bambu.get("available"):
            return {"success": False, "error": "Bambu CLI is not available on this machine."}
        if not bambu.get("supports_printing"):
            return {
                "success": False,
                "error": "A Bambu slicer was detected, but no printer-capable Bambu CLI command is configured.",
            }

        selected_printer = (
            str(printer_name or params.get("printer_name") or params.get("printer") or "").strip()
            or os.environ.get("BAMBU_PRINTER", "").strip()
        )
        if callable(phase):
            phase("Fabrication", "Submitting the model to the Bambu printer backend.", 0.82)

        print_result = self._submit_print_job(
            bambu=bambu,
            model_file=Path(str(last_export.get("stl_file") or "")),
            printer_name=selected_printer or None,
        )
        if not print_result.get("success"):
            return print_result

        if callable(log):
            log(print_result.get("message") or "Fabrication print submitted.")
        if callable(phase):
            phase("Fabrication", "Fabrication print submitted.", 1.0)

        return {
            "success": True,
            "message": print_result.get("message") or "Fabrication print submitted.",
            "export": last_export,
            "print": print_result,
        }

    @_serialized_fabrication_operation
    def slice_current_model(
        self,
        *,
        skill_key: Optional[str],
        params: Mapping[str, Any],
        modeler: Any,
        printer_name: Optional[str] = None,
        log: Optional[Any] = None,
        phase: Optional[Any] = None,
    ) -> Dict[str, Any]:
        skill = self._resolve_skill(skill_key or params.get("pattern_type"))
        if not skill:
            return {"success": False, "error": "No skill is selected for fabrication slicing."}

        normalized_params = self._merge_skill_params(skill, params)
        export_signature = yaml_io.dumps(
            {"skill_key": skill["key"], "params": normalized_params},
            sort_keys=True,
        )

        with self._lock:
            last_export = dict(self._last_export) if self._last_export else None
            last_signature = self._last_export_signature

        if not last_export or last_signature != export_signature or not Path(str(last_export.get("stl_file") or "")).is_file():
            export_result = self.export_current_model(
                skill_key=skill["key"],
                params=normalized_params,
                modeler=modeler,
                log=log,
                phase=phase,
            )
            if not export_result.get("success"):
                return export_result
            last_export = dict(export_result.get("export") or {})

        bambu = self._detect_bambu(force_refresh=True)
        if not bambu.get("available"):
            return {"success": False, "error": "Bambu CLI is not available on this machine."}
        if not bambu.get("supports_slicing"):
            return {"success": False, "error": "The detected Bambu CLI does not support slicing."}

        selected_printer = (
            str(printer_name or params.get("printer_name") or params.get("printer") or "").strip()
            or os.environ.get("BAMBU_PRINTER", "").strip()
        )
        if callable(phase):
            phase("Fabrication", "Slicing the model with Bambu Studio CLI.", 0.82)

        slice_result = self._slice_model(
            bambu=bambu,
            model_file=Path(str(last_export.get("stl_file") or "")),
            printer_name=selected_printer or None,
        )
        if not slice_result.get("success"):
            return slice_result

        if callable(log):
            log(slice_result.get("message") or "Fabrication slice completed.")
        if callable(phase):
            phase("Fabrication", "Fabrication slicing completed.", 1.0)

        return {
            "success": True,
            "message": slice_result.get("message") or "Fabrication slicing completed.",
            "export": last_export,
            "slice": slice_result,
        }

    def _resolve_skill(self, skill_key: Any) -> Optional[Dict[str, Any]]:
        key = str(skill_key or "").strip().lower()
        if not FABRICATION_SKILL_KEY_PATTERN.fullmatch(key):
            return None
        try:
            skills_root = SKILLS_DIR.resolve(strict=True)
            unresolved_skill_path = skills_root / f"{key}.yaml"
            skill_path = unresolved_skill_path.resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if (
            not skill_path.is_relative_to(skills_root)
            or unresolved_skill_path.is_symlink()
            or not skill_path.is_file()
        ):
            return None
        try:
            payload = yaml_io.read_yaml(skill_path, max_bytes=1024 * 1024)
        except Exception:
            return None
        if not isinstance(payload, Mapping):
            return None
        payload = dict(payload)
        payload["key"] = key
        payload["engine"] = str(payload.get("engine", "hfss")).strip().lower() or "hfss"
        return payload

    def _merge_skill_params(self, skill: Mapping[str, Any], params: Mapping[str, Any]) -> Dict[str, Any]:
        merged: Dict[str, Any] = dict(skill.get("defaults") or {})
        merged.update(dict(params))
        merged["pattern_type"] = skill["key"]
        merged["cell_width"] = _safe_float(merged.get("cell_width"), DEFAULT_FOOTPRINT_MM[0])
        merged["cell_height"] = _safe_float(merged.get("cell_height"), DEFAULT_FOOTPRINT_MM[1])
        merged["substrate_thickness"] = _safe_float(merged.get("substrate_thickness"), 1.0)
        merged["substrate_er"] = _safe_float(merged.get("substrate_er"), 2.57)
        merged["frequency_ghz"] = _safe_float(
            merged.get("frequency_ghz", merged.get("target_freq_ghz")),
            _safe_float((skill.get("defaults") or {}).get("target_freq_ghz"), 60.0),
        )
        return merged

    def _build_geometry(self, skill: Mapping[str, Any], params: Mapping[str, Any]) -> Dict[str, Any]:
        engine = str(skill.get("engine") or "hfss").lower()
        if engine == "tmm":
            return self._build_tmm_stack_geometry(skill, params)
        return self._build_hfss_geometry(skill, params)

    def _build_hfss_geometry(self, skill: Mapping[str, Any], params: Mapping[str, Any]) -> Dict[str, Any]:
        width = _safe_float(params.get("cell_width"), DEFAULT_FOOTPRINT_MM[0])
        height = _safe_float(params.get("cell_height"), DEFAULT_FOOTPRINT_MM[1])
        substrate_t = max(_safe_float(params.get("substrate_thickness"), 1.0), 0.2)

        # If incident/reflection angles are provided, generate a phased surface
        # with per-element variable-height cuboids instead of a uniform slab.
        inc_ang = params.get("incident_angle")
        ref_ang = params.get("reflection_angle")
        if inc_ang is not None and ref_ang is not None:
            return self._build_phased_surface_geometry(skill, params)

        triangles = [_box_triangles((0.0, 0.0, 0.0), (width, height, substrate_t))]
        metadata: Dict[str, Any] = {
            "generator": "hfss_config_fallback",
            "footprint_mm": [width, height],
            "substrate_thickness_mm": substrate_t,
            "pattern": str(skill.get("hfss_pattern") or skill["key"]),
        }

        effective_pattern = str(skill.get("hfss_pattern") or skill["key"]).strip().lower()
        if effective_pattern == "split_ring_resonator":
            base_dim = min(width, height)
            outer_radius = base_dim * (4.0 / 9.9)
            ring_width = max(base_dim * (0.5 / 9.9), 0.25)
            inner_radius = max(outer_radius - ring_width, ring_width)
            gap_width = max(base_dim * (0.15 / 9.9), 0.15)
            ring_height = 0.35
            triangles.append(
                _ring_triangles(
                    width / 2.0,
                    height / 2.0,
                    substrate_t,
                    outer_radius=outer_radius,
                    inner_radius=inner_radius,
                    height=ring_height,
                    gap_width=gap_width,
                )
            )
            metadata.update(
                {
                    "feature": "split_ring_resonator",
                    "outer_radius_mm": round(outer_radius, 4),
                    "inner_radius_mm": round(inner_radius, 4),
                    "ring_height_mm": ring_height,
                }
            )

        return {"triangles": np.concatenate(triangles, axis=0), "metadata": metadata}

    def _build_phased_surface_geometry(
        self, skill: Mapping[str, Any], params: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Generate NxN variable-height cuboids for a beam-steering metasurface."""
        try:
            from .phase_calculator import SurfacePhaseCalculator
        except ImportError:
            from phase_calculator import SurfacePhaseCalculator

        surface_size = int(params.get("surface_size", 32))
        frequency_ghz = _safe_float(params.get("frequency_ghz"), 60.0)
        element_spacing = _safe_float(params.get("element_spacing"), 0.5)
        substrate_er = _safe_float(params.get("substrate_er"), 2.55)
        inc_ang = params["incident_angle"]
        ref_ang = params["reflection_angle"]

        calc = SurfacePhaseCalculator(
            surface_size=surface_size,
            frequency_ghz=frequency_ghz,
            element_spacing=element_spacing,
            incident_angle=inc_ang,
            reflection_angle=ref_ang,
            substrate_er=substrate_er,
        )

        phases = calc.calculate_phase_array()
        heights = calc.phase_to_height(phases)
        pitch = calc.element_pitch_mm

        # Build one cuboid per element.  The ground plane sits at z=0;
        # each dielectric cuboid rises from z=0 to z=h(i,j).
        n = surface_size
        triangles: List[np.ndarray] = []
        for row in range(n):
            for col in range(n):
                x0 = col * pitch
                y0 = row * pitch
                h = float(heights[row, col])
                if h < 1e-4:
                    continue
                triangles.append(_box_triangles((x0, y0, 0.0), (pitch, pitch, h)))

        surface_w, surface_h = calc.surface_extent_mm()
        metadata: Dict[str, Any] = {
            "generator": "phased_surface",
            "surface_size": surface_size,
            "footprint_mm": [round(surface_w, 4), round(surface_h, 4)],
            "element_pitch_mm": round(pitch, 4),
            "frequency_ghz": frequency_ghz,
            "incident_angle_deg": list(calc.incident_angle),
            "reflection_angle_deg": list(calc.reflection_angle),
            "substrate_er": substrate_er,
            "height_min_mm": round(float(np.min(heights)), 4),
            "height_max_mm": round(float(np.max(heights)), 4),
            "pattern": str(skill.get("hfss_pattern") or skill.get("key", "phased")),
        }

        if not triangles:
            triangles.append(_box_triangles((0.0, 0.0, 0.0), (surface_w, surface_h, 0.1)))

        return {"triangles": np.concatenate(triangles, axis=0), "metadata": metadata}

    def _build_tmm_stack_geometry(self, skill: Mapping[str, Any], params: Mapping[str, Any]) -> Dict[str, Any]:
        tmm_block = skill.get("tmm") or {}
        config_path_value = str((tmm_block if isinstance(tmm_block, Mapping) else {}).get("config_path") or "").strip()
        resolved_config: Optional[Path] = None
        if config_path_value:
            try:
                project_root = PROJECT_ROOT.resolve(strict=True)
                unresolved_config = Path(config_path_value).expanduser()
                if not unresolved_config.is_absolute():
                    unresolved_config = project_root / unresolved_config
                candidate = unresolved_config.resolve(strict=True)
                if (
                    candidate.is_relative_to(project_root)
                    and not unresolved_config.is_symlink()
                    and candidate.is_file()
                ):
                    resolved_config = candidate
            except (OSError, RuntimeError):
                resolved_config = None
        if resolved_config is None:
            footprint_x, footprint_y = self._resolve_footprint()
            thickness = 1.0
            triangles = _box_triangles((0.0, 0.0, 0.0), (footprint_x, footprint_y, thickness))
            return {
                "triangles": triangles,
                "metadata": {
                    "generator": "tmm_fallback_block",
                    "footprint_mm": [footprint_x, footprint_y],
                    "stack_height_mm": thickness,
                },
            }

        config = _json_load(resolved_config)
        layer_block = config.get("layers") if isinstance(config.get("layers"), Mapping) else {}
        layers = list((layer_block or {}).get("layers") or [])
        footprint_x, footprint_y = self._resolve_footprint()
        z_cursor = 0.0
        triangle_parts: List[np.ndarray] = []
        printable_layers: List[Dict[str, Any]] = []
        omitted_layers: List[str] = []

        spacer_thickness_mm = _safe_float((layer_block or {}).get("spacer_thickness"), 0.0) * 1000.0
        if spacer_thickness_mm > 0.0:
            triangle_parts.append(_box_triangles((0.0, 0.0, z_cursor), (footprint_x, footprint_y, spacer_thickness_mm)))
            printable_layers.append(
                {"name": "leading_spacer", "thickness_mm": round(spacer_thickness_mm, 4), "material": "PLA"}
            )
            z_cursor += spacer_thickness_mm

        for layer in layers:
            if not isinstance(layer, Mapping):
                continue
            name = str(layer.get("name") or f"layer_{len(printable_layers) + len(omitted_layers) + 1}").strip()
            thickness_mm = _safe_float(layer.get("fixed_thickness"), 0.0) * 1000.0
            if thickness_mm <= 0:
                thickness_mm = (
                    _safe_float(layer.get("thickness_min"), 0.0) + _safe_float(layer.get("thickness_max"), 0.0)
                ) * 500.0
            material_block = layer.get("material") if isinstance(layer.get("material"), Mapping) else {}
            material = str((material_block or {}).get("name") or "layer").strip()
            if name.lower() in NON_PRINTABLE_LAYER_NAMES or material.lower() in NON_PRINTABLE_LAYER_NAMES:
                omitted_layers.append(name)
                continue

            triangle_parts.append(_box_triangles((0.0, 0.0, z_cursor), (footprint_x, footprint_y, thickness_mm)))
            printable_layers.append(
                {"name": name, "thickness_mm": round(thickness_mm, 4), "material": material or "layer"}
            )
            z_cursor += thickness_mm

        if not triangle_parts:
            triangle_parts.append(_box_triangles((0.0, 0.0, 0.0), (footprint_x, footprint_y, 1.0)))
            z_cursor = 1.0

        return {
            "triangles": np.concatenate(triangle_parts, axis=0),
            "metadata": {
                "generator": "tmm_stack_numpy_stl",
                "config_path": str(resolved_config),
                "footprint_mm": [footprint_x, footprint_y],
                "stack_height_mm": round(z_cursor, 4),
                "printable_layers": printable_layers,
                "omitted_layers": omitted_layers,
            },
        }

    def _resolve_footprint(self) -> tuple[float, float]:
        env_value = os.environ.get("METACLAW_FABRICATION_FOOTPRINT_MM", "").strip()
        if "x" in env_value.lower():
            x_raw, y_raw = env_value.lower().split("x", 1)
            return (
                max(_safe_float(x_raw, DEFAULT_FOOTPRINT_MM[0]), 1.0),
                max(_safe_float(y_raw, DEFAULT_FOOTPRINT_MM[1]), 1.0),
            )
        if env_value:
            size = max(_safe_float(env_value, DEFAULT_FOOTPRINT_MM[0]), 1.0)
            return size, size
        return DEFAULT_FOOTPRINT_MM

    def _try_export_from_hfss(
        self,
        skill: Mapping[str, Any],
        modeler: Any,
        output_dir: Path,
        *,
        log: Optional[Any] = None,
    ) -> Optional[Path]:
        exporter = getattr(modeler, "export_fabrication_step", None)
        if not callable(exporter):
            return None

        export_path = output_dir / f"{skill['key']}.step"
        try:
            result = exporter(
                expected_skill_key=str(skill["key"]),
                output_directory=output_dir,
                file_name=export_path.name,
            )
        except Exception as exc:
            if callable(log):
                log(f"HFSS CAD export skipped: {exc}")
            return None

        if not isinstance(result, Mapping) or not result.get("success"):
            if callable(log) and isinstance(result, Mapping) and result.get("error"):
                log(f"HFSS CAD export skipped: {result['error']}")
            return None
        reported_path = Path(str(result.get("step_file") or ""))
        try:
            if (
                reported_path.resolve(strict=True) == export_path.resolve(strict=True)
                and reported_path.is_file()
                and not reported_path.is_symlink()
                and reported_path.stat().st_size > 0
            ):
                return reported_path
        except (OSError, RuntimeError):
            pass
        return None

    def _detect_bambu(self, *, force_refresh: bool = False) -> Dict[str, Any]:
        with self._lock:
            if (
                not force_refresh
                and self._bambu_cache is not None
                and (time.time() - self._bambu_cache_ts) < 15.0
            ):
                return dict(self._bambu_cache)

        detection = self._detect_bambu_uncached()
        with self._lock:
            self._bambu_cache = dict(detection)
            self._bambu_cache_ts = time.time()
        return detection

    def _detect_bambu_uncached(self) -> Dict[str, Any]:
        env_candidates = [
            os.environ.get("BAMBU_CLI_PATH", "").strip(),
            os.environ.get("BAMBU_STUDIO_PATH", "").strip(),
        ]
        executable: Optional[Path] = None
        for candidate in env_candidates:
            if candidate and Path(candidate).is_file():
                executable = Path(candidate)
                break

        if executable is None:
            for name in ("bambu-cli.exe", "bambu-cli", "bambu-studio.exe", "bambu-studio", "BambuStudio.exe", "BambuStudio"):
                resolved = shutil.which(name)
                if resolved:
                    executable = Path(resolved)
                    break

        if executable is None:
            common_paths = [
                _default_program_files_dir() / "Bambu Studio" / "bambu-studio.exe",
                _default_program_files_dir() / "Bambu Studio" / "BambuStudio.exe",
                _default_program_files_dir(True) / "Bambu Studio" / "bambu-studio.exe",
                _default_program_files_dir(True) / "Bambu Studio" / "BambuStudio.exe",
            ]
            for candidate in common_paths:
                if candidate.is_file():
                    executable = candidate
                    break

        supports_template_print = bool(os.environ.get("BAMBU_PRINT_COMMAND_TEMPLATE", "").strip())
        if executable is None:
            return {
                "available": False,
                "label": "Not detected",
                "path": None,
                "kind": None,
                "supports_printing": supports_template_print,
                "supports_slicing": False,
            }

        lower_name = executable.name.lower()
        kind = "printer_cli" if "bambu-cli" in lower_name else "studio_cli"
        return {
            "available": True,
            "label": "Bambu CLI" if kind == "printer_cli" else "Bambu Studio CLI",
            "path": str(executable),
            "kind": kind,
            "supports_printing": supports_template_print or kind == "printer_cli",
            "supports_slicing": True,
        }

    def _discover_printers(
        self,
        *,
        force_refresh: bool = False,
        bambu: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            if not force_refresh and (time.time() - self._printer_cache_ts) < 20.0:
                return [dict(entry) for entry in self._printer_cache]

        printers = self._discover_printers_uncached(bambu or self._detect_bambu(force_refresh=force_refresh))
        with self._lock:
            self._printer_cache = [dict(entry) for entry in printers]
            self._printer_cache_ts = time.time()
        return printers

    def _discover_printers_uncached(self, bambu: Mapping[str, Any]) -> List[Dict[str, Any]]:
        configured_default = os.environ.get("BAMBU_PRINTER", "").strip()
        command_template = os.environ.get("BAMBU_LIST_PRINTERS_COMMAND", "").strip()
        if command_template:
            try:
                command = _render_bambu_argv_template(
                    "BAMBU_LIST_PRINTERS_COMMAND",
                    {"cli": str(bambu.get("path") or "")},
                )
                result = _run_bambu_command(command, timeout_seconds=20.0)
            except (BambuCommandConfigurationError, OSError, subprocess.SubprocessError, ValueError):
                result = None
            if result and not result["timed_out"] and result["returncode"] == 0:
                printers = self._parse_printer_output(result["stdout"])
                if printers:
                    return printers

        if not bambu.get("available") or not bambu.get("path"):
            studio_printers = self._discover_studio_registered_printers(configured_default=configured_default)
            return studio_printers or (
                [{"name": configured_default, "id": configured_default, "status": "configured"}] if configured_default else []
            )

        if bambu.get("kind") != "printer_cli":
            studio_printers = self._discover_studio_registered_printers(configured_default=configured_default)
            return studio_printers or (
                [{"name": configured_default, "id": configured_default, "status": "configured"}] if configured_default else []
            )

        executable = str(bambu["path"])
        candidate_commands = [
            [executable, "printers", "list", "--json"],
            [executable, "devices", "list", "--json"],
            [executable, "printers", "list"],
            [executable, "devices", "list"],
        ]
        for command in candidate_commands:
            try:
                result = _run_bambu_command(command, timeout_seconds=20.0)
            except (BambuCommandConfigurationError, OSError, subprocess.SubprocessError, ValueError):
                continue
            if result["timed_out"] or result["returncode"] != 0:
                continue
            printers = self._parse_printer_output(result["stdout"])
            if printers:
                return printers

        studio_printers = self._discover_studio_registered_printers(configured_default=configured_default)
        return studio_printers or (
            [{"name": configured_default, "id": configured_default, "status": "configured"}] if configured_default else []
        )

    def _discover_studio_registered_printers(self, *, configured_default: str) -> List[Dict[str, Any]]:
        config = self._load_bambu_studio_config()
        if not config:
            return [{"name": configured_default, "id": configured_default, "status": "configured"}] if configured_default else []

        registered: Dict[str, Dict[str, Any]] = {}
        for key in ("access_code", "user_access_code"):
            payload = config.get(key)
            if not isinstance(payload, Mapping):
                continue
            for serial_raw, access_code in payload.items():
                serial = str(serial_raw or "").strip()
                if not serial:
                    continue
                registered.setdefault(
                    serial,
                    {
                        "name": serial,
                        "id": serial,
                        "status": "registered",
                    },
                )
                if str(access_code or "").strip():
                    registered[serial]["has_access_code"] = True

        selected_serial = str(((config.get("app") or {}).get("user_last_selected_machine") or "")).strip()
        preset_machine = ""
        for key in ("presets", "preset"):
            preset_payload = config.get(key)
            if isinstance(preset_payload, Mapping):
                preset_machine = str(preset_payload.get("machine") or "").strip()
                if preset_machine:
                    break

        if configured_default:
            registered.setdefault(
                configured_default,
                {
                    "name": configured_default,
                    "id": configured_default,
                    "status": "configured",
                },
            )

        if selected_serial and selected_serial in registered:
            registered[selected_serial]["status"] = "selected"
            registered[selected_serial]["selected"] = True
            if preset_machine:
                registered[selected_serial]["name"] = f"{preset_machine} ({selected_serial})"

        printers = list(registered.values())
        printers.sort(key=lambda entry: (0 if entry.get("selected") else 1, str(entry.get("name") or entry.get("id") or "")))
        return printers

    def _load_bambu_studio_config(self) -> Dict[str, Any]:
        candidates = [
            _default_appdata_dir(roaming=True) / "BambuStudio" / "BambuStudio.conf",
            _default_appdata_dir(roaming=True) / "Bambu Studio" / "BambuStudio.conf",
        ]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                payload = _json_load_loose(candidate)
            except Exception:
                continue
            if isinstance(payload, Mapping):
                return dict(payload)
        return {}

    def _parse_printer_output(self, output: str) -> List[Dict[str, Any]]:
        text = str(output or "").strip()
        if not text:
            return []

        try:
            parsed = external_json.loads(text)
        except Exception:
            parsed = None

        if isinstance(parsed, Mapping):
            for key in ("printers", "devices", "data"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break

        if isinstance(parsed, list):
            printers: List[Dict[str, Any]] = []
            for entry in parsed:
                if not isinstance(entry, Mapping):
                    continue
                name = str(entry.get("name") or entry.get("printer") or entry.get("id") or "").strip()
                if not name:
                    continue
                printers.append(
                    {
                        "name": name,
                        "id": str(entry.get("id") or name),
                        "status": str(entry.get("status") or "available"),
                    }
                )
            return printers

        printers = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.lower().startswith(("name", "printer", "id", "---")):
                continue
            parts = [part.strip() for part in line.split("|") if part.strip()]
            if not parts:
                parts = [part.strip() for part in line.split(",") if part.strip()]
            name = parts[0] if parts else line
            printers.append(
                {
                    "name": name,
                    "id": name,
                    "status": parts[1] if len(parts) > 1 else "available",
                }
            )
        return printers

    def _submit_print_job(
        self,
        *,
        bambu: Mapping[str, Any],
        model_file: Path,
        printer_name: Optional[str],
    ) -> Dict[str, Any]:
        if not model_file.is_file():
            return {"success": False, "error": f"Fabrication STL not found: {model_file}"}

        template = os.environ.get("BAMBU_PRINT_COMMAND_TEMPLATE", "").strip()
        if template:
            try:
                command = _render_bambu_argv_template(
                    "BAMBU_PRINT_COMMAND_TEMPLATE",
                    {
                        "cli": str(bambu.get("path") or ""),
                        "file": str(model_file),
                        "printer": printer_name or "",
                    },
                )
                result = _run_bambu_command(
                    command,
                    timeout_seconds=60.0,
                    cwd=model_file.parent,
                )
            except BambuCommandConfigurationError as exc:
                return {"success": False, "error": str(exc), "configuration_error": True}
            except (OSError, subprocess.SubprocessError, ValueError):
                return {"success": False, "error": "The configured Bambu print helper could not be started."}
            evidence = _bambu_command_evidence(command)
            if result["timed_out"]:
                return {
                    "success": False,
                    "error": "The Bambu print helper timed out and its owned process tree was stopped.",
                    "timed_out": True,
                    "process_stopped": result["process_stopped"],
                    **evidence,
                }
            if not result["process_stopped"]:
                return {
                    "success": False,
                    "error": "The Bambu print helper did not reach a verified stopped state.",
                    "process_stopped": False,
                    **evidence,
                }
            if result["returncode"] == 0:
                printer_label = printer_name or os.environ.get("BAMBU_PRINTER", "").strip() or "default printer"
                return {
                    "success": True,
                    **evidence,
                    "stdout": result["stdout"].strip(),
                    "stderr": result["stderr"].strip(),
                    "stdout_truncated": result["stdout_truncated"],
                    "stderr_truncated": result["stderr_truncated"],
                    "message": f"Print submitted to {printer_label}.",
                }
            return {
                "success": False,
                "error": (result["stderr"] or result["stdout"] or "Bambu print command failed.").strip(),
                **evidence,
            }

        if bambu.get("kind") != "printer_cli" or not bambu.get("path"):
            return {
                "success": False,
                "error": "No printer-capable Bambu CLI command is configured. Set BAMBU_PRINT_COMMAND_TEMPLATE.",
            }

        executable = str(bambu["path"])
        candidate_commands: List[List[str]] = []
        if printer_name:
            candidate_commands.extend(
                [
                    [executable, "print", "--file", str(model_file), "--printer", printer_name],
                    [executable, "job", "print", "--file", str(model_file), "--printer", printer_name],
                ]
            )
        candidate_commands.extend(
            [
                [executable, "print", "--file", str(model_file)],
                [executable, "job", "print", "--file", str(model_file)],
            ]
        )

        last_error = "Bambu CLI print command failed."
        for command in candidate_commands:
            try:
                result = _run_bambu_command(
                    command,
                    timeout_seconds=60.0,
                    cwd=model_file.parent,
                )
            except (BambuCommandConfigurationError, OSError, subprocess.SubprocessError, ValueError):
                last_error = "The Bambu print helper could not be started."
                continue
            if result["timed_out"]:
                last_error = "The Bambu print helper timed out and its owned process tree was stopped."
                continue
            if not result["process_stopped"]:
                last_error = "The Bambu print helper did not reach a verified stopped state."
                continue
            if result["returncode"] == 0:
                printer_label = printer_name or os.environ.get("BAMBU_PRINTER", "").strip() or "default printer"
                return {
                    "success": True,
                    **_bambu_command_evidence(command),
                    "stdout": result["stdout"].strip(),
                    "stderr": result["stderr"].strip(),
                    "stdout_truncated": result["stdout_truncated"],
                    "stderr_truncated": result["stderr_truncated"],
                    "message": f"Print submitted to {printer_label}.",
                }
            stderr = result["stderr"].strip()
            stdout = result["stdout"].strip()
            if stderr or stdout:
                last_error = stderr or stdout

        return {"success": False, "error": last_error}

    def _slice_model(
        self,
        *,
        bambu: Mapping[str, Any],
        model_file: Path,
        printer_name: Optional[str],
    ) -> Dict[str, Any]:
        if not model_file.is_file():
            return {"success": False, "error": f"Fabrication STL not found: {model_file}"}

        output_dir = model_file.parent / "bambu_slice"
        output_dir.mkdir(parents=True, exist_ok=True)
        sliced_project = output_dir / f"{model_file.stem}.3mf"
        sliced_data_dir = output_dir / "slicedata"

        template = os.environ.get("BAMBU_SLICE_COMMAND_TEMPLATE", "").strip()
        if template:
            try:
                command = _render_bambu_argv_template(
                    "BAMBU_SLICE_COMMAND_TEMPLATE",
                    {
                        "cli": str(bambu.get("path") or ""),
                        "file": str(model_file),
                        "printer": printer_name or "",
                        "output_dir": str(output_dir),
                        "output_3mf": str(sliced_project),
                        "slicedata_dir": str(sliced_data_dir),
                    },
                )
                result = _run_bambu_command(
                    command,
                    timeout_seconds=180.0,
                    cwd=output_dir,
                )
            except BambuCommandConfigurationError as exc:
                return {"success": False, "error": str(exc), "configuration_error": True}
            except (OSError, subprocess.SubprocessError, ValueError):
                return {"success": False, "error": "The configured Bambu slicing helper could not be started."}
            evidence = _bambu_command_evidence(command)
            if result["timed_out"]:
                return {
                    "success": False,
                    "error": "The Bambu slicing helper timed out and its owned process tree was stopped.",
                    "timed_out": True,
                    "process_stopped": result["process_stopped"],
                    **evidence,
                }
            if not result["process_stopped"]:
                return {
                    "success": False,
                    "error": "The Bambu slicing helper did not reach a verified stopped state.",
                    "process_stopped": False,
                    **evidence,
                }
            if result["returncode"] == 0 and (sliced_project.is_file() or sliced_data_dir.exists()):
                return {
                    "success": True,
                    **evidence,
                    "stdout": result["stdout"].strip(),
                    "stderr": result["stderr"].strip(),
                    "stdout_truncated": result["stdout_truncated"],
                    "stderr_truncated": result["stderr_truncated"],
                    "project_file": str(sliced_project) if sliced_project.is_file() else None,
                    "slicedata_dir": str(sliced_data_dir) if sliced_data_dir.exists() else None,
                    "message": f"Sliced model ready: {sliced_project if sliced_project.is_file() else sliced_data_dir}",
                }
            return {
                "success": False,
                "error": (result["stderr"] or result["stdout"] or "Bambu slice command failed.").strip(),
                **evidence,
            }

        executable = str(bambu.get("path") or "").strip()
        if not executable:
            return {"success": False, "error": "Bambu Studio CLI path is not configured."}

        candidate_commands: List[List[str]] = [
            [
                executable,
                "--slice",
                "0",
                "--outputdir",
                str(output_dir),
                "--export-3mf",
                sliced_project.name,
                "--export-slicedata",
                str(sliced_data_dir),
                str(model_file),
            ],
            [
                executable,
                "--outputdir",
                str(output_dir),
                "--export-3mf",
                sliced_project.name,
                str(model_file),
            ],
        ]

        last_error = "Bambu Studio CLI slicing failed."
        for command in candidate_commands:
            try:
                result = _run_bambu_command(
                    command,
                    timeout_seconds=180.0,
                    cwd=output_dir,
                )
            except (BambuCommandConfigurationError, OSError, subprocess.SubprocessError, ValueError):
                last_error = "The Bambu slicing helper could not be started."
                continue

            if result["timed_out"]:
                last_error = "The Bambu slicing helper timed out and its owned process tree was stopped."
                continue
            if not result["process_stopped"]:
                last_error = "The Bambu slicing helper did not reach a verified stopped state."
                continue

            project_exists = sliced_project.is_file()
            slicedata_exists = sliced_data_dir.exists()
            if result["returncode"] == 0 and (project_exists or slicedata_exists):
                target_label = str(sliced_project) if project_exists else str(sliced_data_dir)
                printer_label = printer_name or os.environ.get("BAMBU_PRINTER", "").strip()
                message = f"Sliced model ready: {target_label}"
                if printer_label:
                    message += f" (target printer: {printer_label})"
                return {
                    "success": True,
                    **_bambu_command_evidence(command),
                    "stdout": result["stdout"].strip(),
                    "stderr": result["stderr"].strip(),
                    "stdout_truncated": result["stdout_truncated"],
                    "stderr_truncated": result["stderr_truncated"],
                    "project_file": str(sliced_project) if project_exists else None,
                    "slicedata_dir": str(sliced_data_dir) if slicedata_exists else None,
                    "message": message,
                }

            stderr = result["stderr"].strip()
            stdout = result["stdout"].strip()
            if stderr or stdout:
                last_error = stderr or stdout

        return {"success": False, "error": last_error}
