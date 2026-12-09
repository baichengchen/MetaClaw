"""Managed AEDT execution: preflight, one-owner lease, batch command, bounded run, Touchstone read.

Every entry point fails closed. Nothing in this module starts AEDT except
:func:`run_managed_process`, and that requires a held lease and a command
whose executable passed preflight. A return code of zero or a non-empty
export is process evidence only, never convergence or scientific validity.
"""
from __future__ import annotations

import cmath
import json
import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "DEFAULT_SCRATCH_ROOT", "HfssEngineConfig", "HfssEngineError", "HfssLease", "HfssLeaseBusy",
    "PreflightResult", "ProcessResult", "TouchstoneData", "acquire_hfss_lease", "allocate_scratch",
    "build_batch_command", "list_aedt_processes", "parse_touchstone_export",
    "preflight_aedt_environment", "run_managed_process",
]

DEFAULT_SCRATCH_ROOT = Path(tempfile.gettempdir()) / "MetaClaw" / "hfss"
LICENSE_VARIABLES = ("ANSYSLMD_LICENSE_FILE", "ANSYSLI_SERVERS", "LM_LICENSE_FILE")
LEASE_FILE = "hfss-engine.lease"
OWNER_FILE = "hfss-engine.owner.json"
MAX_SCRATCH_ROOT_CHARS = 64   # AEDT result trees nest deeply; keep the root short
MAX_PROJECT_PATH_CHARS = 180
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_SAFE_TARGET = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_ .-]*$")


class HfssEngineError(RuntimeError):
    """The engine refused an unsafe or unverifiable request."""


class HfssLeaseBusy(HfssEngineError):
    def __init__(self, path: Path, holder: Mapping[str, Any] | None):
        self.path, self.holder = path, dict(holder or {})
        who = f"{self.holder.get('owner')} (pid {self.holder.get('pid')}, since {self.holder.get('acquired_at')})" \
            if self.holder else "an unknown owner"
        super().__init__(f"HFSS lease {path} is held by {who}")


@dataclass(frozen=True)
class HfssEngineConfig:
    aedt_version: str = "2025.2"
    executable: Path | None = None
    scratch_root: Path = DEFAULT_SCRATCH_ROOT
    lease_dir: Path | None = None
    non_graphical: bool = True
    require_license_variable: bool = True
    require_no_running_aedt: bool = True

    @property
    def release_code(self) -> str:
        match = re.fullmatch(r"20(\d\d)\.([1-9])", self.aedt_version)
        if not match:
            raise HfssEngineError(f"AEDT version must look like 2025.2, not {self.aedt_version!r}")
        return match.group(1) + match.group(2)

    @property
    def lease_directory(self) -> Path:
        return Path(self.lease_dir) if self.lease_dir is not None else Path(self.scratch_root) / "_lease"

    def candidate_executables(self, env: Mapping[str, str]) -> list[Path]:
        if self.executable is not None:
            return [Path(self.executable)]
        code = self.release_code
        name = "ansysedt.exe" if os.name == "nt" else "ansysedt"
        out = []
        root = env.get(f"ANSYSEM_ROOT{code}")
        if root:
            out.append(Path(root) / name)
        out += [Path(f"C:/Program Files/ANSYS Inc/v{code}/AnsysEM") / name,
                Path(f"C:/Program Files/AnsysEM/v{code}/Win64") / name]
        return out


@dataclass
class PreflightResult:
    ok: bool
    executable: Path | None
    checks: list[dict[str, Any]] = field(default_factory=list)

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [c for c in self.checks if c["required"] and not c["ok"]]

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "executable": str(self.executable) if self.executable else None,
                "checks": self.checks}

    def require(self) -> "PreflightResult":
        if not self.ok:
            raise HfssEngineError("AEDT preflight failed: " + "; ".join(
                f"{c['name']}: {c['detail']}" for c in self.failures))
        return self


def list_aedt_processes() -> list[int] | None:
    """PIDs of running ``ansysedt`` processes, or ``None`` when they cannot be listed."""
    try:
        import psutil
    except ImportError:
        return None
    pids = []
    for process in psutil.process_iter(["name"]):
        if str(process.info.get("name") or "").casefold() in ("ansysedt.exe", "ansysedt"):
            pids.append(process.pid)
    return sorted(pids)


def _lease_holder(directory: Path) -> dict[str, Any] | None:
    try:
        return json.loads((directory / OWNER_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _lock(handle, exclusive: bool) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK if exclusive else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), (fcntl.LOCK_EX | fcntl.LOCK_NB) if exclusive else fcntl.LOCK_UN)


def _lease_is_free(directory: Path) -> bool:
    path = directory / LEASE_FILE
    if not path.exists():
        return True
    try:
        with open(path, "a+b") as handle:
            _lock(handle, True)
            _lock(handle, False)
        return True
    except OSError:
        return False


def preflight_aedt_environment(config: HfssEngineConfig | None = None, *,
                               env: Mapping[str, str] | None = None,
                               process_lister: Callable[[], list[int] | None] = list_aedt_processes,
                               ) -> PreflightResult:
    """Check executable, license configuration, scratch root, running AEDT and lease. Starts nothing.

    The license check only confirms that a license variable is set (its value is
    never read into the result); whether a seat can be checked out is not tested.
    """
    config = config or HfssEngineConfig()
    env = os.environ if env is None else env
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str, required: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "required": required, "detail": detail})

    executable = None
    try:
        candidates = config.candidate_executables(env)
    except HfssEngineError as exc:
        candidates = []
        check("version", False, str(exc))
    for candidate in candidates:
        if candidate.is_file():
            executable = candidate
            break
    if executable is None:
        check("executable", False, "ansysedt not found at " + ", ".join(str(c) for c in candidates)
              if candidates else "no candidate executable")
    elif not executable.name.casefold().startswith("ansysedt"):
        check("executable", False, f"{executable} is not an ansysedt executable")
        executable = None
    else:
        check("executable", True, str(executable))

    present = [name for name in LICENSE_VARIABLES if str(env.get(name, "")).strip()]
    check("license_variable", bool(present),
          f"set: {', '.join(present)} (seat availability not tested)" if present
          else "none of " + ", ".join(LICENSE_VARIABLES) + " is set",
          required=config.require_license_variable)

    root = Path(config.scratch_root)
    text = str(root)
    if not root.is_absolute():
        check("scratch_root", False, f"{text} is not absolute")
    elif len(text) > MAX_SCRATCH_ROOT_CHARS or " " in text:
        check("scratch_root", False, f"{text} must be at most {MAX_SCRATCH_ROOT_CHARS} characters with no spaces")
    else:
        anchor = next((p for p in (root, *root.parents) if p.exists()), None)
        writable = anchor is not None and anchor.is_dir() and os.access(anchor, os.W_OK)
        check("scratch_root", writable, f"{text} (nearest existing directory "
              f"{anchor} is {'writable' if writable else 'missing or not writable'})")

    running = process_lister()
    if running is None:
        check("running_aedt", False, "running processes could not be listed",
              required=config.require_no_running_aedt)
    else:
        check("running_aedt", not running,
              f"ansysedt already running: pids {running}" if running else "no ansysedt process",
              required=config.require_no_running_aedt)

    free = _lease_is_free(config.lease_directory)
    holder = None if free else _lease_holder(config.lease_directory)
    check("lease", free, "free" if free else f"held by {holder.get('owner') if holder else 'an unknown owner'}")

    ok = all(c["ok"] for c in checks if c["required"])
    return PreflightResult(ok, executable, checks)


class HfssLease:
    """Exclusive, crash-released OS lock that marks the single owner of local AEDT work."""

    def __init__(self, directory: Path, owner: str):
        if not owner or not str(owner).strip():
            raise HfssEngineError("a lease needs a named owner")
        self.directory, self.owner = Path(directory), str(owner)
        self.path = self.directory / LEASE_FILE
        self._handle = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def acquire(self, timeout_s: float = 0.0, poll_s: float = 0.2) -> "HfssLease":
        if self.held:
            raise HfssEngineError(f"this lease object already holds {self.path}")
        self.directory.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            handle = open(self.path, "a+b")
            try:
                _lock(handle, True)
            except OSError:
                handle.close()
                if time.monotonic() >= deadline:
                    raise HfssLeaseBusy(self.path, _lease_holder(self.directory)) from None
                time.sleep(poll_s)
                continue
            self._handle = handle
            record = {"owner": self.owner, "pid": os.getpid(),
                      "acquired_at": datetime.now().astimezone().isoformat(timespec="milliseconds")}
            (self.directory / OWNER_FILE).write_text(json.dumps(record), encoding="utf-8")
            return self

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            try:
                (self.directory / OWNER_FILE).unlink()
            except OSError:
                pass
            _lock(handle, False)
        finally:
            handle.close()

    def __enter__(self) -> "HfssLease":
        return self if self.held else self.acquire()

    def __exit__(self, *unused: Any) -> None:
        self.release()


def acquire_hfss_lease(config: HfssEngineConfig | None = None, *, owner: str, timeout_s: float = 0.0) -> HfssLease:
    """Take the single HFSS lease or raise :class:`HfssLeaseBusy`. Use as a context manager."""
    config = config or HfssEngineConfig()
    return HfssLease(config.lease_directory, owner).acquire(timeout_s)


def allocate_scratch(config: HfssEngineConfig, campaign: str, run: str) -> Path:
    """Create ``<scratch_root>/<campaign>/<run>`` with short, safe names. The run must be new."""
    for segment in (campaign, run):
        if not _SAFE_SEGMENT.match(str(segment)):
            raise HfssEngineError(f"scratch segment {segment!r} must be 1-32 characters of A-Z a-z 0-9 . _ -")
    root = Path(config.scratch_root)
    if not root.is_absolute() or len(str(root)) > MAX_SCRATCH_ROOT_CHARS or " " in str(root):
        raise HfssEngineError(f"scratch root {root} is not a short absolute path without spaces")
    target = root / campaign / run
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise HfssEngineError(f"scratch run {target} already exists; choose a new run name") from None
    return target


def build_batch_command(config: HfssEngineConfig, project: str | os.PathLike, *, executable: str | os.PathLike,
                        design: str | None = None, setup: str | None = None,
                        script: str | os.PathLike | None = None, log_file: str | os.PathLike | None = None,
                        cores: int | None = None) -> list[str]:
    """Argument list (never a shell string) for a batch solve, or a script run when ``script`` is given.

    ``executable`` is the path that passed :func:`preflight_aedt_environment`.
    """
    exe = Path(executable)
    if not exe.is_file() or not exe.name.casefold().startswith("ansysedt"):
        raise HfssEngineError(f"{exe} is not an existing ansysedt executable")
    project = Path(project)
    if project.suffix.casefold() != ".aedt":
        raise HfssEngineError(f"{project.name}: only .aedt projects are run; convert legacy .hfss files in AEDT first")
    if not project.is_absolute() or not project.is_file():
        raise HfssEngineError(f"project {project} must be an existing absolute path")
    if len(str(project)) > MAX_PROJECT_PATH_CHARS:
        raise HfssEngineError(f"project path exceeds {MAX_PROJECT_PATH_CHARS} characters; AEDT result paths would overflow")
    if Path(str(project) + ".lock").exists():
        raise HfssEngineError(f"{project.name} is locked by another AEDT session")
    if setup is not None and design is None:
        raise HfssEngineError("a setup can only be selected together with its design")
    for label, value in (("design", design), ("setup", setup)):
        if value is not None and (not _SAFE_TARGET.match(value) or ":" in value):
            raise HfssEngineError(f"{label} name {value!r} cannot be passed on a batch command line")
    command = [str(exe)]
    if config.non_graphical:
        command.append("-ng")
    if script is not None:
        script = Path(script)
        if design or setup or cores:
            raise HfssEngineError("a script run takes no design, setup or core selection")
        if not script.is_absolute() or not script.is_file() or script.suffix.casefold() != ".py":
            raise HfssEngineError(f"script {script} must be an existing absolute .py path")
        command += ["-RunScriptAndExit", str(script)]
    else:
        command += ["-BatchSolve", "-Monitor"]
        if cores is not None:
            if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
                raise HfssEngineError("cores must be a positive integer")
            command += ["-Local", "-Machinelist", f"list=localhost:1:{cores}"]
        if log_file is not None:
            command += ["-LogFile", str(Path(log_file))]
        if design is not None:
            command.append(f"{design}:Nominal" + (f":{setup}" if setup else ""))
    command.append(str(project))
    return command


@dataclass
class ProcessResult:
    command: list[str]
    returncode: int | None
    timed_out: bool
    duration_s: float
    started_at: str
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _terminate(process: Any, grace_s: float) -> None:
    """Stop the process and its children, politely first, then by force."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        process.terminate()
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=grace_s)


def run_managed_process(command: Sequence[str], *, lease: HfssLease, timeout_s: float,
                        cwd: str | os.PathLike | None = None, grace_s: float = 10.0,
                        popen: Callable[..., Any] = subprocess.Popen) -> ProcessResult:
    """Run one command under a held lease with a hard timeout and guaranteed teardown."""
    if not isinstance(lease, HfssLease) or not lease.held:
        raise HfssEngineError("a held HFSS lease is required to start a process")
    if isinstance(command, (str, bytes)) or not command:
        raise HfssEngineError("command must be a non-empty argument list")
    if not (isinstance(timeout_s, (int, float)) and math.isfinite(timeout_s) and timeout_s > 0):
        raise HfssEngineError("a finite positive timeout is required")
    started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
    start = time.monotonic()
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    process = popen(list(command), cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL, text=True, shell=False, creationflags=flags)
    timed_out = False
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate(process, grace_s)
            stdout, stderr = process.communicate()
    except BaseException:
        _terminate(process, grace_s)
        raise
    return ProcessResult(list(command), process.returncode, timed_out, time.monotonic() - start, started_at,
                         stdout or "", stderr or "")


# --------------------------------------------------------------------------- Touchstone

@dataclass
class TouchstoneData:
    ports: int
    frequency_hz: list[float]
    s: list[list[list[complex]]]          # s[k][row][column] at frequency k
    reference_ohm: float
    data_format: str

    def s_db(self, row: int, column: int) -> list[float]:
        return [20 * math.log10(abs(m[row][column])) if abs(m[row][column]) > 0 else -math.inf for m in self.s]

    def to_dict(self) -> dict[str, Any]:
        return {"ports": self.ports, "points": len(self.frequency_hz), "reference_ohm": self.reference_ohm,
                "format": self.data_format, "frequency_hz": [self.frequency_hz[0], self.frequency_hz[-1]]}


_TOUCHSTONE_UNITS = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


def parse_touchstone_export(source: str | os.PathLike, *, ports: int | None = None) -> TouchstoneData:
    """Read a Touchstone 1.x S-parameter export. Anything malformed or nonfinite is refused.

    ``source`` is a ``.sNp`` path, or the file text when ``ports`` is given.
    """
    if ports is None:
        path = Path(source)
        match = re.fullmatch(r"\.s(\d+)p", path.suffix.casefold())
        if not match:
            raise HfssEngineError(f"{path.name}: port count comes from a .sNp suffix; pass ports= for text")
        ports, text = int(match.group(1)), path.read_text(encoding="latin-1")
    else:
        text = str(source)
    if isinstance(ports, bool) or not isinstance(ports, int) or ports < 1:
        raise HfssEngineError("ports must be a positive integer")
    unit, parameter, data_format, reference = 1e9, "S", "MA", 50.0
    option_seen = False
    numbers: list[float] = []
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            raise HfssEngineError("Touchstone 2 keyword files are not supported")
        if line.startswith("#"):
            if option_seen:
                continue
            option_seen = True
            words = line[1:].upper().split()
            index = 0
            while index < len(words):
                word = words[index]
                if word in _TOUCHSTONE_UNITS:
                    unit = _TOUCHSTONE_UNITS[word]
                elif word in ("S", "Y", "Z", "H", "G"):
                    parameter = word
                elif word in ("MA", "DB", "RI"):
                    data_format = word
                elif word == "R" and index + 1 < len(words):
                    index += 1
                    try:
                        reference = float(words[index])
                    except ValueError:
                        raise HfssEngineError(f"bad reference impedance {words[index]!r}") from None
                else:
                    raise HfssEngineError(f"unknown option {word!r} in Touchstone option line")
                index += 1
            continue
        for word in line.split():
            try:
                value = float(word)
            except ValueError:
                raise HfssEngineError(f"non-numeric Touchstone data {word!r}") from None
            if not math.isfinite(value):
                raise HfssEngineError("nonfinite value in Touchstone data")
            numbers.append(value)
    if parameter != "S":
        raise HfssEngineError(f"only S-parameter exports are read, not {parameter}")
    if not (math.isfinite(reference) and reference > 0):
        raise HfssEngineError("reference impedance must be positive")
    record = 1 + 2 * ports * ports
    if not numbers or len(numbers) % record:
        raise HfssEngineError(f"{len(numbers)} values do not form whole {ports}-port records of {record} values")
    frequencies, matrices = [], []
    for offset in range(0, len(numbers), record):
        frequencies.append(numbers[offset] * unit)
        flat = []
        for k in range(ports * ports):
            a, b = numbers[offset + 1 + 2 * k], numbers[offset + 2 + 2 * k]
            if data_format == "RI":
                flat.append(complex(a, b))
            else:
                magnitude = 10 ** (a / 20) if data_format == "DB" else a
                flat.append(cmath.rect(magnitude, math.radians(b)))
        if ports == 2:  # two-port files are stored S11 S21 S12 S22
            flat = [flat[0], flat[2], flat[1], flat[3]]
        matrices.append([flat[r * ports:(r + 1) * ports] for r in range(ports)])
    if any(f < 0 for f in frequencies) or any(b <= a for a, b in zip(frequencies, frequencies[1:])):
        raise HfssEngineError("Touchstone frequencies must be non-negative and strictly increasing")
    return TouchstoneData(ports, frequencies, matrices, reference, data_format)
