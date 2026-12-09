#!/usr/bin/env python3
"""Manage the two owned, loopback-only Linux systemd user services.

Install requires an existing deploy.py runtime. Units are written only beneath
the current user's ~/.config/systemd/user. No system units, sudo, credentials,
or login linger settings are changed. Windows uses the existing foreground
deploy.py start / serve.py commands instead.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from types import SimpleNamespace
import runpy
protocol = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] / 'service' / 'data_protocol.py')))

VIDEO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = VIDEO_ROOT.parent
WORKER = "metaclaw-videogen-worker.service"
API = "metaclaw-videogen-api.service"
UNITS = (WORKER, API)
OWNER = "# Managed by MetaClaw videoGen: metaclaw.videogen.user-services/1"


class ServiceError(RuntimeError):
    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code if 0 < exit_code <= 255 else 1


def checked_text(value: str) -> str:
    if not value or any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in value):
        raise ServiceError("Paths and arguments must be nonempty and contain no control characters")
    return value


def systemd_argument(value: str) -> str:
    """Quote one ExecStart argument; this is systemd syntax, never shell syntax.

    See upstream man/systemd.service.xml and man/systemd.syntax.xml. Percent
    specifiers and dollar environment expansion are independent of quoting.
    """
    value = checked_text(value)
    value = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{value}"'


def working_directory(value: str) -> str:
    # systemd's config_parse_working_directory() accepts a raw path, not argv
    # quotes/C escapes. A final slash prevents a literal trailing backslash or
    # whitespace in a directory name from becoming continuation/trim syntax.
    return checked_text(value).replace("%", "%%") + "/"


def unit_directory() -> Path:
    home = Path.home().resolve()
    directory = home / ".config" / "systemd" / "user"
    resolved = directory.resolve()
    if home not in resolved.parents:
        raise ServiceError("The user unit directory resolves outside the current user's home")
    return directory


def unit_path(directory: Path, name: str) -> Path:
    if name not in UNITS:
        raise ServiceError("Only the two fixed MetaClaw videoGen unit names are supported")
    path = directory / name
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ServiceError(f"Refusing a symlink or non-file at owned unit path: {path}")
    if (directory / f"{name}.d").exists():
        raise ServiceError(f"Existing unit drop-ins require manual review: {name}.d")
    return path


def owned_contents(path: Path) -> str | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if not text.startswith(OWNER + "\n"):
        raise ServiceError(f"Existing unit is not owned by this manager; preserved unchanged: {path}")
    return text


def build_units(runtime: Path, source: Path, comfy_port: int, api_port: int, gpu: int) -> dict[str, str]:
    if not 1024 <= comfy_port <= 65535 or not 1024 <= api_port <= 65535 or comfy_port == api_port:
        raise ServiceError("Worker/API ports must be different values between 1024 and 65535")
    if gpu < 0:
        raise ServiceError("GPU index must be nonnegative")
    for path in (runtime, source):
        checked_text(str(path))
    python = runtime / "venv" / "bin" / "python"
    worker_command = [str(python), "-s", str(source / "videoGen" / "deploy" / "deploy.py"), "start",
                      "--runtime-dir", str(runtime), "--port", str(comfy_port), "--gpu", str(gpu)]
    api_command = [str(python), "-s", str(source / "videoGen" / "scripts" / "serve.py"),
                   "--port", str(api_port), "--endpoint", f"http://127.0.0.1:{comfy_port}"]
    result = {}
    for name, description, command in ((WORKER, "MetaClaw video generation worker", worker_command),
                                        (API, "MetaClaw local prompt API", api_command)):
        lines = [OWNER, "[Unit]", f"Description={description}", "StartLimitIntervalSec=300", "StartLimitBurst=5"]
        if name == API:
            lines += [f"Wants={WORKER}", f"After={WORKER}"]
        lines += ["", "[Service]", "Type=exec", f"WorkingDirectory={working_directory(str(source))}",
                  'Environment="PYTHONUNBUFFERED=1"', 'Environment="PYTHONNOUSERSITE=1"',
                  "ExecStart=" + " ".join(systemd_argument(arg) for arg in command),
                  "Restart=on-failure", "RestartSec=10", "KillMode=control-group", "TimeoutStopSec=45",
                  "UMask=0077", "StandardOutput=journal", "StandardError=journal",
                  "", "[Install]", "WantedBy=default.target", ""]
        result[name] = "\n".join(lines)
    return result


def command(argv: list[str], *, required: bool = True) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        if required:
            raise ServiceError(f"Could not run {argv[0]}: {exc}") from exc
        return subprocess.CompletedProcess(argv, 1, "", str(exc))
    if required and result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise ServiceError(f"{' '.join(argv[:3])} failed: {detail}", result.returncode)
    return result


def linger_status() -> dict:
    result = command(["loginctl", "show-user", str(os.getuid()), "-p", "Linger"], required=False)
    value = result.stdout.strip().removeprefix("Linger=") if result.returncode == 0 else "unknown"
    return {"linger": value if value in ("yes", "no") else "unknown", "linger_changed": False}


def publish_unit(path: Path, content: str) -> None:
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def install(args: argparse.Namespace) -> dict:
    checked_text(args.runtime_dir)
    runtime = Path(args.runtime_dir).expanduser()
    if not runtime.is_absolute():
        raise ServiceError("--runtime-dir must be an absolute path")
    runtime = runtime.resolve()
    source = SOURCE_ROOT.resolve()
    for path in (runtime / "venv" / "bin" / "python", source / "videoGen" / "deploy" / "deploy.py",
                 source / "videoGen" / "scripts" / "serve.py"):
        if not path.is_file():
            raise ServiceError(f"Required runtime/source file is missing: {path}")
    content = build_units(runtime, source, args.comfy_port, args.api_port, args.gpu)
    directory = unit_directory()
    # Inspect BOTH files before creating/changing either, preserving unrelated
    # content even when only the second unit collides.
    paths = {name: unit_path(directory, name) for name in UNITS}
    previous = {name: owned_contents(path) for name, path in paths.items()}
    directory.mkdir(parents=True, exist_ok=True)
    changed = [name for name in UNITS if previous[name] != content[name]]
    for name in changed:
        publish_unit(paths[name], content[name])
    command(["systemctl", "--user", "daemon-reload"])
    command(["systemctl", "--user", "enable", "--now", *UNITS])
    changed_existing = [name for name in changed if previous[name] is not None]
    if changed_existing:
        command(["systemctl", "--user", "restart", *changed_existing])
    return {"state": "installed", "units": [str(paths[name]) for name in UNITS], "changed": changed,
            "worker_endpoint": f"http://127.0.0.1:{args.comfy_port}", "api_endpoint": f"http://127.0.0.1:{args.api_port}",
            "gpu": args.gpu, "readiness": "not_checked; query the API /health endpoint", **linger_status()}


def status() -> dict:
    result = command(["systemctl", "--user", "show", "--no-pager",
                      "--property=Id,LoadState,ActiveState,SubState,UnitFileState,FragmentPath,Result,MainPID,ExecMainStatus", *UNITS])
    units = []
    for block in result.stdout.strip().split("\n\n"):
        properties = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if properties:
            units.append(properties)
    active = len(units) == len(UNITS) and all(unit.get("ActiveState") == "active" for unit in units)
    return {"state": "active" if active else "inactive_or_missing", "units": units,
            "readiness": "not_checked; process activity alone does not establish API readiness", **linger_status()}


def stop() -> dict:
    directory = unit_directory()
    paths = {name: unit_path(directory, name) for name in UNITS}
    existing = [name for name, path in paths.items() if owned_contents(path) is not None]
    if existing:
        command(["systemctl", "--user", "disable", "--now", *existing])
    return {"state": "stopped_and_disabled" if existing else "not_installed", "units": existing, **linger_status()}


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    add = commands.add_parser("install", help="Install/enable the owned user services using an existing runtime")
    add.add_argument("--runtime-dir", required=True)
    add.add_argument("--comfy-port", type=int, default=8188)
    add.add_argument("--api-port", type=int, default=8190)
    add.add_argument("--gpu", type=int, default=0)
    commands.add_parser("status", help="Read service state and current linger setting")
    commands.add_parser("stop", help="Stop and disable only owned services; retain the unit files")
    return cli


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if not sys.platform.startswith("linux"):
            raise ServiceError("User systemd services require Linux; use deploy.py start and scripts/serve.py in the foreground on Windows")
        result = install(args) if args.action == "install" else status() if args.action == "status" else stop()
        print(protocol.yaml.dumps(result))
        return 3 if args.action == "status" and result["state"] != "active" else 0
    except (ServiceError, OSError, ValueError) as exc:
        print(f"videoGen services error: {exc}", file=sys.stderr)
        return exc.exit_code if isinstance(exc, ServiceError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
