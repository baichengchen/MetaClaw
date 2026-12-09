#!/usr/bin/env python
"""Start the compatibility overlay or inspect its launch prerequisites."""

from __future__ import annotations

import argparse
import importlib.util
import runpy
from types import SimpleNamespace
from functools import lru_cache
import os
from pathlib import Path
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from enum import IntEnum
from typing import Any

@lru_cache(maxsize=1)
def _yaml_codec():
    # Fixed packaged source, never a document-provided import or path.
    source = Path(__file__).resolve().parents[1] / 'metaclaw_core' / 'yaml_io.py'
    return SimpleNamespace(**runpy.run_path(str(source)))



PREFLIGHT_SCHEMA = "metaclaw.overlay-preflight.v2"


class PreflightExitCode(IntEnum):
    """Stable process exit codes for automation calling the preflight."""

    READY = 0
    UNSUPPORTED_PLATFORM = 10
    REQUIRED_FILE_MISSING = 11
    REQUIRED_DEPENDENCY_MISSING = 12
    INVALID_CONFIGURATION = 13


def _module_available(module_name: str) -> bool:
    """Return whether a module can be resolved without importing it."""

    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _configured_overlay_port(environment: Mapping[str, str]) -> tuple[bool, str]:
    raw = environment.get("METACLAW_OVERLAY_PORT")
    if raw is None or not raw.strip():
        return True, "default:18765"
    try:
        port = int(raw.strip())
    except ValueError:
        return False, "must be an integer from 1 through 65535"
    if not 1 <= port <= 65_535:
        return False, "must be an integer from 1 through 65535"
    return True, "configured"


def collect_preflight(
    *,
    component_dir: Path | None = None,
    platform_name: str | None = None,
    environment: Mapping[str, str] | None = None,
    module_available: Callable[[str], bool] | None = None,
    executable_lookup: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Collect a deterministic, side-effect-free overlay readiness report.

    The function deliberately does not import Tkinter, contact either control
    server, create a window, or start a child process. Injectable probes keep
    the same contract testable on non-Windows build hosts.
    """

    root = (component_dir or Path(__file__).resolve().parent).resolve()
    actual_platform = platform_name if platform_name is not None else sys.platform
    env = environment if environment is not None else os.environ
    has_module = module_available or _module_available
    find_executable = executable_lookup or shutil.which

    checks: list[dict[str, str]] = []

    platform_ok = actual_platform == "win32"
    checks.append(
        {
            "id": "platform.windows",
            "status": "pass" if platform_ok else "fail",
            "detail": actual_platform,
        }
    )

    files_ok = True
    for filename in (
        "__init__.py",
        "metaclaw_overlay.py",
        "metaclaw_tray.ps1",
        "overlay_control.mjs",
        "start_overlay.py",
    ):
        exists = (root / filename).is_file()
        files_ok = files_ok and exists
        checks.append(
            {
                "id": f"file.{filename}",
                "status": "pass" if exists else "fail",
                "detail": filename,
            }
        )

    tkinter_ok = has_module("tkinter")
    checks.append(
        {
            "id": "dependency.tkinter",
            "status": "pass" if tkinter_ok else "fail",
            "detail": "python-module",
        }
    )

    powershell_ok = bool(find_executable("powershell.exe") or find_executable("pwsh.exe"))
    checks.append(
        {
            "id": "dependency.powershell",
            "status": "pass" if powershell_ok else "fail",
            "detail": "powershell.exe-or-pwsh.exe",
        }
    )

    configuration_ok, configuration_detail = _configured_overlay_port(env)
    checks.append(
        {
            "id": "configuration.overlay-port",
            "status": "pass" if configuration_ok else "fail",
            "detail": configuration_detail,
        }
    )

    if not platform_ok:
        exit_code = PreflightExitCode.UNSUPPORTED_PLATFORM
    elif not files_ok:
        exit_code = PreflightExitCode.REQUIRED_FILE_MISSING
    elif not (tkinter_ok and powershell_ok):
        exit_code = PreflightExitCode.REQUIRED_DEPENDENCY_MISSING
    elif not configuration_ok:
        exit_code = PreflightExitCode.INVALID_CONFIGURATION
    else:
        exit_code = PreflightExitCode.READY

    return {
        "schema": PREFLIGHT_SCHEMA,
        "status": "ready" if exit_code == PreflightExitCode.READY else "blocked",
        "exit_code": int(exit_code),
        "checks": checks,
    }


def render_preflight(report: Mapping[str, Any]) -> str:
    """Render a stable YAML representation suitable for scripts and logs."""

    return _yaml_codec().dumps(report, sort_keys=True)


def _launch_overlay() -> None:
    # This compatibility entrypoint is invoked as a file by the TypeScript
    # control plane, so the existing package-root insertion remains necessary.
    package_root = str(Path(__file__).resolve().parent.parent)
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    from overlay.metaclaw_overlay import MetaClawOverlay

    app = MetaClawOverlay()
    app.run()


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight",
        "--status",
        dest="preflight",
        action="store_true",
        help="print deterministic YAML readiness status without starting the overlay",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    if args.preflight:
        report = collect_preflight()
        print(render_preflight(report))
        return int(report["exit_code"])

    _launch_overlay()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
