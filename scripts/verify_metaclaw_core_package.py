"""Build and inspect ``metaclaw-core`` from an isolated source snapshot.

The verification is local-only: pip receives ``--no-index``, build isolation is
disabled, and the wheel is imported directly without installation. Temporary
files live under the repository's ``tmp/`` directory and are removed on exit.
"""

from __future__ import annotations

import argparse
import hashlib
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Sequence
import zipfile


REPORT_SCHEMA = "metaclaw.core-package-verification/1.0"
MAX_WHEEL_BYTES = 8 * 1024 * 1024
MAX_ARCHIVE_FILES = 256
MAX_UNCOMPRESSED_BYTES = 16 * 1024 * 1024

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = REPOSITORY_ROOT / "python"
PACKAGE_ROOT = SOURCE_ROOT / "metaclaw_core"
PYPROJECT_PATH = SOURCE_ROOT / "pyproject.toml"
TMP_ROOT = REPOSITORY_ROOT / "tmp"


class PackageVerificationError(RuntimeError):
    """Bounded local package verification failure."""


def _copy_source_snapshot(target: Path) -> set[str]:
    shutil.copy2(PYPROJECT_PATH, target / "pyproject.toml")
    destination = target / "metaclaw_core"
    shutil.copytree(
        PACKAGE_ROOT,
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"),
    )
    expected = {
        path.relative_to(target).as_posix()
        for path in destination.rglob("*.py")
        if path.is_file()
    }
    expected.add("metaclaw_core/py.typed")
    return expected


def _bounded_process(command: Sequence[str], *, cwd: Path, timeout: int = 120) -> str:
    environment = os.environ.copy()
    environment.update(
        {
            "PIP_NO_INDEX": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONHASHSEED": "0",
            "SOURCE_DATE_EPOCH": "1704067200",
        }
    )
    completed = subprocess.run(
        list(command),
        cwd=cwd,
        env=environment,
        check=False,
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = (completed.stdout + completed.stderr)[-32_768:]
    if completed.returncode != 0:
        raise PackageVerificationError(
            f"subprocess failed with exit {completed.returncode}: {output}"
        )
    return output


def _inspect_wheel(wheel_path: Path, expected_sources: set[str]) -> dict[str, Any]:
    wheel_bytes = wheel_path.read_bytes()
    if len(wheel_bytes) > MAX_WHEEL_BYTES:
        raise PackageVerificationError(f"wheel exceeds {MAX_WHEEL_BYTES} bytes")
    try:
        with zipfile.ZipFile(wheel_path) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_FILES:
                raise PackageVerificationError(
                    f"wheel contains more than {MAX_ARCHIVE_FILES} archive members"
                )
            names: list[str] = []
            total_size = 0
            for member in members:
                pure = PurePosixPath(member.filename)
                if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
                    raise PackageVerificationError(
                        f"wheel contains unsafe member path: {member.filename!r}"
                    )
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise PackageVerificationError(
                        f"wheel contains a symbolic link: {member.filename!r}"
                    )
                total_size += member.file_size
                if total_size > MAX_UNCOMPRESSED_BYTES:
                    raise PackageVerificationError(
                        f"wheel expands beyond {MAX_UNCOMPRESSED_BYTES} bytes"
                    )
                names.append(member.filename)
    except zipfile.BadZipFile as exc:
        raise PackageVerificationError(f"wheel is not a valid ZIP archive: {exc}") from exc

    if len(names) != len(set(name.casefold() for name in names)):
        raise PackageVerificationError("wheel contains duplicate or case-colliding member names")
    name_set = set(names)
    missing = sorted(expected_sources - name_set)
    if missing:
        raise PackageVerificationError(f"wheel is missing package sources: {missing}")
    forbidden = sorted(
        name for name in names if "/tests/" in f"/{name}" or "__pycache__" in name
    )
    if forbidden:
        raise PackageVerificationError(f"wheel contains forbidden test/cache files: {forbidden}")
    dist_info = sorted(name for name in names if ".dist-info/" in name)
    if not dist_info:
        raise PackageVerificationError("wheel contains no distribution metadata")
    return {
        "wheel_bytes": len(wheel_bytes),
        "wheel_sha256": hashlib.sha256(wheel_bytes).hexdigest(),
        "archive_files": len(names),
        "uncompressed_bytes": total_size,
        "package_source_files": len(expected_sources),
    }


def verify_package() -> dict[str, Any]:
    """Build, inspect, and import the package without installing it."""

    if not PYPROJECT_PATH.is_file() or not PACKAGE_ROOT.is_dir():
        raise PackageVerificationError("metaclaw-core package source is incomplete")
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="metaclaw-core-package-", dir=TMP_ROOT) as raw_temp:
        temp_root = Path(raw_temp).resolve()
        if TMP_ROOT.resolve() not in temp_root.parents:
            raise PackageVerificationError("temporary package root escaped repository tmp")
        builds: list[tuple[Path, dict[str, Any]]] = []
        for attempt in (1, 2):
            snapshot = temp_root / f"source-{attempt}"
            wheel_dir = temp_root / f"wheel-{attempt}"
            snapshot.mkdir()
            wheel_dir.mkdir()
            expected_sources = _copy_source_snapshot(snapshot)
            _bounded_process(
                (
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-index",
                    "--no-deps",
                    "--no-build-isolation",
                    "--disable-pip-version-check",
                    "--wheel-dir",
                    str(wheel_dir),
                    str(snapshot),
                ),
                cwd=temp_root,
            )
            wheels = sorted(wheel_dir.glob("*.whl"))
            if len(wheels) != 1:
                raise PackageVerificationError(
                    f"expected one wheel in build {attempt}, found {len(wheels)}"
                )
            builds.append((wheels[0], _inspect_wheel(wheels[0], expected_sources)))
        wheel, wheel_report = builds[0]
        if builds[1][1]["wheel_sha256"] != wheel_report["wheel_sha256"]:
            raise PackageVerificationError("two isolated package builds produced different wheels")
        import_code = (
            "import sys;sys.path.insert(0,sys.argv[1]);"
            "from metaclaw_core.aedt_edit import recipe_ids;"
            "from metaclaw_core.yaml_io import dumps;"
            "print(dumps({'recipes':list(recipe_ids())},sort_keys=True))"
        )
        import_output = _bounded_process(
            (sys.executable, "-I", "-c", import_code, str(wheel)),
            cwd=temp_root,
            timeout=30,
        )
        try:
            imported = loads(import_output)
        except (IndexError, YamlError) as exc:
            raise PackageVerificationError("isolated wheel import returned invalid YAML") from exc
        if imported != {"recipes": ["polar_srr_flowform"]}:
            raise PackageVerificationError(f"unexpected packaged recipe surface: {imported}")

    return {
        "schema": REPORT_SCHEMA,
        "valid": True,
        "distribution": "metaclaw-core",
        "version": "0.0.1",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        **wheel_report,
        "isolated_import": {"accepted": True, "recipes": imported["recipes"]},
        "claims": {
            "package_build_verified": True,
            "wheel_inventory_verified": True,
            "reproducible_wheel_verified": True,
            "isolated_import_verified": True,
            "aedt_launched": False,
            "solver_execution_verified": False,
            "native_openability_verified": False,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretty", action="store_true", help="compatibility option; YAML is always readable")
    args = parser.parse_args(argv)
    try:
        report = verify_package()
        print(dumps(report, sort_keys=True), end="")
        return 0
    except (OSError, PackageVerificationError, subprocess.TimeoutExpired) as exc:
        print(
            dumps(
                {
                    "schema": REPORT_SCHEMA,
                    "valid": False,
                    "error": {"code": "package_verification_failed", "message": str(exc)},
                },
                sort_keys=True,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
