#!/usr/bin/env python3
"""Build and verify MetaClaw's Windows/CPython 3.11 dependency evidence.

The compiler asks pip's resolver for one wheel-only Windows environment, then
turns the resolver report into a fully pinned, SHA-256-locked requirements file
and a deterministic CycloneDX 1.5 SBOM. It never derives a lock by freezing the
developer machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json as external_json  # CycloneDX/pip/npm required interchange.
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote, urlparse


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REQUIREMENTS = REPO_ROOT / "python" / "simulation" / "requirements.txt"
DEFAULT_LOCK = REPO_ROOT / "python" / "simulation" / "locks" / "requirements-win-py311.lock"
DEFAULT_SBOM = REPO_ROOT / "python" / "simulation" / "locks" / "metaclaw-python-win-py311.cdx.json"
TARGET_PLATFORM = "win_amd64"
TARGET_PYTHON = "3.11"
TARGET_IMPLEMENTATION = "cp"
TARGET_ABI = "cp311"
TARGET_DESCRIPTION = "Windows AMD64 / CPython 3.11 / binary wheels only"
LOCK_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s]+) "
    r"--hash=sha256:(?P<hash>[0-9a-f]{64})$"
)
INPUT_HASH_RE = re.compile(r"^# Input-SHA256: (?P<path>.+) (?P<hash>[0-9a-f]{64})$")


class SupplyChainError(RuntimeError):
    """Raised when dependency evidence cannot be produced safely."""


def _normalize_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(value, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _require_windows_python_311() -> None:
    if platform.system() != "Windows":
        raise SupplyChainError(
            "Lock compilation is fail-closed to a Windows host because pip evaluates "
            "environment markers using the host environment."
        )
    if sys.version_info[:2] != (3, 11):
        raise SupplyChainError(f"CPython 3.11 is required; found {platform.python_version()}.")
    machine = platform.machine().lower()
    if machine not in {"amd64", "x86_64"}:
        raise SupplyChainError(f"Windows AMD64 is required; found {platform.machine()!r}.")


def _repository_file(path: Path) -> Path:
    resolved = (REPO_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise SupplyChainError(f"Input must be inside the repository: {resolved}") from exc
    if not resolved.is_file():
        raise SupplyChainError(f"Input file does not exist: {resolved}")
    return resolved


def _relative_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def _requirements_evidence(requirements: Sequence[Path]) -> list[tuple[str, str]]:
    return [(_relative_path(path), _sha256_file(path)) for path in requirements]


def _validate_report_environment(report: Mapping[str, Any]) -> None:
    environment = report.get("environment")
    if not isinstance(environment, Mapping):
        raise SupplyChainError("pip report is missing its environment block.")
    if str(environment.get("sys_platform", "")).lower() != "win32":
        raise SupplyChainError("pip report was not resolved on Windows.")
    if str(environment.get("python_version", "")) != TARGET_PYTHON:
        raise SupplyChainError("pip report was not resolved with CPython 3.11.")
    if str(environment.get("implementation_name", "")).lower() != "cpython":
        raise SupplyChainError("pip report was not resolved with CPython.")
    if str(environment.get("platform_machine", "")).lower() not in {"amd64", "x86_64"}:
        raise SupplyChainError("pip report was not resolved on Windows AMD64.")


def _packages_from_report(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    _validate_report_environment(report)
    installs = report.get("install")
    if not isinstance(installs, list) or not installs:
        raise SupplyChainError("pip report contains no resolved distributions.")

    packages: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in installs:
        if not isinstance(entry, Mapping):
            raise SupplyChainError("pip report contains a malformed install entry.")
        metadata = entry.get("metadata")
        download = entry.get("download_info")
        if not isinstance(metadata, Mapping) or not isinstance(download, Mapping):
            raise SupplyChainError("pip report entry is missing metadata or download evidence.")

        display_name = str(metadata.get("name", "")).strip()
        version = str(metadata.get("version", "")).strip()
        if not display_name or not version or any(character.isspace() for character in version):
            raise SupplyChainError("pip report contains an invalid package name or version.")
        name = _normalize_name(display_name)
        if name in seen:
            raise SupplyChainError(f"pip report resolves {name!r} more than once.")
        seen.add(name)

        if entry.get("is_yanked"):
            raise SupplyChainError(f"Refusing to lock yanked distribution {name}=={version}.")
        url = str(download.get("url", ""))
        scheme = urlparse(url).scheme.lower()
        if scheme != "https":
            raise SupplyChainError(f"Refusing non-HTTPS distribution for {name}=={version}.")
        archive = download.get("archive_info")
        hashes = archive.get("hashes") if isinstance(archive, Mapping) else None
        sha256 = str(hashes.get("sha256", "")).lower() if isinstance(hashes, Mapping) else ""
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise SupplyChainError(f"Missing SHA-256 archive evidence for {name}=={version}.")

        packages.append(
            {
                "name": name,
                "display_name": display_name,
                "version": version,
                "sha256": sha256,
                "requested": bool(entry.get("requested")),
                "requested_extras": sorted(str(value) for value in entry.get("requested_extras", []) or []),
                "metadata": dict(metadata),
            }
        )
    return sorted(packages, key=lambda item: item["name"])


def _render_lock(packages: Sequence[Mapping[str, Any]], evidence: Sequence[tuple[str, str]]) -> str:
    lines = [
        "# Generated by scripts/python_supply_chain.py. Do not edit by hand.",
        f"# Target: {TARGET_DESCRIPTION}",
    ]
    lines.extend(f"# Input-SHA256: {path} {digest}" for path, digest in evidence)
    lines.extend(
        [
            "# Regenerate: python scripts/python_supply_chain.py compile",
            "--require-hashes",
            "--only-binary=:all:",
            "",
        ]
    )
    lines.extend(
        f"{package['name']}=={package['version']} --hash=sha256:{package['sha256']}"
        for package in packages
    )
    return "\n".join(lines) + "\n"


def _requirement_parser() -> tuple[Any, Any]:
    try:
        from packaging.markers import default_environment
        from packaging.requirements import Requirement
    except ImportError:
        try:
            from pip._vendor.packaging.markers import default_environment  # type: ignore
            from pip._vendor.packaging.requirements import Requirement  # type: ignore
        except ImportError as exc:  # pragma: no cover - pip always vendors packaging
            raise SupplyChainError("The pip packaging parser is unavailable.") from exc
    return Requirement, default_environment


def _active_dependency_names(package: Mapping[str, Any], available: set[str]) -> list[str]:
    Requirement, default_environment = _requirement_parser()
    target_environment = default_environment()
    target_environment.update(
        {
            "implementation_name": "cpython",
            "os_name": "nt",
            "platform_machine": "AMD64",
            "platform_python_implementation": "CPython",
            "platform_system": "Windows",
            "python_full_version": "3.11.7",
            "python_version": TARGET_PYTHON,
            "sys_platform": "win32",
        }
    )
    active_extras = [""] + list(package.get("requested_extras", []))
    dependencies: set[str] = set()
    for raw_requirement in package.get("metadata", {}).get("requires_dist", []) or []:
        try:
            requirement = Requirement(str(raw_requirement))
        except Exception as exc:
            raise SupplyChainError(
                f"Cannot parse dependency metadata for {package['name']}: {raw_requirement!r}"
            ) from exc
        if requirement.marker is not None:
            applies = any(
                requirement.marker.evaluate({**target_environment, "extra": extra})
                for extra in active_extras
            )
            if not applies:
                continue
        dependency = _normalize_name(requirement.name)
        if dependency in available:
            dependencies.add(dependency)
    return sorted(dependencies)


def _purl(name: str, version: str) -> str:
    return f"pkg:pypi/{quote(name, safe='.-_~')}@{quote(version, safe='.-_~')}"


def _license_payload(metadata: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    expression = str(metadata.get("license_expression", "")).strip()
    if expression and len(expression) <= 256:
        return [{"expression": expression}]
    license_name = " ".join(str(metadata.get("license", "")).split())
    if license_name and len(license_name) <= 256 and "\n" not in license_name:
        return [{"license": {"name": license_name}}]
    return None


def _application_version() -> str:
    package_json = external_json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    return str(package_json.get("version") or "0.0.0")


def _render_sbom(
    packages: Sequence[Mapping[str, Any]],
    evidence: Sequence[tuple[str, str]],
    lock_sha256: str,
) -> str:
    available = {str(package["name"]) for package in packages}
    root_ref = f"pkg:generic/metaclaw@{quote(_application_version(), safe='.-_~')}"
    components: list[dict[str, Any]] = []
    dependencies: list[dict[str, Any]] = []
    requested_refs: list[str] = []

    for package in packages:
        reference = _purl(str(package["name"]), str(package["version"]))
        component: dict[str, Any] = {
            "type": "library",
            "bom-ref": reference,
            "name": package["display_name"],
            "version": package["version"],
            "hashes": [{"alg": "SHA-256", "content": package["sha256"]}],
            "purl": reference,
        }
        summary = " ".join(str(package.get("metadata", {}).get("summary", "")).split())
        if summary:
            component["description"] = summary[:1024]
        licenses = _license_payload(package.get("metadata", {}))
        if licenses:
            component["licenses"] = licenses
        components.append(component)

        dependency_refs = [
            _purl(name, next(str(item["version"]) for item in packages if item["name"] == name))
            for name in _active_dependency_names(package, available)
        ]
        dependencies.append({"ref": reference, "dependsOn": dependency_refs})
        if package.get("requested"):
            requested_refs.append(reference)

    properties = [
        {"name": "metaclaw:target", "value": TARGET_DESCRIPTION},
        {"name": "metaclaw:lock:sha256", "value": lock_sha256},
    ]
    properties.extend(
        {"name": f"metaclaw:input:{path}:sha256", "value": digest}
        for path, digest in evidence
    )
    dependencies.insert(0, {"ref": root_ref, "dependsOn": sorted(requested_refs)})
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "bom-ref": root_ref,
                "name": "MetaClaw",
                "version": _application_version(),
                "properties": properties,
            }
        },
        "components": components,
        "dependencies": dependencies,
    }
    return external_json.dumps(sbom, indent=2, ensure_ascii=False) + "\n"


def render_report(report_path: Path, requirements: Sequence[Path], lock_path: Path, sbom_path: Path) -> None:
    _require_windows_python_311()
    report = external_json.loads(_repository_file(report_path).read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise SupplyChainError("pip report must be a JSON object.")
    packages = _packages_from_report(report)
    evidence = _requirements_evidence(requirements)
    lock_text = _render_lock(packages, evidence)
    sbom_text = _render_sbom(packages, evidence, _sha256_text(lock_text))
    _atomic_write_text(lock_path, lock_text)
    _atomic_write_text(sbom_path, sbom_text)


def _pip_target_arguments() -> list[str]:
    return [
        "--platform",
        TARGET_PLATFORM,
        "--python-version",
        TARGET_PYTHON,
        "--implementation",
        TARGET_IMPLEMENTATION,
        "--abi",
        TARGET_ABI,
    ]


def compile_lock(requirements: Sequence[Path], lock_path: Path, sbom_path: Path) -> None:
    _require_windows_python_311()
    scratch = REPO_ROOT / "tmp" / "python-supply-chain"
    scratch.mkdir(parents=True, exist_ok=True)
    descriptor, report_name = tempfile.mkstemp(prefix="pip-report-", suffix=".json", dir=scratch)
    os.close(descriptor)
    report_path = Path(report_name)
    report_path.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--dry-run",
        "--ignore-installed",
        "--only-binary=:all:",
        *_pip_target_arguments(),
        "--report",
        str(report_path),
    ]
    for requirement in requirements:
        command.extend(["-r", str(requirement)])
    try:
        completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
        if completed.returncode != 0:
            raise SupplyChainError(f"pip resolver failed with exit code {completed.returncode}.")
        render_report(report_path, requirements, lock_path, sbom_path)
    finally:
        report_path.unlink(missing_ok=True)


def _parse_lock(lock_path: Path) -> tuple[list[dict[str, str]], list[tuple[str, str]], str]:
    lock_text = lock_path.read_text(encoding="utf-8")
    packages: list[dict[str, str]] = []
    evidence: list[tuple[str, str]] = []
    options: set[str] = set()
    target_found = False
    for line_number, raw_line in enumerate(lock_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line == f"# Target: {TARGET_DESCRIPTION}":
            target_found = True
        input_match = INPUT_HASH_RE.fullmatch(line)
        if input_match:
            evidence.append((input_match.group("path"), input_match.group("hash")))
            continue
        if line.startswith("#"):
            continue
        if line.startswith("--"):
            options.add(line)
            continue
        match = LOCK_LINE_RE.fullmatch(line)
        if not match:
            raise SupplyChainError(f"Malformed lock entry at line {line_number}: {line!r}")
        package = match.groupdict()
        package["name"] = _normalize_name(package["name"])
        packages.append(package)

    if not target_found:
        raise SupplyChainError("Lock target header is missing or incorrect.")
    required_options = {"--require-hashes", "--only-binary=:all:"}
    extra_options = options - required_options
    allowed_torch_indexes = {
        "--extra-index-url https://download.pytorch.org/whl/cu126",
        "--extra-index-url https://download.pytorch.org/whl/cu128",
        "--extra-index-url https://download.pytorch.org/whl/cu130",
    }
    if not required_options.issubset(options) or len(extra_options) > 1 or not extra_options.issubset(allowed_torch_indexes):
        raise SupplyChainError("Lock must enforce --require-hashes and --only-binary=:all:.")
    if not packages:
        raise SupplyChainError("Lock contains no packages.")
    names = [package["name"] for package in packages]
    if names != sorted(names) or len(names) != len(set(names)):
        raise SupplyChainError("Lock package names must be unique and sorted.")
    if not evidence:
        raise SupplyChainError("Lock contains no source-requirements hashes.")
    return packages, evidence, lock_text


def verify(lock_path: Path, sbom_path: Path, *, resolve: bool) -> None:
    _require_windows_python_311()
    lock_path = _repository_file(lock_path)
    sbom_path = _repository_file(sbom_path)
    packages, evidence, lock_text = _parse_lock(lock_path)

    for relative_path, expected_hash in evidence:
        source = _repository_file(Path(relative_path))
        actual_hash = _sha256_file(source)
        if actual_hash != expected_hash:
            raise SupplyChainError(f"Requirements drift detected: {relative_path}")

    sbom = external_json.loads(sbom_path.read_text(encoding="utf-8"))
    if not isinstance(sbom, Mapping):
        raise SupplyChainError("SBOM must be a JSON object.")
    if sbom.get("bomFormat") != "CycloneDX" or sbom.get("specVersion") != "1.5":
        raise SupplyChainError("SBOM must use CycloneDX 1.5.")
    metadata = sbom.get("metadata")
    application = metadata.get("component") if isinstance(metadata, Mapping) else None
    if not isinstance(application, Mapping) or application.get("name") != "MetaClaw":
        raise SupplyChainError("SBOM application component is missing.")
    properties = {
        str(item.get("name")): str(item.get("value"))
        for item in application.get("properties", [])
        if isinstance(item, Mapping)
    }
    if properties.get("metaclaw:lock:sha256") != _sha256_text(lock_text):
        raise SupplyChainError("SBOM is not bound to the current lock file.")

    lock_components = {(package["name"], package["version"], package["hash"]) for package in packages}
    sbom_components: set[tuple[str, str, str]] = set()
    known_refs = {str(application.get("bom-ref"))}
    for component in sbom.get("components", []) or []:
        if not isinstance(component, Mapping):
            raise SupplyChainError("SBOM contains a malformed component.")
        hashes = component.get("hashes", [])
        sha256_values = [
            str(item.get("content", "")).lower()
            for item in hashes
            if isinstance(item, Mapping) and item.get("alg") == "SHA-256"
        ]
        if len(sha256_values) != 1 or not re.fullmatch(r"[0-9a-f]{64}", sha256_values[0]):
            raise SupplyChainError(f"SBOM component {component.get('name')!r} lacks one SHA-256 hash.")
        sbom_components.add(
            (_normalize_name(str(component.get("name", ""))), str(component.get("version", "")), sha256_values[0])
        )
        known_refs.add(str(component.get("bom-ref")))
    if sbom_components != lock_components:
        raise SupplyChainError("SBOM component inventory does not match the lock file.")

    dependency_refs: set[str] = set()
    for dependency in sbom.get("dependencies", []) or []:
        if not isinstance(dependency, Mapping):
            raise SupplyChainError("SBOM contains a malformed dependency relationship.")
        dependency_refs.add(str(dependency.get("ref")))
        if any(str(value) not in known_refs for value in dependency.get("dependsOn", []) or []):
            raise SupplyChainError("SBOM dependency graph references an unknown component.")
    if dependency_refs != known_refs:
        raise SupplyChainError("SBOM dependency graph does not cover every component.")

    if resolve:
        scratch = REPO_ROOT / "tmp" / "python-supply-chain"
        scratch.mkdir(parents=True, exist_ok=True)
        descriptor, report_name = tempfile.mkstemp(prefix="verify-report-", suffix=".json", dir=scratch)
        os.close(descriptor)
        report_path = Path(report_name)
        report_path.unlink(missing_ok=True)
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--dry-run",
            "--ignore-installed",
            "--only-binary=:all:",
            *_pip_target_arguments(),
            "--report",
            str(report_path),
            "-r",
            str(lock_path),
        ]
        try:
            completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
            if completed.returncode != 0:
                raise SupplyChainError(f"Hash-locked resolver verification failed ({completed.returncode}).")
        finally:
            report_path.unlink(missing_ok=True)


def _requirements_from_args(values: Iterable[Path]) -> list[Path]:
    paths = list(values) or [DEFAULT_REQUIREMENTS]
    return [_repository_file(path) for path in paths]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("compile", "render"):
        child = subparsers.add_parser(command)
        child.add_argument("--requirements", action="append", type=Path, default=[])
        child.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
        child.add_argument("--sbom", type=Path, default=DEFAULT_SBOM)
        if command == "render":
            child.add_argument("--report", type=Path, required=True)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    verify_parser.add_argument("--sbom", type=Path, default=DEFAULT_SBOM)
    verify_parser.add_argument(
        "--resolve",
        action="store_true",
        help="Also ask pip to re-resolve every pinned wheel and verify archive hashes.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "compile":
            requirements = _requirements_from_args(args.requirements)
            compile_lock(requirements, args.lock.resolve(), args.sbom.resolve())
            print(f"Wrote {args.lock.resolve()}")
            print(f"Wrote {args.sbom.resolve()}")
        elif args.command == "render":
            requirements = _requirements_from_args(args.requirements)
            render_report(args.report, requirements, args.lock.resolve(), args.sbom.resolve())
            print(f"Wrote {args.lock.resolve()}")
            print(f"Wrote {args.sbom.resolve()}")
        else:
            verify(args.lock, args.sbom, resolve=args.resolve)
            print("Python lock and CycloneDX SBOM verification passed.")
    except (OSError, ValueError, external_json.JSONDecodeError, SupplyChainError) as exc:
        print(f"python_supply_chain: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
