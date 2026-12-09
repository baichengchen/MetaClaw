"""Generate and verify a package-metadata-derived source path manifest.

The current contract is intentionally scoped to the standalone
``metaclaw-core`` distribution declared by ``python/pyproject.toml``.  It
interprets the reviewed setuptools package-discovery fields without importing
project code, building a wheel, installing dependencies, or launching a
solver.  The committed manifest therefore proves only static source selection
and console-entrypoint resolution.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import copy
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
import tomllib
from typing import Any, Mapping, Sequence


SCHEMA = "metaclaw.package-source-path-manifest/2.0"
GENERATOR_PATH = "scripts/package_path_manifest.py"
SCHEMA_PATH = "scripts/package-path-manifest.schema.yaml"
METADATA_PATH = "python/pyproject.toml"
DEFAULT_MANIFEST_PATH = "scripts/metaclaw-core-package-paths.yaml"

MAX_METADATA_BYTES = 256 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_DIRECTORIES = 512
MAX_PACKAGES = 128
MAX_PATHS = 512
MAX_PATH_BYTES = 4 * 1024 * 1024
MAX_TOTAL_SOURCE_BYTES = 16 * 1024 * 1024
MAX_PATTERN_COUNT = 64
MAX_PATH_DEPTH = 20

_PACKAGE_PATTERN = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.(?:[A-Za-z_][A-Za-z0-9_]*|\*))*$"
)
_PACKAGE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SCRIPT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ENTRYPOINT = re.compile(
    r"^(?P<module>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*):"
    r"(?P<callable>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)$"
)

CLAIM_LIMITS = (
    "The manifest verifies static package metadata, selected source paths, and console-script module resolution only.",
    "The inventory digest commits source paths, roles, archive mappings, and recorded byte counts; it does not hash or attest source contents.",
    "It does not build or inspect a wheel, install the package, import project modules, or attest publishability.",
    "It does not launch AEDT or any solver and provides no runtime, convergence, or scientific-result evidence.",
)

CLAIMS = {
    "console_script_modules_resolved": True,
    "package_source_selection_verified": True,
    "package_imported": False,
    "solver_launched": False,
    "wheel_built": False,
    "wheel_contents_verified": False,
}


class PackagePathManifestError(RuntimeError):
    """A deterministic package path manifest contract failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _is_link_or_reparse(path: Path) -> bool:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise PackagePathManifestError("unreadable_path", f"Cannot inspect {path}: {exc}") from exc
    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return stat.S_ISLNK(metadata.st_mode) or bool(attributes & reparse_flag)


def _require_regular_file(path: Path, *, label: str, max_bytes: int) -> os.stat_result:
    if _is_link_or_reparse(path):
        raise PackagePathManifestError("linked_path", f"{label} must not be a link or reparse point: {path}")
    try:
        metadata = path.stat()
    except OSError as exc:
        raise PackagePathManifestError("unreadable_path", f"Cannot inspect {label}: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise PackagePathManifestError("invalid_path", f"{label} must be a regular file: {path}")
    if metadata.st_size < 1 or metadata.st_size > max_bytes:
        raise PackagePathManifestError(
            "invalid_size", f"{label} must be 1-{max_bytes} bytes: {path}"
        )
    return metadata


def _read_bytes(path: Path, *, label: str, max_bytes: int) -> bytes:
    metadata = _require_regular_file(path, label=label, max_bytes=max_bytes)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise PackagePathManifestError("unreadable_path", f"Cannot read {label}: {path}") from exc
    if len(payload) != metadata.st_size:
        raise PackagePathManifestError("unstable_path", f"{label} changed while it was read: {path}")
    return payload


def _portable_relative(value: object, *, label: str, allow_dot: bool = False) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise PackagePathManifestError("invalid_metadata", f"{label} must be a portable relative path")
    if allow_dot and value == ".":
        return value
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise PackagePathManifestError("path_escape", f"{label} escapes or does not normalize: {value!r}")
    if len(pure.parts) > MAX_PATH_DEPTH:
        raise PackagePathManifestError("path_limit", f"{label} exceeds the path-depth limit")
    return pure.as_posix()


def _contained(root: Path, relative: str, *, label: str) -> Path:
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    try:
        resolved_root = root.resolve(strict=True)
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise PackagePathManifestError("unreadable_path", f"Cannot resolve {label}: {relative}") from exc
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise PackagePathManifestError("path_escape", f"{label} escapes its source root: {relative}")
    return candidate


def _mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise PackagePathManifestError("invalid_metadata", f"{label} must be an object")
    return value


def _string(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise PackagePathManifestError("invalid_metadata", f"{label} must be a bounded non-empty string")
    return value


def _string_list(value: object, *, label: str, patterns: bool = False) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or len(value) > MAX_PATTERN_COUNT
        or not all(isinstance(item, str) for item in value)
    ):
        raise PackagePathManifestError("invalid_metadata", f"{label} must be a bounded non-empty string list")
    items = list(value)
    if len(items) != len(set(item.casefold() for item in items)):
        raise PackagePathManifestError("invalid_metadata", f"{label} contains duplicates")
    if patterns and any(not _PACKAGE_PATTERN.fullmatch(item) for item in items):
        raise PackagePathManifestError("invalid_metadata", f"{label} contains an unsupported package pattern")
    return items


def _parse_metadata(repository_root: Path) -> tuple[dict[str, Any], bytes]:
    metadata_file = _contained(repository_root, METADATA_PATH, label="package metadata")
    payload = _read_bytes(metadata_file, label="package metadata", max_bytes=MAX_METADATA_BYTES)
    try:
        document = tomllib.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise PackagePathManifestError("invalid_metadata", f"Package metadata is invalid UTF-8 TOML: {exc}") from exc

    project = _mapping(document.get("project"), label="project")
    build_system = _mapping(document.get("build-system"), label="build-system")
    tool = _mapping(document.get("tool"), label="tool")
    setuptools = _mapping(tool.get("setuptools"), label="tool.setuptools")
    packages = _mapping(setuptools.get("packages"), label="tool.setuptools.packages")
    finder = _mapping(packages.get("find"), label="tool.setuptools.packages.find")

    if build_system.get("build-backend") != "setuptools.build_meta":
        raise PackagePathManifestError(
            "unsupported_backend", "Only the reviewed setuptools.build_meta backend is supported"
        )
    include_package_data = setuptools.get("include-package-data")
    if include_package_data is not False:
        raise PackagePathManifestError(
            "unsupported_selection", "tool.setuptools.include-package-data must be false"
        )

    where = _string_list(finder.get("where"), label="packages.find.where")
    normalized_where = [
        _portable_relative(item, label="packages.find.where", allow_dot=True) for item in where
    ]
    include = _string_list(finder.get("include"), label="packages.find.include", patterns=True)
    exclude = _string_list(finder.get("exclude"), label="packages.find.exclude", patterns=True)

    readme_raw = project.get("readme")
    readme = _mapping(readme_raw, label="project.readme")
    if set(readme) != {"file", "content-type"}:
        raise PackagePathManifestError(
            "invalid_metadata", "project.readme must contain exactly file and content-type"
        )
    readme_path = _portable_relative(readme.get("file"), label="project.readme.file")
    _string(readme.get("content-type"), label="project.readme.content-type")

    scripts = project.get("scripts", {})
    script_map = _mapping(scripts, label="project.scripts")
    if len(script_map) > 64:
        raise PackagePathManifestError("metadata_limit", "project.scripts exceeds 64 entries")

    package_data_raw = setuptools.get("package-data", {})
    package_data = _mapping(package_data_raw, label="tool.setuptools.package-data")
    if len(package_data) > MAX_PACKAGES:
        raise PackagePathManifestError("metadata_limit", "tool.setuptools.package-data is too large")

    normalized = {
        "distribution": {
            "name": _string(project.get("name"), label="project.name"),
            "requires_python": _string(project.get("requires-python"), label="project.requires-python"),
            "version": _string(project.get("version"), label="project.version"),
        },
        "readme": readme_path,
        "scripts": dict(script_map),
        "selection": {
            "exclude": exclude,
            "include": include,
            "include_package_data": include_package_data,
            "package_data": dict(package_data),
            "where": normalized_where,
        },
    }
    return normalized, payload


def _matches_package(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _directory_children(path: Path) -> list[Path]:
    try:
        entries = sorted(os.scandir(path), key=lambda item: item.name.casefold())
    except OSError as exc:
        raise PackagePathManifestError("unreadable_path", f"Cannot scan package directory: {path}") from exc
    children: list[Path] = []
    for entry in entries:
        child = Path(entry.path)
        if entry.is_symlink() or _is_link_or_reparse(child):
            raise PackagePathManifestError(
                "linked_path", f"Package discovery refuses links and reparse points: {child}"
            )
        if entry.is_dir(follow_symlinks=False):
            if entry.name not in {"__pycache__"} and not entry.name.startswith("."):
                children.append(child)
    return children


def _discover_packages(source_root: Path, selection: Mapping[str, Any]) -> dict[str, Path]:
    include = list(selection["include"])
    exclude = list(selection["exclude"])
    where_values = list(selection["where"])
    roots = sorted({pattern.split(".", 1)[0] for pattern in include}, key=str.casefold)
    if not roots or any(not _PACKAGE_NAME.fullmatch(root) for root in roots):
        raise PackagePathManifestError(
            "unsupported_selection", "Every include pattern must start with a literal top-level package"
        )

    discovered: dict[str, Path] = {}
    directory_count = 0
    for where in where_values:
        search_root = source_root if where == "." else _contained(source_root, where, label="package search root")
        for package_root_name in roots:
            package_root = search_root / package_root_name
            if not package_root.exists():
                raise PackagePathManifestError(
                    "missing_package", f"Included top-level package is missing: {package_root_name}"
                )
            if _is_link_or_reparse(package_root) or not package_root.is_dir():
                raise PackagePathManifestError(
                    "invalid_package", f"Included package root must be a regular directory: {package_root}"
                )
            pending = [package_root]
            while pending:
                directory = pending.pop(0)
                directory_count += 1
                if directory_count > MAX_DIRECTORIES:
                    raise PackagePathManifestError(
                        "scan_limit", f"Package discovery exceeds {MAX_DIRECTORIES} directories"
                    )
                relative = directory.relative_to(search_root)
                package_name = ".".join(relative.parts)
                init_path = directory / "__init__.py"
                if init_path.exists():
                    _require_regular_file(init_path, label=f"{package_name} package marker", max_bytes=MAX_PATH_BYTES)
                    if _matches_package(package_name, include) and not _matches_package(package_name, exclude):
                        prior = discovered.get(package_name)
                        if prior is not None and prior.resolve() != directory.resolve():
                            raise PackagePathManifestError(
                                "ambiguous_package", f"Package is discovered from more than one root: {package_name}"
                            )
                        discovered[package_name] = directory
                pending.extend(_directory_children(directory))

    if not discovered:
        raise PackagePathManifestError("missing_package", "Package metadata selected no packages")
    if len(discovered) > MAX_PACKAGES:
        raise PackagePathManifestError("scan_limit", f"Package selection exceeds {MAX_PACKAGES} packages")
    return dict(sorted(discovered.items(), key=lambda item: item[0].casefold()))


def _source_record(repository_root: Path, source: Path, *, role: str, archive_path: str | None) -> dict[str, Any]:
    metadata = _require_regular_file(source, label=f"{role} source", max_bytes=MAX_PATH_BYTES)
    relative = source.relative_to(repository_root).as_posix()
    _portable_relative(relative, label=f"{role} source")
    if archive_path is not None:
        archive_path = _portable_relative(archive_path, label=f"{role} archive path")
    return {
        "archive_path": archive_path,
        "path": relative,
        "role": role,
        "size_bytes": metadata.st_size,
    }


def _package_records(
    repository_root: Path,
    source_root: Path,
    packages: Mapping[str, Path],
    package_data: Mapping[str, Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for package_name, package_dir in packages.items():
        try:
            children = sorted(os.scandir(package_dir), key=lambda item: item.name.casefold())
        except OSError as exc:
            raise PackagePathManifestError("unreadable_path", f"Cannot scan package: {package_name}") from exc
        for entry in children:
            if not entry.name.endswith(".py") or not entry.is_file(follow_symlinks=False):
                continue
            source = Path(entry.path)
            if entry.is_symlink() or _is_link_or_reparse(source):
                raise PackagePathManifestError("linked_path", f"Python package module is linked: {source}")
            archive = source.relative_to(source_root).as_posix()
            record = _source_record(repository_root, source, role="python_module", archive_path=archive)
            records.append(record)
            seen_sources.add(record["path"].casefold())

    for package_name, raw_patterns in sorted(package_data.items(), key=lambda item: item[0].casefold()):
        if package_name not in packages:
            raise PackagePathManifestError(
                "invalid_metadata", f"Package data names a package that is not selected: {package_name}"
            )
        patterns = _string_list(raw_patterns, label=f"package-data.{package_name}")
        package_dir = packages[package_name]
        for pattern in patterns:
            normalized = _portable_relative(pattern, label=f"package-data.{package_name}")
            if any(character in normalized for character in "*?[]"):
                raise PackagePathManifestError(
                    "unsupported_selection", "Package-data glob patterns are not supported by this bounded contract"
                )
            source = _contained(package_dir, normalized, label=f"package-data.{package_name}")
            archive = source.relative_to(source_root).as_posix()
            record = _source_record(repository_root, source, role="package_data", archive_path=archive)
            if record["path"].casefold() in seen_sources:
                raise PackagePathManifestError("duplicate_path", f"Package source selected twice: {record['path']}")
            records.append(record)
            seen_sources.add(record["path"].casefold())

    if len(records) > MAX_PATHS:
        raise PackagePathManifestError("scan_limit", f"Package source selection exceeds {MAX_PATHS} paths")
    return records


def _console_scripts(
    scripts: Mapping[str, Any],
    *,
    source_root: Path,
    repository_root: Path,
    packaged_paths: set[str],
) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for name, raw_target in sorted(scripts.items(), key=lambda item: item[0].casefold()):
        if not _SCRIPT_NAME.fullmatch(name):
            raise PackagePathManifestError("invalid_metadata", f"Invalid console-script name: {name!r}")
        target = _string(raw_target, label=f"project.scripts.{name}")
        match = _ENTRYPOINT.fullmatch(target)
        if match is None:
            raise PackagePathManifestError(
                "invalid_metadata", f"Console-script target must be module:callable: {target!r}"
            )
        module_relative = PurePosixPath(*match.group("module").split(".")).with_suffix(".py").as_posix()
        module_source = source_root.joinpath(*PurePosixPath(module_relative).parts)
        module_path = module_source.relative_to(repository_root).as_posix()
        if module_path.casefold() not in packaged_paths:
            raise PackagePathManifestError(
                "unpackaged_entrypoint",
                f"Console-script module is not selected as package source: {name} -> {module_path}",
            )
        result.append({"module_path": module_path, "name": name, "target": target})
    return result


def _inventory_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    payload = dumps(list(records), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_manifest(repository_root: os.PathLike[str] | str) -> dict[str, Any]:
    """Build the deterministic static package-source manifest in memory."""

    root = Path(repository_root).resolve(strict=True)
    metadata, metadata_bytes = _parse_metadata(root)
    metadata_file = _contained(root, METADATA_PATH, label="package metadata")
    source_root = metadata_file.parent
    packages = _discover_packages(source_root, metadata["selection"])

    records = [
        _source_record(root, metadata_file, role="build_metadata", archive_path=None),
        _source_record(
            root,
            _contained(source_root, metadata["readme"], label="distribution readme"),
            role="distribution_readme",
            archive_path=None,
        ),
    ]
    records.extend(
        _package_records(
            root,
            source_root,
            packages,
            metadata["selection"]["package_data"],
        )
    )
    records.sort(key=lambda record: record["path"].casefold())
    if len(records) != len({record["path"].casefold() for record in records}):
        raise PackagePathManifestError("duplicate_path", "Package source paths collide by case")
    if len(records) > MAX_PATHS:
        raise PackagePathManifestError("scan_limit", f"Package source selection exceeds {MAX_PATHS} paths")
    if sum(record["size_bytes"] for record in records) > MAX_TOTAL_SOURCE_BYTES:
        raise PackagePathManifestError(
            "scan_limit", f"Package source selection exceeds {MAX_TOTAL_SOURCE_BYTES} bytes"
        )

    packaged_paths = {
        record["path"].casefold() for record in records if record["archive_path"] is not None
    }
    scripts = _console_scripts(
        metadata["scripts"],
        source_root=source_root,
        repository_root=root,
        packaged_paths=packaged_paths,
    )
    selection = metadata["selection"]
    normalized_package_data = [
        {"package": name, "patterns": list(patterns)}
        for name, patterns in sorted(selection["package_data"].items(), key=lambda item: item[0].casefold())
    ]
    manifest = {
        "schema": SCHEMA,
        "schema_document": SCHEMA_PATH,
        "generator": GENERATOR_PATH,
        "metadata": {"path": METADATA_PATH, "sha256": hashlib.sha256(metadata_bytes).hexdigest()},
        "distribution": metadata["distribution"],
        "source_root": source_root.relative_to(root).as_posix(),
        "selection": {
            "exclude": list(selection["exclude"]),
            "include": list(selection["include"]),
            "include_package_data": selection["include_package_data"],
            "package_data": normalized_package_data,
            "where": list(selection["where"]),
        },
        "packages": list(packages),
        "console_scripts": scripts,
        "paths": records,
        "path_count": len(records),
        "wheel_path_count": sum(record["archive_path"] is not None for record in records),
        "path_inventory_sha256": _inventory_sha256(records),
        "claims": dict(CLAIMS),
        "claim_limits": list(CLAIM_LIMITS),
    }
    return validate_manifest(manifest)


def _exact_keys(value: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise PackagePathManifestError(
            "invalid_manifest", f"{label} keys differ (missing={missing}, unexpected={unexpected})"
        )


def _manifest_string_list(value: object, *, label: str, max_items: int) -> list[str]:
    if not isinstance(value, list) or len(value) > max_items or not all(isinstance(item, str) for item in value):
        raise PackagePathManifestError("invalid_manifest", f"{label} must be a bounded string list")
    if value != sorted(value, key=str.casefold) or len(value) != len(set(item.casefold() for item in value)):
        raise PackagePathManifestError("invalid_manifest", f"{label} must be sorted and case-unique")
    return list(value)


def validate_manifest(document: object) -> dict[str, Any]:
    """Validate and detach a closed manifest document."""

    root = _mapping(document, label="manifest")
    _exact_keys(
        root,
        {
            "claim_limits",
            "claims",
            "console_scripts",
            "distribution",
            "generator",
            "metadata",
            "packages",
            "path_count",
            "path_inventory_sha256",
            "paths",
            "schema",
            "schema_document",
            "selection",
            "source_root",
            "wheel_path_count",
        },
        label="manifest",
    )
    if root["schema"] != SCHEMA or root["schema_document"] != SCHEMA_PATH or root["generator"] != GENERATOR_PATH:
        raise PackagePathManifestError("invalid_manifest", "Manifest schema or generator identity is unsupported")
    if root["source_root"] != "python":
        raise PackagePathManifestError("invalid_manifest", "Manifest source_root must be python")

    metadata = _mapping(root["metadata"], label="manifest.metadata")
    _exact_keys(metadata, {"path", "sha256"}, label="manifest.metadata")
    if metadata["path"] != METADATA_PATH or not isinstance(metadata["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", metadata["sha256"]):
        raise PackagePathManifestError("invalid_manifest", "Manifest metadata binding is invalid")

    distribution = _mapping(root["distribution"], label="manifest.distribution")
    _exact_keys(distribution, {"name", "requires_python", "version"}, label="manifest.distribution")
    if not all(isinstance(distribution[key], str) and distribution[key] for key in distribution):
        raise PackagePathManifestError("invalid_manifest", "Manifest distribution fields must be strings")

    selection = _mapping(root["selection"], label="manifest.selection")
    _exact_keys(
        selection,
        {"exclude", "include", "include_package_data", "package_data", "where"},
        label="manifest.selection",
    )
    if selection["include_package_data"] is not False:
        raise PackagePathManifestError("invalid_manifest", "Manifest selection must disable implicit package data")
    for key in ("exclude", "include", "where"):
        if not isinstance(selection[key], list) or not selection[key] or len(selection[key]) > MAX_PATTERN_COUNT or not all(isinstance(item, str) for item in selection[key]):
            raise PackagePathManifestError("invalid_manifest", f"manifest.selection.{key} is invalid")
    package_data = selection["package_data"]
    if not isinstance(package_data, list) or len(package_data) > MAX_PACKAGES:
        raise PackagePathManifestError("invalid_manifest", "manifest.selection.package_data is invalid")
    package_data_names: list[str] = []
    for index, item in enumerate(package_data):
        mapping = _mapping(item, label=f"manifest.selection.package_data[{index}]")
        _exact_keys(mapping, {"package", "patterns"}, label=f"manifest.selection.package_data[{index}]")
        if not isinstance(mapping["package"], str) or not _PACKAGE_NAME.fullmatch(mapping["package"]):
            raise PackagePathManifestError("invalid_manifest", "Manifest package-data package is invalid")
        if not isinstance(mapping["patterns"], list) or not mapping["patterns"] or not all(isinstance(pattern, str) for pattern in mapping["patterns"]):
            raise PackagePathManifestError("invalid_manifest", "Manifest package-data patterns are invalid")
        package_data_names.append(mapping["package"])
    if package_data_names != sorted(package_data_names, key=str.casefold) or len(package_data_names) != len(set(name.casefold() for name in package_data_names)):
        raise PackagePathManifestError("invalid_manifest", "Manifest package-data entries must be sorted and unique")

    packages = _manifest_string_list(root["packages"], label="manifest.packages", max_items=MAX_PACKAGES)
    if not packages or any(not _PACKAGE_NAME.fullmatch(package) for package in packages):
        raise PackagePathManifestError("invalid_manifest", "Manifest packages are invalid")

    raw_paths = root["paths"]
    if not isinstance(raw_paths, list) or not raw_paths or len(raw_paths) > MAX_PATHS:
        raise PackagePathManifestError("invalid_manifest", "Manifest paths must be a bounded non-empty list")
    normalized_paths: list[dict[str, Any]] = []
    for index, item in enumerate(raw_paths):
        record = _mapping(item, label=f"manifest.paths[{index}]")
        _exact_keys(record, {"archive_path", "path", "role", "size_bytes"}, label=f"manifest.paths[{index}]")
        path = _portable_relative(record["path"], label=f"manifest.paths[{index}].path")
        if record["role"] not in {"build_metadata", "distribution_readme", "package_data", "python_module"}:
            raise PackagePathManifestError("invalid_manifest", "Manifest path role is invalid")
        archive_path = record["archive_path"]
        if archive_path is not None:
            archive_path = _portable_relative(archive_path, label=f"manifest.paths[{index}].archive_path")
        if record["role"] in {"build_metadata", "distribution_readme"} and archive_path is not None:
            raise PackagePathManifestError("invalid_manifest", "Metadata inputs cannot be wheel paths")
        if record["role"] in {"package_data", "python_module"} and archive_path is None:
            raise PackagePathManifestError("invalid_manifest", "Package sources require wheel paths")
        if not isinstance(record["size_bytes"], int) or isinstance(record["size_bytes"], bool) or not 1 <= record["size_bytes"] <= MAX_PATH_BYTES:
            raise PackagePathManifestError("invalid_manifest", "Manifest source size is invalid")
        normalized_paths.append(
            {"archive_path": archive_path, "path": path, "role": record["role"], "size_bytes": record["size_bytes"]}
        )
    if normalized_paths != sorted(normalized_paths, key=lambda record: record["path"].casefold()):
        raise PackagePathManifestError("invalid_manifest", "Manifest paths are not sorted")
    if len(normalized_paths) != len({record["path"].casefold() for record in normalized_paths}):
        raise PackagePathManifestError("invalid_manifest", "Manifest paths collide by case")
    if sum(record["size_bytes"] for record in normalized_paths) > MAX_TOTAL_SOURCE_BYTES:
        raise PackagePathManifestError("invalid_manifest", "Manifest source bytes exceed the total limit")

    scripts = root["console_scripts"]
    if not isinstance(scripts, list) or len(scripts) > 64:
        raise PackagePathManifestError("invalid_manifest", "Manifest console_scripts is invalid")
    script_names: list[str] = []
    selected_source_paths = {record["path"] for record in normalized_paths}
    for index, item in enumerate(scripts):
        script = _mapping(item, label=f"manifest.console_scripts[{index}]")
        _exact_keys(script, {"module_path", "name", "target"}, label=f"manifest.console_scripts[{index}]")
        if not isinstance(script["name"], str) or not _SCRIPT_NAME.fullmatch(script["name"]):
            raise PackagePathManifestError("invalid_manifest", "Manifest console-script name is invalid")
        if not isinstance(script["target"], str) or _ENTRYPOINT.fullmatch(script["target"]) is None:
            raise PackagePathManifestError("invalid_manifest", "Manifest console-script target is invalid")
        module_path = _portable_relative(script["module_path"], label="manifest console-script module")
        if module_path not in selected_source_paths:
            raise PackagePathManifestError("invalid_manifest", "Manifest console-script module is not selected")
        script_names.append(script["name"])
    if script_names != sorted(script_names, key=str.casefold) or len(script_names) != len(set(name.casefold() for name in script_names)):
        raise PackagePathManifestError("invalid_manifest", "Manifest console scripts must be sorted and unique")

    if root["path_count"] != len(normalized_paths):
        raise PackagePathManifestError("invalid_manifest", "Manifest path_count does not match paths")
    wheel_count = sum(record["archive_path"] is not None for record in normalized_paths)
    if root["wheel_path_count"] != wheel_count:
        raise PackagePathManifestError("invalid_manifest", "Manifest wheel_path_count does not match paths")
    if root["path_inventory_sha256"] != _inventory_sha256(normalized_paths):
        raise PackagePathManifestError("invalid_manifest", "Manifest path inventory digest is invalid")

    claims = _mapping(root["claims"], label="manifest.claims")
    _exact_keys(claims, set(CLAIMS), label="manifest.claims")
    if dict(claims) != CLAIMS:
        raise PackagePathManifestError("invalid_manifest", "Manifest claims differ from the supported static scope")
    if root["claim_limits"] != list(CLAIM_LIMITS):
        raise PackagePathManifestError("invalid_manifest", "Manifest claim limits differ from the supported static scope")

    return copy.deepcopy(dict(root))


def read_manifest(path: os.PathLike[str] | str) -> dict[str, Any]:
    candidate = Path(path)
    payload = _read_bytes(candidate, label="package path manifest", max_bytes=MAX_MANIFEST_BYTES)
    try:
        document = loads(payload.decode("utf-8"), max_bytes=MAX_MANIFEST_BYTES)
    except UnicodeDecodeError as exc:
        raise PackagePathManifestError("invalid_manifest", "Manifest is not UTF-8") from exc
    except YamlError as exc:
        raise PackagePathManifestError("invalid_manifest", f"Manifest is not valid YAML: {exc}") from exc
    return validate_manifest(document)


def _manifest_bytes(document: Mapping[str, Any]) -> bytes:
    validated = validate_manifest(document)
    payload = dumps(validated, sort_keys=True).encode("utf-8")
    if len(payload) > MAX_MANIFEST_BYTES:
        raise PackagePathManifestError("manifest_limit", "Serialized manifest exceeds its byte limit")
    return payload


def write_manifest(repository_root: os.PathLike[str] | str, document: Mapping[str, Any]) -> Path:
    root = Path(repository_root).resolve(strict=True)
    output = root.joinpath(*PurePosixPath(DEFAULT_MANIFEST_PATH).parts)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and (_is_link_or_reparse(output) or not output.is_file()):
        raise PackagePathManifestError("invalid_output", "Manifest output must be a regular unlinked file")
    payload = _manifest_bytes(document)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".package-paths-", suffix=".tmp", dir=output.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return output


def check_manifest(repository_root: os.PathLike[str] | str) -> dict[str, Any]:
    root = Path(repository_root).resolve(strict=True)
    expected = build_manifest(root)
    actual = read_manifest(root.joinpath(*PurePosixPath(DEFAULT_MANIFEST_PATH).parts))
    if actual != expected:
        raise PackagePathManifestError(
            "stale_manifest", "Committed package path manifest differs from current package metadata or source paths"
        )
    return expected


def _error_document(exc: PackagePathManifestError) -> dict[str, Any]:
    return {"schema": SCHEMA, "valid": False, "error": {"code": exc.code, "message": str(exc)}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the committed manifest")
    mode.add_argument("--write", action="store_true", help="regenerate the committed manifest")
    mode.add_argument("--describe", action="store_true", help="print the current derived manifest")
    args = parser.parse_args(argv)
    repository_root = Path(__file__).resolve().parent.parent
    try:
        if args.check:
            document = check_manifest(repository_root)
            print(
                f"Package path manifest OK: {document['path_count']} sources, "
                f"{document['wheel_path_count']} wheel paths, {len(document['packages'])} packages"
            )
        elif args.write:
            document = build_manifest(repository_root)
            output = write_manifest(repository_root, document)
            print(f"Wrote {output.relative_to(repository_root).as_posix()}")
        else:
            document = build_manifest(repository_root)
            print(dumps(document, sort_keys=True))
        return 0
    except (OSError, PackagePathManifestError) as exc:
        error = exc if isinstance(exc, PackagePathManifestError) else PackagePathManifestError("io_error", str(exc))
        print(dumps(_error_document(error), sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
