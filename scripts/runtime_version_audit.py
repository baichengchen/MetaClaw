#!/usr/bin/env python3
"""Verify the repository's declared Node and managed-Python version contract.

The audit is deliberately static: it reads bounded UTF-8 source files and does
not import project modules, probe installed interpreters, install packages, or
launch any runtime.  It keeps three Python meanings distinct:

* the exact managed interpreter patch used by the installer and lock evidence;
* the major/minor series accepted by dependency-bearing verification; and
* the broader package metadata specifier for the solver-neutral core wheel.
"""

from __future__ import annotations

import argparse
import hashlib
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
import re
import stat
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any


CONTRACT_SCHEMA = "metaclaw.runtime-version-contract.v2"
REPORT_SCHEMA = "metaclaw.runtime-version-audit.v1"
DEFAULT_CONTRACT = "scripts/runtime-version-contract.yaml"
MAX_CONTRACT_BYTES = 1024 * 1024
REPO_ROOT = Path(__file__).resolve().parents[1]

_ROOT_KEYS = {"$schema", "limits", "versions", "checks"}
_LIMIT_KEYS = {"max_checks", "max_source_bytes"}
_VERSION_KEYS = {
    "node_engine_specifier",
    "node_minimum",
    "node_minimum_major_minor",
    "python_classifier",
    "python_managed",
    "python_package_specifier",
    "python_series",
}
_BASE_CHECK_KEYS = {"id", "path", "kind", "locator", "expected_ref"}
_CHECK_KINDS = {"yaml_pointer", "regex", "toml_contains", "toml_key"}
_SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_SERIES_RE = re.compile(r"^[0-9]+\.[0-9]+$")


class RuntimeVersionAuditError(ValueError):
    """Raised when the contract or a repository input is unsafe or malformed."""


def _parse_yaml(text: str, *, label: str) -> Any:
    try:
        return loads(text, max_bytes=MAX_CONTRACT_BYTES)
    except YamlError as exc:
        raise RuntimeVersionAuditError(f"{label} is not valid YAML: {exc}") from exc


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        detail: list[str] = []
        if missing:
            detail.append(f"missing={missing}")
        if unknown:
            detail.append(f"unknown={unknown}")
        raise RuntimeVersionAuditError(f"{label} has invalid keys ({', '.join(detail)})")


def _is_reparse_point(file_stat: Any) -> bool:
    attribute = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(attribute and getattr(file_stat, "st_file_attributes", 0) & attribute)


def _normalize_relative_path(raw: str, *, label: str) -> PurePosixPath:
    if not isinstance(raw, str) or not raw or "\\" in raw:
        raise RuntimeVersionAuditError(f"{label} must be a non-empty POSIX relative path")
    relative = PurePosixPath(raw)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise RuntimeVersionAuditError(f"{label} escapes or does not normalize within the repository: {raw!r}")
    if any(":" in part for part in relative.parts):
        raise RuntimeVersionAuditError(f"{label} contains a drive or alternate stream marker: {raw!r}")
    return relative


def _read_bounded_file(
    root: Path,
    relative_path: str,
    *,
    max_bytes: int,
    label: str,
) -> tuple[str, dict[str, Any]]:
    relative = _normalize_relative_path(relative_path, label=label)
    candidate = root
    for part in relative.parts:
        candidate = candidate / part
        try:
            file_stat = candidate.lstat()
        except FileNotFoundError as exc:
            raise RuntimeVersionAuditError(f"{label} does not exist: {relative.as_posix()}") from exc
        if stat.S_ISLNK(file_stat.st_mode) or _is_reparse_point(file_stat):
            raise RuntimeVersionAuditError(f"{label} traverses a link or reparse point: {relative.as_posix()}")

    before = candidate.stat()
    if not stat.S_ISREG(before.st_mode):
        raise RuntimeVersionAuditError(f"{label} is not a regular file: {relative.as_posix()}")
    if before.st_size <= 0 or before.st_size > max_bytes:
        raise RuntimeVersionAuditError(
            f"{label} size {before.st_size} is outside the allowed range 1..{max_bytes}: "
            f"{relative.as_posix()}"
        )
    data = candidate.read_bytes()
    after = candidate.stat()
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or len(data) != before.st_size
    ):
        raise RuntimeVersionAuditError(f"{label} changed while it was read: {relative.as_posix()}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeVersionAuditError(f"{label} is not strict UTF-8: {relative.as_posix()}") from exc
    return text, {
        "path": relative.as_posix(),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _validate_versions(versions: Any) -> dict[str, str]:
    if not isinstance(versions, Mapping):
        raise RuntimeVersionAuditError("versions must be an object")
    _require_exact_keys(versions, _VERSION_KEYS, label="versions")
    normalized: dict[str, str] = {}
    for key in sorted(_VERSION_KEYS):
        value = versions[key]
        if not isinstance(value, str) or not value:
            raise RuntimeVersionAuditError(f"versions.{key} must be a non-empty string")
        normalized[key] = value

    node_minimum = normalized["node_minimum"]
    python_managed = normalized["python_managed"]
    python_series = normalized["python_series"]
    if not _SEMVER_RE.fullmatch(node_minimum):
        raise RuntimeVersionAuditError("versions.node_minimum must be an x.y.z version")
    if not _SEMVER_RE.fullmatch(python_managed):
        raise RuntimeVersionAuditError("versions.python_managed must be an x.y.z version")
    if not _SERIES_RE.fullmatch(python_series):
        raise RuntimeVersionAuditError("versions.python_series must be an x.y series")

    node_major_minor = ".".join(node_minimum.split(".")[:2])
    if normalized["node_minimum_major_minor"] != node_major_minor:
        raise RuntimeVersionAuditError("node_minimum_major_minor is not derived from node_minimum")
    if normalized["node_engine_specifier"] != f">={node_minimum}":
        raise RuntimeVersionAuditError("node_engine_specifier is not derived from node_minimum")
    if not python_managed.startswith(f"{python_series}."):
        raise RuntimeVersionAuditError("python_managed is outside python_series")
    if normalized["python_package_specifier"] != f">={python_series}":
        raise RuntimeVersionAuditError("python_package_specifier is not derived from python_series")
    if normalized["python_classifier"] != f"Programming Language :: Python :: {python_series}":
        raise RuntimeVersionAuditError("python_classifier is not derived from python_series")
    return normalized


def _validate_check(raw: Any, *, index: int, versions: Mapping[str, str]) -> dict[str, Any]:
    label = f"checks[{index}]"
    if not isinstance(raw, Mapping):
        raise RuntimeVersionAuditError(f"{label} must be an object")
    kind = raw.get("kind")
    expected_keys = _BASE_CHECK_KEYS | ({"groups"} if kind == "regex" else set())
    _require_exact_keys(raw, expected_keys, label=label)
    check_id = raw["id"]
    if not isinstance(check_id, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", check_id):
        raise RuntimeVersionAuditError(f"{label}.id must be a lowercase kebab-case identifier")
    if kind not in _CHECK_KINDS:
        raise RuntimeVersionAuditError(f"{label}.kind is unsupported: {kind!r}")
    path = raw["path"]
    _normalize_relative_path(path, label=f"{label}.path")
    expected_ref = raw["expected_ref"]
    if not isinstance(expected_ref, str) or expected_ref not in versions:
        raise RuntimeVersionAuditError(f"{label}.expected_ref is not a declared version")

    locator = raw["locator"]
    result = dict(raw)
    if kind in {"toml_key", "toml_contains"}:
        if (
            not isinstance(locator, list)
            or not locator
            or any(not isinstance(part, str) or not part for part in locator)
        ):
            raise RuntimeVersionAuditError(f"{label}.locator must be a non-empty string list")
    elif not isinstance(locator, str) or not locator:
        raise RuntimeVersionAuditError(f"{label}.locator must be a non-empty string")

    if kind == "regex":
        groups = raw["groups"]
        if (
            not isinstance(groups, list)
            or not groups
            or len(set(groups)) != len(groups)
            or any(not isinstance(group, str) or not group for group in groups)
        ):
            raise RuntimeVersionAuditError(f"{label}.groups must contain unique non-empty names")
        try:
            compiled = re.compile(locator)
        except re.error as exc:
            raise RuntimeVersionAuditError(f"{label}.locator is not a valid regex: {exc}") from exc
        missing_groups = sorted(set(groups) - set(compiled.groupindex))
        if missing_groups:
            raise RuntimeVersionAuditError(f"{label}.groups are absent from the regex: {missing_groups}")
    return result


def _load_contract(text: str) -> dict[str, Any]:
    contract = _parse_yaml(text, label="runtime version contract")
    if not isinstance(contract, Mapping):
        raise RuntimeVersionAuditError("runtime version contract must be an object")
    _require_exact_keys(contract, _ROOT_KEYS, label="runtime version contract")
    if contract["$schema"] != CONTRACT_SCHEMA:
        raise RuntimeVersionAuditError(f"unsupported contract schema: {contract['$schema']!r}")

    limits = contract["limits"]
    if not isinstance(limits, Mapping):
        raise RuntimeVersionAuditError("limits must be an object")
    _require_exact_keys(limits, _LIMIT_KEYS, label="limits")
    for key in sorted(_LIMIT_KEYS):
        if not isinstance(limits[key], int) or isinstance(limits[key], bool) or limits[key] <= 0:
            raise RuntimeVersionAuditError(f"limits.{key} must be a positive integer")
    if limits["max_checks"] > 256 or limits["max_source_bytes"] > 16 * 1024 * 1024:
        raise RuntimeVersionAuditError("contract limits exceed the hard audit ceilings")

    versions = _validate_versions(contract["versions"])
    checks = contract["checks"]
    if not isinstance(checks, list) or not checks:
        raise RuntimeVersionAuditError("checks must be a non-empty list")
    if len(checks) > limits["max_checks"]:
        raise RuntimeVersionAuditError("check count exceeds limits.max_checks")
    validated_checks = [
        _validate_check(check, index=index, versions=versions)
        for index, check in enumerate(checks)
    ]
    ids = [check["id"] for check in validated_checks]
    if len(ids) != len(set(ids)):
        raise RuntimeVersionAuditError("check ids must be unique")
    return {
        "$schema": CONTRACT_SCHEMA,
        "limits": dict(limits),
        "versions": versions,
        "checks": validated_checks,
    }


def _walk_key(value: Any, locator: Sequence[str], *, label: str) -> Any:
    current = value
    for part in locator:
        if not isinstance(current, Mapping) or part not in current:
            raise RuntimeVersionAuditError(f"{label} is missing key {part!r}")
        current = current[part]
    return current


def _yaml_pointer(value: Any, pointer: str, *, label: str) -> Any:
    if not pointer.startswith("/"):
        raise RuntimeVersionAuditError(f"{label} must start with '/'")
    current = value
    for encoded in pointer[1:].split("/"):
        part = encoded.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise RuntimeVersionAuditError(f"{label} does not resolve at {part!r}")
    return current


def _extract_observed(check: Mapping[str, Any], text: str, expected: str) -> str:
    kind = check["kind"]
    locator = check["locator"]
    label = f"check {check['id']!r}"
    if kind == "regex":
        matches = list(re.finditer(locator, text))
        if len(matches) != 1:
            raise RuntimeVersionAuditError(
                f"{label} expected exactly one regex match; found {len(matches)}"
            )
        values = [matches[0].group(group) for group in check["groups"]]
        if any(not value for value in values):
            raise RuntimeVersionAuditError(f"{label} captured an empty value")
        return ".".join(values)
    if kind == "yaml_pointer":
        value = _yaml_pointer(_parse_yaml(text, label=check["path"]), locator, label=label)
    else:
        try:
            document = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise RuntimeVersionAuditError(f"{check['path']} is not valid TOML: {exc}") from exc
        value = _walk_key(document, locator, label=label)
        if kind == "toml_contains":
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise RuntimeVersionAuditError(f"{label} target must be a string list")
            return expected if expected in value else f"<absent from {len(value)} values>"
    if not isinstance(value, str):
        raise RuntimeVersionAuditError(f"{label} resolved to a non-string value")
    return value


def audit_repository(
    repo_root: Path | str = REPO_ROOT,
    contract_path: Path | str = DEFAULT_CONTRACT,
) -> dict[str, Any]:
    """Return a deterministic static alignment report for ``repo_root``."""

    root = Path(repo_root).resolve(strict=True)
    if not root.is_dir():
        raise RuntimeVersionAuditError(f"repository root is not a directory: {root}")
    raw_contract_path = Path(contract_path)
    if raw_contract_path.is_absolute():
        try:
            contract_relative = raw_contract_path.resolve(strict=True).relative_to(root).as_posix()
        except (FileNotFoundError, ValueError) as exc:
            raise RuntimeVersionAuditError("contract must be a file inside the repository") from exc
    else:
        contract_relative = raw_contract_path.as_posix()
    contract_text, contract_file = _read_bounded_file(
        root,
        contract_relative,
        max_bytes=MAX_CONTRACT_BYTES,
        label="contract",
    )
    contract = _load_contract(contract_text)
    versions = contract["versions"]
    max_source_bytes = contract["limits"]["max_source_bytes"]

    file_cache: dict[str, tuple[str, dict[str, Any]]] = {}
    check_results: list[dict[str, Any]] = []
    violations: list[str] = []
    for check in contract["checks"]:
        check_id = check["id"]
        expected = versions[check["expected_ref"]]
        try:
            if check["path"] not in file_cache:
                file_cache[check["path"]] = _read_bounded_file(
                    root,
                    check["path"],
                    max_bytes=max_source_bytes,
                    label=f"source for {check_id}",
                )
            observed = _extract_observed(check, file_cache[check["path"]][0], expected)
            status_value = "pass" if observed == expected else "fail"
            result: dict[str, Any] = {
                "id": check_id,
                "path": check["path"],
                "kind": check["kind"],
                "expected": expected,
                "observed": observed,
                "status": status_value,
            }
            if status_value == "fail":
                violations.append(f"{check_id}: expected {expected!r}, observed {observed!r}")
        except RuntimeVersionAuditError as exc:
            result = {
                "id": check_id,
                "path": check["path"],
                "kind": check["kind"],
                "expected": expected,
                "status": "fail",
                "error": str(exc),
            }
            violations.append(f"{check_id}: {exc}")
        check_results.append(result)

    source_files = sorted(
        (metadata for _, metadata in file_cache.values()),
        key=lambda item: item["path"],
    )
    return {
        "$schema": REPORT_SCHEMA,
        "status": "pass" if not violations else "fail",
        "contract": contract_file,
        "versions": versions,
        "check_count": len(check_results),
        "source_file_count": len(source_files),
        "source_files": source_files,
        "checks": check_results,
        "violations": violations,
        "claim_limits": [
            "Static source alignment does not verify an installed Node or Python runtime.",
            "The exact managed Python patch is distinct from the accepted verification series and package specifier.",
            "Solver-specific auxiliary runtimes, including OpenEMS Python 3.13/3.14, are outside this contract.",
        ],
    }


def _summary(report: Mapping[str, Any]) -> str:
    versions = report["versions"]
    prefix = "Runtime version contract OK" if report["status"] == "pass" else "Runtime version contract FAILED"
    return (
        f"{prefix}: {report['check_count']} checks across {report['source_file_count']} sources; "
        f"Node {versions['node_engine_specifier']}; managed CPython {versions['python_managed']}; "
        f"verification/package series {versions['python_series']}."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(DEFAULT_CONTRACT),
        help="repository-relative contract path",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--check", action="store_true", help="print a compact gate result (default)")
    output.add_argument("--describe", action="store_true", help="print the complete deterministic JSON report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_repository(args.root, args.contract)
    except (OSError, RuntimeVersionAuditError) as exc:
        print(f"Runtime version audit error: {exc}", file=sys.stderr)
        return 2
    if args.describe:
        print(dumps(report, sort_keys=True))
    elif report["status"] == "pass":
        print(_summary(report))
    else:
        print(_summary(report), file=sys.stderr)
        for violation in report["violations"]:
            print(f"  - {violation}", file=sys.stderr)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
