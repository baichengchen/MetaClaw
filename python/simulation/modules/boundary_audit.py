"""Static ownership and import-boundary audit for the legacy modules package.

The audit parses source with :mod:`ast`; it never imports an integration and
therefore cannot initialize a solver, optional scientific dependency, or GUI.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
from ..repository_yaml import YamlError, loads, dumps, read_yaml
from pathlib import Path
import re
import stat
import sys
from typing import Any, Iterable, Mapping, Sequence


POLICY_SCHEMA = "metaclaw.simulation-module-boundaries/1.0"
REPORT_SCHEMA = "metaclaw.simulation-module-boundary-audit/1.0"
MAX_POLICY_BYTES = 512 * 1024
MAX_MODULE_BYTES = 4 * 1024 * 1024

_ROOT_KEYS = frozenset(
    {
        "schema",
        "preferred_internal_import_style",
        "legacy_absolute_import_allowlist",
        "flat_absolute_import_allowlist",
        "modules",
        "claim_limits",
    }
)
_MODULE_KEYS = frozenset({"owner", "role", "lifecycle", "target_boundary"})
_ROLES = frozenset(
    {
        "architecture_tooling",
        "composition",
        "desktop_support",
        "research_kernel",
        "shared_contract",
        "solver_integration",
    }
)
_LIFECYCLES = frozenset(
    {"operational", "mixed", "experimental", "legacy", "supporting", "externally_gated"}
)
_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_BOUNDARY_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")


class BoundaryAuditError(ValueError):
    """Machine-readable fail-closed audit error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


def _error(code: str, message: str) -> None:
    raise BoundaryAuditError(code, message)


def _read_stable_regular_file(path: Path, *, max_bytes: int, label: str) -> bytes:
    try:
        before = path.lstat()
    except OSError as exc:
        _error("file_unavailable", f"{label} is unavailable: {exc}")
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        _error("unsafe_file_type", f"{label} must be a regular non-link file: {path.name}")
    if before.st_size > max_bytes:
        _error("file_too_large", f"{label} exceeds {max_bytes} bytes: {path.name}")
    try:
        payload = path.read_bytes()
        after = path.lstat()
    except OSError as exc:
        _error("file_unavailable", f"{label} could not be read: {exc}")
    identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if identity_before != identity_after or len(payload) != before.st_size:
        _error("source_changed", f"{label} changed while being read: {path.name}")
    return payload


def _require_closed_mapping(value: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        _error("invalid_policy", f"{label} must be an object")
    actual = frozenset(value)
    if actual != keys:
        missing = sorted(keys - actual)
        unknown = sorted(actual - keys)
        _error(
            "invalid_policy",
            f"{label} has an invalid shape; missing={missing or []}; unknown={unknown or []}",
        )
    return value


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        _error("invalid_policy", f"{label} must be a non-empty string without NUL")
    return value


def _require_string_list(value: Any, label: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not allow_empty and not value):
        qualifier = "an array" if allow_empty else "a non-empty array"
        _error("invalid_policy", f"{label} must be {qualifier}")
    result = [_require_string(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if len(set(result)) != len(result):
        _error("invalid_policy", f"{label} contains duplicates")
    return result


def load_boundary_policy(policy_path: Path) -> dict[str, Any]:
    """Load and validate a closed boundary-policy document."""

    payload = _read_stable_regular_file(
        policy_path, max_bytes=MAX_POLICY_BYTES, label="boundary policy"
    )
    try:
        policy = loads(payload.decode("utf-8"))
    except UnicodeDecodeError as exc:
        _error("invalid_policy_encoding", f"boundary policy must be UTF-8: {exc}")
    except YamlError as exc:
        _error("invalid_policy_yaml", f"boundary policy is invalid YAML: {exc}")

    root = _require_closed_mapping(policy, _ROOT_KEYS, "policy")
    if root["schema"] != POLICY_SCHEMA:
        _error("unsupported_policy_schema", f"unsupported policy schema: {root['schema']!r}")
    if root["preferred_internal_import_style"] != "relative":
        _error("invalid_policy", "preferred_internal_import_style must be 'relative'")

    allowlist = _require_string_list(
        root["legacy_absolute_import_allowlist"],
        "legacy_absolute_import_allowlist",
        allow_empty=True,
    )
    if allowlist != sorted(allowlist):
        _error("invalid_policy", "legacy_absolute_import_allowlist must be sorted")
    for filename in allowlist:
        if Path(filename).name != filename or not filename.endswith(".py"):
            _error("invalid_policy", f"unsafe allowlist filename: {filename!r}")
    flat_allowlist = _require_string_list(
        root["flat_absolute_import_allowlist"],
        "flat_absolute_import_allowlist",
        allow_empty=True,
    )
    if flat_allowlist != sorted(flat_allowlist):
        _error("invalid_policy", "flat_absolute_import_allowlist must be sorted")
    for filename in flat_allowlist:
        if Path(filename).name != filename or not filename.endswith(".py"):
            _error("invalid_policy", f"unsafe flat-import allowlist filename: {filename!r}")

    modules = root["modules"]
    if not isinstance(modules, dict) or not modules:
        _error("invalid_policy", "modules must be a non-empty object")
    if list(modules) != sorted(modules):
        _error("invalid_policy", "module records must be sorted by filename")
    for filename, raw_record in modules.items():
        if Path(filename).name != filename or not filename.endswith(".py"):
            _error("invalid_policy", f"unsafe module filename: {filename!r}")
        record = _require_closed_mapping(raw_record, _MODULE_KEYS, f"modules.{filename}")
        owner = _require_string(record["owner"], f"modules.{filename}.owner")
        if not _IDENTIFIER_RE.fullmatch(owner):
            _error("invalid_policy", f"invalid owner for {filename}: {owner!r}")
        role = _require_string(record["role"], f"modules.{filename}.role")
        if role not in _ROLES:
            _error("invalid_policy", f"invalid role for {filename}: {role!r}")
        lifecycle = _require_string(record["lifecycle"], f"modules.{filename}.lifecycle")
        if lifecycle not in _LIFECYCLES:
            _error("invalid_policy", f"invalid lifecycle for {filename}: {lifecycle!r}")
        boundary = _require_string(
            record["target_boundary"], f"modules.{filename}.target_boundary"
        )
        if not _BOUNDARY_RE.fullmatch(boundary):
            _error("invalid_policy", f"invalid target boundary for {filename}: {boundary!r}")

    unknown_allowlist = sorted(set(allowlist) - set(modules))
    if unknown_allowlist:
        _error("invalid_policy", f"legacy allowlist has unknown modules: {unknown_allowlist}")
    unknown_flat_allowlist = sorted(set(flat_allowlist) - set(modules))
    if unknown_flat_allowlist:
        _error(
            "invalid_policy",
            f"flat-import allowlist has unknown modules: {unknown_flat_allowlist}",
        )
    _require_string_list(root["claim_limits"], "claim_limits")
    return dict(root)


def _absolute_local_target(module: str | None, aliases: Sequence[ast.alias]) -> str | None:
    if module in {"modules", "simulation.modules", "python.simulation.modules"}:
        return aliases[0].name.split(".", 1)[0] if aliases else None
    prefixes = ("modules.", "simulation.modules.", "python.simulation.modules.")
    for prefix in prefixes:
        if module and module.startswith(prefix):
            return module[len(prefix) :].split(".", 1)[0]
    return None


def _classify_imports(tree: ast.AST, known_stems: frozenset[str]) -> dict[str, Any]:
    local_sites: list[dict[str, Any]] = []
    third_party: set[str] = set()
    stdlib = sys.stdlib_module_names

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = _absolute_local_target(alias.name, ())
                if target is not None:
                    local_sites.append(
                        {"line": node.lineno, "style": "legacy_absolute", "target": target}
                    )
                    continue
                top = alias.name.split(".", 1)[0]
                if top in known_stems:
                    local_sites.append(
                        {"line": node.lineno, "style": "flat_absolute", "target": top}
                    )
                    continue
                if top not in stdlib:
                    third_party.add(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                targets: list[str] = []
                if node.module:
                    targets.append(node.module.split(".", 1)[0])
                else:
                    targets.extend(alias.name.split(".", 1)[0] for alias in node.names)
                for target in targets:
                    if target in known_stems:
                        local_sites.append(
                            {"line": node.lineno, "style": "relative", "target": target}
                        )
                continue
            target = _absolute_local_target(node.module, node.names)
            if target is not None:
                prefix = node.module or ""
                style = (
                    "legacy_absolute"
                    if prefix == "modules" or prefix.startswith("modules.")
                    else "package_absolute"
                )
                local_sites.append({"line": node.lineno, "style": style, "target": target})
                continue
            if node.module:
                top = node.module.split(".", 1)[0]
                if top in known_stems:
                    local_sites.append(
                        {"line": node.lineno, "style": "flat_absolute", "target": top}
                    )
                    continue
                if top not in stdlib and top != "__future__":
                    third_party.add(top)

    unique_sites = {
        (site["line"], site["style"], site["target"]): site for site in local_sites
    }
    ordered_sites = [unique_sites[key] for key in sorted(unique_sites)]
    return {"local_sites": ordered_sites, "third_party": sorted(third_party)}


def audit_module_boundaries(
    modules_dir: Path | None = None,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Return a deterministic report or raise :class:`BoundaryAuditError`."""

    base = (modules_dir or Path(__file__).resolve().parent).resolve()
    policy_file = (policy_path or base / "boundary_policy.yaml").resolve()
    policy = load_boundary_policy(policy_file)

    try:
        entries = list(base.iterdir())
    except OSError as exc:
        _error("modules_unavailable", f"modules directory is unavailable: {exc}")
    actual_names = sorted(entry.name for entry in entries if entry.name.endswith(".py"))
    declared_names = list(policy["modules"])
    if actual_names != declared_names:
        _error(
            "module_coverage_mismatch",
            "module policy coverage mismatch; "
            f"undeclared={sorted(set(actual_names) - set(declared_names))}; "
            f"missing={sorted(set(declared_names) - set(actual_names))}",
        )

    stem_to_filename = {Path(name).stem: name for name in actual_names}
    known_stems = frozenset(stem_to_filename)
    module_rows: list[dict[str, Any]] = []
    actual_legacy_importers: set[str] = set()
    actual_flat_importers: set[str] = set()
    owner_edges: set[tuple[str, str]] = set()

    for filename in actual_names:
        source_path = base / filename
        payload = _read_stable_regular_file(
            source_path, max_bytes=MAX_MODULE_BYTES, label="module source"
        )
        try:
            # ``utf-8-sig`` accepts ordinary UTF-8 and strips the one retained
            # legacy BOM that Python's AST rejects when handed a decoded str.
            source_text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            _error("invalid_source_encoding", f"{filename} must be UTF-8: {exc}")
        try:
            tree = ast.parse(source_text, filename=filename)
        except SyntaxError as exc:
            _error("invalid_python_source", f"{filename} cannot be parsed: {exc}")

        imports = _classify_imports(tree, known_stems)
        package_absolute = [
            site for site in imports["local_sites"] if site["style"] == "package_absolute"
        ]
        if package_absolute:
            _error(
                "non_relative_package_import",
                f"{filename} uses package-absolute internal imports: {package_absolute}",
            )
        if any(site["style"] == "legacy_absolute" for site in imports["local_sites"]):
            actual_legacy_importers.add(filename)
        if any(site["style"] == "flat_absolute" for site in imports["local_sites"]):
            actual_flat_importers.add(filename)

        local_dependencies: set[str] = set()
        for site in imports["local_sites"]:
            target = site["target"]
            target_filename = stem_to_filename.get(target)
            if target_filename is None:
                _error(
                    "unknown_local_dependency",
                    f"{filename}:{site['line']} refers to unknown local module {target!r}",
                )
            if target_filename != filename:
                local_dependencies.add(target_filename)

        record = policy["modules"][filename]
        for target_filename in local_dependencies:
            target_record = policy["modules"][target_filename]
            if target_record["owner"] != record["owner"]:
                owner_edges.add((record["owner"], target_record["owner"]))
        module_rows.append(
            {
                "path": filename,
                "owner": record["owner"],
                "role": record["role"],
                "lifecycle": record["lifecycle"],
                "target_boundary": record["target_boundary"],
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "local_dependencies": sorted(local_dependencies),
                "third_party_dependencies": imports["third_party"],
                "internal_import_sites": imports["local_sites"],
            }
        )

    declared_legacy = set(policy["legacy_absolute_import_allowlist"])
    if actual_legacy_importers != declared_legacy:
        _error(
            "legacy_import_allowlist_mismatch",
            "legacy absolute import allowlist mismatch; "
            f"undeclared={sorted(actual_legacy_importers - declared_legacy)}; "
            f"stale={sorted(declared_legacy - actual_legacy_importers)}",
        )
    declared_flat = set(policy["flat_absolute_import_allowlist"])
    if actual_flat_importers != declared_flat:
        _error(
            "flat_import_allowlist_mismatch",
            "flat absolute import allowlist mismatch; "
            f"undeclared={sorted(actual_flat_importers - declared_flat)}; "
            f"stale={sorted(declared_flat - actual_flat_importers)}",
        )

    owner_counts = Counter(row["owner"] for row in module_rows)
    lifecycle_counts = Counter(row["lifecycle"] for row in module_rows)
    return {
        "schema": REPORT_SCHEMA,
        "policy_schema": policy["schema"],
        "valid": True,
        "summary": {
            "module_count": len(module_rows),
            "owner_count": len(owner_counts),
            "legacy_absolute_importer_count": len(actual_legacy_importers),
            "flat_absolute_importer_count": len(actual_flat_importers),
            "owner_counts": dict(sorted(owner_counts.items())),
            "lifecycle_counts": dict(sorted(lifecycle_counts.items())),
        },
        "preferred_internal_import_style": policy["preferred_internal_import_style"],
        "legacy_absolute_importers": sorted(actual_legacy_importers),
        "flat_absolute_importers": sorted(actual_flat_importers),
        "cross_owner_dependencies": [
            {"from": source, "to": target} for source, target in sorted(owner_edges)
        ],
        "modules": module_rows,
        "claim_limits": list(policy["claim_limits"]),
    }


def _yaml_dump(value: Any, *, pretty: bool) -> str:
    return dumps(value, sort_keys=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="validate and report every module")
    action.add_argument("--describe", metavar="MODULE.py", help="report one declared module")
    parser.add_argument("--pretty", action="store_true", help="compatibility option; YAML is always readable")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = audit_module_boundaries()
        if args.describe:
            rows = [row for row in report["modules"] if row["path"] == args.describe]
            if not rows:
                _error("unknown_module", f"unknown module: {args.describe}")
            output: Any = {
                "schema": REPORT_SCHEMA,
                "valid": True,
                "module": rows[0],
                "claim_limits": report["claim_limits"],
            }
        else:
            output = {
                "schema": REPORT_SCHEMA,
                "valid": True,
                "summary": report["summary"],
                "preferred_internal_import_style": report[
                    "preferred_internal_import_style"
                ],
                "legacy_absolute_importers": report["legacy_absolute_importers"],
                "flat_absolute_importers": report["flat_absolute_importers"],
                "cross_owner_dependencies": report["cross_owner_dependencies"],
                "claim_limits": report["claim_limits"],
            }
        print(_yaml_dump(output, pretty=args.pretty))
        return 0
    except BoundaryAuditError as exc:
        print(_yaml_dump({"schema": REPORT_SCHEMA, "valid": False, "error": exc.as_dict()}, pretty=args.pretty))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
