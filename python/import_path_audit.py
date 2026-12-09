"""Static contract for Python import-path mutation debt.

The scanner parses non-test source below ``python/`` without importing it. It
tracks direct ``sys.path`` changes, ``site.addsitedir`` calls, and explicit
``PYTHONPATH`` environment mutations so compatibility debt cannot grow
silently while package boundaries are normalized.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
if __package__ == "python":
    from .metaclaw_core.yaml_io import YamlError, loads, dumps, read_yaml
else:
    from metaclaw_core.yaml_io import YamlError, loads, dumps, read_yaml
import os
from pathlib import Path
import re
import stat
from typing import Any, Iterable, Mapping, Sequence


CONTRACT_SCHEMA = "metaclaw.python-import-path-contract/2.0"
REPORT_SCHEMA = "metaclaw.python-import-path-audit/1.0"
MAX_SOURCE_FILES = 4096
MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_CONTRACT_BYTES = 512 * 1024
CLAIM_LIMITS = (
    "A valid audit proves only static coverage of recognized import-path mutation forms in non-test Python source.",
    "A contracted mutation is migration debt or an isolated-runtime boundary, not permission to add new path mutation.",
    "The audit does not execute imports, prove package installability, or validate solver/runtime behavior.",
)

_EXCLUDED_DIRECTORIES = frozenset(
    {"__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", "results", "tests", "tmp"}
)
_CONTRACT_KEYS = frozenset({"schema", "mutation_digest_sha256", "records", "claim_limits"})
_RECORD_KEYS = frozenset({"path", "classification", "mutations"})
_MUTATION_KEYS = frozenset({"kind", "operation", "scope", "count"})
_KINDS = frozenset(
    {
        "pythonpath_assignment",
        "pythonpath_call",
        "site_addsitedir",
        "sys_path_assignment",
        "sys_path_call",
    }
)
_SCOPES = frozenset({"function", "module"})
_SYS_PATH_METHODS = frozenset(
    {"append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort"}
)
_PYTHONPATH_METHODS = frozenset({"pop", "setdefault", "update"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class ImportPathAuditError(ValueError):
    """Fail-closed, machine-readable import-path audit error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


def _error(code: str, message: str) -> None:
    raise ImportPathAuditError(code, message)


def _is_reparse(metadata: os.stat_result) -> bool:
    attributes = getattr(metadata, "st_file_attributes", 0)
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & flag)


def _stable_regular_bytes(path: Path, *, max_bytes: int, label: str) -> bytes:
    try:
        before = path.lstat()
    except OSError as exc:
        _error("file_unavailable", f"{label} is unavailable: {exc}")
    if stat.S_ISLNK(before.st_mode) or _is_reparse(before) or not stat.S_ISREG(before.st_mode):
        _error("unsafe_file_type", f"{label} must be a regular non-link file: {path.name}")
    if before.st_size > max_bytes:
        _error("file_too_large", f"{label} exceeds {max_bytes} bytes: {path.name}")
    try:
        payload = path.read_bytes()
        after = path.lstat()
    except OSError as exc:
        _error("file_unavailable", f"{label} could not be read: {exc}")
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity or len(payload) != before.st_size:
        _error("source_changed", f"{label} changed while being read: {path.name}")
    return payload


def _safe_python_sources(root: Path) -> list[Path]:
    root = root.resolve()
    try:
        root_metadata = root.lstat()
    except OSError as exc:
        _error("root_unavailable", f"Python root is unavailable: {exc}")
    if not stat.S_ISDIR(root_metadata.st_mode) or _is_reparse(root_metadata):
        _error("unsafe_root", "Python root must be a regular non-reparse directory")

    sources: list[Path] = []
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name.casefold())
        except OSError as exc:
            _error("directory_unavailable", f"could not enumerate {directory.name}: {exc}")
        child_directories: list[Path] = []
        for entry in entries:
            if entry.name in _EXCLUDED_DIRECTORIES and entry.is_dir(follow_symlinks=False):
                continue
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as exc:
                _error("file_unavailable", f"could not inspect {entry.name}: {exc}")
            if entry.is_symlink() or _is_reparse(metadata):
                _error("unsafe_tree_link", f"link/reparse point is forbidden in source scope: {entry.path}")
            if stat.S_ISDIR(metadata.st_mode):
                child_directories.append(Path(entry.path))
            elif stat.S_ISREG(metadata.st_mode) and entry.name.endswith(".py"):
                if (
                    entry.name == "conftest.py"
                    or entry.name.startswith("test_")
                    or entry.name.endswith("_test.py")
                ):
                    continue
                sources.append(Path(entry.path))
        stack.extend(reversed(child_directories))
        if len(sources) > MAX_SOURCE_FILES:
            _error("source_count_exceeded", f"source count exceeds {MAX_SOURCE_FILES}")
    return sorted(sources, key=lambda item: item.relative_to(root).as_posix())


def _slice_string(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_sys_path(node: ast.AST, sys_aliases: frozenset[str], path_aliases: frozenset[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in path_aliases:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "path"
        and isinstance(node.value, ast.Name)
        and node.value.id in sys_aliases
    )


def _is_pythonpath_subscript(node: ast.AST) -> bool:
    return isinstance(node, ast.Subscript) and _slice_string(node.slice) == "PYTHONPATH"


class _MutationVisitor(ast.NodeVisitor):
    def __init__(self, tree: ast.Module) -> None:
        self.function_depth = 0
        sys_aliases = {"sys"}
        path_aliases: set[str] = set()
        site_aliases = {"site"}
        addsitedir_aliases: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "sys":
                        sys_aliases.add(alias.asname or "sys")
                    elif alias.name == "site":
                        site_aliases.add(alias.asname or "site")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "sys":
                    for alias in node.names:
                        if alias.name == "path":
                            path_aliases.add(alias.asname or "path")
                elif node.module == "site":
                    for alias in node.names:
                        if alias.name == "addsitedir":
                            addsitedir_aliases.add(alias.asname or "addsitedir")
        self.sys_aliases = frozenset(sys_aliases)
        self.path_aliases = frozenset(path_aliases)
        self.site_aliases = frozenset(site_aliases)
        self.addsitedir_aliases = frozenset(addsitedir_aliases)
        self.mutations: Counter[tuple[str, str, str]] = Counter()

    @property
    def scope(self) -> str:
        return "function" if self.function_depth else "module"

    def _record(self, kind: str, operation: str) -> None:
        self.mutations[(kind, operation, self.scope)] += 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        if isinstance(function, ast.Attribute):
            if (
                function.attr in _SYS_PATH_METHODS
                and _is_sys_path(function.value, self.sys_aliases, self.path_aliases)
            ):
                self._record("sys_path_call", function.attr)
            elif (
                function.attr in _PYTHONPATH_METHODS
                and node.args
                and _slice_string(node.args[0]) == "PYTHONPATH"
            ):
                self._record("pythonpath_call", function.attr)
            elif (
                function.attr == "addsitedir"
                and isinstance(function.value, ast.Name)
                and function.value.id in self.site_aliases
            ):
                self._record("site_addsitedir", "call")
        elif isinstance(function, ast.Name) and function.id in self.addsitedir_aliases:
            self._record("site_addsitedir", "call")
        self.generic_visit(node)

    def _visit_assignment_targets(self, targets: Sequence[ast.expr], operation: str) -> None:
        for target in targets:
            candidate = target.value if isinstance(target, ast.Subscript) else target
            if _is_sys_path(candidate, self.sys_aliases, self.path_aliases):
                self._record("sys_path_assignment", operation)
            if _is_pythonpath_subscript(target):
                self._record("pythonpath_assignment", operation)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._visit_assignment_targets(node.targets, "assign")
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._visit_assignment_targets([node.target], "assign")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._visit_assignment_targets([node.target], type(node.op).__name__.lower())
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        self._visit_assignment_targets(node.targets, "delete")
        self.generic_visit(node)


def _classification(relative_path: str) -> str:
    if relative_path == "simulation/app.py":
        return "production_server"
    if relative_path in {"simulation/launch.py", "simulation/eval_efficiency.py"}:
        return "legacy_launcher"
    if relative_path in {"simulation/rfic_service.py", "simulation/rfic_array_service.py",
                         "simulation/modules/harp_integration.py",
                         "simulation/antenna_local.py"}:
        # These assignments configure a copied environment for an owned child.
        # Keep their exact mutation signatures audited; this is not an exemption.
        return "isolated_runtime_bootstrap"
    if relative_path.startswith("metaclaw_hfss/runtime/"):
        return "isolated_runtime_bootstrap"
    if relative_path.startswith("simulation/validation/"):
        return "validation_tool"
    if relative_path.startswith("simulation/capsule_resonator_hfss/"):
        return "experimental_hfss_script"
    if relative_path.startswith("simulation/filterlib/"):
        return "filter_research_tool"
    if relative_path.startswith("simulation/scientific_compiler/"):
        return "scientific_research_tool"
    if relative_path.startswith("simulation/distillation/"):
        return "distillation_research_cli"
    if relative_path.startswith("overlay/"):
        return "desktop_helper"
    return "compatibility_script"


def scan_import_path_mutations(root: Path) -> dict[str, Any]:
    """Return deterministic mutation records and source identities."""

    resolved_root = root.resolve()
    source_files = _safe_python_sources(resolved_root)
    total_bytes = 0
    records: list[dict[str, Any]] = []
    for source_path in source_files:
        payload = _stable_regular_bytes(
            source_path, max_bytes=MAX_SOURCE_BYTES, label="Python source"
        )
        total_bytes += len(payload)
        if total_bytes > MAX_TOTAL_BYTES:
            _error("source_bytes_exceeded", f"source bytes exceed {MAX_TOTAL_BYTES}")
        relative_path = source_path.relative_to(resolved_root).as_posix()
        try:
            source = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            _error("invalid_source_encoding", f"{relative_path} must be UTF-8: {exc}")
        try:
            tree = ast.parse(source, filename=relative_path)
        except SyntaxError as exc:
            _error("invalid_python_source", f"{relative_path} cannot be parsed: {exc}")
        visitor = _MutationVisitor(tree)
        visitor.visit(tree)
        if not visitor.mutations:
            continue
        mutations = [
            {"kind": kind, "operation": operation, "scope": scope, "count": count}
            for (kind, operation, scope), count in sorted(visitor.mutations.items())
        ]
        records.append(
            {
                "path": relative_path,
                "classification": _classification(relative_path),
                "mutations": mutations,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return {
        "source_files_scanned": len(source_files),
        "source_bytes_scanned": total_bytes,
        "records": records,
    }


def _contract_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": record["path"],
        "classification": record["classification"],
        "mutations": [dict(mutation) for mutation in record["mutations"]],
    }


def _mutation_digest(records: Sequence[Mapping[str, Any]]) -> str:
    canonical = dumps(list(records), sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_import_path_contract(root: Path) -> dict[str, Any]:
    scan = scan_import_path_mutations(root)
    records = [_contract_record(record) for record in scan["records"]]
    return {
        "schema": CONTRACT_SCHEMA,
        "mutation_digest_sha256": _mutation_digest(records),
        "records": records,
        "claim_limits": list(CLAIM_LIMITS),
    }


def _closed_mapping(value: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        _error("invalid_contract", f"{label} must be an object")
    actual = frozenset(value)
    if actual != keys:
        _error(
            "invalid_contract",
            f"{label} shape mismatch; missing={sorted(keys - actual)}; "
            f"unknown={sorted(actual - keys)}",
        )
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        _error("invalid_contract", f"{label} must be a non-empty string without NUL")
    return value


def load_import_path_contract(path: Path) -> dict[str, Any]:
    payload = _stable_regular_bytes(path, max_bytes=MAX_CONTRACT_BYTES, label="import-path contract")
    try:
        contract = loads(payload.decode("utf-8"))
    except UnicodeDecodeError as exc:
        _error("invalid_contract_encoding", f"contract must be UTF-8: {exc}")
    except YamlError as exc:
        _error("invalid_contract_yaml", f"contract is invalid YAML: {exc}")
    root = _closed_mapping(contract, _CONTRACT_KEYS, "contract")
    if root["schema"] != CONTRACT_SCHEMA:
        _error("unsupported_contract_schema", f"unsupported contract schema: {root['schema']!r}")
    raw_records = root["records"]
    if not isinstance(raw_records, list):
        _error("invalid_contract", "records must be an array")
    records: list[dict[str, Any]] = []
    paths: list[str] = []
    for record_index, raw_record in enumerate(raw_records):
        record = _closed_mapping(raw_record, _RECORD_KEYS, f"records[{record_index}]")
        record_path = _string(record["path"], f"records[{record_index}].path")
        pure = Path(record_path)
        if pure.is_absolute() or "\\" in record_path or any(
            segment in {"", ".", ".."} for segment in record_path.split("/")
        ):
            _error("invalid_contract", f"unsafe contract path: {record_path!r}")
        classification = _string(
            record["classification"], f"records[{record_index}].classification"
        )
        if classification != _classification(record_path):
            _error("invalid_contract", f"classification contradicts path: {record_path}")
        raw_mutations = record["mutations"]
        if not isinstance(raw_mutations, list) or not raw_mutations:
            _error("invalid_contract", f"{record_path} mutations must be non-empty")
        mutations: list[dict[str, Any]] = []
        for mutation_index, raw_mutation in enumerate(raw_mutations):
            mutation = _closed_mapping(
                raw_mutation,
                _MUTATION_KEYS,
                f"records[{record_index}].mutations[{mutation_index}]",
            )
            kind = _string(mutation["kind"], "mutation.kind")
            operation = _string(mutation["operation"], "mutation.operation")
            scope = _string(mutation["scope"], "mutation.scope")
            count = mutation["count"]
            if kind not in _KINDS or scope not in _SCOPES:
                _error("invalid_contract", f"invalid mutation kind/scope in {record_path}")
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                _error("invalid_contract", f"invalid mutation count in {record_path}")
            mutations.append(
                {"kind": kind, "operation": operation, "scope": scope, "count": count}
            )
        if mutations != sorted(
            mutations, key=lambda item: (item["kind"], item["operation"], item["scope"])
        ):
            _error("invalid_contract", f"mutations must be sorted in {record_path}")
        records.append(
            {"path": record_path, "classification": classification, "mutations": mutations}
        )
        paths.append(record_path)
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        _error("invalid_contract", "record paths must be unique and sorted")
    digest = _string(root["mutation_digest_sha256"], "mutation_digest_sha256")
    if not _HEX64_RE.fullmatch(digest) or digest != _mutation_digest(records):
        _error("contract_digest_mismatch", "import-path contract digest is invalid")
    if root["claim_limits"] != list(CLAIM_LIMITS):
        _error("claim_boundary_mismatch", "import-path contract claim limits changed")
    return dict(root)


def audit_import_path_contract(root: Path, contract_path: Path) -> dict[str, Any]:
    scan = scan_import_path_mutations(root)
    contract = load_import_path_contract(contract_path)
    actual = [_contract_record(record) for record in scan["records"]]
    if actual != contract["records"]:
        expected_by_path = {record["path"]: record for record in contract["records"]}
        actual_by_path = {record["path"]: record for record in actual}
        expected_paths = set(expected_by_path)
        actual_paths = set(actual_by_path)
        changed = sorted(
            path
            for path in expected_paths & actual_paths
            if expected_by_path[path] != actual_by_path[path]
        )
        _error(
            "mutation_contract_mismatch",
            f"import-path mutation surface changed; added={sorted(actual_paths - expected_paths)}; "
            f"removed={sorted(expected_paths - actual_paths)}; "
            f"changed={changed}",
        )
    classification_counts = Counter(record["classification"] for record in actual)
    kind_counts: Counter[str] = Counter()
    mutation_count = 0
    for record in actual:
        for mutation in record["mutations"]:
            kind_counts[mutation["kind"]] += mutation["count"]
            mutation_count += mutation["count"]
    return {
        "schema": REPORT_SCHEMA,
        "valid": True,
        "mutation_digest_sha256": contract["mutation_digest_sha256"],
        "summary": {
            "source_files_scanned": scan["source_files_scanned"],
            "source_bytes_scanned": scan["source_bytes_scanned"],
            "files_with_mutations": len(actual),
            "mutation_count": mutation_count,
            "classification_counts": dict(sorted(classification_counts.items())),
            "kind_counts": dict(sorted(kind_counts.items())),
        },
        "records": scan["records"],
        "claim_limits": list(CLAIM_LIMITS),
    }


def _dump(value: Any, *, pretty: bool) -> str:
    return dumps(value, sort_keys=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check", action="store_true", help="validate the checked-in contract")
    actions.add_argument("--list", action="store_true", help="list every contracted mutation")
    actions.add_argument("--describe", metavar="PATH", help="describe one root-relative source path")
    actions.add_argument("--emit-contract", action="store_true", help="print a fresh contract to stdout")
    actions.add_argument(
        "--write-contract", action="store_true", help="create the default contract if absent"
    )
    parser.add_argument("--pretty", action="store_true", help="compatibility option; YAML is always readable")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = Path(__file__).resolve().parent
    contract_path = root / "import_path_contract.yaml"
    try:
        if args.emit_contract or args.write_contract:
            contract = build_import_path_contract(root)
            if args.write_contract:
                try:
                    with contract_path.open("x", encoding="utf-8", newline="\n") as handle:
                        handle.write(_dump(contract, pretty=True) + "\n")
                except FileExistsError:
                    _error("contract_exists", "import-path contract already exists")
                output: Any = {
                    "schema": REPORT_SCHEMA,
                    "valid": True,
                    "status": "created",
                    "records": len(contract["records"]),
                    "path": "python/import_path_contract.yaml",
                }
            else:
                output = contract
        else:
            report = audit_import_path_contract(root, contract_path)
            if args.describe:
                matches = [record for record in report["records"] if record["path"] == args.describe]
                if not matches:
                    _error("unknown_path", f"no contracted mutation path matches {args.describe!r}")
                output = {
                    "schema": REPORT_SCHEMA,
                    "valid": True,
                    "record": matches[0],
                    "claim_limits": report["claim_limits"],
                }
            elif args.list:
                output = report
            else:
                output = {
                    "schema": REPORT_SCHEMA,
                    "valid": True,
                    "mutation_digest_sha256": report["mutation_digest_sha256"],
                    "summary": report["summary"],
                    "claim_limits": report["claim_limits"],
                }
        print(_dump(output, pretty=args.pretty))
        return 0
    except ImportPathAuditError as exc:
        print(
            _dump(
                {"schema": REPORT_SCHEMA, "valid": False, "error": exc.as_dict()},
                pretty=args.pretty,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
