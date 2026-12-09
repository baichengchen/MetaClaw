#!/usr/bin/env python3
"""Statically audit in-repository callers and dependencies of ``parse_pdf.py``.

The audit is standard-library-only and never imports or probes PDF libraries.
It inventories a bounded set of repository source files, builds a reverse
TypeScript/JavaScript import graph, parses Python imports with ``ast``, and
records dependency declarations separately from installed-package state.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json  # Only mandatory npm input and explicit original identity inspection.
import runpy
from types import SimpleNamespace
from functools import lru_cache
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

@lru_cache(maxsize=1)
def _yaml_codec():
    # Exact packaged source; never input-selected executable content.
    return SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] / 'metaclaw_core' / 'yaml_io.py')))


ENCODING = 'metaclaw.static-inspection-yaml/2'



AUDIT_SCHEMA = "metaclaw.legacy-pdf-dependency-audit/2.0"
VERIFICATION_SCHEMA = "metaclaw.legacy-pdf-dependency-audit-verification/2.0"
ERROR_SCHEMA = "metaclaw.legacy-pdf-dependency-audit-error/2.0"
TARGET_PATH = "python/utils/parse_pdf.py"
TYPESCRIPT_ADAPTER_PATH = "src/utils/pdf-parser.ts"
AUDIT_PATH = "python/utils/pdf_dependency_audit.py"
HASH_ALGORITHM = "sha256"

DEFAULT_MAX_ENTRIES = 50_000
DEFAULT_MAX_FILES = 20_000
DEFAULT_MAX_FILE_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_AUDIT_BYTES = 32 * 1024 * 1024

SOURCE_SUFFIXES = (
    ".bat",
    ".cjs",
    ".cmd",
    ".js",
    ".jsx",
    ".md",
    ".mjs",
    ".ps1",
    ".py",
    ".ts",
    ".tsx",
    ".yaml",
    ".yml",
)
JS_TS_SUFFIXES = {".cjs", ".js", ".jsx", ".mjs", ".ts", ".tsx"}
EXECUTABLE_SUFFIXES = JS_TS_SUFFIXES | {".bat", ".cmd", ".ps1", ".py"}
DOCUMENTATION_SUFFIXES = {".md"}
DEPENDENCY_FILENAMES = {
    "package.json",
    "package-lock.json",
    "pyproject.toml",
    "setup.cfg",
}

EXCLUDED_DIRECTORY_NAMES = {
    ".git",
    ".dart_tool",
    ".gradle",
    ".idea",
    ".metaclaw",
    ".mypy_cache",
    ".next",
    ".pytest_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "dist-bundle",
    "node_modules",
    "output",
    "Pods",
    "tmp",
    "venv",
}
EXCLUDED_PATH_PREFIXES = (
    "python/results",
    "python/simulation/static/three",
    "python/simulation/whatsapp_helper_bundled.cjs",
    "research/artifacts",
    "src/generated",
    "src/installer/python-assets.ts",
)
SENSITIVE_BASENAMES = {
    ".env",
    "client_secret.json",
    "client_secret.yaml",
    "client_secret.yml",
    "credentials.json",
    "credentials.yaml",
    "credentials.yml",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
}

BACKENDS: tuple[dict[str, Any], ...] = (
    {
        "backend_id": "pymupdf",
        "ecosystem": "python",
        "import_roots": ("fitz", "pymupdf"),
        "distribution_names": ("pymupdf",),
        "extractor_function": "_extract_with_fitz_bounded",
    },
    {
        "backend_id": "pdfminer_six",
        "ecosystem": "python",
        "import_roots": ("pdfminer",),
        "distribution_names": ("pdfminer-six",),
        "extractor_function": "_extract_with_pdfminer_bounded",
    },
    {
        "backend_id": "pypdf",
        "ecosystem": "python",
        "import_roots": ("pypdf",),
        "distribution_names": ("pypdf",),
        "extractor_function": "_extract_with_pypdf_bounded",
    },
    {
        "backend_id": "pdf_parse_npm",
        "ecosystem": "node",
        "import_roots": ("pdf-parse",),
        "distribution_names": ("pdf-parse",),
        "extractor_function": None,
    },
)

_IMPORT_FROM_RE = re.compile(
    r"^\s*(?:import|export)\s+(?:type\s+)?(?:.+?\s+from\s+)?[\"']([^\"']+)[\"']",
    re.MULTILINE,
)
_DYNAMIC_IMPORT_RE = re.compile(r"\bimport\s*\(\s*[\"']([^\"']+)[\"']\s*\)")
_REQUIRE_RE = re.compile(r"\brequire\s*\(\s*[\"']([^\"']+)[\"']\s*\)")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class PdfAuditError(ValueError):
    """A bounded, deterministic audit failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AuditLimits:
    max_entries: int = DEFAULT_MAX_ENTRIES
    max_files: int = DEFAULT_MAX_FILES
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES

    def validate(self) -> "AuditLimits":
        for name, value in (
            ("max_entries", self.max_entries),
            ("max_files", self.max_files),
            ("max_file_bytes", self.max_file_bytes),
            ("max_total_bytes", self.max_total_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise PdfAuditError("invalid_limit", f"{name} must be a positive integer")
        return self


@dataclass(frozen=True)
class SourceFile:
    path: str
    text: str
    size_bytes: int
    sha256: str


def _canonical_yaml(value: Any) -> bytes:
    try:
        return (ENCODING + '\n' + _yaml_codec().dumps(value, sort_keys=True)).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise PdfAuditError('invalid_yaml_value', 'audit values must be finite YAML data') from exc

def _sha256_yaml(value: Any) -> str:
    return hashlib.sha256(_canonical_yaml(value)).hexdigest()


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PdfAuditError("duplicate_json_key", f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise PdfAuditError("nonfinite_json_number", f"non-finite JSON number: {value}")


def _is_link_or_reparse(path: Path, metadata: os.stat_result) -> bool:
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    attributes = getattr(metadata, "st_file_attributes", 0)
    return path.is_symlink() or bool(reparse_flag and attributes & reparse_flag)


def _same_snapshot(left: os.stat_result, right: os.stat_result) -> bool:
    if left.st_size != right.st_size or left.st_mtime_ns != right.st_mtime_ns:
        return False
    for field in ("st_dev", "st_ino"):
        first = getattr(left, field, 0)
        second = getattr(right, field, 0)
        if first and second and first != second:
            return False
    return True


def _validate_root(root: Path | str) -> Path:
    candidate = Path(root)
    try:
        metadata = candidate.lstat()
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise PdfAuditError("invalid_root", f"repository root is unavailable: {candidate}") from exc
    if _is_link_or_reparse(candidate, metadata) or not stat.S_ISDIR(metadata.st_mode):
        raise PdfAuditError("invalid_root", "repository root must be a non-link directory")
    return resolved


def _relative_path(root: Path, path: Path) -> str:
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise PdfAuditError("path_escape", "a scan path escaped the repository root") from exc
    parsed = PurePosixPath(relative)
    if (
        not relative
        or "\\" in relative
        or parsed.is_absolute()
        or parsed.as_posix() != relative
        or any(part in {"", ".", ".."} for part in parsed.parts)
    ):
        raise PdfAuditError("unsafe_path", f"unsafe repository path: {relative!r}")
    return relative


def _excluded(relative: str, *, is_directory: bool) -> bool:
    parts = PurePosixPath(relative).parts
    if is_directory and parts and parts[-1] in EXCLUDED_DIRECTORY_NAMES:
        return True
    return any(
        relative == prefix or relative.startswith(f"{prefix}/")
        for prefix in EXCLUDED_PATH_PREFIXES
    )


def _sensitive(relative: str) -> bool:
    name = PurePosixPath(relative).name.lower()
    return (
        name in SENSITIVE_BASENAMES
        or name.startswith(".env.")
        or name.endswith((".key", ".pem", ".pfx", ".p12"))
    )


def _should_scan(path: Path) -> bool:
    name = path.name.lower()
    if path.suffix.lower() in SOURCE_SUFFIXES:
        return True
    if name in DEPENDENCY_FILENAMES:
        return True
    if name.startswith("requirements") and name.endswith((".txt", ".lock")):
        return True
    return name.startswith("environment") and name.endswith((".yaml", ".yml"))


def _read_source(
    path: Path,
    metadata: os.stat_result,
    *,
    maximum_bytes: int,
    relative: str,
) -> SourceFile:
    if metadata.st_size > maximum_bytes:
        raise PdfAuditError(
            "file_byte_limit", f"scan file exceeds the byte limit: {relative}"
        )
    try:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or not _same_snapshot(metadata, opened):
                raise PdfAuditError("file_changed", f"scan file changed while opening: {relative}")
            raw = stream.read(maximum_bytes + 1)
            after = os.fstat(stream.fileno())
    except PdfAuditError:
        raise
    except OSError as exc:
        raise PdfAuditError("file_unreadable", f"scan file could not be read: {relative}") from exc
    if len(raw) > maximum_bytes:
        raise PdfAuditError("file_byte_limit", f"scan file exceeds the byte limit: {relative}")
    if len(raw) != opened.st_size or not _same_snapshot(opened, after):
        raise PdfAuditError("file_changed", f"scan file changed while reading: {relative}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PdfAuditError("invalid_utf8", f"scan source is not UTF-8: {relative}") from exc
    return SourceFile(relative, text, len(raw), hashlib.sha256(raw).hexdigest())


def scan_repository_sources(
    root: Path | str,
    *,
    limits: AuditLimits | None = None,
) -> tuple[Path, list[SourceFile], list[str]]:
    """Read a bounded deterministic source set without following links."""

    active = (limits or AuditLimits()).validate()
    resolved_root = _validate_root(root)
    pending = [resolved_root]
    entries_seen = 0
    total_bytes = 0
    sources: list[SourceFile] = []
    excluded_sensitive: list[str] = []
    casefold_paths: set[str] = set()
    while pending:
        directory = pending.pop()
        try:
            children = sorted(
                os.scandir(directory), key=lambda entry: (entry.name.casefold(), entry.name)
            )
        except OSError as exc:
            raise PdfAuditError("directory_unreadable", "a repository directory is unreadable") from exc
        directories: list[Path] = []
        for child in children:
            entries_seen += 1
            if entries_seen > active.max_entries:
                raise PdfAuditError("entry_limit", "repository scan exceeds its entry limit")
            child_path = Path(child.path)
            relative = _relative_path(resolved_root, child_path)
            try:
                metadata = child.stat(follow_symlinks=False)
            except OSError as exc:
                raise PdfAuditError("path_unreadable", f"cannot stat repository path: {relative}") from exc
            is_directory = stat.S_ISDIR(metadata.st_mode)
            if _excluded(relative, is_directory=is_directory):
                continue
            if child.is_symlink() or _is_link_or_reparse(child_path, metadata):
                raise PdfAuditError("linked_path", f"links are not allowed in scan scope: {relative}")
            if is_directory:
                directories.append(child_path.resolve(strict=True))
                continue
            if not stat.S_ISREG(metadata.st_mode):
                continue
            if _sensitive(relative):
                excluded_sensitive.append(relative)
                continue
            if not _should_scan(child_path):
                continue
            folded = relative.casefold()
            if folded in casefold_paths:
                raise PdfAuditError(
                    "ambiguous_path", f"scan paths collide case-insensitively: {relative}"
                )
            casefold_paths.add(folded)
            if len(sources) >= active.max_files:
                raise PdfAuditError("file_limit", "repository scan exceeds its file limit")
            if metadata.st_size > active.max_total_bytes - total_bytes:
                raise PdfAuditError("total_byte_limit", "repository scan exceeds its byte limit")
            source = _read_source(
                child_path.resolve(strict=True),
                metadata,
                maximum_bytes=min(
                    active.max_file_bytes,
                    active.max_total_bytes - total_bytes,
                ),
                relative=relative,
            )
            sources.append(source)
            total_bytes += source.size_bytes
        pending.extend(reversed(directories))
    sources.sort(key=lambda source: (source.path.casefold(), source.path))
    excluded_sensitive.sort(key=lambda value: (value.casefold(), value))
    return resolved_root, sources, excluded_sensitive


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _path_role(path: str) -> str:
    parts = PurePosixPath(path).parts
    name = parts[-1].lower()
    if "tests" in parts or "__tests__" in parts or ".test." in name or name.startswith("test_"):
        return "test"
    if path == "scripts/python-runtime-files.js":
        return "packaging"
    if PurePosixPath(path).suffix.lower() in DOCUMENTATION_SUFFIXES or path.startswith("docs/"):
        return "documentation"
    return "runtime_source"


def _python_analysis(source: SourceFile) -> tuple[list[dict[str, Any]], list[dict[str, Any]], ast.Module]:
    parse_text = source.text[1:] if source.text.startswith("\ufeff") else source.text
    try:
        tree = ast.parse(parse_text, filename=source.path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise PdfAuditError("python_parse_error", f"cannot parse Python source: {source.path}") from exc
    target_references: list[dict[str, Any]] = []
    backend_imports: list[dict[str, Any]] = []
    role = _path_role(source.path)
    for node in ast.walk(tree):
        modules: list[str] = []
        reference_kind = "static_import"
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.append(node.module)
                if node.module in {"utils", "python.utils"} and any(
                    alias.name == "parse_pdf" for alias in node.names
                ):
                    target_references.append(
                        {
                            "path": source.path,
                            "line": node.lineno,
                            "language": "python",
                            "relationship": "imports_legacy_pdf_module",
                            "role": role,
                        }
                    )
        elif isinstance(node, ast.Call):
            function_name = ""
            if isinstance(node.func, ast.Attribute):
                function_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                function_name = node.func.id
            if function_name in {"import_module", "importorskip"} and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    modules.append(first.value)
                    reference_kind = "dynamic_probe" if function_name == "importorskip" else "dynamic_import"
        for module in modules:
            if module == "utils.parse_pdf" or module == "python.utils.parse_pdf":
                target_references.append(
                    {
                        "path": source.path,
                        "line": getattr(node, "lineno", 1),
                        "language": "python",
                        "relationship": "imports_legacy_pdf_module",
                        "role": role,
                    }
                )
            root = module.split(".", 1)[0]
            for backend in BACKENDS:
                if backend["ecosystem"] == "python" and root in backend["import_roots"]:
                    backend_imports.append(
                        {
                            "backend_id": backend["backend_id"],
                            "path": source.path,
                            "line": getattr(node, "lineno", 1),
                            "kind": reference_kind,
                            "role": role,
                        }
                    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        normalized = node.value.replace("\\", "/")
        if "parse_pdf.py" in normalized or "utils.parse_pdf" in normalized:
            target_references.append(
                {
                    "path": source.path,
                    "line": getattr(node, "lineno", 1),
                    "language": "python",
                    "relationship": "references_legacy_pdf_path",
                    "role": role,
                }
            )
    return target_references, backend_imports, tree


def _python_is_relevant(source: SourceFile) -> bool:
    lowered = source.text.lower()
    return any(
        token in lowered
        for token in ("parse_pdf", "fitz", "pymupdf", "pdfminer", "pypdf")
    )


def _js_imports(source: SourceFile) -> list[tuple[str, int, str]]:
    imports: list[tuple[str, int, str]] = []
    for kind, pattern in (
        ("static_import", _IMPORT_FROM_RE),
        ("dynamic_import", _DYNAMIC_IMPORT_RE),
        ("require", _REQUIRE_RE),
    ):
        for match in pattern.finditer(source.text):
            imports.append((match.group(1), _line_number(source.text, match.start()), kind))
    return sorted(set(imports), key=lambda item: (item[1], item[0], item[2]))


def _resolve_js_module(importer: str, specifier: str, paths: set[str]) -> str | None:
    if not specifier.startswith("."):
        return None
    base = PurePosixPath(importer).parent.joinpath(PurePosixPath(specifier))
    parts: list[str] = []
    for part in base.parts:
        if part == ".":
            continue
        if part == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(part)
    normalized = PurePosixPath(*parts).as_posix()
    suffix = PurePosixPath(normalized).suffix.lower()
    candidates: list[str] = []
    if suffix in {".js", ".jsx", ".mjs", ".cjs"}:
        stem = normalized[: -len(suffix)]
        candidates.extend(f"{stem}{extension}" for extension in (".ts", ".tsx", suffix))
    elif suffix:
        candidates.append(normalized)
    else:
        candidates.extend(f"{normalized}{extension}" for extension in (".ts", ".tsx", ".js", ".mjs", ".cjs"))
        candidates.extend(
            f"{normalized}/index{extension}"
            for extension in (".ts", ".tsx", ".js", ".mjs", ".cjs")
        )
    return next((candidate for candidate in candidates if candidate in paths), None)


def _extractor_order(tree: ast.Module) -> list[str]:
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name != "_extract_validated_pdf":
            continue
        for statement in node.body:
            if not isinstance(statement, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == "extractors" for target in statement.targets):
                continue
            if isinstance(statement.value, (ast.Tuple, ast.List)):
                return [
                    element.id
                    for element in statement.value.elts
                    if isinstance(element, ast.Name)
                ]
    return []


def _canonical_distribution(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value.strip().lower())


def _requirement_declarations(source: SourceFile) -> list[dict[str, Any]]:
    name = PurePosixPath(source.path).name.lower()
    if not (name.startswith("requirements") and name.endswith((".txt", ".lock"))):
        return []
    sites: list[dict[str, Any]] = []
    known = {
        distribution
        for backend in BACKENDS
        if backend["ecosystem"] == "python"
        for distribution in backend["distribution_names"]
    }
    for line_number, raw_line in enumerate(source.text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "--")):
            continue
        distribution = re.split(r"[<>=!~;\s\[]", line, maxsplit=1)[0]
        canonical = _canonical_distribution(distribution)
        if canonical not in known:
            continue
        sites.append(
            {
                "distribution": canonical,
                "path": source.path,
                "line": line_number,
                "kind": "python_requirement",
            }
        )
    return sites


def _json_dependency_declarations(source: SourceFile) -> list[dict[str, Any]]:
    name = PurePosixPath(source.path).name.lower()
    if name not in {"package.json", "package-lock.json"}:
        return []
    try:
        value = json.loads(
            source.text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except PdfAuditError:
        raise
    except (json.JSONDecodeError, RecursionError) as exc:
        raise PdfAuditError("dependency_parse_error", f"cannot parse dependency JSON: {source.path}") from exc
    sites: list[dict[str, Any]] = []
    if not isinstance(value, dict):
        return sites
    containers: list[tuple[str, Mapping[str, Any]]] = []
    for field in (
        "dependencies",
        "devDependencies",
        "optionalDependencies",
        "peerDependencies",
    ):
        candidate = value.get(field)
        if isinstance(candidate, Mapping):
            containers.append((field, candidate))
    packages = value.get("packages")
    if isinstance(packages, Mapping):
        root_package = packages.get("")
        if isinstance(root_package, Mapping):
            for field in ("dependencies", "devDependencies", "optionalDependencies"):
                candidate = root_package.get(field)
                if isinstance(candidate, Mapping):
                    containers.append((f"packages[''].{field}", candidate))
    for field, container in containers:
        if "pdf-parse" in container:
            sites.append(
                {
                    "distribution": "pdf-parse",
                    "path": source.path,
                    "line": next(
                        (
                            index
                            for index, line in enumerate(source.text.splitlines(), start=1)
                            if '"pdf-parse"' in line
                        ),
                        1,
                    ),
                    "kind": "node_dependency" if name == "package.json" else "node_lock",
                    "field": field,
                }
            )
    return sites


def _source_set_identity(sources: Sequence[SourceFile]) -> dict[str, Any]:
    entries = [
        {"path": source.path, "size_bytes": source.size_bytes, "sha256": source.sha256}
        for source in sources
    ]
    return {
        "file_count": len(entries),
        "total_size_bytes": sum(entry["size_bytes"] for entry in entries),
        "source_set_sha256": _sha256_yaml(entries),
    }


def _deduplicate_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_identity: dict[bytes, dict[str, Any]] = {}
    for record in records:
        normalized = dict(record)
        by_identity[_canonical_yaml(normalized)] = normalized
    return sorted(
        by_identity.values(),
        key=lambda item: (
            str(item.get("path", "")).casefold(),
            int(item.get("line", 0)),
            str(item.get("relationship", item.get("kind", ""))),
        ),
    )


def build_pdf_dependency_audit(
    root: Path | str,
    *,
    limits: AuditLimits | None = None,
) -> dict[str, Any]:
    """Return a deterministic audit without importing any PDF backend."""

    _resolved_root, sources, excluded_sensitive = scan_repository_sources(root, limits=limits)
    by_path = {source.path: source for source in sources}
    target = by_path.get(TARGET_PATH)
    if target is None:
        raise PdfAuditError("target_missing", f"legacy PDF utility is absent: {TARGET_PATH}")

    target_references: list[dict[str, Any]] = []
    backend_imports: list[dict[str, Any]] = []
    python_trees: dict[str, ast.Module] = {}
    js_imports: dict[str, list[tuple[str, int, str]]] = {}
    dependency_sites: list[dict[str, Any]] = []
    non_runtime_references: list[dict[str, Any]] = []

    for source in sources:
        suffix = PurePosixPath(source.path).suffix.lower()
        if suffix == ".py" and _python_is_relevant(source):
            references, imports, tree = _python_analysis(source)
            if source.path != AUDIT_PATH:
                target_references.extend(references)
            backend_imports.extend(imports)
            python_trees[source.path] = tree
        if suffix in JS_TS_SUFFIXES:
            js_imports[source.path] = _js_imports(source)
        dependency_sites.extend(_requirement_declarations(source))
        dependency_sites.extend(_json_dependency_declarations(source))

        if source.path in {TARGET_PATH, AUDIT_PATH, TYPESCRIPT_ADAPTER_PATH}:
            continue
        for line_number, line in enumerate(source.text.splitlines(), start=1):
            normalized_line = line.replace("\\", "/")
            if "parse_pdf.py" not in normalized_line and "utils.parse_pdf" not in normalized_line:
                continue
            role = _path_role(source.path)
            record = {
                "path": source.path,
                "line": line_number,
                "relationship": "references_legacy_pdf_path",
                "role": role,
            }
            if role in {"documentation", "packaging", "test"}:
                non_runtime_references.append(record)
            elif suffix in EXECUTABLE_SUFFIXES and not line.lstrip().startswith(("//", "*", "#")):
                target_references.append(
                    {**record, "language": "python" if suffix == ".py" else "javascript_typescript"}
                )

    source_paths = set(by_path)
    reverse_graph: dict[str, list[tuple[str, int]]] = defaultdict(list)
    node_backend_imports: list[dict[str, Any]] = []
    for importer, imports in js_imports.items():
        for specifier, line, _kind in imports:
            resolved = _resolve_js_module(importer, specifier, source_paths)
            if resolved is not None:
                reverse_graph[resolved].append((importer, line))
            if specifier == "pdf-parse":
                node_backend_imports.append(
                    {
                        "backend_id": "pdf_parse_npm",
                        "path": importer,
                        "line": line,
                        "kind": _kind,
                        "role": _path_role(importer),
                    }
                )

    if TYPESCRIPT_ADAPTER_PATH in source_paths:
        target_references.append(
            {
                "path": TYPESCRIPT_ADAPTER_PATH,
                "line": min(
                    (
                        line_number
                        for line_number, line in enumerate(
                            by_path[TYPESCRIPT_ADAPTER_PATH].text.splitlines(), start=1
                        )
                        if "parse_pdf.py" in line
                        and not line.lstrip().startswith(("//", "*"))
                    ),
                    default=1,
                ),
                "language": "typescript",
                "relationship": "invokes_legacy_python_script",
                "role": "runtime_source",
                "import_depth": 0,
                "via": TARGET_PATH,
            }
        )
        queue: deque[tuple[str, int]] = deque([(TYPESCRIPT_ADAPTER_PATH, 0)])
        distances = {TYPESCRIPT_ADAPTER_PATH: 0}
        while queue:
            imported, distance = queue.popleft()
            for importer, line in sorted(reverse_graph.get(imported, [])):
                candidate_distance = distance + 1
                previous = distances.get(importer)
                if previous is not None and previous <= candidate_distance:
                    continue
                distances[importer] = candidate_distance
                queue.append((importer, candidate_distance))
                target_references.append(
                    {
                        "path": importer,
                        "line": line,
                        "language": "javascript_typescript",
                        "relationship": (
                            "imports_typescript_pdf_adapter"
                            if candidate_distance == 1
                            else "transitively_depends_on_pdf_adapter"
                        ),
                        "role": _path_role(importer),
                        "import_depth": candidate_distance,
                        "via": imported,
                    }
                )

    extractor_order = _extractor_order(python_trees[TARGET_PATH])
    function_to_backend = {
        backend["extractor_function"]: backend["backend_id"]
        for backend in BACKENDS
        if backend["extractor_function"] is not None
    }
    legacy_order = [
        function_to_backend[function]
        for function in extractor_order
        if function in function_to_backend
    ]

    all_backend_imports = _deduplicate_records([*backend_imports, *node_backend_imports])
    declarations = _deduplicate_records(dependency_sites)
    backend_records: list[dict[str, Any]] = []
    for backend in BACKENDS:
        backend_id = backend["backend_id"]
        imports = [record for record in all_backend_imports if record["backend_id"] == backend_id]
        distribution_names = {
            _canonical_distribution(name) for name in backend["distribution_names"]
        }
        backend_declarations = [
            site
            for site in declarations
            if _canonical_distribution(str(site["distribution"])) in distribution_names
        ]
        legacy_sites = [record for record in imports if record["path"] == TARGET_PATH]
        other_sites = [record for record in imports if record["path"] != TARGET_PATH]
        backend_records.append(
            {
                "backend_id": backend_id,
                "ecosystem": backend["ecosystem"],
                "import_roots": list(backend["import_roots"]),
                "distribution_names": list(backend["distribution_names"]),
                "legacy_preference_order": (
                    legacy_order.index(backend_id) + 1 if backend_id in legacy_order else None
                ),
                "legacy_import_sites": legacy_sites,
                "other_repository_import_sites": other_sites,
                "dependency_declarations": backend_declarations,
                "repository_declaration_state": (
                    "declared" if backend_declarations else "not_declared"
                ),
                "installed_state": "not_probed",
                "supported_runtime_selection": "not_established_by_static_audit",
            }
        )

    callers = _deduplicate_records(
        record
        for record in target_references
        if record.get("role") in {"runtime_source", "test"}
    )
    references = _deduplicate_records(non_runtime_references)
    runtime_callers = [caller for caller in callers if caller["role"] == "runtime_source"]
    test_callers = [caller for caller in callers if caller["role"] == "test"]
    source_identity = _source_set_identity(sources)
    body = {
        "schema": AUDIT_SCHEMA,
        "encoding": ENCODING,
        "hash_algorithm": HASH_ALGORITHM,
        "target": {
            "path": TARGET_PATH,
            "size_bytes": target.size_bytes,
            "sha256": target.sha256,
        },
        "scan": {
            **source_identity,
            "source_suffixes": list(SOURCE_SUFFIXES),
            "excluded_directory_names": sorted(EXCLUDED_DIRECTORY_NAMES),
            "excluded_path_prefixes": list(EXCLUDED_PATH_PREFIXES),
            "sensitive_paths_not_read": excluded_sensitive,
            "absolute_repository_path_in_identity": False,
        },
        "callers": callers,
        "caller_summary": {
            "runtime_source_count": len(runtime_callers),
            "test_count": len(test_callers),
            "by_relationship": dict(
                sorted(
                    (relationship, sum(caller["relationship"] == relationship for caller in callers))
                    for relationship in sorted({caller["relationship"] for caller in callers})
                )
            ),
        },
        "non_runtime_references": references,
        "backends": backend_records,
        "migration_state": {
            "legacy_python_backend_preference_order": legacy_order,
            "python_backend_selection_established_by_audit": False,
            "external_callers_assessed": False,
            "in_repository_callers_hash_bound": True,
            "recommended_interpretation": (
                "Use this audit to plan migration; declaration presence is not installation, "
                "support, execution, or extraction evidence."
            ),
        },
        "scope": {
            "static_repository_scan_only": True,
            "pdf_files_opened": False,
            "pdf_backends_imported_or_probed": False,
            "external_callers_discovered": False,
            "dependency_installation_verified": False,
            "pdf_extraction_verified": False,
        },
    }
    return {**body, "audit_sha256": _sha256_yaml(body)}


def _read_audit(path: Path | str) -> dict[str, Any]:
    source = Path(path)
    if source.suffix.lower() not in {".yaml", ".yml"}:
        raise PdfAuditError("original_read_only", "Current recorded audit requires YAML; original inspection is separate")
    try:
        metadata = source.lstat()
        resolved = source.resolve(strict=True)
    except OSError as exc:
        raise PdfAuditError("audit_unavailable", "recorded audit is unavailable") from exc
    if _is_link_or_reparse(source, metadata) or not stat.S_ISREG(metadata.st_mode):
        raise PdfAuditError("invalid_audit", "recorded audit must be a non-link regular file")
    if metadata.st_size > MAX_AUDIT_BYTES:
        raise PdfAuditError("audit_byte_limit", "recorded audit exceeds its byte limit")
    loaded = _read_source(
        resolved,
        metadata,
        maximum_bytes=MAX_AUDIT_BYTES,
        relative="recorded audit",
    )
    try:
        value = _yaml_codec().loads(loaded.text, max_bytes=MAX_AUDIT_BYTES)
    except PdfAuditError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise PdfAuditError("invalid_audit", "recorded audit must contain valid UTF-8 YAML") from exc
    if not isinstance(value, dict):
        raise PdfAuditError("invalid_audit", "recorded audit root must be an object")
    return value


def verify_pdf_dependency_audit(
    recorded: Mapping[str, Any],
    root: Path | str,
    *,
    limits: AuditLimits | None = None,
) -> dict[str, Any]:
    """Compare a recorded audit with a fresh bounded static scan."""

    errors: list[str] = []
    if not isinstance(recorded, Mapping):
        return {
            "schema": VERIFICATION_SCHEMA,
            "valid": False,
            "errors": ["audit_not_object"],
            "recorded_audit_sha256": None,
            "current_audit_sha256": None,
        }
    if recorded.get("schema") != AUDIT_SCHEMA or recorded.get("encoding") != ENCODING:
        errors.append("audit_schema_invalid")
    unsigned = {key: value for key, value in recorded.items() if key != "audit_sha256"}
    try:
        computed = _sha256_yaml(unsigned)
    except PdfAuditError:
        computed = None
    declared = recorded.get("audit_sha256")
    if (
        not isinstance(declared, str)
        or not _SHA256_RE.fullmatch(declared)
        or declared != computed
    ):
        errors.append("recorded_audit_hash_invalid")
    try:
        current = build_pdf_dependency_audit(root, limits=limits)
    except PdfAuditError as exc:
        return {
            "schema": VERIFICATION_SCHEMA,
            "valid": False,
            "errors": [*errors, f"audit_rebuild_failed:{exc.code}"],
            "recorded_audit_sha256": declared,
            "current_audit_sha256": None,
        }
    if dict(recorded) != current:
        errors.append("repository_audit_mismatch")
    return {
        "schema": VERIFICATION_SCHEMA,
        "valid": not errors,
        "errors": errors,
        "recorded_audit_sha256": declared,
        "current_audit_sha256": current["audit_sha256"],
    }


def _atomic_write_create_only(path: Path | str, value: Mapping[str, Any]) -> None:
    output = Path(path)
    if output.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current audit output requires a YAML path')
    output.parent.mkdir(parents=True, exist_ok=True)
    _yaml_codec().write_yaml(output, value, sort_keys=True, max_bytes=MAX_AUDIT_BYTES)


def inspect_original_audit(path: Path | str) -> dict[str, Any]:
    """Original self-identity only; no source audit, rewrite or removal authority."""
    source = Path(path)
    metadata = source.lstat()
    if source.suffix.lower() != '.json' or _is_link_or_reparse(source, metadata) or not stat.S_ISREG(metadata.st_mode):
        raise ValueError('Original audit must keep its original regular-file path')
    value = _yaml_codec().read_yaml(source, max_bytes=MAX_AUDIT_BYTES)
    if not isinstance(value, dict) or value.get('schema') != AUDIT_SCHEMA.replace('/2.0', '/1.0') or 'encoding' in value:
        raise ValueError('Original audit schema required; mixed generations reject')
    body = {k:v for k,v in value.items() if k != 'audit_sha256'}
    original_bytes = json.dumps(body, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {'read_only_original': True, 'original_record': value,
            'metadata_identity_valid': value.get('audit_sha256') == hashlib.sha256(original_bytes).hexdigest(),
            'current_sources_verified': False, 'removal_authorized': False}

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="build the current static audit")
    audit.add_argument("--root", type=Path, default=Path.cwd())
    audit.add_argument("--output", type=Path)
    verify = commands.add_parser("verify", help="compare a saved audit with the repository")
    verify.add_argument("--root", type=Path, default=Path.cwd())
    verify.add_argument("--audit", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "audit":
            audit = build_pdf_dependency_audit(args.root)
            if args.output is not None:
                _atomic_write_create_only(args.output, audit)
                receipt = {
                    "schema": AUDIT_SCHEMA,
        "encoding": ENCODING,
                    "output": str(args.output.resolve()),
                    "audit_sha256": audit["audit_sha256"],
                    "caller_summary": audit["caller_summary"],
                    "scope": audit["scope"],
                }
                print(_yaml_codec().dumps(receipt, sort_keys=True))
            else:
                print(_yaml_codec().dumps(audit, sort_keys=True))
            return 0
        result = verify_pdf_dependency_audit(_read_audit(args.audit), args.root)
        print(_yaml_codec().dumps(result, sort_keys=True))
        return 0 if result["valid"] else 1
    except (PdfAuditError, FileExistsError) as exc:
        if isinstance(exc, PdfAuditError):
            code, message = exc.code, str(exc)
        else:
            code, message = "output_exists", "output path already exists"
        print(
            _yaml_codec().dumps(
                {"schema": ERROR_SCHEMA, "error": code, "message": message},
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
