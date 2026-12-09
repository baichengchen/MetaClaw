#!/usr/bin/env python3
"""Resolve MetaClaw component context and validate repository organization.

This script is intentionally standard-library only so a new session can run it
before installing the project. It does not import runtime or solver modules.
"""

from __future__ import annotations

import argparse
import hashlib
try:
    from scripts.yaml_data import loads, dumps, YamlError
except ImportError:
    from yaml_data import loads, dumps, YamlError
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit

try:
    from .retained_local_artifacts import (
        SourceBoundary,
        is_recorded_local,
        is_recorded_local_directory,
        read_inventory,
        tracked_paths,
    )
    from .local_archive_links import read_relocations, is_registered_archive_link
except ImportError:  # Direct CLI execution from any working directory.
    from retained_local_artifacts import (  # type: ignore[no-redef]
        SourceBoundary,
        is_recorded_local,
        is_recorded_local_directory,
        read_inventory,
        tracked_paths,
    )
    from local_archive_links import read_relocations, is_registered_archive_link


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "docs" / "capabilities" / "registry.yaml"


def _system_model():
    """Import the system-model tooling lazily; it shares this script's dependency-free codec."""
    try:
        from scripts import system_model
    except ImportError:
        import system_model  # type: ignore  # direct CLI execution from scripts/
    return system_model


def _git_dirty_paths() -> list[str]:
    import subprocess

    try:
        output = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line for line in output.splitlines() if line.strip()]


def _model_gate_summary() -> dict[str, Any]:
    """Run the read-only strict system-model gate; raise RegistryError with actionable lines on failure."""
    try:
        result = _system_model().gate(strict=True)
    except Exception as exc:  # the gate must fail closed, never pass by accident
        raise RegistryError(f"system model gate could not run: {type(exc).__name__}: {exc}") from exc
    if not result["ok"]:
        joined = "\n".join(f"- {line}" for line in result["failures"])
        raise RegistryError(
            "system model validation failed (docs/system-model/README.md, section Enforcement):\n"
            f"{joined}\n- deterministic facts: `python scripts/system_model.py reconcile --apply`; "
            "views: `python scripts/system_model.py render`"
        )
    return result


def _model_task_context(component_id: str, issue_id: str | None) -> dict[str, Any]:
    """Model slice for the task-start path; degrades to a note instead of hiding a broken model."""
    try:
        module = _system_model()
        model = module.build_model()
        return module.task_context(model, component_id=component_id, issue_id=issue_id, dirty=_git_dirty_paths())
    except Exception as exc:
        return {"scope": [], "notes": [f"system model unavailable: {type(exc).__name__}: {exc}; run `python scripts/system_model.py validate`"]}


def _issue_target(issue_id: str) -> tuple[str, str]:
    """Resolve a roadmap row to the registry component its mapping lands in (path, component id)."""
    module = _system_model()
    model = module.build_model()
    owner, target, note = module.issue_component(model, issue_id)
    if owner is None:
        raise RegistryError(f"{issue_id}: {note}")
    for component in load_registry()["components"]:
        if component["id"] == owner:
            return component["path"], owner
    raise RegistryError(f"{issue_id}: mapped component {owner} is not registered")
ENGINE_IDS_PATH = ROOT / "python" / "simulation" / "engine_ids.yaml"
RUNTIME_SKILL_SCHEMA_PATH = ROOT / "python" / "simulation" / "runtime_skill_profile.schema.yaml"
SCHEMA = "metaclaw.repository-components/1.0"
ENGINE_IDS_SCHEMA = "metaclaw.simulation-engine-ids/1.0"
RUNTIME_SKILL_SCHEMA = "metaclaw.runtime-skill-profile/1.0"
BACKLOG_SCHEMA = "metaclaw.component-backlog/1.0"
STATUSES = {
    "operational",
    "externally_gated",
    "mixed",
    "experimental",
    "draft",
    "reference",
    "generated",
    "legacy",
    "planned",
    "supporting",
}
COMPONENT_FIELDS = {
    "id",
    "path",
    "kind",
    "status",
    "summary",
    "read_first",
    "entrypoints",
    "capability_docs",
    "current_capabilities",
    "future",
    "needs_work",
}
CATALOG_REQUIRED_FIELDS = {
    "catalog_schema_version",
    "key",
    "engine",
    "defaults",
    "implemented",
    "ui_enabled",
}
CATALOG_KEY = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
ARTIFACT_ROLE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
ARTIFACT_BINDING_FIELDS = {
    "role",
    "path",
    "sha256",
    "byte_count",
    "evidence_scope",
}
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\r\n]+)\)")
MARKDOWN_REFERENCE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
HTML_LINK = re.compile(r"\b(?:href|src)\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
MARKDOWN_FENCE = re.compile(r"```.*?```", re.DOTALL)
COMPONENT_MANIFESTS = (
    "Cargo.toml",
    "CMakeLists.txt",
    "go.mod",
    "package.json",
    "pom.xml",
    "pubspec.yaml",
    "pyproject.toml",
)
DISCOVERY_PRUNE_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".metaclaw",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".svn",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "coverage",
        "dist",
        "dist-bundle",
        "env",
        "node_modules",
        "output",
        "outputs",
        "results",
        "temp",
        "tmp",
        "vendor",
        "venv",
    }
)
MAX_DISCOVERY_DIRECTORIES = 25_000


class RegistryError(ValueError):
    """Raised when repository metadata fails closed validation."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RegistryError(f"duplicate YAML key: {key!r}")
        result[key] = value
    return result


def _load_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise RegistryError(f"cannot read UTF-8 YAML {path}: {exc}") from exc
    try:
        return loads(text)
    except (YamlError, RegistryError) as exc:
        raise RegistryError(f"invalid YAML {path}: {exc}") from exc


def _repo_path(raw: str, *, field: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise RegistryError(f"{field} must be a non-empty repository-relative path")
    candidate = Path(raw)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RegistryError(f"{field} must stay within the repository: {raw!r}")
    resolved = (ROOT / candidate).resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError as exc:
        raise RegistryError(f"{field} escapes the repository: {raw!r}") from exc
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_profile_artifact_bindings(
    payload: dict[str, Any], *, label: str, root: Path = ROOT
) -> list[str]:
    """Validate optional repository artifact bindings without importing runtime code."""

    bindings = payload.get("artifact_bindings")
    if bindings is None:
        return []
    if not isinstance(bindings, list) or not bindings or len(bindings) > 32:
        return [f"{label}: artifact_bindings must be a non-empty array of at most 32 entries"]

    errors: list[str] = []
    roles: set[str] = set()
    paths: set[str] = set()
    resolved_root = root.resolve()
    for index, raw in enumerate(bindings):
        context = f"{label}: artifact_bindings[{index}]"
        if not isinstance(raw, dict) or set(raw) != ARTIFACT_BINDING_FIELDS:
            errors.append(
                f"{context} must contain exactly {sorted(ARTIFACT_BINDING_FIELDS)}"
            )
            continue
        role = raw.get("role")
        if not isinstance(role, str) or ARTIFACT_ROLE.fullmatch(role) is None:
            errors.append(f"{context}.role must be a canonical lowercase identifier")
        elif role in roles:
            errors.append(f"{context}.role duplicates {role!r}")
        else:
            roles.add(role)

        relative = raw.get("path")
        if (
            not isinstance(relative, str)
            or not relative
            or len(relative) > 512
            or relative.startswith("/")
            or "\\" in relative
            or ":" in relative
            or any(part in {"", ".", ".."} for part in relative.split("/"))
        ):
            errors.append(f"{context}.path must be a canonical repository-relative POSIX path")
            continue
        if relative in paths:
            errors.append(f"{context}.path duplicates {relative!r}")
            continue
        paths.add(relative)
        unresolved = root.joinpath(*relative.split("/"))
        current = root
        linked = False
        for part in relative.split("/"):
            current = current / part
            if current.is_symlink():
                linked = True
                break
        if linked:
            errors.append(f"{context}.path contains a linked segment: {relative!r}")
            continue
        try:
            target = unresolved.resolve(strict=True)
            target.relative_to(resolved_root)
        except (OSError, ValueError):
            errors.append(f"{context}.path is missing or escapes the repository: {relative!r}")
            continue
        try:
            file_stat = target.stat()
        except OSError as exc:
            errors.append(f"{context}.path cannot be inspected: {exc}")
            continue
        if not stat.S_ISREG(file_stat.st_mode):
            errors.append(f"{context}.path must identify a regular file: {relative!r}")
            continue

        byte_count = raw.get("byte_count")
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count <= 0:
            errors.append(f"{context}.byte_count must be a positive integer")
        elif file_stat.st_size != byte_count:
            errors.append(
                f"{context}.byte_count mismatch: declared {byte_count}, actual {file_stat.st_size}"
            )
        digest = raw.get("sha256")
        if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
            errors.append(f"{context}.sha256 must be a lowercase SHA-256 digest")
        else:
            try:
                actual_digest = _sha256_file(target)
            except OSError as exc:
                errors.append(f"{context}.path cannot be hashed: {exc}")
            else:
                if actual_digest != digest:
                    errors.append(
                        f"{context}.sha256 mismatch: declared {digest}, actual {actual_digest}"
                    )
        evidence_scope = raw.get("evidence_scope")
        if (
            not isinstance(evidence_scope, str)
            or not evidence_scope.strip()
            or len(evidence_scope) > 500
        ):
            errors.append(f"{context}.evidence_scope must be a bounded non-empty string")
    return errors


def _string_list(value: Any, *, field: str, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not allow_empty and not value):
        raise RegistryError(f"{field} must be a non-empty list")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise RegistryError(f"{field} must contain only non-empty strings")
    if len(value) != len(set(value)):
        raise RegistryError(f"{field} contains duplicates")
    return value


def load_registry() -> dict[str, Any]:
    registry = _load_yaml(REGISTRY_PATH)
    if not isinstance(registry, dict):
        raise RegistryError("registry root must be an object")
    if registry.get("schema") != SCHEMA:
        raise RegistryError(f"registry schema must be {SCHEMA!r}")
    return registry


def _validate_catalog() -> tuple[int, list[str]]:
    errors: list[str] = []
    keys: dict[str, str] = {}
    try:
        engine_registry = _load_yaml(ENGINE_IDS_PATH)
        if not isinstance(engine_registry, dict) or engine_registry.get("schema") != ENGINE_IDS_SCHEMA:
            raise RegistryError(f"engine registry schema must be {ENGINE_IDS_SCHEMA!r}")
        raw_engine_ids = _string_list(engine_registry.get("engines"), field="engine registry engines")
        normalized_engine_ids = [item.strip().lower() for item in raw_engine_ids]
        if len(normalized_engine_ids) != len(set(normalized_engine_ids)):
            raise RegistryError("engine registry contains case-insensitive duplicates")
        engine_ids = set(normalized_engine_ids)
    except RegistryError as exc:
        errors.append(str(exc))
        engine_ids = set()
    try:
        baseline_schema = _load_yaml(RUNTIME_SKILL_SCHEMA_PATH)
        version_property = (
            baseline_schema.get("properties", {}).get("catalog_schema_version", {})
            if isinstance(baseline_schema, dict)
            else {}
        )
        required = baseline_schema.get("required") if isinstance(baseline_schema, dict) else None
        if (
            not isinstance(required, list)
            or not CATALOG_REQUIRED_FIELDS.issubset(required)
            or not isinstance(version_property, dict)
            or version_property.get("const") != RUNTIME_SKILL_SCHEMA
        ):
            raise RegistryError("runtime skill baseline schema does not match its loader contract")
    except RegistryError as exc:
        errors.append(str(exc))
    catalog_dir = ROOT / "python" / "simulation" / "skills"
    if not catalog_dir.is_dir():
        errors.append("runtime skill catalog directory is missing")
        return 0, errors
    files = sorted(catalog_dir.glob("*.yaml"))
    if not files:
        errors.append("runtime skill catalog must contain at least one profile")
    for path in files:
        label = path.relative_to(ROOT).as_posix()
        try:
            payload = _load_yaml(path)
        except RegistryError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(payload, dict):
            errors.append(f"{label}: profile must be an object")
            continue
        if payload.get("skill_source") == "batch_extracted" or "extraction_errors" in payload:
            errors.append(f"{label}: rejected extraction record is not an executable profile")
        if payload.get("catalog_schema_version") != RUNTIME_SKILL_SCHEMA:
            errors.append(
                f"{label}: catalog_schema_version must be {RUNTIME_SKILL_SCHEMA!r}"
            )
        missing = sorted(CATALOG_REQUIRED_FIELDS - payload.keys())
        if missing:
            errors.append(f"{label}: missing required fields {missing}")
        has_status = isinstance(payload.get("status"), str) and bool(payload["status"].strip())
        has_maturity = isinstance(payload.get("maturity"), str) and bool(
            payload["maturity"].strip()
        )
        if not has_status and not has_maturity:
            errors.append(f"{label}: requires explicit non-empty status or maturity")
        key = payload.get("key")
        if not isinstance(key, str) or not CATALOG_KEY.fullmatch(key):
            errors.append(f"{label}: key must be a canonical lowercase identifier")
        else:
            normalized = key.casefold()
            if path.stem.casefold() != normalized:
                errors.append(f"{label}: key must match its YAML filename")
            if normalized in keys:
                errors.append(f"{label}: duplicate key {normalized!r} also used by {keys[normalized]}")
            keys[normalized] = label
        engine = payload.get("engine")
        if not isinstance(engine, str) or not engine.strip():
            errors.append(f"{label}: engine must be explicit and non-empty")
        elif engine.strip().lower() not in engine_ids:
            errors.append(f"{label}: unknown engine {engine!r}")
        alternates = payload.get("engines")
        if alternates is not None:
            if (
                not isinstance(alternates, list)
                or not alternates
                or any(not isinstance(item, str) or not item.strip() for item in alternates)
            ):
                errors.append(f"{label}: engines must be a non-empty string list")
            else:
                normalized_alternates = [item.strip().lower() for item in alternates]
                if len(normalized_alternates) != len(set(normalized_alternates)):
                    errors.append(f"{label}: engines contains duplicates")
                if any(item not in engine_ids for item in normalized_alternates):
                    errors.append(f"{label}: engines contains an unknown engine")
                if isinstance(engine, str) and engine.strip().lower() not in normalized_alternates:
                    errors.append(f"{label}: engines must include the primary engine")
        if not isinstance(payload.get("defaults"), dict):
            errors.append(f"{label}: defaults must be an object")
        for flag in ("implemented", "ui_enabled"):
            if not isinstance(payload.get(flag), bool):
                errors.append(f"{label}: {flag} must be an explicit boolean")
        errors.extend(_validate_profile_artifact_bindings(payload, label=label))
    return len(files), errors


class LocalOnlyLedger:
    """Count every absent target admitted as a local-only evidence boundary.

    Admission is explicit and bounded: an exact retained-local inventory entry,
    a directory whose recorded contents are inventory entries, or an untracked
    path that the committed ``.gitignore`` rules keep out of every source export.
    A missing tracked file or any other missing path stays a canonical error.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.inventory = read_inventory(root)
        self.boundary = SourceBoundary(root, tracked_paths(root))
        self.references: list[dict[str, str]] = []

    def admit(self, candidate: Path, *, kind: str, source: str) -> bool:
        if is_recorded_local(candidate, self.root, self.inventory):
            basis = "retained_local_inventory"
        elif is_recorded_local_directory(candidate, self.root, self.inventory):
            basis = "retained_local_inventory_directory"
        elif self.boundary.is_local_only(candidate):
            basis = "committed_gitignore_boundary"
        else:
            return False
        target = self.boundary.relative(candidate) or candidate.as_posix()
        self.references.append(
            {"kind": kind, "source": source, "target": target, "basis": basis}
        )
        return True

    def summary(self) -> dict[str, Any]:
        def counts(key: str) -> dict[str, int]:
            result: dict[str, int] = {}
            for row in self.references:
                if key == "root":
                    value = row["target"].split("/", 1)[0] + "/"
                else:
                    value = row[key]
                result[value] = result.get(value, 0) + 1
            return dict(sorted(result.items()))

        return {
            "total": len(self.references),
            "by_kind": counts("kind"),
            "by_basis": counts("basis"),
            "by_root": counts("root"),
            "components_outside_source": sorted(
                row["source"]
                for row in self.references
                if row["kind"] == "component_directory"
            ),
        }


def _validate_navigation_links(
    files: Iterable[Path], ledger: LocalOnlyLedger | None = None
) -> tuple[int, int, list[str]]:
    try:
        if ledger is None:
            ledger = LocalOnlyLedger(ROOT)
        relocations = read_relocations(ROOT)
    except (ValueError, OSError) as exc:
        return 0, 0, [str(exc)]
    errors: list[str] = []
    checked_files = 0
    checked_links = 0
    for path in sorted(set(files)):
        if not path.is_file() or path.suffix.lower() != ".md":
            continue
        checked_files += 1
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            errors.append(f"cannot read navigation Markdown {_display_path(path)}: {exc}")
            continue
        text = MARKDOWN_FENCE.sub("", text)
        raw_targets = [
            match.group(1)
            for pattern in (MARKDOWN_LINK, MARKDOWN_REFERENCE, HTML_LINK)
            for match in pattern.finditer(text)
        ]
        for original_target in raw_targets:
            raw_target = original_target.strip()
            if raw_target.startswith("<") and raw_target.endswith(">"):
                raw_target = raw_target[1:-1].strip()
            elif " " in raw_target:
                # Optional Markdown title follows the destination. Paths with
                # spaces must use the angle-bracket form above.
                raw_target = raw_target.split(None, 1)[0]
            parsed = urlsplit(raw_target)
            if parsed.scheme or raw_target.startswith("#"):
                continue
            relative_target = unquote(parsed.path)
            if not relative_target:
                continue
            unresolved = path.parent / relative_target
            candidate = unresolved.resolve()
            try:
                candidate.relative_to(ROOT)
            except ValueError:
                if not is_registered_archive_link(unresolved, candidate, ROOT, relocations):
                    errors.append(
                        f"{_display_path(path)}: local link escapes repository: {original_target!r}"
                    )
                    continue
            checked_links += 1
            if not candidate.exists() and not ledger.admit(
                candidate, kind="navigation_link", source=_display_path(path)
            ):
                errors.append(
                    f"{_display_path(path)}: missing local link target {original_target!r}"
                )
    return checked_files, checked_links, errors


def _normalized_component_path(raw: str) -> str:
    """Return a stable repository-relative component path for comparisons."""

    rendered = Path(raw).as_posix().rstrip("/") or "."
    return rendered.casefold()


# Explicit component-discovery role only; no archive verification or modification.
HISTORICAL_SOURCE_TREES = (
    {
        "path": "research/artifacts/rfic-whitebox-v2-20261002/source-checkpoint/source",
        "owner": "rfic_array_design",
        "role": "historical_source_snapshot",
        "reason": "Immutable copied implementation retained as evidence, not an independent live component",
        "reference": "research/artifacts/rfic-whitebox-v2-20261002/source-checkpoint/manifest.json",
    },
)


def _historical_source_classifications(root: Path) -> list[dict[str, str]]:
    """Report explicit discovery policy; never inspect or authenticate archive bytes."""
    return [dict(row) for row in HISTORICAL_SOURCE_TREES if (root / row["path"]).is_dir()]


def discover_unregistered_components(
    *,
    root: Path,
    managed_roots: Iterable[str],
    registered_paths: Iterable[str],
) -> list[dict[str, Any]]:
    """Find high-signal ownership boundaries missing from the registry.

    The scan is deliberately conservative. A scoped ``AGENTS.md`` or a direct
    project manifest is enforcement-grade. A README-backed Python package with
    direct implementation code is review-grade because it may still be an
    internal package rather than a separately owned component.
    """

    root = root.resolve()
    registered = {_normalized_component_path(raw) for raw in registered_paths}
    historical = tuple(row["path"].casefold() for row in HISTORICAL_SOURCE_TREES)
    visited: set[str] = set()
    candidates: list[dict[str, Any]] = []

    normalized_roots: dict[str, Path] = {}
    for raw in managed_roots:
        candidate = Path(raw)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise RegistryError(f"managed root escapes discovery root: {raw!r}")
        resolved = (root / candidate).resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise RegistryError(f"managed root escapes discovery root: {raw!r}") from exc
        normalized_roots[relative.as_posix().casefold()] = resolved

    for _, base in sorted(normalized_roots.items()):
        if not base.is_dir():
            continue
        stack = [base]
        while stack:
            current = stack.pop()
            relative = current.relative_to(root).as_posix()
            normalized = relative.casefold()
            if normalized in visited or any(
                normalized == path or normalized.startswith(path + "/") for path in historical
            ):
                continue
            visited.add(normalized)
            if len(visited) > MAX_DISCOVERY_DIRECTORIES:
                raise RegistryError(
                    "component discovery exceeded its bounded directory limit "
                    f"of {MAX_DISCOVERY_DIRECTORIES}"
                )

            try:
                with os.scandir(current) as iterator:
                    entries = sorted(
                        iterator,
                        key=lambda entry: (entry.name.casefold(), entry.name),
                    )
            except OSError as exc:
                raise RegistryError(
                    f"cannot inspect component directory {relative}: {exc}"
                ) from exc

            direct_files: dict[str, str] = {}
            child_directories: list[Path] = []
            try:
                for entry in entries:
                    metadata = entry.stat(follow_symlinks=False)
                    reparse_mask = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                    file_attributes = getattr(metadata, "st_file_attributes", 0)
                    if entry.is_symlink() or bool(file_attributes & reparse_mask):
                        continue
                    if entry.is_file(follow_symlinks=False):
                        direct_files[entry.name.casefold()] = entry.name
                    elif entry.is_dir(follow_symlinks=False):
                        if (
                            entry.name.casefold() not in DISCOVERY_PRUNE_NAMES
                            and not entry.name.startswith(".")
                        ):
                            child_directories.append(Path(entry.path))
            except OSError as exc:
                raise RegistryError(
                    f"cannot classify component directory entries in {relative}: {exc}"
                ) from exc

            if normalized not in registered:
                required_signals: list[str] = []
                review_signals: list[str] = []
                if "agents.md" in direct_files:
                    required_signals.append("scoped AGENTS.md")
                for manifest in COMPONENT_MANIFESTS:
                    if manifest.casefold() in direct_files:
                        required_signals.append(f"project manifest {manifest}")

                has_python_implementation = any(
                    name.endswith(".py")
                    and name != "__init__.py"
                    and name != "conftest.py"
                    and not name.startswith("test_")
                    for name in direct_files
                )
                if (
                    "readme.md" in direct_files
                    and "__init__.py" in direct_files
                    and has_python_implementation
                ):
                    review_signals.append("README-backed Python package")

                signals = required_signals + review_signals
                if signals:
                    candidates.append(
                        {
                            "path": relative,
                            "enforcement": "required" if required_signals else "review",
                            "signals": signals,
                        }
                    )

            # Reverse insertion preserves ascending traversal with a LIFO stack.
            stack.extend(reversed(child_directories))

    return sorted(candidates, key=lambda item: item["path"].casefold())


def _discover_candidates_from_registry(registry: dict[str, Any]) -> list[dict[str, Any]]:
    """Run discovery from only the registry fields needed by report mode."""

    managed_roots = _string_list(registry.get("managed_roots"), field="managed_roots")
    components = registry.get("components")
    if not isinstance(components, list) or not components:
        raise RegistryError("components must be a non-empty list")
    registered_paths: list[str] = []
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            raise RegistryError(f"components[{index}] must be an object")
        raw_path = component.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise RegistryError(f"components[{index}].path must be a non-empty string")
        registered_paths.append(raw_path)
    return discover_unregistered_components(
        root=ROOT,
        managed_roots=managed_roots,
        registered_paths=registered_paths,
    )


def _component_discovery_errors(
    candidates: Iterable[dict[str, Any]], *, strict: bool
) -> list[str]:
    errors: list[str] = []
    for candidate in candidates:
        if candidate["enforcement"] != "required" and not strict:
            continue
        signals = ", ".join(candidate["signals"])
        errors.append(
            f"unregistered significant component {candidate['path']!r} ({signals})"
        )
    return errors


def validate_registry(
    registry: dict[str, Any], *, strict_components: bool = False
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        ledger: LocalOnlyLedger | None = LocalOnlyLedger(ROOT)
    except (ValueError, OSError) as exc:
        errors.append(f"local-only evidence boundary unavailable: {exc}")
        ledger = None

    def admitted(path: Path, *, kind: str, source: str) -> bool:
        return ledger is not None and ledger.admit(path, kind=kind, source=source)

    navigation_files: set[Path] = {ROOT / "AGENTS.md", ROOT / "README.md"}
    navigation_files.update((ROOT / "docs").rglob("*.md"))

    for field in ("status_definitions", "component_contract"):
        try:
            path = _repo_path(registry.get(field), field=field)
            if not path.is_file():
                errors.append(f"{field} does not exist: {path.relative_to(ROOT)}")
        except RegistryError as exc:
            errors.append(str(exc))

    try:
        managed_roots = _string_list(registry.get("managed_roots"), field="managed_roots")
    except RegistryError as exc:
        errors.append(str(exc))
        managed_roots = []
    for raw in managed_roots:
        try:
            path = _repo_path(raw, field="managed_roots")
            if not path.is_dir():
                errors.append(f"managed root is not a directory: {raw}")
                continue
            for required in ("README.md", "AGENTS.md"):
                required_path = path / required
                navigation_files.add(required_path)
                if not required_path.is_file():
                    errors.append(f"managed root {raw!r} is missing {required}")
        except RegistryError as exc:
            errors.append(str(exc))

    components = registry.get("components")
    if not isinstance(components, list) or not components:
        errors.append("components must be a non-empty list")
        components = []
    ids: set[str] = set()
    paths: set[str] = set()
    for index, component in enumerate(components):
        prefix = f"components[{index}]"
        if not isinstance(component, dict):
            errors.append(f"{prefix} must be an object")
            continue
        missing = sorted(COMPONENT_FIELDS - component.keys())
        unknown = sorted(component.keys() - COMPONENT_FIELDS)
        if missing:
            errors.append(f"{prefix} missing fields {missing}")
        if unknown:
            errors.append(f"{prefix} has unknown fields {unknown}")
        component_id = component.get("id")
        if not isinstance(component_id, str) or not component_id.strip():
            errors.append(f"{prefix}.id must be a non-empty string")
        elif component_id in ids:
            errors.append(f"duplicate component id: {component_id}")
        else:
            ids.add(component_id)
        raw_path = component.get("path")
        if isinstance(raw_path, str):
            normalized = Path(raw_path).as_posix().rstrip("/") or "."
            if normalized in paths:
                errors.append(f"duplicate component path: {normalized}")
            paths.add(normalized)
            try:
                component_path = _repo_path(raw_path, field=f"{prefix}.path")
                if not component_path.is_dir() and not (
                    not component_path.exists()
                    and admitted(
                        component_path,
                        kind="component_directory",
                        source=str(component_id or prefix),
                    )
                ):
                    errors.append(f"{prefix}.path is not a directory: {raw_path}")
            except RegistryError as exc:
                errors.append(str(exc))
        else:
            errors.append(f"{prefix}.path must be a string")
        status = component.get("status")
        if status not in STATUSES:
            errors.append(f"{prefix}.status must be one of {sorted(STATUSES)}")
        for scalar in ("kind", "summary"):
            if not isinstance(component.get(scalar), str) or not component[scalar].strip():
                errors.append(f"{prefix}.{scalar} must be a non-empty string")
        for field in (
            "read_first",
            "entrypoints",
            "capability_docs",
            "current_capabilities",
            "future",
            "needs_work",
        ):
            try:
                values = _string_list(component.get(field), field=f"{prefix}.{field}")
            except RegistryError as exc:
                errors.append(str(exc))
                continue
            if field in {"read_first", "entrypoints", "capability_docs"}:
                for raw in values:
                    try:
                        path = _repo_path(raw, field=f"{prefix}.{field}")
                        if not path.exists():
                            if not admitted(
                                path,
                                kind=f"registry_{field}",
                                source=str(component_id or prefix),
                            ):
                                errors.append(f"{prefix}.{field} does not exist: {raw}")
                        elif path.suffix.lower() == ".md":
                            navigation_files.add(path)
                    except RegistryError as exc:
                        errors.append(str(exc))

    try:
        unregistered_components = discover_unregistered_components(
            root=ROOT,
            managed_roots=managed_roots,
            registered_paths=paths,
        )
        errors.extend(
            _component_discovery_errors(
                unregistered_components,
                strict=strict_components,
            )
        )
    except RegistryError as exc:
        errors.append(str(exc))
        unregistered_components = []

    catalog_count, catalog_errors = _validate_catalog()
    errors.extend(catalog_errors)
    if ledger is None:
        documentation_count, local_link_count, link_errors = 0, 0, []
    else:
        documentation_count, local_link_count, link_errors = _validate_navigation_links(
            navigation_files, ledger
        )
    errors.extend(link_errors)

    if errors:
        joined = "\n".join(f"- {error}" for error in errors)
        raise RegistryError(f"repository structure validation failed:\n{joined}")
    return {
        "components": len(components),
        "retained_local_artifacts": len(ledger.inventory) if ledger else 0,
        "local_only_boundary": ledger.summary() if ledger else {},
        "documentation_files": documentation_count,
        "local_links": local_link_count,
        "managed_roots": len(managed_roots),
        "skill_profiles": catalog_count,
        "unregistered_component_candidates": unregistered_components,
        "historical_source_classifications": _historical_source_classifications(ROOT),
    }


def _resolve_target(raw: str | None) -> Path:
    candidate = Path(raw).expanduser() if raw else Path.cwd()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(ROOT)
    except ValueError as exc:
        raise RegistryError(f"target is outside the repository: {resolved}") from exc
    return resolved


def _component_for(registry: dict[str, Any], target: Path) -> dict[str, Any]:
    relative = target.relative_to(ROOT)
    candidates: list[tuple[int, dict[str, Any]]] = []
    for component in registry["components"]:
        raw = component["path"]
        component_rel = Path() if raw == "." else Path(raw)
        try:
            relative.relative_to(component_rel)
        except ValueError:
            continue
        candidates.append((len(component_rel.parts), component))
    if not candidates:
        raise RegistryError(f"no registered component owns {relative.as_posix() or '.'}")
    return max(candidates, key=lambda item: item[0])[1]


def _applicable_agent_files(target: Path) -> list[Path]:
    relative = target.relative_to(ROOT)
    if target.exists() and target.is_file():
        relative = relative.parent
    current = ROOT
    agents: list[Path] = []
    root_agents = ROOT / "AGENTS.md"
    if root_agents.is_file():
        agents.append(root_agents)
    for part in relative.parts:
        current = current / part
        candidate = current / "AGENTS.md"
        if candidate.is_file() and candidate != root_agents:
            agents.append(candidate)
    return agents


def _applicable_readme_files(target: Path) -> list[Path]:
    """Return every README from the root through the target's nearest boundary."""

    relative = target.relative_to(ROOT)
    if target.exists() and target.is_file():
        relative = relative.parent
    current = ROOT
    readmes: list[Path] = []
    root_readme = ROOT / "README.md"
    if root_readme.is_file():
        readmes.append(root_readme)
    for part in relative.parts:
        current = current / part
        candidate = current / "README.md"
        if candidate.is_file() and candidate != root_readme:
            readmes.append(candidate)
    return readmes


def _display_path(path: Path) -> str:
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        return str(path)
    rendered = relative.as_posix()
    return rendered or "."


def _context_payload(registry: dict[str, Any], target: Path, issue_id: str | None = None) -> dict[str, Any]:
    component = _component_for(registry, target)
    return {
        "repository_root": str(ROOT),
        "target": _display_path(target),
        "component": component,
        "applicable_agents": [_display_path(path) for path in _applicable_agent_files(target)],
        "applicable_readmes": [_display_path(path) for path in _applicable_readme_files(target)],
        "system_model": _model_task_context(component["id"], issue_id),
    }


def _print_context(payload: dict[str, Any]) -> None:
    component = payload["component"]
    print(f"Repository: {payload['repository_root']}")
    print(f"Target:     {payload['target']}")
    print(f"Component:  {component['id']} [{component['status']}]")
    print(f"Purpose:    {component['summary']}")
    print("Read first:")
    for item in component["read_first"]:
        print(f"  - {item}")
    print("Applicable instructions:")
    for item in payload["applicable_agents"]:
        print(f"  - {item}")
    print("Applicable documentation:")
    for item in payload["applicable_readmes"]:
        print(f"  - {item}")
    for label, field in (
        ("Entrypoints", "entrypoints"),
        ("Works now", "current_capabilities"),
        ("Future", "future"),
        ("Needs work", "needs_work"),
    ):
        print(f"{label}:")
        for item in component[field]:
            print(f"  - {item}")
    context = payload.get("system_model")
    if context is not None:
        for line in _system_model().format_task_context(context):
            print(line)


def _backlog_payload(registry: dict[str, Any]) -> dict[str, Any]:
    """Return one explicit next-capability record for every component.

    The registry remains the source of truth. This projection lets agents
    choose work without inferring maturity from directory names or prose.
    """

    items = [
        {
            "id": component["id"],
            "path": component["path"],
            "status": component["status"],
            "next_capability": component["future"][0],
            "primary_need": component["needs_work"][0],
            "future": list(component["future"]),
            "needs_work": list(component["needs_work"]),
        }
        for component in registry["components"]
    ]
    return {
        "schema": BACKLOG_SCHEMA,
        "component_count": len(items),
        "items": items,
    }


def _print_backlog(payload: dict[str, Any]) -> None:
    print(f"Component backlog ({payload['component_count']} registered components):")
    for item in payload["items"]:
        print(f"  - {item['id']} [{item['status']}] {item['path']}")
        print(f"    next: {item['next_capability']}")
        print(f"    need: {item['primary_need']}")


def main(argv: Iterable[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # model slices carry UTF-8 text; never crash on a cp1252 console
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(
        description="Show MetaClaw component context/backlog or validate its repository registry."
    )
    parser.add_argument("--path", help="Repository path to resolve; defaults to the current directory")
    parser.add_argument("--issue", help="Roadmap row id (for example HARP-002); resolves its mapped component and adds the row to the context")
    parser.add_argument("--check", action="store_true", help="Validate registry, documentation, and runtime skill catalog")
    parser.add_argument(
        "--unregistered",
        action="store_true",
        help="Report significant component-boundary candidates missing from the registry",
    )
    parser.add_argument(
        "--backlog",
        action="store_true",
        help="List the explicit next capability and primary need for every registered component",
    )
    parser.add_argument(
        "--strict-components",
        action="store_true",
        help="Fail validation for review-grade as well as enforcement-grade component candidates",
    )
    parser.add_argument("--yaml", action="store_true", help="Emit machine-readable YAML")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.path is not None and (args.unregistered or args.backlog):
        parser.error("--path cannot be combined with --unregistered or --backlog")
    if args.issue is not None and (args.unregistered or args.backlog or args.check):
        parser.error("--issue cannot be combined with --unregistered, --backlog or --check")
    if args.unregistered and args.backlog:
        parser.error("--unregistered and --backlog cannot be combined")
    if args.strict_components and not (args.check or args.unregistered or args.backlog):
        parser.error("--strict-components requires --check, --unregistered, or --backlog")

    try:
        registry = load_registry()
        if args.backlog:
            validate_registry(registry, strict_components=args.strict_components)
            payload = _backlog_payload(registry)
            if args.yaml:
                print(dumps(payload, indent=2, sort_keys=True))
            else:
                _print_backlog(payload)
            return 0
        if args.unregistered:
            candidates = _discover_candidates_from_registry(registry)
            discovery_errors = _component_discovery_errors(
                candidates,
                strict=args.strict_components,
            )
            if discovery_errors:
                joined = "\n".join(f"- {error}" for error in discovery_errors)
                raise RegistryError(f"component discovery failed:\n{joined}")
            if args.yaml:
                print(
                    dumps(
                        {"ok": True, "unregistered_component_candidates": candidates,
                         "historical_source_classifications": _historical_source_classifications(ROOT)},
                        indent=2,
                        sort_keys=True,
                    )
                )
            elif not candidates:
                print("No unregistered component candidates found.")
            else:
                print("Unregistered component candidates:")
                for candidate in candidates:
                    signals = ", ".join(candidate["signals"])
                    print(
                        f"  - {candidate['path']} "
                        f"[{candidate['enforcement']}]: {signals}"
                    )
            return 0
        summary = validate_registry(registry, strict_components=args.strict_components)
        if args.check and args.path is None:
            model_summary = _model_gate_summary()
            summary["system_model"] = model_summary
            if args.yaml:
                print(dumps({"ok": True, **summary}, indent=2, sort_keys=True))
            else:
                candidates = summary["unregistered_component_candidates"]
                print(
                    "Repository structure OK: "
                    f"{summary['components']} components, "
                    f"{summary['managed_roots']} managed roots, "
                    f"{summary['skill_profiles']} runtime skill profiles, "
                    f"{summary['documentation_files']} navigation documents, "
                    f"{summary['local_links']} local links, "
                    f"{summary['retained_local_artifacts']} explicitly local artifact(s), "
                    f"{len(candidates)} review candidate(s)."
                )
                boundary = summary["local_only_boundary"]
                if boundary.get("total"):
                    kinds = ", ".join(
                        f"{count} {kind}" for kind, count in boundary["by_kind"].items()
                    )
                    roots = ", ".join(
                        f"{root} {count}" for root, count in boundary["by_root"].items()
                    )
                    print(
                        "Local-only evidence boundary: "
                        f"{boundary['total']} absent reference(s) admitted ({kinds}); "
                        f"roots: {roots}. Canonical source references remain required."
                    )
                    for component in boundary["components_outside_source"]:
                        print(
                            "  LOCAL-ONLY component directory absent from source: "
                            f"{component}"
                        )
                for candidate in candidates:
                    if candidate["enforcement"] == "review":
                        print(f"  REVIEW component registration: {candidate['path']}")
                impact = model_summary["dirty_impact"]
                print(
                    "System model OK: "
                    f"{model_summary['nodes']} nodes, {model_summary['relations']} relations, "
                    f"{model_summary['pre_existing']} tolerated debt item(s), {model_summary['warnings']} warning(s), generated views current; "
                    f"dirty worktree: {impact['architectural_fact']} model-source, {impact['evidence_claim']} evidence-bound, "
                    f"{impact['implementation']} implementation, {impact['unclassified']} unclassified path(s)."
                )
            return 0
        issue_id = None
        if args.issue is not None:
            issue_id = args.issue if args.issue.startswith("issue:") else f"issue:{args.issue}"
            if args.path is None:
                args.path, _ = _issue_target(issue_id)
        target = _resolve_target(args.path)
        payload = _context_payload(registry, target, issue_id)
        if args.yaml:
            print(dumps(payload, indent=2, sort_keys=True))
        else:
            _print_context(payload)
        return 0
    except RegistryError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
