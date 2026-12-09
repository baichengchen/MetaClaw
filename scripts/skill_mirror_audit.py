"""Audit repository-owned Codex skills against a discovery-cache mirror.

The repository is authoritative.  This module is deliberately read-only: it
produces a bounded, hash-aware drift report and never copies or deletes files.
"""

from __future__ import annotations

import argparse
import hashlib
try:
    from scripts import yaml_data as yaml_io
except ImportError:
    import yaml_data as yaml_io
try:
    from scripts.yaml_data import loads, YamlError
except ImportError:
    from yaml_data import loads, YamlError
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


SCHEMA = "metaclaw.codex-skill-mirror-audit/2.0"
SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
MAX_SKILLS = 128
MAX_FILES_PER_SKILL = 4096
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES_PER_SKILL = 512 * 1024 * 1024
MAX_DIRECTORIES_PER_SKILL = 4096
MAX_REPORTED_PATHS = 4096
FILE_ATTRIBUTE_REPARSE_POINT = 0x400
IGNORED_DIRECTORY_NAMES = frozenset({"__pycache__", ".pytest_cache"})
IGNORED_RELATIVE_DIRECTORIES = frozenset({"scripts/uia/bin"})
IGNORED_SUFFIXES = frozenset({".pyc", ".pyo"})
_IGNORED_DIRECTORY_NAMES_CASEFOLD = frozenset(
    item.casefold() for item in IGNORED_DIRECTORY_NAMES
)
_IGNORED_RELATIVE_DIRECTORIES_CASEFOLD = frozenset(
    item.casefold() for item in IGNORED_RELATIVE_DIRECTORIES
)


class SkillMirrorAuditError(RuntimeError):
    """Stable fail-closed input or inventory error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class FileIdentity:
    size: int
    sha256: str


def _reject_duplicate_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SkillMirrorAuditError("duplicate_json_key", f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _is_link_or_reparse(path: Path) -> bool:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise SkillMirrorAuditError(
            "path_stat_failed", f"Cannot inspect path identity for {path}: {exc}"
        ) from exc
    return path.is_symlink() or bool(
        int(getattr(metadata, "st_file_attributes", 0))
        & FILE_ATTRIBUTE_REPARSE_POINT
    )


def _load_skill_ids(catalog_path: Path) -> list[str]:
    if (
        not catalog_path.exists()
        or _is_link_or_reparse(catalog_path)
        or not catalog_path.is_file()
    ):
        raise SkillMirrorAuditError(
            "missing_catalog", f"Skill catalog is unavailable: {catalog_path}"
        )
    maximum_bytes = 2 * 1024 * 1024
    try:
        with catalog_path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if before.st_size > maximum_bytes:
                raise SkillMirrorAuditError(
                    "catalog_too_large", f"Skill catalog is too large: {catalog_path}"
                )
            raw = stream.read(maximum_bytes + 1)
            after = os.fstat(stream.fileno())
        if (
            len(raw) > maximum_bytes
            or len(raw) != before.st_size
            or (before.st_size, before.st_mtime_ns)
            != (after.st_size, after.st_mtime_ns)
        ):
            raise SkillMirrorAuditError(
                "catalog_changed_during_read",
                f"Skill catalog changed while it was read: {catalog_path}",
            )
        document = loads(raw, max_bytes=maximum_bytes)
    except SkillMirrorAuditError:
        raise
    except (OSError, UnicodeError, YamlError) as exc:
        raise SkillMirrorAuditError("invalid_catalog", f"Cannot parse {catalog_path}: {exc}") from exc
    rows = document.get("skills") if isinstance(document, dict) else None
    if (
        not isinstance(document, dict)
        or document.get("schema") != "metaclaw.codex-solver-skill-catalog/1.0"
        or document.get("component_registry_id") != "codex_solver_skills"
    ):
        raise SkillMirrorAuditError(
            "invalid_catalog_identity",
            "Skill catalog schema or component identity is unsupported",
        )
    if not isinstance(rows, list) or not rows:
        raise SkillMirrorAuditError("invalid_catalog", "Skill catalog needs a non-empty skills array")
    if len(rows) > MAX_SKILLS:
        raise SkillMirrorAuditError("skill_limit_exceeded", f"More than {MAX_SKILLS} skills")
    identifiers: list[str] = []
    for index, row in enumerate(rows):
        identifier = row.get("id") if isinstance(row, dict) else None
        if not isinstance(identifier, str) or SKILL_ID_RE.fullmatch(identifier) is None:
            raise SkillMirrorAuditError("invalid_skill_id", f"Invalid skills[{index}].id")
        identifiers.append(identifier)
    if len(set(identifiers)) != len(identifiers):
        raise SkillMirrorAuditError("duplicate_skill_id", "Skill catalog contains duplicate IDs")
    return sorted(identifiers)


def _hash_file(path: Path) -> FileIdentity:
    digest = hashlib.sha256()
    byte_count = 0
    try:
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise SkillMirrorAuditError(
                    "unsafe_skill_file", f"Skill member is not a regular file: {path}"
                )
            if before.st_size > MAX_FILE_BYTES:
                raise SkillMirrorAuditError(
                    "file_too_large",
                    f"Skill file exceeds {MAX_FILE_BYTES} bytes: {path}",
                )
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                byte_count += len(chunk)
                digest.update(chunk)
            after = os.fstat(handle.fileno())
    except SkillMirrorAuditError:
        raise
    except OSError as exc:
        raise SkillMirrorAuditError("file_read_failed", f"Cannot read {path}: {exc}") from exc
    stable_fields_before = (
        before.st_size,
        before.st_mtime_ns,
        getattr(before, "st_ino", 0),
        getattr(before, "st_dev", 0),
    )
    stable_fields_after = (
        after.st_size,
        after.st_mtime_ns,
        getattr(after, "st_ino", 0),
        getattr(after, "st_dev", 0),
    )
    if byte_count != before.st_size or stable_fields_before != stable_fields_after:
        raise SkillMirrorAuditError(
            "file_changed_during_read", f"Skill file changed while hashing: {path}"
        )
    return FileIdentity(size=byte_count, sha256=digest.hexdigest())


def _is_ignored_directory(relative: str, name: str) -> bool:
    return (
        name.casefold() in _IGNORED_DIRECTORY_NAMES_CASEFOLD
        or relative.casefold()
        in _IGNORED_RELATIVE_DIRECTORIES_CASEFOLD
    )


def _inventory(root: Path, *, required: bool) -> tuple[dict[str, FileIdentity], list[str]]:
    if not root.exists():
        if required:
            raise SkillMirrorAuditError("missing_skill_source", f"Skill source is missing: {root}")
        return {}, []
    if _is_link_or_reparse(root) or not root.is_dir():
        raise SkillMirrorAuditError("unsafe_skill_root", f"Skill root is linked or not a directory: {root}")

    files: dict[str, FileIdentity] = {}
    unsafe: list[str] = []
    portable_paths: dict[str, str] = {}
    directory_count = 1
    total_bytes = 0
    stack: list[tuple[Path, str]] = [(root, "")]
    while stack:
        directory, prefix = stack.pop()
        try:
            children = sorted(directory.iterdir(), key=lambda item: item.name.casefold(), reverse=True)
        except OSError as exc:
            raise SkillMirrorAuditError("directory_read_failed", f"Cannot list {directory}: {exc}") from exc
        for child in children:
            relative = f"{prefix}/{child.name}".lstrip("/")
            portable_key = relative.casefold()
            previous = portable_paths.get(portable_key)
            if previous is not None and previous != relative:
                raise SkillMirrorAuditError(
                    "portable_path_collision",
                    f"Skill has paths that collide case-insensitively: {previous}, {relative}",
                )
            portable_paths[portable_key] = relative
            if _is_link_or_reparse(child):
                unsafe.append(relative)
                continue
            if child.is_dir():
                if not _is_ignored_directory(relative, child.name):
                    directory_count += 1
                    if directory_count > MAX_DIRECTORIES_PER_SKILL:
                        raise SkillMirrorAuditError(
                            "directory_limit_exceeded",
                            f"Skill contains more than {MAX_DIRECTORIES_PER_SKILL} directories: {root}",
                        )
                    stack.append((child, relative))
                continue
            if not child.is_file():
                unsafe.append(relative)
                continue
            if child.suffix.casefold() in IGNORED_SUFFIXES:
                continue
            if len(files) >= MAX_FILES_PER_SKILL:
                raise SkillMirrorAuditError(
                    "file_limit_exceeded",
                    f"Skill contains more than {MAX_FILES_PER_SKILL} files: {root}",
                )
            identity = _hash_file(child)
            total_bytes += identity.size
            if total_bytes > MAX_TOTAL_BYTES_PER_SKILL:
                raise SkillMirrorAuditError(
                    "skill_byte_limit_exceeded",
                    f"Skill exceeds {MAX_TOTAL_BYTES_PER_SKILL} total bytes: {root}",
                )
            files[relative] = identity
    return dict(sorted(files.items())), sorted(unsafe)


def _manifest_sha256(files: dict[str, FileIdentity]) -> str:
    payload = {
        path: {"sha256": identity.sha256, "size": identity.size}
        for path, identity in files.items()
    }
    encoded = yaml_io.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def audit_skill_mirror(
    repository: Path,
    destination: Path,
    *,
    selected_skills: Sequence[str] = (),
) -> dict[str, Any]:
    repository_input = repository.expanduser()
    if not repository_input.is_absolute():
        repository_input = Path.cwd() / repository_input
    if (
        not repository_input.exists()
        or _is_link_or_reparse(repository_input)
        or not repository_input.is_dir()
    ):
        raise SkillMirrorAuditError("unsafe_repository", f"Invalid repository root: {repository_input}")
    repository = repository_input.resolve(strict=True)
    if not repository.is_dir():
        raise SkillMirrorAuditError("unsafe_repository", f"Invalid repository root: {repository}")
    source_root = repository / "skills"
    if (
        not source_root.exists()
        or _is_link_or_reparse(source_root)
        or not source_root.is_dir()
    ):
        raise SkillMirrorAuditError(
            "unsafe_source_root", f"Invalid canonical skill root: {source_root}"
        )
    catalog_ids = _load_skill_ids(source_root / "catalog.yaml")

    requested = list(selected_skills)
    if len(set(requested)) != len(requested):
        raise SkillMirrorAuditError("duplicate_selection", "A skill was selected more than once")
    unknown = sorted(set(requested) - set(catalog_ids))
    if unknown:
        raise SkillMirrorAuditError("unknown_skill", f"Unknown selected skills: {unknown}")
    skill_ids = sorted(requested) if requested else catalog_ids
    destination_input = destination.expanduser()
    if not destination_input.is_absolute():
        destination_input = Path.cwd() / destination_input
    if destination_input.exists() and (
        _is_link_or_reparse(destination_input) or not destination_input.is_dir()
    ):
        raise SkillMirrorAuditError(
            "unsafe_destination", f"Invalid mirror destination root: {destination_input}"
        )
    destination = destination_input.resolve(strict=False)

    rows: list[dict[str, Any]] = []
    totals = {
        "skills": len(skill_ids),
        "identical_skills": 0,
        "missing_files": 0,
        "changed_files": 0,
        "extra_files": 0,
        "unsafe_paths": 0,
    }
    reported_path_count = 0
    for skill_id in skill_ids:
        source_files, source_unsafe = _inventory(source_root / skill_id, required=True)
        if source_unsafe:
            raise SkillMirrorAuditError(
                "unsafe_source_path", f"Source skill {skill_id} contains unsafe paths: {source_unsafe}"
            )
        if "SKILL.md" not in source_files:
            raise SkillMirrorAuditError(
                "missing_skill_entrypoint",
                f"Source skill {skill_id} does not contain a regular SKILL.md",
            )
        mirror_files, mirror_unsafe = _inventory(destination / skill_id, required=False)
        source_paths = set(source_files)
        mirror_paths = set(mirror_files)
        missing = sorted(source_paths - mirror_paths)
        extra = sorted(mirror_paths - source_paths)
        changed = sorted(
            path
            for path in source_paths & mirror_paths
            if source_files[path] != mirror_files[path]
        )
        reported_path_count += (
            len(missing) + len(extra) + len(changed) + len(mirror_unsafe)
        )
        if reported_path_count > MAX_REPORTED_PATHS:
            raise SkillMirrorAuditError("drift_limit_exceeded", "Mirror drift exceeds report bound")
        identical = not (missing or extra or changed or mirror_unsafe)
        if identical:
            totals["identical_skills"] += 1
        totals["missing_files"] += len(missing)
        totals["changed_files"] += len(changed)
        totals["extra_files"] += len(extra)
        totals["unsafe_paths"] += len(mirror_unsafe)
        rows.append(
            {
                "id": skill_id,
                "identical": identical,
                "source_file_count": len(source_files),
                "source_bytes": sum(item.size for item in source_files.values()),
                "source_manifest_sha256": _manifest_sha256(source_files),
                "mirror_file_count": len(mirror_files),
                "missing_files": missing,
                "changed_files": changed,
                "extra_files": extra,
                "unsafe_paths": mirror_unsafe,
            }
        )

    return {
        "schema": SCHEMA,
        "accepted": totals["identical_skills"] == totals["skills"],
        "read_only": True,
        "repository": str(repository),
        "source_root": str(source_root),
        "destination_root": str(destination),
        "ignored": {
            "directory_names": sorted(IGNORED_DIRECTORY_NAMES),
            "relative_directories": sorted(IGNORED_RELATIVE_DIRECTORIES),
            "suffixes": sorted(IGNORED_SUFFIXES),
        },
        "totals": totals,
        "skills": rows,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--destination", type=Path, default=Path.home() / ".codex" / "skills")
    parser.add_argument("--skill", action="append", default=[], dest="skills")
    parser.add_argument("--check", action="store_true", help="Exit one when any mirror drift exists")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = audit_skill_mirror(
            args.repository,
            args.destination,
            selected_skills=args.skills,
        )
    except SkillMirrorAuditError as exc:
        print(
            yaml_io.dumps({"schema": SCHEMA, "accepted": False, "error": {"code": exc.code, "message": str(exc)}}, sort_keys=True)
        )
        return 2
    print(yaml_io.dumps(report, sort_keys=True))
    return 1 if args.check and not report["accepted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
