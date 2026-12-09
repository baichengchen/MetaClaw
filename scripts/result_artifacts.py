"""Create, verify, and compare manifests for generated MetaClaw result trees.

This utility never launches a solver and never edits an artifact.  It scans a
single caller-selected directory without following links, binds every regular
file by relative path, byte count, and SHA-256, and can publish a new manifest
outside that directory.  It can also compare two validated external manifests
without reopening their artifact trees.  A valid manifest or comparison is
structural provenance only; it does not assert solver execution, convergence,
scientific validity, or copy/rename lineage.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from copy import deepcopy
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from typing import Any, Mapping, Sequence

try:
    from scripts import yaml_data, result_artifacts_legacy as legacy
except ModuleNotFoundError:
    import yaml_data
    import result_artifacts_legacy as legacy


SCHEMA = "metaclaw.result-artifact-manifest/2.0"
ENCODING = "metaclaw.result-artifact-yaml/2"
COMPARISON_SCHEMA = "metaclaw.result-artifact-comparison/2.0"
EVIDENCE_CLASSIFICATION = "generated_unverified"
HASH_ALGORITHM = "sha256"

DEFAULT_MAX_ENTRIES = 20_000
DEFAULT_MAX_FILES = 10_000
DEFAULT_MAX_TOTAL_BYTES = 64 * 1024**3
HARD_MAX_ENTRIES = 200_000
HARD_MAX_FILES = 100_000
HARD_MAX_TOTAL_BYTES = 1024**4
MAX_RELATIVE_PATH_BYTES = 2_048
MAX_MANIFEST_BYTES = 16 * 1024**2
MAX_PARAMETERS_BYTES = 64 * 1024
MAX_PARAMETER_NODES = 4_096
MAX_PARAMETER_DEPTH = 32

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PRODUCER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_MANIFEST_REQUIRED_KEYS = {
    "schema",
    "artifact_root",
    "evidence_classification",
    "claims",
    "hash_algorithm",
    "producer",
    "parameters",
    "files",
    "file_count",
    "total_bytes",
    "inventory_sha256",
}
_MANIFEST_OPTIONAL_KEYS = {"source", "created_at"}


class ArtifactManifestError(ValueError):
    """A deterministic, user-facing result-manifest contract failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class VerificationMismatch(ArtifactManifestError):
    """The current artifact tree does not match the manifest inventory."""

    def __init__(self, message: str) -> None:
        super().__init__("inventory_mismatch", message)


@dataclass(frozen=True)
class ScanLimits:
    """Caller-configurable limits constrained by non-overridable hard caps."""

    max_entries: int = DEFAULT_MAX_ENTRIES
    max_files: int = DEFAULT_MAX_FILES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES

    def validate(self) -> "ScanLimits":
        _bounded_positive("max_entries", self.max_entries, HARD_MAX_ENTRIES)
        _bounded_positive("max_files", self.max_files, HARD_MAX_FILES)
        _bounded_positive("max_total_bytes", self.max_total_bytes, HARD_MAX_TOTAL_BYTES)
        return self


def _bounded_positive(name: str, value: object, hard_maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= hard_maximum:
        raise ArtifactManifestError(
            "invalid_limit",
            f"{name} must be an integer from 1 through {hard_maximum}.",
        )
    return value


def _is_reparse_point(metadata: os.stat_result) -> bool:
    attributes = getattr(metadata, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_artifact_root(root: os.PathLike[str] | str) -> Path:
    candidate = Path(root)
    try:
        requested_metadata = candidate.lstat()
        resolved = candidate.resolve(strict=True)
        metadata = resolved.stat(follow_symlinks=False)
    except OSError as exc:
        raise ArtifactManifestError(
            "invalid_root", f"Artifact root is unavailable: {candidate}"
        ) from exc
    if not stat.S_ISDIR(metadata.st_mode):
        raise ArtifactManifestError("invalid_root", f"Artifact root is not a directory: {candidate}")
    if candidate.is_symlink() or _is_reparse_point(requested_metadata) or _is_reparse_point(metadata):
        raise ArtifactManifestError("linked_path", "Artifact root cannot be a link or reparse point.")
    return resolved


def _relative_path(root: Path, path: Path) -> str:
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ArtifactManifestError("path_escape", "An artifact escaped the selected root.") from exc
    _validate_relative_path(relative)
    return relative


def _validate_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ArtifactManifestError("invalid_manifest", "Artifact paths must be non-empty strings.")
    if len(value.encode("utf-8")) > MAX_RELATIVE_PATH_BYTES:
        raise ArtifactManifestError("path_too_long", "An artifact relative path exceeds the safe limit.")
    if "\\" in value or "\x00" in value:
        raise ArtifactManifestError(
            "invalid_manifest", "Artifact paths must use portable forward-slash syntax."
        )
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or value != parsed.as_posix() or any(part in {"", ".", ".."} for part in parsed.parts):
        raise ArtifactManifestError(
            "path_escape", f"Artifact manifest path is not a contained relative path: {value!r}"
        )
    return value


def _same_open_file(before: os.stat_result, opened: os.stat_result) -> bool:
    # Windows DirEntry metadata can report a zero inode/device even when fstat
    # reports the real file identity.  Size and nanosecond mtime are portable;
    # compare identity fields only when both APIs supplied meaningful values.
    if before.st_size != opened.st_size or before.st_mtime_ns != opened.st_mtime_ns:
        return False
    for field in ("st_dev", "st_ino"):
        left = getattr(before, field, 0)
        right = getattr(opened, field, 0)
        if left and right and left != right:
            return False
    return True


def _hash_regular_file(
    path: Path,
    before: os.stat_result,
    *,
    max_bytes: int,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    consumed = 0
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or not _same_open_file(before, opened):
                raise ArtifactManifestError(
                    "artifact_changed", f"Artifact changed while it was being opened: {path.name}"
                )
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                consumed += len(chunk)
                if consumed > max_bytes:
                    raise ArtifactManifestError(
                        "byte_limit_exceeded",
                        "Artifact tree exceeded its byte limit while a changing file was read.",
                    )
                digest.update(chunk)
            after = os.fstat(handle.fileno())
    except ArtifactManifestError:
        raise
    except OSError as exc:
        raise ArtifactManifestError(
            "artifact_unreadable", f"Artifact could not be read: {path.name}"
        ) from exc
    if consumed != opened.st_size or not _same_open_file(opened, after):
        raise ArtifactManifestError(
            "artifact_changed", f"Artifact changed while it was being hashed: {path.name}"
        )
    return consumed, digest.hexdigest()


def inventory_tree(
    root: os.PathLike[str] | str,
    *,
    limits: ScanLimits | None = None,
) -> tuple[list[dict[str, object]], Path]:
    """Return a deterministic file inventory and the canonical artifact root.

    Directory links, file links, Windows reparse points, special files, path
    escapes, over-limit trees, and files that change during hashing fail closed.
    """

    effective_limits = (limits or ScanLimits()).validate()
    canonical_root = _resolve_artifact_root(root)
    pending = [canonical_root]
    entries_seen = 0
    files_seen = 0
    total_bytes = 0
    records: list[dict[str, object]] = []
    casefold_paths: set[str] = set()

    while pending:
        directory = pending.pop()
        try:
            children = sorted(os.scandir(directory), key=lambda item: (item.name.casefold(), item.name))
        except OSError as exc:
            raise ArtifactManifestError(
                "artifact_unreadable", f"Artifact directory could not be read: {_relative_path(canonical_root, directory) if directory != canonical_root else '.'}"
            ) from exc

        directories: list[Path] = []
        for child in children:
            entries_seen += 1
            if entries_seen > effective_limits.max_entries:
                raise ArtifactManifestError(
                    "entry_limit_exceeded",
                    f"Artifact tree exceeds the {effective_limits.max_entries}-entry scan limit.",
                )
            child_path = Path(child.path)
            relative = _relative_path(canonical_root, child_path)
            folded = relative.casefold()
            if folded in casefold_paths:
                raise ArtifactManifestError(
                    "ambiguous_path", f"Artifact paths collide under case-insensitive lookup: {relative}"
                )
            casefold_paths.add(folded)
            try:
                metadata = child.stat(follow_symlinks=False)
            except OSError as exc:
                raise ArtifactManifestError(
                    "artifact_unreadable", f"Artifact metadata could not be read: {relative}"
                ) from exc
            if child.is_symlink() or stat.S_ISLNK(metadata.st_mode) or _is_reparse_point(metadata):
                raise ArtifactManifestError(
                    "linked_path", f"Links and reparse points are not allowed in artifact trees: {relative}"
                )

            try:
                resolved = child_path.resolve(strict=True)
            except OSError as exc:
                raise ArtifactManifestError(
                    "artifact_unreadable", f"Artifact could not be resolved: {relative}"
                ) from exc
            if not _inside(resolved, canonical_root):
                raise ArtifactManifestError("path_escape", f"Artifact escaped the selected root: {relative}")

            if stat.S_ISDIR(metadata.st_mode):
                directories.append(resolved)
                continue
            if not stat.S_ISREG(metadata.st_mode):
                raise ArtifactManifestError(
                    "special_file", f"Only regular files are allowed in artifact trees: {relative}"
                )

            files_seen += 1
            if files_seen > effective_limits.max_files:
                raise ArtifactManifestError(
                    "file_limit_exceeded",
                    f"Artifact tree exceeds the {effective_limits.max_files}-file scan limit.",
                )
            if metadata.st_size < 0 or metadata.st_size > effective_limits.max_total_bytes - total_bytes:
                raise ArtifactManifestError(
                    "byte_limit_exceeded",
                    f"Artifact tree exceeds the {effective_limits.max_total_bytes}-byte scan limit.",
                )
            size_bytes, sha256 = _hash_regular_file(
                resolved,
                metadata,
                max_bytes=effective_limits.max_total_bytes - total_bytes,
            )
            total_bytes += size_bytes
            records.append({"path": relative, "size_bytes": size_bytes, "sha256": sha256})

        # Reverse-push so the lexicographically first directory is processed first.
        pending.extend(reversed(directories))

    records.sort(key=lambda record: str(record["path"]))
    return records, canonical_root


def _canonical_yaml(value: object) -> bytes:
    try:
        return (ENCODING + "\n" + yaml_data.dumps(value, sort_keys=True,
            max_bytes=MAX_MANIFEST_BYTES)).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ArtifactManifestError("invalid_metadata", "Metadata must be finite YAML data.") from exc


def _inventory_sha256(files: Sequence[Mapping[str, object]], *, original=False) -> str:
    encoded = legacy.identity_bytes(files) if original else _canonical_yaml(files)
    return hashlib.sha256(encoded).hexdigest()


def _validate_parameters(parameters: object, *, original=False) -> dict[str, Any]:
    if parameters is None:
        return {}
    if not isinstance(parameters, dict):
        raise ArtifactManifestError("invalid_metadata", "parameters must be a mapping.")

    nodes = 0

    def visit(value: object, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > MAX_PARAMETER_NODES or depth > MAX_PARAMETER_DEPTH:
            raise ArtifactManifestError("invalid_metadata", "parameters exceed the structural limit.")
        if value is None or isinstance(value, (bool, int, str)):
            return
        if isinstance(value, float):
            if value != value or value in {float("inf"), float("-inf")}:
                raise ArtifactManifestError("invalid_metadata", "parameters contain a non-finite number.")
            return
        if isinstance(value, list):
            for item in value:
                visit(item, depth + 1)
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str) or not key or len(key.encode("utf-8")) > 512:
                    raise ArtifactManifestError("invalid_metadata", "parameters contain an invalid key.")
                visit(item, depth + 1)
            return
        raise ArtifactManifestError("invalid_metadata", "parameters contain an unsupported typed value.")

    visit(parameters, 0)
    encoded = legacy.identity_bytes(parameters) if original else _canonical_yaml(parameters)
    if len(encoded) > MAX_PARAMETERS_BYTES:
        raise ArtifactManifestError(
            "invalid_metadata", f"parameters exceed the {MAX_PARAMETERS_BYTES}-byte limit."
        )
    return deepcopy(parameters)


def _validate_producer(producer: object, version: object = None) -> dict[str, str]:
    if not isinstance(producer, str) or not _PRODUCER_RE.fullmatch(producer):
        raise ArtifactManifestError(
            "invalid_metadata",
            "producer must be a 1-128 character stable identifier using letters, digits, . _ : / or -.",
        )
    result = {"id": producer}
    if version is not None:
        if not isinstance(version, str) or not version or len(version.encode("utf-8")) > 128:
            raise ArtifactManifestError("invalid_metadata", "producer version is invalid or too long.")
        result["version"] = version
    return result


def _normalize_created_at(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 64:
        raise ArtifactManifestError("invalid_metadata", "created_at must be a bounded ISO-8601 string.")
    candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ArtifactManifestError(
            "invalid_metadata", "created_at must be a valid ISO-8601 timestamp."
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ArtifactManifestError("invalid_metadata", "created_at must include a UTC offset.")
    normalized = parsed.astimezone(timezone.utc)
    timespec = "microseconds" if normalized.microsecond else "seconds"
    return normalized.isoformat(timespec=timespec).replace("+00:00", "Z")


def build_manifest(
    root: os.PathLike[str] | str,
    *,
    producer: str,
    producer_version: str | None = None,
    source_sha256: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    created_at: str | None = None,
    limits: ScanLimits | None = None,
) -> dict[str, Any]:
    """Build an in-memory structural manifest without writing any file."""

    files, _canonical_root = inventory_tree(root, limits=limits)
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "encoding": ENCODING,
        "artifact_root": ".",
        "evidence_classification": EVIDENCE_CLASSIFICATION,
        "claims": {
            "solver_execution": False,
            "convergence": False,
            "scientific_validity": False,
        },
        "hash_algorithm": HASH_ALGORITHM,
        "producer": _validate_producer(producer, producer_version),
        "parameters": _validate_parameters(parameters),
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(int(record["size_bytes"]) for record in files),
        "inventory_sha256": _inventory_sha256(files),
    }
    if source_sha256 is not None:
        if not isinstance(source_sha256, str) or not _SHA256_RE.fullmatch(source_sha256):
            raise ArtifactManifestError("invalid_metadata", "source_sha256 must contain 64 hexadecimal characters.")
        document["source"] = {"sha256": source_sha256.lower()}
    if created_at is not None:
        document["created_at"] = _normalize_created_at(created_at)
    return validate_manifest_document(document)


def read_manifest(path: os.PathLike[str] | str) -> dict[str, Any]:
    """Read explicit current YAML2 or original JSON1; no format fallback."""

    candidate = Path(path)
    try:
        metadata = candidate.stat(follow_symlinks=False)
    except OSError as exc:
        raise ArtifactManifestError("manifest_unreadable", f"Manifest is unavailable: {candidate}") from exc
    if candidate.is_symlink() or _is_reparse_point(metadata) or not stat.S_ISREG(metadata.st_mode):
        raise ArtifactManifestError("manifest_unreadable", "Manifest must be a regular, unlinked file.")
    if metadata.st_size <= 0 or metadata.st_size > MAX_MANIFEST_BYTES:
        raise ArtifactManifestError(
            "manifest_unreadable", f"Manifest must be 1-{MAX_MANIFEST_BYTES} bytes."
        )
    try:
        payload = candidate.read_bytes()
        if len(payload) > MAX_MANIFEST_BYTES:
            raise ArtifactManifestError("manifest_unreadable", "Manifest grew beyond the read limit.")
        if candidate.suffix.lower() in {".yaml", ".yml"}:
            document = yaml_data.loads(payload, max_bytes=MAX_MANIFEST_BYTES)
            if not isinstance(document, dict) or document.get("schema") != SCHEMA:
                raise ArtifactManifestError("invalid_manifest", "Current YAML path requires manifest schema2.")
        elif candidate.suffix.lower() == ".json":
            document = legacy.read_original(payload)
            if not isinstance(document, dict) or document.get("schema") != legacy.SCHEMA:
                raise ArtifactManifestError("invalid_manifest", "Original JSON path requires original schema1.")
        else:
            raise ArtifactManifestError("manifest_unreadable", "Expected current YAML or explicit original JSON manifest.")
    except ArtifactManifestError:
        raise
    except legacy.LegacyArtifactError as exc:
        raise ArtifactManifestError(exc.code, str(exc)) from exc
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ArtifactManifestError("manifest_unreadable", "Manifest data is invalid.") from exc
    return validate_manifest_document(document)


def validate_manifest_document(document: object) -> dict[str, Any]:
    """Validate the closed result-artifact manifest contract."""

    if not isinstance(document, dict):
        raise ArtifactManifestError("invalid_manifest", "Manifest root must be a mapping.")
    keys = set(document)
    original = document.get("schema") == legacy.SCHEMA
    required = _MANIFEST_REQUIRED_KEYS if original else _MANIFEST_REQUIRED_KEYS | {"encoding"}
    if not required <= keys or keys - (required | _MANIFEST_OPTIONAL_KEYS):
        raise ArtifactManifestError("invalid_manifest", "Manifest has missing or unsupported top-level fields.")
    if not original and (document["schema"] != SCHEMA or document.get("encoding") != ENCODING):
        raise ArtifactManifestError("invalid_manifest", f"Unsupported manifest schema: {document['schema']!r}")
    if document["artifact_root"] != "." or document["evidence_classification"] != EVIDENCE_CLASSIFICATION:
        raise ArtifactManifestError("invalid_manifest", "Manifest root or evidence classification is invalid.")
    if document["hash_algorithm"] != HASH_ALGORITHM:
        raise ArtifactManifestError("invalid_manifest", "Manifest hash algorithm must be sha256.")
    if document["claims"] != {
        "solver_execution": False,
        "convergence": False,
        "scientific_validity": False,
    }:
        raise ArtifactManifestError(
            "invalid_manifest", "Generated-result manifests cannot assert solver or scientific claims."
        )
    producer = document["producer"]
    if not isinstance(producer, dict) or set(producer) not in ({"id"}, {"id", "version"}):
        raise ArtifactManifestError("invalid_manifest", "Manifest producer object is invalid.")
    normalized_producer = _validate_producer(producer.get("id"), producer.get("version"))
    normalized_parameters = _validate_parameters(document["parameters"], original=original)

    files = document["files"]
    if not isinstance(files, list) or len(files) > HARD_MAX_FILES:
        raise ArtifactManifestError("invalid_manifest", "Manifest file inventory is missing or too large.")
    normalized_files: list[dict[str, object]] = []
    folded_paths: set[str] = set()
    for record in files:
        if not isinstance(record, dict) or set(record) != {"path", "size_bytes", "sha256"}:
            raise ArtifactManifestError("invalid_manifest", "Manifest contains an invalid file record.")
        relative = _validate_relative_path(record["path"])
        folded = relative.casefold()
        if folded in folded_paths:
            raise ArtifactManifestError("invalid_manifest", "Manifest contains duplicate or ambiguous paths.")
        folded_paths.add(folded)
        size_bytes = record["size_bytes"]
        sha256 = record["sha256"]
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or not 0 <= size_bytes <= HARD_MAX_TOTAL_BYTES:
            raise ArtifactManifestError("invalid_manifest", f"Manifest has an invalid byte count for {relative}.")
        if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
            raise ArtifactManifestError("invalid_manifest", f"Manifest has an invalid SHA-256 for {relative}.")
        normalized_files.append(
            {"path": relative, "size_bytes": size_bytes, "sha256": sha256.lower()}
        )
    if normalized_files != sorted(normalized_files, key=lambda record: str(record["path"])):
        raise ArtifactManifestError("invalid_manifest", "Manifest file inventory is not sorted by path.")

    file_count = document["file_count"]
    total_bytes = document["total_bytes"]
    if isinstance(file_count, bool) or not isinstance(file_count, int) or file_count != len(normalized_files):
        raise ArtifactManifestError("invalid_manifest", "Manifest file_count does not match its inventory.")
    expected_total = sum(int(record["size_bytes"]) for record in normalized_files)
    if (
        isinstance(total_bytes, bool)
        or not isinstance(total_bytes, int)
        or total_bytes != expected_total
        or expected_total > HARD_MAX_TOTAL_BYTES
    ):
        raise ArtifactManifestError("invalid_manifest", "Manifest total_bytes does not match its inventory.")
    inventory_sha256 = document["inventory_sha256"]
    if not isinstance(inventory_sha256, str) or inventory_sha256.lower() != _inventory_sha256(normalized_files, original=original):
        raise ArtifactManifestError("invalid_manifest", "Manifest inventory_sha256 does not match its inventory.")

    normalized: dict[str, Any] = {
        **document,
        "producer": normalized_producer,
        "parameters": normalized_parameters,
        "files": normalized_files,
        "inventory_sha256": inventory_sha256.lower(),
    }
    if "source" in document:
        source = document["source"]
        if not isinstance(source, dict) or set(source) != {"sha256"}:
            raise ArtifactManifestError("invalid_manifest", "Manifest source object is invalid.")
        source_digest = source["sha256"]
        if not isinstance(source_digest, str) or not _SHA256_RE.fullmatch(source_digest):
            raise ArtifactManifestError("invalid_manifest", "Manifest source SHA-256 is invalid.")
        normalized["source"] = {"sha256": source_digest.lower()}
    if "created_at" in document:
        normalized["created_at"] = _normalize_created_at(document["created_at"])
        if normalized["created_at"] != document["created_at"]:
            raise ArtifactManifestError("invalid_manifest", "Manifest created_at is not normalized UTC.")
    return normalized


def _manifest_bytes(document: Mapping[str, Any]) -> bytes:
    validated = validate_manifest_document(dict(document))
    if validated["schema"] != SCHEMA:
        raise ArtifactManifestError("original_read_only", "Original manifests cannot be republished or resealed.")
    return yaml_data.dumps(validated, sort_keys=True, max_bytes=MAX_MANIFEST_BYTES).encode("utf-8")


def publish_manifest(
    root: os.PathLike[str] | str,
    output: os.PathLike[str] | str,
    document: Mapping[str, Any],
) -> Path:
    """Publish a new manifest outside the artifact root without overwriting."""

    canonical_root = _resolve_artifact_root(root)
    destination = Path(output)
    if destination.suffix.lower() not in {".yaml", ".yml"}:
        raise ArtifactManifestError("invalid_output", "New manifests require .yaml or .yml.")
    if destination.with_suffix(".json").exists():
        raise ArtifactManifestError("original_read_only", "Do not reseal an original manifest in place.")
    if destination.name in {"", ".", ".."}:
        raise ArtifactManifestError("invalid_output", "Manifest output must name a file.")
    try:
        parent = destination.parent.resolve(strict=True)
        parent_metadata = parent.stat(follow_symlinks=False)
        requested_parent_metadata = destination.parent.lstat()
    except OSError as exc:
        raise ArtifactManifestError("invalid_output", "Manifest output parent is unavailable.") from exc
    if (
        not stat.S_ISDIR(parent_metadata.st_mode)
        or destination.parent.is_symlink()
        or _is_reparse_point(requested_parent_metadata)
        or _is_reparse_point(parent_metadata)
    ):
        raise ArtifactManifestError("invalid_output", "Manifest output parent must be an unlinked directory.")
    resolved_destination = parent / destination.name
    if _inside(resolved_destination, canonical_root):
        raise ArtifactManifestError(
            "output_inside_root", "Manifest output must be outside the artifact root it describes."
        )
    payload = _manifest_bytes(document)
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ArtifactManifestError("invalid_manifest", "Serialized manifest exceeds the safe size limit.")

    descriptor: int | None = None
    created = False
    try:
        descriptor = os.open(resolved_destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created = True
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ArtifactManifestError("output_exists", "Manifest output already exists; overwrite is forbidden.") from exc
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        if created:
            try:
                resolved_destination.unlink()
            except OSError:
                pass
        raise ArtifactManifestError("publication_failed", "Manifest could not be published.") from exc
    return resolved_destination


def create_manifest(
    root: os.PathLike[str] | str,
    output: os.PathLike[str] | str,
    **build_options: Any,
) -> tuple[dict[str, Any], Path]:
    """Build and exclusively publish a new result-artifact manifest."""

    document = build_manifest(root, **build_options)
    return document, publish_manifest(root, output, document)


def verify_manifest(
    root: os.PathLike[str] | str,
    manifest: os.PathLike[str] | str | Mapping[str, Any],
    *,
    limits: ScanLimits | None = None,
) -> dict[str, Any]:
    """Verify that a current result tree exactly matches a manifest."""

    expected = read_manifest(manifest) if isinstance(manifest, (str, os.PathLike)) else validate_manifest_document(dict(manifest))
    actual_files, _canonical_root = inventory_tree(root, limits=limits)
    if actual_files != expected["files"]:
        expected_by_path = {record["path"]: record for record in expected["files"]}
        actual_by_path = {record["path"]: record for record in actual_files}
        missing = sorted(set(expected_by_path) - set(actual_by_path))
        unexpected = sorted(set(actual_by_path) - set(expected_by_path))
        changed = sorted(
            path
            for path in set(expected_by_path) & set(actual_by_path)
            if expected_by_path[path] != actual_by_path[path]
        )
        details = []
        if missing:
            details.append(f"missing={missing[:5]!r}")
        if unexpected:
            details.append(f"unexpected={unexpected[:5]!r}")
        if changed:
            details.append(f"changed={changed[:5]!r}")
        raise VerificationMismatch("Artifact inventory differs from the manifest (" + ", ".join(details) + ").")
    if _inventory_sha256(actual_files, original=expected["schema"] == legacy.SCHEMA) != expected["inventory_sha256"]:
        raise VerificationMismatch("Artifact inventory digest differs from the manifest.")
    return {
        "ok": True,
        "manifest_schema": expected["schema"],
        "schema": SCHEMA,
        "encoding": ENCODING,
        "evidence_classification": EVIDENCE_CLASSIFICATION,
        "file_count": len(actual_files),
        "total_bytes": sum(int(record["size_bytes"]) for record in actual_files),
        "inventory_sha256": expected["inventory_sha256"],
    }


def _manifest_input(
    value: os.PathLike[str] | str | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(value, (str, os.PathLike)):
        return read_manifest(value)
    return validate_manifest_document(value)


def _comparison_snapshot(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact, non-interpretive provenance recorded by one manifest."""

    return {
        "schema": document["schema"],
        "encoding": document.get("encoding", "original-json/1"),
        "inventory_sha256": document["inventory_sha256"],
        "file_count": document["file_count"],
        "total_bytes": document["total_bytes"],
        "producer": document["producer"],
        "source": document.get("source"),
        "created_at": document.get("created_at"),
        "parameters_sha256": hashlib.sha256(
            (legacy.identity_bytes(document["parameters"]) if document["schema"] == legacy.SCHEMA else _canonical_yaml(document["parameters"]))
        ).hexdigest(),
    }


def _content_path_groups(
    records: Sequence[Mapping[str, object]],
) -> dict[tuple[str, int], list[str]]:
    groups: dict[tuple[str, int], list[str]] = {}
    for record in records:
        identity = (str(record["sha256"]), int(record["size_bytes"]))
        groups.setdefault(identity, []).append(str(record["path"]))
    return groups


def compare_manifests(
    baseline: os.PathLike[str] | str | Mapping[str, Any],
    candidate: os.PathLike[str] | str | Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two validated manifest snapshots without reading artifacts.

    Cross-path groups report only equality of the SHA-256 and byte-count values
    recorded by both manifests.  They deliberately do not label a relationship
    as a rename, copy, producer lineage, solver run, or scientific result.
    Call :func:`verify_manifest` separately when current artifact bytes must be
    checked against either snapshot.
    """

    baseline_document = _manifest_input(baseline)
    candidate_document = _manifest_input(candidate)
    baseline_by_path = {
        str(record["path"]): record for record in baseline_document["files"]
    }
    candidate_by_path = {
        str(record["path"]): record for record in candidate_document["files"]
    }

    baseline_paths = set(baseline_by_path)
    candidate_paths = set(candidate_by_path)
    common_paths = baseline_paths & candidate_paths
    unchanged_paths = sorted(
        path
        for path in common_paths
        if baseline_by_path[path] == candidate_by_path[path]
    )
    changed = [
        {
            "path": path,
            "baseline": {
                "size_bytes": baseline_by_path[path]["size_bytes"],
                "sha256": baseline_by_path[path]["sha256"],
            },
            "candidate": {
                "size_bytes": candidate_by_path[path]["size_bytes"],
                "sha256": candidate_by_path[path]["sha256"],
            },
        }
        for path in sorted(common_paths)
        if baseline_by_path[path] != candidate_by_path[path]
    ]
    removed = [
        dict(baseline_by_path[path])
        for path in sorted(baseline_paths - candidate_paths)
    ]
    added = [
        dict(candidate_by_path[path])
        for path in sorted(candidate_paths - baseline_paths)
    ]

    baseline_content = _content_path_groups(baseline_document["files"])
    candidate_content = _content_path_groups(candidate_document["files"])
    cross_path_byte_identity = []
    for sha256, size_bytes in sorted(set(baseline_content) & set(candidate_content)):
        old_paths = sorted(baseline_content[(sha256, size_bytes)])
        new_paths = sorted(candidate_content[(sha256, size_bytes)])
        if old_paths != new_paths:
            cross_path_byte_identity.append(
                {
                    "sha256": sha256,
                    "size_bytes": size_bytes,
                    "baseline_paths": old_paths,
                    "candidate_paths": new_paths,
                }
            )

    metadata_fields = ("producer", "source", "parameters", "created_at")
    metadata_changes = [
        field
        for field in metadata_fields
        if baseline_document.get(field) != candidate_document.get(field)
    ]
    report: dict[str, Any] = {
        "schema": COMPARISON_SCHEMA,
        "encoding": ENCODING,
        "evidence_classification": EVIDENCE_CLASSIFICATION,
        "hash_algorithm": HASH_ALGORITHM,
        "claims": {
            "solver_execution": False,
            "convergence": False,
            "scientific_validity": False,
            "copy_or_rename_lineage": False,
        },
        "baseline": _comparison_snapshot(baseline_document),
        "candidate": _comparison_snapshot(candidate_document),
        "identical_inventory": (
            baseline_document["files"] == candidate_document["files"]
        ),
        "identical_manifest": baseline_document == candidate_document,
        "metadata_changes": metadata_changes,
        "summary": {
            "unchanged_path_count": len(unchanged_paths),
            "changed_path_count": len(changed),
            "removed_path_count": len(removed),
            "added_path_count": len(added),
            "cross_path_byte_identity_group_count": len(cross_path_byte_identity),
        },
        "unchanged_paths": unchanged_paths,
        "changed": changed,
        "removed": removed,
        "added": added,
        "cross_path_byte_identity": cross_path_byte_identity,
    }
    report["comparison_sha256"] = hashlib.sha256(_canonical_yaml(report)).hexdigest()
    return report


def _parse_parameters(value: str | None) -> dict[str, Any]:
    if value is None:
        return {}
    if len(value.encode("utf-8")) > MAX_PARAMETERS_BYTES:
        raise ArtifactManifestError("invalid_metadata", "parameters YAML exceeds the safe size limit.")
    try:
        parsed = yaml_data.loads(value, max_bytes=MAX_PARAMETERS_BYTES, max_depth=MAX_PARAMETER_DEPTH, max_nodes=MAX_PARAMETER_NODES)
    except ArtifactManifestError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ArtifactManifestError("invalid_metadata", "parameters must be valid YAML.") from exc
    return _validate_parameters(parsed)


def _add_limits(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-entries", type=int, default=DEFAULT_MAX_ENTRIES)
    parser.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    parser.add_argument("--max-total-bytes", type=int, default=DEFAULT_MAX_TOTAL_BYTES)


def _limits_from_args(args: argparse.Namespace) -> ScanLimits:
    return ScanLimits(
        max_entries=args.max_entries,
        max_files=args.max_files,
        max_total_bytes=args.max_total_bytes,
    ).validate()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create", help="create a new manifest without overwriting")
    create.add_argument("--root", required=True, type=Path)
    create.add_argument("--output", required=True, type=Path)
    create.add_argument("--producer", required=True)
    create.add_argument("--producer-version")
    create.add_argument("--source-sha256")
    create.add_argument("--parameters-yaml")
    create.add_argument("--created-at")
    _add_limits(create)

    verify = subparsers.add_parser("verify", help="verify an artifact tree against a manifest")
    verify.add_argument("--root", required=True, type=Path)
    verify.add_argument("--manifest", required=True, type=Path)
    _add_limits(verify)

    compare = subparsers.add_parser(
        "compare", help="compare two manifests without reading their artifact trees"
    )
    compare.add_argument("--baseline-manifest", required=True, type=Path)
    compare.add_argument("--candidate-manifest", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "create":
            limits = _limits_from_args(args)
            document, output = create_manifest(
                args.root,
                args.output,
                producer=args.producer,
                producer_version=args.producer_version,
                source_sha256=args.source_sha256,
                parameters=_parse_parameters(args.parameters_yaml),
                created_at=args.created_at,
                limits=limits,
            )
            result = {
                "ok": True,
                "manifest": str(output),
                "schema": SCHEMA,
                "encoding": ENCODING,
                "evidence_classification": EVIDENCE_CLASSIFICATION,
                "file_count": document["file_count"],
                "total_bytes": document["total_bytes"],
                "inventory_sha256": document["inventory_sha256"],
            }
        elif args.command == "verify":
            limits = _limits_from_args(args)
            result = verify_manifest(args.root, args.manifest, limits=limits)
        else:
            result = compare_manifests(
                args.baseline_manifest,
                args.candidate_manifest,
            )
    except VerificationMismatch as exc:
        print(yaml_data.dumps({"schema": "metaclaw.result-artifact-cli/2", "encoding": ENCODING, "ok": False, "error": {"code": exc.code, "message": str(exc)}}), file=sys.stderr)
        return 3
    except ArtifactManifestError as exc:
        print(yaml_data.dumps({"schema": "metaclaw.result-artifact-cli/2", "encoding": ENCODING, "ok": False, "error": {"code": exc.code, "message": str(exc)}}), file=sys.stderr)
        return 2
    print(yaml_data.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
