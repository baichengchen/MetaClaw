"""Pure source-bound construction plans and create-only verified file staging.

No solver, native client, downloaded script, or admission service is imported.
Source descriptions remain byte-identical; reviewed normalization is a separate
in-memory construction step. All filesystem roots come from the caller.
"""
from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time
from typing import Any, Callable, Iterable, Mapping


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "\0" in value:
        raise ValueError(f"{field} must be a nonempty identifier")
    return value


def _relative(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("A relative file path must be a string")
    text = value.replace("\\", "/")
    parts = text.split("/")
    if not text or any(part in {"", ".", ".."} for part in parts) or PurePosixPath(text).is_absolute():
        raise ValueError(f"Unsafe relative file path {value!r}")
    for part in parts:
        if any(character in part for character in ':<>"|?*\0') or part.endswith((".", " ")):
            raise ValueError(f"Unsafe relative file path {value!r}")
        if re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part, re.IGNORECASE):
            raise ValueError(f"Reserved native filename in {value!r}")
    return PurePosixPath(text).as_posix()


def _root(value: Any) -> Path:
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("An explicit absolute root without parent traversal is required")
    return path


def _binding(value: Mapping[str, Any]) -> tuple[str, int]:
    digest, size = value.get("sha256"), value.get("size")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("Every source file requires a SHA-256 binding")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("Every source file requires a positive byte-count binding")
    return digest.lower(), size


def plan_design(record: Mapping[str, Any], *, source_root: Any, job_id: str | None = None) -> dict[str, Any]:
    """Plan one copied design record without accessing files.

    Required record keys: source_identity, selected_input={relative_path,
    sha256,size}. Each optional assets entry declares path (relative to the
    selected source document), source_relative_path (relative to source_root), sha256,size.
    All remaining record data, including assumptions, is retained verbatim.
    """
    source = _root(source_root)
    identity = _identifier(record.get("source_identity"), "source_identity")
    job_id = _identifier(job_id if job_id is not None else record.get("job_id"), "job_id")
    if "/" in _relative(job_id):
        raise ValueError("job_id must be a single safe path component")
    selected = record.get("selected_input")
    if not isinstance(selected, Mapping):
        raise ValueError("A bound selected_input record is required")
    selected_relative = _relative(selected.get("relative_path"))
    selected_hash, selected_size = _binding(selected)
    files = [{"source_path": str(source / selected_relative), "relative_path": f"inputs/{job_id}/simir_input{PurePosixPath(selected_relative).suffix}",
              "sha256": selected_hash, "size": selected_size, "role": "original_selected_simir"}]
    seen = {files[0]["relative_path"].casefold()}
    assets = record.get("assets", [])
    if not isinstance(assets, list):
        raise ValueError("assets must be a list of explicit file bindings")
    for asset in assets:
        if not isinstance(asset, Mapping):
            raise ValueError("Each asset must be a file binding")
        local_name = _relative(asset.get("path"))
        source_name = _relative(asset.get("source_relative_path"))
        digest, size = _binding(asset)
        destination = f"inputs/{job_id}/{local_name}"
        if destination.casefold() in seen:
            raise ValueError("Two source files map to the same staged path")
        seen.add(destination.casefold())
        files.append({"source_path": str(source / source_name), "relative_path": destination,
                      "sha256": digest, "size": size, "role": "imported_geometry_asset"})
    return {"source_identity": identity, "job_id": job_id,
            "pilot_id": str(record.get("pilot_id") or job_id),
            "input": files[0]["relative_path"], "sha256": selected_hash,
            "output": f"outputs/{job_id}/model.aedt", "files": files,
            "source_record": copy.deepcopy(dict(record)), "source_bytes_preserved": True}


def plan(records: Iterable[Mapping[str, Any]], *, source_root: Any, staging_root: Any) -> dict[str, Any]:
    """Build a deterministic plan, retaining source identities and assumptions."""
    source, destination = _root(source_root), _root(staging_root)
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Source and staging roots must not overlap")
    jobs, identities, ids = [], set(), set()
    for index, record in enumerate(records, 1):
        job = plan_design(record, source_root=source, job_id=record.get("job_id", f"{index:04d}"))
        if job["source_identity"] in identities or job["job_id"].casefold() in ids:
            raise ValueError("Source identities and job IDs must be distinct")
        identities.add(job["source_identity"])
        ids.add(job["job_id"].casefold())
        jobs.append(job)
    if not jobs:
        raise ValueError("At least one bound design is required")
    files = [item for job in jobs for item in job["files"]]
    return {"schema": "metaclaw.hfss-construction-preparation/1", "source_root": str(source),
            "staging_root": str(destination), "jobs": jobs, "job_count": len(jobs),
            "file_count": len(files), "bytes": sum(item["size"] for item in files),
            "native_launched": False, "runtime_execution_manifest_created": False}


def _reject_links(path: Path, *, allow_missing: bool = False) -> None:
    """Reject symlinks and Windows junction/reparse components, including roots."""
    for component in (*reversed(path.parents), path):
        try:
            status = component.lstat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise
        if stat.S_ISLNK(status.st_mode) or getattr(status, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Symlink or reparse path is not an allowed staging input: {component}")


def _copy_identity(status: os.stat_result) -> tuple[int, ...]:
    # These fields agree for a path and its open descriptor on Windows.
    # Compare ctime separately within each source of metadata.
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns)


def _copy_stream(incoming: Any, outgoing: Any, chunk_size: int) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    while block := incoming.read(chunk_size):
        digest.update(block)
        outgoing.write(block)
        size += len(block)
    return digest.hexdigest(), size


def _hash_file(path: Path, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def stage_files(bindings: Iterable[Mapping[str, Any]], *, source_root: Any, staging_root: Any,
                chunk_size: int = 1024 * 1024, progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Stream exact source bytes into new files and retain verification receipts.

    Accepts relative_path or the existing bulk-plan runtime_relative_path key.
    Existing targets, even matching ones, are never replaced or reused. On
    failure an untrusted partial destination may remain in scratch; no success
    receipt is returned. No source is changed and no automatic deletion occurs.
    """
    source, destination = _root(source_root), _root(staging_root)
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Source and staging roots must not overlap")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    _reject_links(source)
    _reject_links(destination, allow_missing=True)
    if not source.is_dir():
        raise ValueError("Source root must be an existing directory")
    prepared, seen = [], set()
    for original in bindings:
        item = dict(original)
        relative = _relative(item.get("relative_path", item.get("runtime_relative_path")))
        if relative.casefold() in seen:
            raise ValueError("Duplicate staged file path")
        seen.add(relative.casefold())
        src = Path(item.get("source_path", ""))
        if not src.is_absolute() or ".." in src.parts or not src.is_relative_to(source):
            raise ValueError("Source file escapes the explicit source root")
        _relative(src.relative_to(source).as_posix())
        digest, size = _binding(item)
        target = destination / relative
        _reject_links(src)
        _reject_links(target, allow_missing=True)
        if target.exists():
            raise FileExistsError(f"Staging is create-only: {target}")
        if not stat.S_ISREG(src.stat().st_mode):
            raise ValueError("Source must be a regular file")
        prepared.append((src, target, {**item, "relative_path": relative, "sha256": digest, "size": size}))
    if not prepared:
        raise ValueError("At least one bound source file is required")
    started, receipts = time.perf_counter(), []
    for src, target, item in prepared:
        _reject_links(src)
        _reject_links(target, allow_missing=True)
        before = src.stat()
        target.parent.mkdir(parents=True, exist_ok=True)
        _reject_links(target.parent)
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        incoming_fd = os.open(src, os.O_RDONLY | getattr(os, "O_BINARY", 0) | nofollow)
        try:
            with os.fdopen(incoming_fd, "rb") as incoming:
                incoming_fd = None
                opened = os.fstat(incoming.fileno())
                if _copy_identity(opened) != _copy_identity(before):
                    raise RuntimeError("Source identity changed before copying")
                output_fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | nofollow, 0o600)
                with os.fdopen(output_fd, "wb") as outgoing:
                    actual_hash, actual_size = _copy_stream(incoming, outgoing, chunk_size)
                after_handle = os.fstat(incoming.fileno())
            _reject_links(src)
            _reject_links(target)
            after_path = src.stat()
            if (_copy_identity(opened) != _copy_identity(after_handle)
                    or opened.st_ctime_ns != after_handle.st_ctime_ns
                    or _copy_identity(before) != _copy_identity(after_path)
                    or before.st_ctime_ns != after_path.st_ctime_ns):
                raise RuntimeError("Source changed during copying; destination is untrusted")
            if actual_hash != item["sha256"] or actual_size != item["size"]:
                raise RuntimeError("Source bytes differ from the bound SHA-256/size; destination is untrusted")
            if _hash_file(target, chunk_size) != item["sha256"]:
                raise RuntimeError("Staged destination SHA-256 differs; destination is untrusted")
            receipts.append({**item, "destination_path": str(target), "source_sha256_verified": True,
                             "destination_sha256_verified": True, "source_stable_during_copy": True})
            if progress:
                progress({"files": len(receipts), "bytes": sum(item["size"] for item in receipts),
                          "elapsed_seconds": time.perf_counter() - started})
        finally:
            if incoming_fd is not None:
                os.close(incoming_fd)
    return {"schema": "metaclaw.hfss-construction-staging-receipt/1", "source_root": str(source),
            "staging_root": str(destination), "files": receipts, "file_count": len(receipts),
            "bytes": sum(item["size"] for item in receipts), "elapsed_seconds": time.perf_counter() - started,
            "source_files_changed": False, "native_launched": False, "runtime_execution_manifest_created": False}


def stage(prepared_plan: Mapping[str, Any], **options: Any) -> dict[str, Any]:
    """Stage an explicit plan; preserve source records and add no execution gate."""
    if prepared_plan.get("schema") != "metaclaw.hfss-construction-preparation/1":
        raise ValueError("Unknown construction preparation plan schema")
    jobs = prepared_plan.get("jobs", [])
    identities, ids = set(), set()
    for job in jobs:
        identity = _identifier(job.get("source_identity"), "source_identity")
        job_id = _identifier(job.get("job_id"), "job_id")
        if identity in identities or job_id.casefold() in ids:
            raise ValueError("Source identities and job IDs must be distinct")
        identities.add(identity)
        ids.add(job_id.casefold())
        expected = plan_design(job["source_record"], source_root=prepared_plan["source_root"], job_id=job_id)
        for field in ("source_identity", "input", "sha256", "output", "files"):
            if job.get(field) != expected[field]:
                raise ValueError(f"Prepared job {field} differs from the retained source record")
    return stage_files((item for job in jobs for item in job["files"]),
                       source_root=prepared_plan["source_root"], staging_root=prepared_plan["staging_root"], **options)
