#!/usr/bin/env python
"""Acquire pinned video models into the archive and a portable ComfyUI cache.

New acquisitions check the pinned Hugging Face revision's LFS SHA-256 metadata.
All new and reused files must match the manifest's SHA-256 and byte count.
Verified temporary copies are published atomically; partial runs exit nonzero.

Windows defaults remain in models/zoo.yaml. Other hosts must explicitly map
the canonical archive and select a local cache, or request --cache-only for a
disposable runtime cache whose canonical archive remains unchanged/unverified.
--cache-only can reuse a fully verified cache offline. Missing files still
require pinned upstream metadata before download.

--dry-run is offline and makes no filesystem changes. --sha256 is retained
for CLI compatibility; hashing is mandatory. Weights never enter this repo.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import socket
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid

from types import SimpleNamespace
import runpy
protocol = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] / 'service' / 'data_protocol.py')))

VIDEOGEN = Path(__file__).resolve().parent.parent
REPO_ROOT = VIDEOGEN.parent
ZOO_PATH = VIDEOGEN / "models" / "zoo.yaml"
SCHEMA = "metaclaw.open_weight_model_download_status/2"
RUN_NAME = "videogen-wave-1"
SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class AcquisitionError(ValueError):
    """Invalid acquisition input, identity, or storage state."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.0f} B" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024
    return str(n)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def existing_ancestor(path: Path) -> Path:
    while not path.exists():
        if path.parent == path:
            raise AcquisitionError(f"no existing storage ancestor for {path}")
        path = path.parent
    return path


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(existing_ancestor(path)).free


def volume_id(path: Path) -> int:
    # Several configured roots may share one underlying filesystem budget.
    return existing_ancestor(path).stat().st_dev


def relative_parts(value: str, label: str, *, single: bool = False) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise AcquisitionError(f"{label} must be a portable relative path")
    parts = tuple(value.split("/"))
    if not parts or (single and len(parts) != 1) or any(not SEGMENT.fullmatch(p) for p in parts):
        raise AcquisitionError(f"invalid {label}: {value!r}")
    return parts


def storage_root(value: str | Path, label: str, *, resolve_links: bool = True) -> Path:
    raw = str(value)
    if os.name != "nt" and (PureWindowsPath(raw).drive or "\\" in raw):
        raise AcquisitionError(f"{label} uses a Windows path; pass an explicit mapped --{label}")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise AcquisitionError(f"{label} must be an absolute path")
    # resolve() opens existing paths on Windows (including SMB shares). An
    # offline dry-run uses lexical normalization and makes no storage probes.
    path = path.resolve() if resolve_links else Path(os.path.abspath(path))
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise AcquisitionError(f"{label} must be outside the repository: {path}")
    return path


def within(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts).resolve()
    if path == root or root not in path.parents:
        raise AcquisitionError(f"storage path escapes its configured root: {path}")
    return path


def validate_models(zoo: dict, only: list[str] | None) -> list[dict]:
    models = zoo.get("models")
    if not isinstance(models, list) or not models or any(not isinstance(m, dict) for m in models):
        raise AcquisitionError("manifest must contain a nonempty models list")
    ids = [m.get("id") for m in models]
    if any(not isinstance(value, str) for value in ids) or len(ids) != len(set(ids)):
        raise AcquisitionError("model ids must be unique strings")
    if only and set(only) - set(ids):
        raise AcquisitionError(f"unknown model ids: {sorted(set(only) - set(ids))}")
    wanted = [m for m in models if not only or m["id"] in only]
    destinations: set[tuple[str, str]] = set()
    for model in wanted:
        relative_parts(model["id"], "model id", single=True)
        relative_parts(model["maker"], "maker", single=True)
        if len(relative_parts(model["repo"], "repository id")) != 2:
            raise AcquisitionError("repository id must be owner/name")
        if not re.fullmatch(r"[0-9a-f]{40}", model.get("revision_sha", "")):
            raise AcquisitionError(f"{model['id']}: revision_sha must be a pinned 40-digit commit")
        if not model.get("license") or not model.get("license_notes"):
            raise AcquisitionError(f"{model['id']}: license and reviewed restrictions are required")
        if not isinstance(model.get("files"), list) or not model["files"]:
            raise AcquisitionError(f"{model['id']}: files must be nonempty")
        paths = set()
        for spec in model["files"]:
            parts = relative_parts(spec["path"], "model file path")
            relative_parts(spec["comfy_folder"], "ComfyUI folder", single=True)
            if spec["path"] in paths:
                raise AcquisitionError(f"duplicate model file: {spec['path']}")
            paths.add(spec["path"])
            destination = (spec["comfy_folder"].casefold(), parts[-1].casefold())
            if destination in destinations:
                raise AcquisitionError(f"duplicate ComfyUI cache destination: {destination}")
            destinations.add(destination)
            if type(spec.get("bytes")) is not int or spec["bytes"] <= 0:
                raise AcquisitionError(f"{spec['path']}: positive byte count is required")
            if not re.fullmatch(r"[0-9a-f]{64}", spec.get("sha256", "")):
                raise AcquisitionError(f"{spec['path']}: pinned upstream SHA-256 is required")
        if model.get("total_bytes") != sum(f["bytes"] for f in model["files"]):
            raise AcquisitionError(f"{model['id']}: total_bytes does not match files")
    return wanted


def upstream_metadata(model: dict) -> dict:
    repo = urllib.parse.quote(model["repo"], safe="/")
    url = f"https://huggingface.co/api/models/{repo}/revision/{model['revision_sha']}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as response:
        return protocol.external.loads(response.read(protocol.MAX_BYTES + 1), max_bytes=protocol.MAX_BYTES)


def verify_upstream(model: dict) -> None:
    metadata = upstream_metadata(model)
    if metadata.get("sha") != model["revision_sha"]:
        raise AcquisitionError(f"{model['id']}: upstream resolved a different revision")
    siblings = {item["rfilename"]: item for item in metadata.get("siblings", [])}
    for spec in model["files"]:
        remote = siblings.get(spec["path"], {})
        lfs = remote.get("lfs") or {}
        if (remote.get("size") != spec["bytes"] or lfs.get("size") != spec["bytes"]
                or lfs.get("sha256") != spec["sha256"]):
            raise AcquisitionError(f"{spec['path']}: pinned upstream size/SHA-256 disagrees with manifest")


def verify_file(path: Path, spec: dict) -> bool:
    if not path.exists():
        return False
    if not path.is_file() or path.stat().st_size != spec["bytes"] or sha256_of(path) != spec["sha256"]:
        raise AcquisitionError(f"integrity mismatch, existing file preserved: {path}")
    return True


def publish_file(source: Path, destination: Path, spec: dict) -> None:
    """Do not expose a partial file or overwrite a conflicting existing file."""
    if verify_file(destination, spec):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".part", dir=destination.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(descriptor, "wb") as output, source.open("rb") as stream:
            shutil.copyfileobj(stream, output, length=1 << 24)
            output.flush()
            os.fsync(output.fileno())
        if not verify_file(temporary, spec):
            raise AcquisitionError(f"copy did not produce a file: {destination}")
        if not verify_file(destination, spec):
            os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_yaml(path: Path, value: dict) -> None:
    protocol.write_atomic(path, value)


@contextmanager
def acquisition_lock(cache_root: Path, catalog: Path):
    """Fail on simultaneous acquisition or an unreconciled interrupted run."""
    owned = []
    try:
        for directory in sorted({cache_root, catalog}, key=str):
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / ".videogen-acquisition.lock"
            try:
                with path.open("x", encoding="utf-8") as output:
                    owned.append(path)
                    output.write(protocol.document({"pid": os.getpid(), "host": socket.gethostname(), "at": utc_now()}))
            except FileExistsError as exc:
                raise AcquisitionError(f"acquisition lock exists; reconcile the prior run before retrying: {path}") from exc
        yield
    finally:
        for path in reversed(owned):
            path.unlink(missing_ok=True)


def append_event(catalog: Path, event: dict) -> None:
    # Separate create-only events make interrupted writes visible without
    # modifying retained original JSONL streams or parsing an unbounded log.
    directory = catalog / f'download-events-{RUN_NAME}'
    directory.mkdir(parents=True, exist_ok=True)
    protocol.write_new(directory / (uuid.uuid4().hex + '.yaml'),
                       {**event, 'written_at_utc': utc_now()})


def plan_files(models: list[dict], archive: Path | None, cache: Path, staging: Path) -> list[dict]:
    plans = []
    for model in models:
        repo_name = model["repo"].split("/")[1]
        archive_dir = within(archive, model["maker"], repo_name) if archive else None
        staging_dir = within(staging, model["maker"], repo_name, model["revision_sha"])
        files = []
        for spec in model["files"]:
            archived = within(archive, model["maker"], repo_name, *PurePosixPath(spec["path"]).parts) if archive else None
            placed = within(cache, spec["comfy_folder"], PurePosixPath(spec["path"]).name)
            files.append({"spec": spec, "archived": archived, "placed": placed,
                          "archive_ok": verify_file(archived, spec) if archived else False,
                          "cache_ok": verify_file(placed, spec)})
        plans.append({"model": model, "archive_dir": archive_dir, "staging_dir": staging_dir, "files": files})
    return plans


def check_capacity(plans: list[dict], archive: Path | None, cache: Path, staging: Path, reserve: int) -> None:
    required = {cache: 0, staging: 0}
    if archive:
        required[archive] = 0
    for plan in plans:
        for item in plan["files"]:
            size = item["spec"]["bytes"]
            if archive:
                required[archive] += 0 if item["archive_ok"] else size
            required[cache] += 0 if item["cache_ok"] else size
            required[staging] += 0 if item["archive_ok"] or item["cache_ok"] else size
    volumes = {}
    for root, needed in required.items():
        key = volume_id(root)
        volume = volumes.setdefault(key, {"free": free_bytes(root), "needed": 0, "reserve": 0, "root": root})
        volume["needed"] += needed
        if root == archive:
            volume["reserve"] = reserve
    for volume in volumes.values():
        if volume["free"] - volume["needed"] < volume["reserve"]:
            raise AcquisitionError(f"insufficient space on {volume['root']}: {human(volume['free'])} free, "
                                   f"{human(volume['needed'])} needed, {human(volume['reserve'])} reserve")


def download_file(model: dict, spec: dict, staging_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(repo_id=model["repo"], filename=spec["path"], revision=model["revision_sha"],
                                local_dir=str(staging_dir), token=False)).resolve()
    if staging_dir not in path.parents:
        raise AcquisitionError("download returned a path outside its configured staging directory")
    return path


def acquire(plans: list[dict], archive: Path | None, cache: Path, catalog: Path, zoo: dict, manifest: Path) -> int:
    attempt_id = f"{RUN_NAME}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:12]}"
    host = socket.gethostname()
    failed = False
    for plan in plans:
        model = plan["model"]
        selected, errors = [], []
        append_event(catalog, {"attempt_id": attempt_id, "repo": model["repo"], "revision_sha": model["revision_sha"],
                               "status": "acquisition_started", "run_name": RUN_NAME, "cache_only": archive is None})
        for item in plan["files"]:
            spec = item["spec"]
            record = {"path": spec["path"], "expected_byte_count": spec["bytes"], "sha256": spec["sha256"]}
            start = time.monotonic()
            downloaded = None
            try:
                source = item["archived"] if item["archive_ok"] else item["placed"] if item["cache_ok"] else None
                if source is None:
                    print(f"downloading {spec['path']} ({human(spec['bytes'])})", flush=True)
                    downloaded = source = download_file(model, spec, plan["staging_dir"])
                if not verify_file(source, spec):
                    raise AcquisitionError(f"source file is missing: {source}")
                if archive:
                    publish_file(source, item["archived"], spec)
                publish_file(source, item["placed"], spec)
                record.update(byte_count=spec["bytes"], status="verified_complete", seconds=round(time.monotonic() - start, 1))
                if downloaded is not None:
                    downloaded.unlink()
                print(f"verified {'archive + cache' if archive else 'cache only'}: {spec['path']}")
            except Exception as exc:
                record.update(status="failed", error=str(exc))
                errors.append({"path": spec["path"], "error": str(exc)})
                print(f"ERROR {spec['path']}: {exc}", file=sys.stderr)
            selected.append(record)
        status = "completed_with_errors" if errors else "downloaded" if archive else "cache_ready"
        failed |= bool(errors)
        record = {
            "schema": SCHEMA, "run_name": RUN_NAME, "attempt_id": attempt_id,
            "maker": model["maker"], "repo": model["repo"], "revision_sha": model["revision_sha"],
            "license": model["license"], "license_notes": model["license_notes"], "gated": model.get("gated", False),
            "destination": str(plan["archive_dir"]) if archive else None, "local_cache": str(cache), "host": host,
            "archive_status": "verified" if archive and not errors else "partial" if archive else "unchanged_unverified_cache_only",
            "canonical_archive_root": zoo["archive_root"], "cache_only": archive is None,
            "selected_files": selected, "selected_byte_count": sum(s.get("byte_count", 0) for s in selected),
            "errors": errors, "status": status, "free_bytes_after": free_bytes(archive or cache), "written_at_utc": utc_now(),
        }
        atomic_yaml(catalog / f"resolved-catalog-{attempt_id}-{model['id']}.yaml", record)
        atomic_yaml(catalog / f"resolved-catalog-{RUN_NAME}-{model['id']}.yaml", record)
        append_event(catalog, {"attempt_id": attempt_id, "repo": model["repo"], "status": status, "run_name": RUN_NAME})
        if archive:
            model["status"] = "partial" if errors else "downloaded"
            canonical = zoo["archive_root"]
            path_type = PureWindowsPath if PureWindowsPath(canonical).drive else Path
            model["archive_dir"] = str(path_type(canonical) / model["maker"] / model["repo"].split("/")[1])
        model.setdefault("machines", {})[host] = {
            "local_cache": str(cache), "status": "partial" if errors else "cache_ready" if not archive else "downloaded",
            "physical_archive_dir": str(plan["archive_dir"]) if archive else None,
            "archive_status": record["archive_status"], "at": record["written_at_utc"],
        }
    zoo["updated"] = utc_now()[:10]
    atomic_yaml(manifest, zoo)
    return 4 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", help="model id, repeatable")
    parser.add_argument("--manifest", type=Path, default=ZOO_PATH)
    parser.add_argument("--archive-root", help="canonical archive root, or its explicit mount on this host")
    parser.add_argument("--local-cache-root", help="local ComfyUI models directory")
    parser.add_argument("--staging-root", help="local staging directory; default: <local-cache-root>/_staging")
    parser.add_argument("--cache-only", action="store_true", help="disposable runtime cache; archive unchanged and unverified")
    parser.add_argument("--dry-run", action="store_true", help="offline plan only; no writes or capacity/availability probes")
    parser.add_argument("--sha256", action="store_true", help="compatibility option; SHA-256 is always required")
    parser.add_argument("--reserve-bytes", type=int, default=1_000_000_000_000,
                        help="archive volume reserve; does not apply to --cache-only")
    args = parser.parse_args(argv)
    try:
        if args.reserve_bytes < 0:
            raise AcquisitionError("reserve-bytes cannot be negative")
        if args.cache_only and args.archive_root:
            raise AcquisitionError("--cache-only does not accept --archive-root; archive is not accessed")
        # --manifest is an explicit import boundary; a current sibling always
        # wins, including invalidity, and original bytes are never overwritten.
        if args.manifest.suffix == '.json':
            original = args.manifest
            current = original.with_suffix('.yaml')
            selected = current if current.exists() or current.is_symlink() else original
            zoo = protocol.read(selected, original=selected.suffix == '.json')
            args.manifest = current
        else:
            zoo = protocol.read(args.manifest)
        models = validate_models(zoo, args.only)
        archive = None if args.cache_only else storage_root(args.archive_root or zoo["archive_root"], "archive-root", resolve_links=not args.dry_run)
        cache = storage_root(args.local_cache_root or zoo["local_cache_root"], "local-cache-root", resolve_links=not args.dry_run)
        staging = storage_root(args.staging_root or cache / "_staging", "staging-root", resolve_links=not args.dry_run)
        if archive and (archive == cache or archive in cache.parents or cache in archive.parents):
            raise AcquisitionError("archive and local cache roots must be separate directory trees")
        if (archive and (archive == staging or archive in staging.parents or staging in archive.parents)) or staging == cache or staging in cache.parents:
            raise AcquisitionError("staging must be separate from archive and must not contain the local cache")
        print(f"archive: {archive if archive else 'unchanged/unverified (cache-only)'}\nlocal cache: {cache}\nstaging: {staging}")
        for model in models:
            print(f"{model['id']}: {model['repo']} @ {model['revision_sha']} ({human(model['total_bytes'])})")
            for spec in model["files"]:
                print(f"  {spec['path']}  {spec['bytes']} bytes  sha256={spec['sha256']}")
        if args.dry_run:
            print("offline plan only; availability, free space, upstream metadata and local file integrity are unverified")
            return 0
        if archive and not archive.is_dir():
            raise AcquisitionError(f"archive root is not reachable: {archive}")
        catalog = within(archive, "_catalog") if archive else within(cache, "_videogen_catalog")
        with acquisition_lock(cache, catalog):
            plans = plan_files(models, archive, cache, staging)
            # Fully verified cache-only reuse is intentionally offline. Every new
            # acquisition and every archival run resolves the pinned upstream.
            for plan in plans:
                if archive or any(not item["cache_ok"] for item in plan["files"]):
                    verify_upstream(plan["model"])
            check_capacity(plans, archive, cache, staging, args.reserve_bytes)
            return acquire(plans, archive, cache, catalog, zoo, args.manifest)
    except (AcquisitionError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"acquisition failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
