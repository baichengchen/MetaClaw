"""Fail-closed source binding and create-only AEDT publication."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from metaclaw_core.yaml_io import YamlError, write_yaml

from typing import Any


MAX_AEDT_BYTES = 512 * 1024 * 1024


class AedtEditRefusal(RuntimeError):
    """The requested copy-on-write transaction was not safe to perform."""


@dataclass(frozen=True)
class StableFile:
    path: Path
    payload: bytes
    stat_result: os.stat_result
    sha256: str


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _exists_or_link(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _is_reparse(path: Path) -> bool:
    try:
        value = path.lstat()
    except OSError:
        return path.is_symlink()
    return path.is_symlink() or bool(
        int(getattr(value, "st_file_attributes", 0)) & 0x400
    )


def reject_reparse_ancestry(path: Path, label: str) -> None:
    absolute = Path(os.path.abspath(os.fspath(path)))
    for candidate in (absolute, *absolute.parents):
        if _exists_or_link(candidate) and _is_reparse(candidate):
            raise AedtEditRefusal(
                f"{label} cannot be or traverse a symlink/reparse point: {candidate}"
            )


def lock_candidates(project: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            {
                Path(str(project) + ".lock"),
                project.with_suffix(".aedt.lock"),
                project.parent / f"{project.stem}.lock",
            },
            key=lambda item: item.name.casefold(),
        )
    )


def reject_locks(project: Path, label: str) -> None:
    present = [str(item) for item in lock_candidates(project) if _exists_or_link(item)]
    if present:
        raise AedtEditRefusal(f"{label} has an adjacent AEDT lock: {present}")


def _signature(value: os.stat_result) -> tuple[int, int, int, int]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
    )


def stable_read(path: Path, *, label: str) -> StableFile:
    raw = Path(os.path.abspath(os.fspath(path)))
    reject_reparse_ancestry(raw, label)
    try:
        resolved = raw.resolve(strict=True)
        before = resolved.stat()
    except OSError as exc:
        raise AedtEditRefusal(f"{label} is unavailable: {raw}") from exc
    if not stat.S_ISREG(before.st_mode):
        raise AedtEditRefusal(f"{label} is not a regular file")
    if int(getattr(before, "st_nlink", 1)) != 1:
        raise AedtEditRefusal(f"{label} must not be hard-linked")
    if before.st_size <= 0 or before.st_size > MAX_AEDT_BYTES:
        raise AedtEditRefusal(f"{label} is outside the bounded AEDT size contract")
    first = resolved.read_bytes()
    middle = resolved.stat()
    second = resolved.read_bytes()
    after = resolved.stat()
    if not (
        _signature(before) == _signature(middle) == _signature(after)
        and first == second
        and len(first) == int(before.st_size)
    ):
        raise AedtEditRefusal(f"{label} changed while it was read")
    return StableFile(resolved, first, after, sha256_bytes(first))


def validate_source(path: Path, expected_sha256: str) -> StableFile:
    reject_locks(path, "source")
    stable = stable_read(path, label="source")
    if stable.sha256 != expected_sha256:
        raise AedtEditRefusal(
            f"source SHA-256 mismatch: expected {expected_sha256}, observed {stable.sha256}"
        )
    return stable


def validate_target_absent(path: Path) -> Path:
    target = Path(os.path.abspath(os.fspath(path)))
    reject_reparse_ancestry(target.parent, "target parent")
    if not target.parent.is_dir():
        raise AedtEditRefusal(f"target parent does not exist: {target.parent}")
    if _exists_or_link(target):
        raise AedtEditRefusal(f"refusing to replace existing target: {target}")
    reject_locks(target, "target")
    return target


def _write_owned_temp(target: Path, payload: bytes) -> Path:
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=".aedt", dir=str(target.parent)
    )
    temp = Path(raw_path)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            temp.unlink()
        except OSError:
            pass
        raise
    return temp


def publish_create_only(
    *,
    source: StableFile,
    target: Path,
    payload: bytes,
    independent_verify: Any,
) -> dict[str, Any]:
    """Verify an owned temporary project, then atomically link it into place."""

    target = validate_target_absent(target)
    temp = _write_owned_temp(target, payload)
    published = False
    published_identity: tuple[int, int] | None = None
    try:
        verification = independent_verify(temp)
        # Close the race window: the source and lock state must still match
        # immediately before the create-only publication.
        reject_locks(source.path, "source")
        current_source = stable_read(source.path, label="source")
        if (
            current_source.sha256 != source.sha256
            or _signature(current_source.stat_result) != _signature(source.stat_result)
        ):
            raise AedtEditRefusal("source changed before target publication")
        validate_target_absent(target)
        try:
            os.link(temp, target)
        except FileExistsError as exc:
            raise AedtEditRefusal(f"target appeared during publication: {target}") from exc
        except OSError as exc:
            raise AedtEditRefusal(f"atomic create-only publication failed: {target}") from exc
        published = True
        linked_stat = temp.stat()
        published_identity = (int(linked_stat.st_dev), int(linked_stat.st_ino))
        temp.unlink()
        stable_target = stable_read(target, label="published target")
        expected_output_sha = sha256_bytes(payload)
        if stable_target.sha256 != expected_output_sha or stable_target.payload != payload:
            raise AedtEditRefusal("published target failed byte-for-byte verification")
        return {
            "target": str(stable_target.path),
            "target_sha256": stable_target.sha256,
            "target_byte_count": len(stable_target.payload),
            "independent_verification": verification,
        }
    except BaseException:
        if published:
            # Only this transaction's inode can be removed.  If another actor
            # changed the path, fail closed and leave it untouched.
            try:
                target_stat = target.stat()
                if published_identity == (int(target_stat.st_dev), int(target_stat.st_ino)):
                    target.unlink()
            except OSError:
                pass
        raise
    finally:
        try:
            temp.unlink()
        except OSError:
            pass


def write_yaml_create_only(path: Path, value: dict[str, Any]) -> Path:
    path = validate_yaml_target_absent(path)
    try:
        write_yaml(path, value, sort_keys=True)
    except (OSError, YamlError) as exc:
        raise AedtEditRefusal(f"evidence could not be published: {path}: {exc}") from exc
    return path.resolve(strict=True)


def validate_yaml_target_absent(path: Path) -> Path:
    path = Path(os.path.abspath(os.fspath(path)))
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise AedtEditRefusal("new evidence must use a .yaml or .yml filename")
    reject_reparse_ancestry(path.parent, "evidence parent")
    if not path.parent.is_dir():
        raise AedtEditRefusal(f"evidence parent does not exist: {path.parent}")
    if _exists_or_link(path):
        raise AedtEditRefusal(f"refusing to replace existing evidence: {path}")
    return path


# Compatibility callable names; these publish YAML only, never new JSON files.
write_json_create_only = write_yaml_create_only
validate_json_target_absent = validate_yaml_target_absent
