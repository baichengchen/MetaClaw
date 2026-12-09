"""Small owned temporary directories with explicit, non-recursive cleanup.

No process is stopped here. Callers provide the expected process identity and a
live-process check; cleanup never infers ownership from a directory name alone.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import stat
import uuid


SCHEMA = 'metaclaw.owned-scratch/1'
PREFIX = 'surface-row-spool-'
RETIRING_PREFIX = '.surface-row-spool-removing-'
MARKER = '.owner.json'
TOKEN = re.compile(r'[a-f0-9]{32}\Z')
JOB = re.compile(r'[A-Za-z0-9_.-]{1,128}\Z')


def checked_root(root, *, create=False):
    """Validate the final absolute target and every existing ancestor first."""
    path = Path(root).absolute()
    for item in [*reversed(path.parents), path]:
        if item.exists() or item.is_symlink():
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Owned scratch paths cannot contain symlinks or reparse points')
    if path.resolve() != path:
        raise ValueError('Owned scratch root is not its canonical absolute path')
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise ValueError('Owned scratch root is unavailable')
    return path


def validate_owner(owner):
    if (not isinstance(owner, dict) or set(owner) != {'pid', 'created_s', 'token'}
            or type(owner['pid']) is not int or owner['pid'] <= 0
            or type(owner['created_s']) not in (int, float) or not math.isfinite(owner['created_s']) or owner['created_s'] <= 0
            or not isinstance(owner['token'], str) or not TOKEN.fullmatch(owner['token'])):
        raise ValueError('Owned scratch needs an explicit process identity and owner token')
    return dict(owner)


def _marker(directory, root, job_id, expected_owner=None):
    root = checked_root(root)
    path = Path(directory).absolute()
    prefix = RETIRING_PREFIX if path.name.startswith(RETIRING_PREFIX) else PREFIX
    suffix = path.name[len(prefix):]
    if (path.parent != root or not path.name.startswith(prefix) or not TOKEN.fullmatch(suffix)):
        raise ValueError('Scratch cleanup target is outside the exact owned root')
    checked_root(path)
    marker = path/MARKER
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('Scratch ownership marker is missing or invalid')
    info = marker.lstat()
    if getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 8192:
        raise ValueError('Scratch ownership marker is invalid')
    record = json.loads(marker.read_text(encoding='utf-8'))
    if (not isinstance(record, dict) or record.get('schema') != SCHEMA
            or record.get('root') != str(root) or record.get('directory') != PREFIX+suffix
            or not isinstance(record.get('job_id'), str) or not JOB.fullmatch(record['job_id'])
            or job_id is not None and record['job_id'] != job_id):
        raise ValueError('Scratch ownership marker does not match the exact root and job')
    owner = validate_owner(record.get('owner'))
    if expected_owner is not None and owner != validate_owner(expected_owner):
        raise ValueError('Scratch belongs to a different process owner')
    return path, record


def remove_owned_directory(directory, root, job_id, expected_owner):
    """Delete only flat regular files after verifying the precise owned target."""
    path, record = _marker(directory, root, job_id, expected_owner)
    entries = list(path.iterdir())
    for item in entries:
        info = item.lstat()
        if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_nlink != 1):
            raise ValueError('Owned scratch cleanup refuses nested directories, links or reparse points')
    # Atomically withdraw the published name before removing the marker. Peers
    # cannot mistake the tiny final unlink/rmdir interval for a malformed spool.
    if path.name.startswith(PREFIX):
        retiring = path.parent/(RETIRING_PREFIX+path.name[len(PREFIX):])
        path.rename(retiring)
        path = retiring
        entries = [path/item.name for item in entries]
    # No recursive operation and no inferred path: retain the ownership marker
    # until every payload file was successfully removed, so retries stay bound.
    for item in entries:
        if item.name != MARKER:
            _marker(path, root, job_id, expected_owner)
            item.unlink()
    _marker(path, root, job_id, expected_owner)
    (path/MARKER).unlink()
    path.rmdir()
    return record


def cleanup_orphans(root, job_id, expected_owner, owner_is_alive):
    """Clean only one recorded dead worker's directories under its explicit root."""
    owner = validate_owner(expected_owner)
    root = checked_root(root)
    if owner_is_alive(owner['pid'], owner['created_s']):
        return {'removed': 0, 'refused': 0, 'skipped': 0, 'owner_alive': True}
    removed = refused = skipped = 0
    for path in root.iterdir():
        if not path.name.startswith((PREFIX, RETIRING_PREFIX)):
            continue
        if path.name.startswith(RETIRING_PREFIX) and not (path/MARKER).exists():
            skipped += 1
            continue
        try:
            _, record = _marker(path, root, None)
            if record['job_id'] != job_id or record['owner'] != owner:
                skipped += 1
                continue
            if owner_is_alive(owner['pid'], owner['created_s']):
                return {'removed': removed, 'refused': refused, 'skipped': skipped, 'owner_alive': True}
            remove_owned_directory(path, root, job_id, owner)
            removed += 1
        except (OSError, ValueError, TypeError):
            if path.name.startswith(RETIRING_PREFIX) and not (path/MARKER).exists():
                skipped += 1
                continue
            try:
                path.lstat()
            except FileNotFoundError:
                continue  # A concurrent owner retired this directory already.
            refused += 1
    return {'removed': removed, 'refused': refused, 'skipped': skipped, 'owner_alive': False}


class OwnedScratchDirectory:
    def __init__(self, root, job_id, owner):
        if not isinstance(job_id, str) or not JOB.fullmatch(job_id):
            raise ValueError('Invalid scratch job identity')
        self.root = checked_root(root, create=True)
        self.job_id, self.owner = job_id, validate_owner(owner)
        self.path = self.root/(PREFIX+uuid.uuid4().hex)
        preparing = self.root/('.surface-row-spool-preparing-'+uuid.uuid4().hex)
        preparing.mkdir(mode=0o700)
        self.record = {'schema': SCHEMA, 'root': str(self.root), 'directory': self.path.name,
                       'job_id': job_id, 'owner': self.owner}
        try:
            with (preparing/MARKER).open('x', encoding='utf-8') as stream:
                json.dump(self.record, stream, separators=(',', ':'))
                stream.flush()
                os.fsync(stream.fileno())
            preparing.rename(self.path)
        except BaseException:
            # A partial marker cannot authorize deletion by another process.
            # This constructor still owns its exact newly-created flat path.
            marker = preparing/MARKER
            if marker.is_file() and not marker.is_symlink():
                marker.unlink()
            preparing.rmdir()
            raise

    def verify(self):
        _, record = _marker(self.path, self.root, self.job_id, self.owner)
        if record != self.record:
            raise ValueError('Owned scratch marker changed after creation')

    def close(self):
        if self.path.exists():
            self.verify()
            remove_owned_directory(self.path, self.root, self.job_id, self.owner)
        else:
            retiring = self.root/(RETIRING_PREFIX+self.path.name[len(PREFIX):])
            if retiring.exists():
                remove_owned_directory(retiring, self.root, self.job_id, self.owner)
