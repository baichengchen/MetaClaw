"""Owned generation-2 YAML records; original JSON is explicit read-only input."""
from __future__ import annotations
import os
from pathlib import Path
import tempfile
from metaclaw_core import yaml_io

STORAGE_SCHEMA = 'metaclaw.sionna-ris-storage/2'
ENCODING = 'yaml-v2'
MAX_BYTES = 16 * 1024 * 1024


def document(data):
    if not isinstance(data, dict):
        raise ValueError('Sionna record payload must be a mapping')
    return yaml_io.dumps({'storage_schema': STORAGE_SCHEMA, 'encoding': ENCODING, 'payload': data}, sort_keys=True)


def decode(raw, *, max_bytes=MAX_BYTES):
    value = yaml_io.loads(raw, max_bytes=max_bytes)
    if (not isinstance(value, dict) or set(value) != {'storage_schema', 'encoding', 'payload'}
            or value['storage_schema'] != STORAGE_SCHEMA or value['encoding'] != ENCODING
            or not isinstance(value['payload'], dict)):
        raise ValueError('Fresh Sionna records require the closed YAML generation-2 envelope')
    return value['payload']


def save(path, data):
    path = Path(path)
    if path.suffix != '.yaml' or path.is_symlink():
        raise ValueError('Fresh Sionna output requires a plain .yaml path')
    raw = document(data).encode('utf-8')
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def selected(directory, stem):
    current = Path(directory) / (stem + '.yaml')
    return current if os.path.lexists(current) else current.with_suffix('.json')


def read(path, *, max_bytes=MAX_BYTES, allow_legacy=True):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError('Required Sionna record is absent, linked or exceeds its bound: ' + path.name)
    with path.open('rb') as stream:
        raw = stream.read(max_bytes + 1)
    if path.suffix == '.yaml':
        return decode(raw, max_bytes=max_bytes)
    if allow_legacy and path.suffix == '.json':
        value = yaml_io.loads(raw, max_bytes=max_bytes)
        if not isinstance(value, dict) or 'storage_schema' in value or 'encoding' in value:
            raise ValueError('Original Sionna record cannot contain current storage authority')
        return value
    raise ValueError('Fresh Sionna request requires a YAML generation-2 record')
