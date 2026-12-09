"""Current PNGF/HFSS YAML records and explicit original-evidence inspection.

Storage generations are separate from fixed physical model/solver policy schemas.
No parser, read or import in this module authorizes solver execution.
"""
from pathlib import Path
from datetime import datetime, timezone
import time
import uuid
from metaclaw_core import yaml_io

SCHEMA = 'metaclaw.pngf-hfss-storage/2'
ENCODING = 'yaml-v2'
MAX_BYTES = 32 * 1024 * 1024
INPUT_ROLES = ('export-model', 'pngf-result', 'source-job')
ROLES = frozenset((*INPUT_ROLES, 'comparison-contract', 'installation-preflight', 'run',
                  'native-input-readback', 'native-input-verification', 'hfss-s11',
                  'pngf-s11', 'comparison', 'supervisor', 'progress', 'inspection',
                  'existing-hfss-traces'))


def _object(value):
    if type(value) is not dict:
        raise ValueError('PNGF/HFSS record requires a mapping')
    return value


def envelope(value, role):
    if role not in ROLES:
        raise ValueError('Unknown PNGF/HFSS record role')
    return {'storage_schema': SCHEMA, 'encoding': ENCODING, 'role': role,
            'payload': _object(value)}


def read(path, role, *, original=False):
    path = Path(path)
    if original:
        current=path.with_suffix('.yaml')
        pending=current.with_name(current.stem+'.pending.yaml')
        if any(p.exists() or p.is_symlink() for p in (current,pending)):
            raise ValueError('Current evidence is authoritative; original fallback is forbidden')
    value = _object(yaml_io.read_yaml(path, max_bytes=MAX_BYTES))
    if original:
        if path.suffix != '.json' or 'storage_schema' in value:
            raise ValueError('Explicit original JSON evidence required')
        return value
    if (path.suffix != '.yaml' or set(value) != {'storage_schema', 'encoding', 'role', 'payload'}
            or value['storage_schema'] != SCHEMA or value['encoding'] != ENCODING or value['role'] != role):
        raise ValueError('Wrong current PNGF/HFSS storage generation or role')
    return _object(value['payload'])


def write(path, value, role, *, overwrite=False):
    path = Path(path)
    if path.suffix != '.yaml':
        raise ValueError('Fresh PNGF/HFSS records require .yaml')
    return yaml_io.write_yaml(path, envelope(value, role), overwrite=overwrite,
                              sort_keys=True, max_bytes=MAX_BYTES)


def selected(directory, role, *, original=False):
    current = Path(directory) / (role + '.yaml')
    pending = current.with_name(role + '.pending.yaml')
    if current.exists() or current.is_symlink() or pending.exists() or pending.is_symlink():
        return current
    if original:
        return Path(directory) / (role + '.json')
    return current


def read_member(directory, role, *, original=False):
    path = selected(directory, role, original=original)
    return read(path, role, original=path.suffix == '.json' and original)


def snapshot(path, role, *, original=False):
    """Newest complete snapshot; malformed published current evidence rejects."""
    path = Path(path)
    suffix = '.json' if original else '.yaml'
    if path.suffix != suffix:
        raise ValueError('Snapshot generation differs from its path')
    rows = []
    for candidate in (path, path.with_name(path.stem + '.pending' + suffix)):
        if candidate.exists() or candidate.is_symlink():
            rows.append((candidate.stat().st_mtime_ns, read(candidate, role, original=original)))
    return max(rows, key=lambda row: row[0])[1] if rows else {}


def save_snapshot(path, value, role):
    path = Path(path)
    if path.suffix != '.yaml':
        raise ValueError('Current snapshots require .yaml')
    for attempt in range(5):
        try:
            write(path, value, role, overwrite=True)
            return
        except PermissionError:
            time.sleep(.02 * (attempt + 1))
    # Keep the existing Windows reader-lock recovery, but publish a complete
    # versioned pending record instead of a potentially truncated success.
    write(path.with_name(path.stem + '.pending.yaml'), value, role, overwrite=True)


def append_progress(root, value):
    directory = Path(root) / 'progress'
    directory.mkdir(exist_ok=True)
    write(directory / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex + '.yaml'),
          value, 'progress')


def read_input(path, role):
    """Current explicit CLI inputs; original native evidence cannot launch anew."""
    path = Path(path)
    if path.suffix != '.yaml' or role not in INPUT_ROLES:
        raise ValueError('Fresh execution requires current YAML inputs')
    value = _object(yaml_io.read_yaml(path, max_bytes=MAX_BYTES))
    if 'storage_schema' in value:
        if value['storage_schema'] == SCHEMA:
            value = read(path, role)
        elif role in ('pngf-result', 'source-job'):
            from metaclaw_solvers.pngf_gpu import planar_store
            value = planar_store.decode(path.read_bytes(), state=role == 'source-job')
        else:
            raise ValueError('Unrecognized comparison input storage')
    if role == 'pngf-result':
        from metaclaw_solvers.pngf_gpu import planar_store
        # Apply the actual current producer's canonical binding validation to
        # both its sealed file and the UI's typed YAML result download.
        if value.get('inputBindingEncoding') != planar_store.ENCODING:
            raise ValueError('Current PNGF candidate input binding required')
        if any(value.get(k) != v for k, v in planar_store.binding_fields(value.get('inputs')).items()):
            raise ValueError('Current PNGF candidate input binding differs')
        if 'inputBindingCanonicalJson' in value:
            raise ValueError('Original candidate binding is inspection-only')
    if role == 'source-job' and value.get('inputBindingEncoding') != ENCODING:
        raise ValueError('Current PNGF job input binding required')
    return value


def input_bundle(root, *, original=False):
    """Read one retained generation for comparison or explicit inspection only."""
    anchor = selected(root, 'run', original=original)
    legacy = anchor.suffix == '.json'
    if legacy and not original:
        raise ValueError('Original run requires explicit inspection')
    members = []
    for role in INPUT_ROLES:
        path = Path(root) / (role + ('.json' if legacy else '.yaml'))
        if legacy and ((Path(root) / (role + '.yaml')).exists() or (Path(root) / (role + '.yaml')).is_symlink()):
            raise ValueError('Mixed original/current comparison input generation')
        members.append(read(path, role, original=legacy))
    return tuple(members), legacy
