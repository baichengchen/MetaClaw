"""Current Maxwell research storage; identities are separate from physical arrays."""
from pathlib import Path
import hashlib
from metaclaw_core import yaml_io

ENCODING = 'metaclaw.maxwell-research-yaml/2'


def canonical_bytes(value):
    return yaml_io.dumps(value, sort_keys=True).encode('utf-8')


def identity(value):
    return hashlib.sha256(ENCODING.encode('ascii') + b'\n' + canonical_bytes(value)).hexdigest()


def require_path(path):
    path = Path(path)
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current Maxwell research output requires a YAML path')
    return path


def write(path, value):
    yaml_io.write_yaml(require_path(path), value, sort_keys=True)


def current(value, schema):
    if not isinstance(value, dict) or value.get('schema') != schema or value.get('encoding') != ENCODING:
        raise ValueError('Current Maxwell research schema and YAML encoding required')
    return value
