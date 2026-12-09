"""Owned filter artifacts; scientific payload schemas are validated by callers."""
from pathlib import Path
from hashlib import sha256

import numpy as np
from metaclaw_core import yaml_io

ENCODING = 'metaclaw.filter-artifact/yaml/2'


def artifact_identity(value):
    """Fresh identity; original preimages must use their isolated verifier."""
    raw = (ENCODING + '\n' + yaml_io.dumps(plain_data(value), sort_keys=True)).encode('utf-8')
    return sha256(raw).hexdigest()


def plain_data(value, *, _depth=0):
    """Adapt explicit numerical producer types without lossy string coercion."""
    if _depth > 64:
        raise ValueError('Filter artifact exceeds the nesting limit')
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: plain_data(item, _depth=_depth+1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_data(item, _depth=_depth+1) for item in value]
    return value


def write_artifact(path, value, *, overwrite=False):
    return yaml_io.write_yaml(path, plain_data(value), overwrite=overwrite, sort_keys=True)


def calibration_path(path):
    """Prefer current metadata; invalid or nonregular current data never falls back."""
    path = Path(path)
    choices = [path.with_suffix('.yaml'), path.with_suffix('.yml')]
    if path.suffix.lower() == '.json':
        choices.append(path)
    elif path.suffix.lower() in ('.yaml', '.yml'):
        choices.append(path.with_suffix('.json'))
    else:
        raise ValueError('Calibration input requires .yaml, .yml or retained .json')
    for candidate in choices:
        if candidate.exists() or candidate.is_symlink():
            return candidate
    return path


def read_artifact_bytes(path, *, max_bytes=16*1024*1024):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError('Filter artifact must be a bounded regular file')
    with path.open('rb') as stream:
        raw = stream.read(max_bytes+1)
    return yaml_io.loads(raw, max_bytes=max_bytes), raw
