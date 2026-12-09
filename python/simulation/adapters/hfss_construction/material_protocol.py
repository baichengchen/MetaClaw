"""Versioned material receipt identities; raw native arguments are not rewritten."""
from . import data_protocol

ENCODING = data_protocol.ENCODING
PLAN_SCHEMA = 'metaclaw.material-definition-plan/2'
REGISTRY_SCHEMA = 'metaclaw.material-registry-entry/2'
ASSIGNMENT_SCHEMA = 'metaclaw.literal-conductivity-material-assignment/2'
REOPEN_SCHEMA = 'metaclaw.reopened-literal-material-assignments/2'
ORIGINAL_ASSIGNMENT_SCHEMA = 'metaclaw.literal-conductivity-material-assignment/1'


def _sequences(value):
    """Project native argument tuples as sequences without changing their values."""
    if isinstance(value, (list, tuple)):
        return [_sequences(item) for item in value]
    if isinstance(value, dict):
        return {key: _sequences(item) for key, item in value.items()}
    return value


def fingerprint(value):
    return data_protocol.canonical_sha256(_sequences(value))


def current(value, schema):
    return isinstance(value, dict) and value.get('schema') == schema and value.get('encoding') == ENCODING


def original_fingerprint(value):
    """Original assignment-receipt verifier only, never a current writer."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()
