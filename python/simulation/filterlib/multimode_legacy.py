"""Exact original multimode identities, for read-only original evidence only."""
from hashlib import sha256
import json

SCHEMAS = frozenset(('metaclaw.multimode-calibration/1.0', 'metaclaw.multimode-network/1.0'))


def original_identity(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def validate_original(value, identity_field):
    if value.get('schema') not in SCHEMAS or 'encoding' in value:
        raise ValueError('Original multimode evidence schema required')
    body = dict(value)
    expected = body.pop(identity_field, None)
    if not isinstance(expected, str) or original_identity(body) != expected:
        raise ValueError('Original multimode evidence identity differs')
