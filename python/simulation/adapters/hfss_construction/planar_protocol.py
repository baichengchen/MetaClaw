"""Explicit current planar identities; original saved evidence is read-only."""
from . import data_protocol

ENCODING = data_protocol.ENCODING
PLAN_SCHEMA = 'metaclaw.planar-step-polygon-plan/2'
READBACK_SCHEMA = 'metaclaw.native-planar-sheet-readback/2'
ORIGINAL_PLAN_SCHEMA = 'metaclaw.planar-step-polygon-plan/1'
ORIGINAL_READBACK_SCHEMA = 'metaclaw.native-planar-sheet-readback/1'
ORIGINAL_ENCODING = 'legacy-json-v1'


def require_current(value, schema):
    if not isinstance(value, dict) or value.get('schema') != schema or value.get('encoding') != ENCODING:
        raise ValueError('Current planar record schema/encoding differs')


def digest(value):
    return data_protocol.canonical_sha256(value)


def original_digest(value):
    """Exact original planar preimage, never used by fresh producers."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def plan_binding(plan, readback, *, original=False):
    if original:
        if (not isinstance(plan, dict) or plan.get('schema') != ORIGINAL_PLAN_SCHEMA or 'encoding' in plan
                or not isinstance(readback, dict) or readback.get('schema') != ORIGINAL_READBACK_SCHEMA
                or 'encoding' in readback):
            raise ValueError('Explicit original planar evidence required')
        return original_digest(plan)
    require_current(plan, PLAN_SCHEMA)
    require_current(readback, READBACK_SCHEMA)
    return digest(plan)


def report_fields(*, original=False):
    return {'encoding': ENCODING, 'source_binding_encoding': ORIGINAL_ENCODING if original else ENCODING,
            'original_evidence_only': original, 'current_authorization_granted': False}
