"""Read-only original construction identity verification; never launches/writes."""
import hashlib
import json


def parallel_plan_identity(value):
    if value.get('schema') != 'metaclaw.hfss-parallel-plan/1':
        raise ValueError('Only an original retained parallel plan uses this verifier')
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
