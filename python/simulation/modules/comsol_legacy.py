"""Original COMSOL project identity for retained verification only.

Active authoring uses the versioned YAML binding. These functions preserve the
original ASCII JSON bytes used by existing physical source evidence.
"""
import json


def canonical_project(payload):
    if payload.get('schema_version') != 'metaclaw.comsol.project/1':
        raise ValueError('Original COMSOL physical schema required')
    return json.dumps(payload, ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(',', ':'))


def manifest_bytes(value):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2,
                       sort_keys=True)+'\n').encode('utf-8')
