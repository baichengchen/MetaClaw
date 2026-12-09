"""Read-only v1 canonical identity compatibility for retained artifact records.

No file writer or approval issuance belongs here. New records use the versioned
YAML encoding in artifact_records.py; these bytes only verify old records.
"""
import json


def historical_json_bytes(value, *, ensure_ascii):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=ensure_ascii).encode("utf-8")
