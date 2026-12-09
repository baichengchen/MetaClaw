"""Original dataset-v1 topology identities only; never emit active artifacts."""
import hashlib
import json


def topology_signature(topology):
    canonical = json.dumps(topology, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def categorical_signature(normalized):
    canonical = json.dumps(normalized, separators=(",", ":"))
    return "mixed:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
