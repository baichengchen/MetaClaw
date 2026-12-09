"""Original command identity for read-only generation-2 HFSS evidence."""
import hashlib
import json


def command_identity(command_items):
    original = json.dumps(command_items, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(original.encode("utf-8")).hexdigest()
