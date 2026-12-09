"""Original manifest/1 data decoder and identity verifier; no publication API."""
import json

SCHEMA = 'metaclaw.result-artifact-manifest/1.0'


class LegacyArtifactError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise LegacyArtifactError('duplicate_json_key', 'Original manifest contains a duplicate key')
        value[key] = item
    return value


def read_original(payload):
    try:
        return json.loads(payload.decode('utf-8'), object_pairs_hook=_pairs)
    except LegacyArtifactError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise LegacyArtifactError('manifest_unreadable', 'Invalid original UTF-8 JSON manifest') from exc


def identity_bytes(value):
    """Original semantic encoding only for checking an existing schema1 input."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
        sort_keys=True, separators=(',', ':')).encode('utf-8')
