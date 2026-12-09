"""Original record inspection only. Never author or re-sign an original record."""
import hashlib
import json
from pathlib import Path
from metaclaw_core import yaml_io


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def read(path, *, schema):
    path = Path(path)
    if path.suffix.lower() != '.json':
        raise ValueError('Original record requires its original JSON path')
    value = yaml_io.read_yaml(path, max_bytes=16*1024*1024)
    if not isinstance(value, dict) or value.get('schema') != schema or 'encoding' in value:
        raise ValueError('Original record schema required; mixed generations reject')
    return value


def inspect_original_dataset(public_root, private_root):
    """Inspect original manifest seals only; never load arrays or authorize replay."""
    public = read(Path(public_root)/'public-manifest.json', schema='metaclaw.maxwell-experiment-public-manifest/1.0')
    private = read(Path(private_root)/'private-manifest.json', schema='metaclaw.maxwell-experiment-private-manifest/1.0')
    public_identity = read(Path(public_root)/'release-identity.json', schema='metaclaw.maxwell-experiment-dataset-identity/1.0')
    private_identity = read(Path(private_root)/'release-identity.json', schema='metaclaw.maxwell-experiment-dataset-identity/1.0')
    body = {k:v for k,v in public_identity.items() if k != 'release_digest'}
    valid = (public_identity == private_identity and public_identity.get('release_digest') == identity(body)
             and public_identity.get('public_manifest_sha256') == identity(public)
             and public_identity.get('private_manifest_sha256') == identity(private))
    return {'read_only_original': True, 'metadata_identity_valid': valid,
            'arrays_verified': False, 'native_evidence_verified': False,
            'execution_authorized': False, 'publication_authorized': False,
            'public_manifest': public, 'private_manifest': private, 'identity': public_identity}
