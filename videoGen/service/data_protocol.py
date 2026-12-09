"""Owned videoGen YAML records and explicit vendor boundaries; no runtime work."""
from pathlib import Path
import os
import runpy
from types import SimpleNamespace
import uuid

CORE = Path(__file__).resolve().parents[2] / 'python' / 'metaclaw_core'
yaml = SimpleNamespace(**runpy.run_path(str(CORE / 'yaml_io.py')))
external = SimpleNamespace(**runpy.run_path(str(CORE / 'external_json.py')))
wire = SimpleNamespace(**runpy.run_path(str(CORE / 'yaml_wire.py'), init_globals={'yaml_io': yaml}))
SCHEMA = 'metaclaw.videogen.storage/2'
ENCODING = 'yaml-v2'
MAX_BYTES = 32 * 1024 * 1024


def document(value):
    return yaml.dumps({'storage_schema': SCHEMA, 'encoding': ENCODING, 'payload': value},
                      sort_keys=True, max_bytes=MAX_BYTES)


def canonical(value):
    return b'metaclaw.videogen/yaml-v2\n' + yaml.dumps(value, sort_keys=True, max_bytes=MAX_BYTES).encode('utf8')


def read(path, *, original=False):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('videoGen data must be a bounded regular file')
    value = yaml.loads(path.read_bytes(), max_bytes=MAX_BYTES)
    if path.suffix == '.json' and original:
        if isinstance(value, dict) and 'storage_schema' in value:
            raise ValueError('Current videoGen storage cannot be relabeled original JSON')
        return value
    if (path.suffix != '.yaml' or type(value) is not dict
            or set(value) != {'storage_schema', 'encoding', 'payload'}
            or value['storage_schema'] != SCHEMA or value['encoding'] != ENCODING):
        raise ValueError('Invalid current videoGen YAML storage')
    return value['payload']


def path_for(directory, stem):
    current = Path(directory) / (stem + '.yaml')
    if current.exists() or current.is_symlink():
        return current
    return Path(directory) / (stem + '.json')


def read_retained(directory, stem):
    path = path_for(directory, stem)
    return read(path, original=path.suffix == '.json')


def write_new(path, value):
    path = Path(path)
    if path.suffix != '.yaml' or path.is_symlink():
        raise ValueError('New videoGen records require a regular YAML path')
    text = document(value)
    with path.open('x', encoding='utf8', newline='\n') as output:
        output.write(text)


def write_atomic(path, value):
    """Atomic owned current state; original JSON is never a write target."""
    path = Path(path)
    if path.suffix != '.yaml' or path.is_symlink():
        raise ValueError('New videoGen state requires a regular YAML path')
    text = document(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf8', newline='\n') as output:
            output.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def import_request(path):
    """Explicit CLI import only; current YAML or retained original JSON syntax."""
    path = Path(path)
    if path.suffix not in ('.yaml', '.yml', '.json') or path.is_symlink() or path.stat().st_size > 64 * 1024:
        raise ValueError('Request import must be a bounded YAML or explicit original JSON file')
    return yaml.loads(path.read_bytes(), max_bytes=64 * 1024)


# This literal prefix is passed only to owned probe processes. The next argv is
# an application-selected exact codec path; request data can never select it.
PROBE_PREFIX = "import runpy,sys\nyaml_codec=runpy.run_path(sys.argv[1])\n"


def probe_command(python, body, *arguments):
    return [str(python), '-I', '-B', '-c', PROBE_PREFIX + body,
            str(CORE / 'yaml_io.py'), *map(str, arguments)]
