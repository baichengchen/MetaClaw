"""Bounded YAML records for experimental capsule tools, not native authority."""
from pathlib import Path
import runpy
import os
import uuid
import shutil
import zipfile
from xml.etree import ElementTree as ET

_SOURCE = Path(__file__).resolve().parents[2] / "metaclaw_core" / "yaml_io.py"
if _SOURCE.is_symlink() or not _SOURCE.is_file():
    raise RuntimeError("Canonical YAML codec source is unavailable")
_CODEC = runpy.run_path(str(_SOURCE))
loads = _CODEC["loads"]
dumps = _CODEC["dumps"]
SCHEMA = "metaclaw.capsule-hfss-storage/2"
ENCODING = "yaml-v2"
MAX_BYTES = 16 * 1024**2


def record_value(value):
    """Preserve Python tuple sequences as YAML arrays without numeric coercion."""
    active = set()
    nodes = 0
    def convert(item, depth):
        nonlocal nodes
        nodes += 1
        if depth > 64 or nodes > 1000000:
            raise ValueError("Capsule record exceeds its data budget")
        if isinstance(item, (tuple, list, dict)):
            if id(item) in active:
                raise ValueError("Cyclic capsule record")
            active.add(id(item))
            try:
                if isinstance(item, dict):
                    return {key: convert(entry, depth + 1) for key, entry in item.items()}
                return [convert(entry, depth + 1) for entry in item]
            finally:
                active.remove(id(item))
        return item
    return convert(value, 0)


def document(value):
    return dumps({"storage_schema": SCHEMA, "encoding": ENCODING, "payload": record_value(value)}, sort_keys=True, max_bytes=MAX_BYTES)


def canonical_bytes(value):
    return b"metaclaw.capsule-hfss/yaml-v2\n" + dumps(value, sort_keys=True, max_bytes=MAX_BYTES).encode("utf8")


def selected_path(path):
    path = Path(path)
    if path.suffix == ".json":
        current = path.with_suffix(".yaml")
        if current.exists() or current.is_symlink():
            return current
    if path.suffix not in (".yaml", ".json"):
        raise ValueError("Expected current YAML or explicit original JSON import")
    return path


def read_record(path):
    path = selected_path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Record must be a bounded regular file")
    value = loads(path.read_bytes(), max_bytes=MAX_BYTES)
    if path.suffix == ".json":
        if isinstance(value, dict) and "storage_schema" in value:
            raise ValueError("Current records cannot be relabeled as original JSON")
        return value
    if type(value) is not dict or value.get("encoding") != ENCODING:
        raise ValueError("Invalid current capsule YAML envelope")
    expected = {"storage_schema", "encoding", "payload"}
    if value.get("storage_schema") == NATIVE_SCHEMA:
        expected.add("execution_id")
        if not isinstance(value.get("execution_id"), str) or not value["execution_id"]:
            raise ValueError("Native record is missing its execution binding")
    elif value.get("storage_schema") != SCHEMA:
        raise ValueError("Unsupported capsule storage schema")
    if set(value) != expected:
        raise ValueError("Invalid current capsule YAML fields")
    return value["payload"]


NATIVE_SCHEMA = "metaclaw.capsule-hfss-native-record/2"


def read_native_record(path, execution_id):
    """Current invocation completion only; original evidence is never accepted."""
    path = Path(path)
    if path.suffix != ".yaml" or path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Native completion requires a current bounded YAML file")
    value = loads(path.read_bytes(), max_bytes=MAX_BYTES)
    if (type(value) is not dict or set(value) != {"storage_schema", "encoding", "execution_id", "payload"}
            or value["storage_schema"] != NATIVE_SCHEMA or value["encoding"] != ENCODING
            or not execution_id or value["execution_id"] != execution_id):
        raise ValueError("Native completion is not bound to this staged invocation")
    return value["payload"]


def require_new(paths):
    for path in map(Path, paths):
        if path.exists() or path.is_symlink():
            raise FileExistsError("Create-only capsule output already exists: " + str(path))


def prepare_project(path):
    """Reserve no native resource; refuse replacement of retained project data."""
    path = Path(path)
    require_new([path, path.with_suffix('.aedt.lock'), path.with_suffix('.aedtresults'), path.with_suffix('.pyaedt')])
    path.parent.mkdir(parents=True, exist_ok=True)


def save_figure(figure, path, **kwargs):
    """Keep plot format unchanged while refusing prior output replacement."""
    path = Path(path)
    require_new([path])
    if path.suffix != '.png':
        raise ValueError('Capsule figure export requires .png')
    with path.open('xb') as handle:
        figure.savefig(handle, format='png', **kwargs)


def copy_record_if_exists(source, target_dir):
    """Copy selected current or explicit original bytes without relabeling them."""
    source = selected_path(source)
    if not source.exists() and not source.is_symlink():
        return None
    read_record(source)  # A malformed current sibling cannot fall back.
    target = Path(target_dir) / source.name
    require_new([target])
    with source.open('rb') as incoming, target.open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    return str(target)


def yaml_content_types(raw):
    namespace = 'http://schemas.openxmlformats.org/package/2006/content-types'
    root = ET.fromstring(raw)
    if root.tag != '{' + namespace + '}Types':
        raise ValueError('Invalid 3MF content-type document')
    declarations = [child for child in root if child.get('Extension') == 'yaml']
    if not declarations:
        ET.SubElement(root, '{' + namespace + '}Default', {'Extension': 'yaml', 'ContentType': 'application/yaml'})
    elif len(declarations) != 1 or declarations[0].get('ContentType') != 'application/yaml':
        raise ValueError('Conflicting YAML archive content type')
    return ET.tostring(root, encoding='utf8', xml_declaration=True)


def patch_owned_archive(source, replacements):
    """Create a new package, retaining the original archive unmodified."""
    source = Path(source)
    target = source.with_name(source.stem + '-metaclaw.3mf')
    require_new([target])
    replacements = dict(replacements)
    with zipfile.ZipFile(source, 'r') as incoming:
        replacements['[Content_Types].xml'] = yaml_content_types(incoming.read('[Content_Types].xml'))
        with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED) as outgoing:
            for name in incoming.namelist():
                if name not in replacements and name != 'Metadata/metaclaw_materials.json':
                    outgoing.writestr(name, incoming.read(name))
            for name, raw in replacements.items():
                outgoing.writestr(name, raw)
    return target


def write_record(path, value):
    path = Path(path)
    if path.suffix != ".yaml":
        raise ValueError("New capsule records require .yaml")
    text = document(value)  # Validate before creating output.
    require_new([path])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as handle:
        handle.write(text)
    return path


_OWNED_PROGRESS = {}


def write_progress(path, value):
    """Retain every step; update only the current view created by this process."""
    path = Path(path)
    if path.suffix != '.yaml' or path.is_symlink():
        raise ValueError('Capsule progress requires a regular current YAML path')
    path = path.resolve()
    text = document(value)
    prior = _OWNED_PROGRESS.get(str(path))
    if prior is None:
        require_new([path])
        step = 1
    else:
        if path.is_symlink() or path.read_bytes() != prior[1]:
            raise ValueError("Owned progress view was changed externally")
        step = prior[0] + 1
    snapshot = path.with_name(path.stem + ".step-%06d.yaml" % step)
    write_record(snapshot, value)
    if prior is None:
        write_record(path, value)
    else:
        temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with temporary.open("x", encoding="utf8", newline="\n") as handle:
                handle.write(text)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
    _OWNED_PROGRESS[str(path)] = (step, text.encode("utf8"))
    return path
