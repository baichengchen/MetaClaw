# IronPython 2.7-compatible in-AEDT canary.  This script must stay free of
# project, design, geometry, setup, solve, export, COM, and gRPC operations.
# BEGIN GENERATED CANONICAL IRONPYTHON YAML WRITER
from __future__ import unicode_literals
import math
import re
try:
    _string_types = (basestring,)
    _integer_types = (int, long)
except NameError:
    _string_types = (str,)
    _integer_types = (int,)
def _isfinite(value):
    return not math.isnan(value) and not math.isinf(value)
MAX_BYTES = 16 * 1024 * 1024
MAX_DEPTH = 64
MAX_NODES = 1000000
_INT = re.compile('[-+]?(?:0|[1-9][0-9]*)\\Z')
_FLOAT = re.compile('[-+]?(?:(?:0|[1-9][0-9]*)\\.[0-9]*|\\.[0-9]+|(?:0|[1-9][0-9]*))(?:[eE][-+]?[0-9]+)?\\Z')
_NONFINITE = re.compile('[-+]?(?:\\.?(?:inf|nan)|infinity)\\Z', re.I)

class YamlError(ValueError):
    """Malformed, ambiguous or out-of-policy YAML data."""

def _scalar(text):
    if text in ('null', 'Null', 'NULL', '~', ''):
        return None
    if text in ('true', 'True', 'TRUE'):
        return True
    if text in ('false', 'False', 'FALSE'):
        return False
    if _NONFINITE.match(text):
        raise YamlError('Nonfinite numbers are not permitted')
    if _INT.match(text):
        if text == '-0':
            return -0.0
        try:
            return int(text)
        except ValueError as exc:
            raise YamlError('Integer exceeds parser limits')
    if _FLOAT.match(text) and any((c in text for c in '.eE')):
        result = float(text)
        if not _isfinite(result):
            raise YamlError('Nonfinite numbers are not permitted')
        return result
    if text.startswith(('!', '&', '*', '%', '`', '@')):
        raise YamlError('Tags, anchors, aliases and directives are not supported')
    return text

def _quote(text):
    if any((ord(c) < 32 or c in '\x7f\x85\u2028\u2029' for c in text)):
        escapes = {'"': '\\"', '\\': '\\\\', '\n': '\\n', '\r': '\\r', '\t': '\\t'}
        return '"' + ''.join((escapes.get(c, '\\u' + format(ord(c), '04x') if ord(c) < 32 or c in '\x7f\x85\u2028\u2029' else c) for c in text)) + '"'
    return "'" + text.replace("'", "''") + "'"

def _string(text, key=False):
    try:
        text.encode('utf-8')
    except UnicodeError as exc:
        raise YamlError('Unpaired Unicode surrogate')
    plain = bool(text) and text == text.strip() and (text not in ('---', '...', '<<')) and (not text.startswith(tuple('-?:,[]{}#&*!|>\'"%@`'))) and (not any((c in text for c in '\n\r\t#[]{}'))) and (': ' not in text) and (not text.endswith(':')) and (not any((ord(c) < 32 or c in '\x7f\x85\u2028\u2029' for c in text))) and (text.lower() not in ('yes', 'no', 'on', 'off', 'y', 'n')) and (re.match('[-+]?(?:[0-9]|\\.[0-9])', text) is None)
    if plain:
        try:
            plain = isinstance(_scalar(text), _string_types)
        except YamlError:
            plain = False
    return text if plain else _quote(text)

def dumps(value, sort_keys=False, indent=2, max_bytes=MAX_BYTES, max_depth=MAX_DEPTH, max_nodes=MAX_NODES):
    """Write readable block YAML; never delegate to a JSON encoder."""
    if type(indent) is not int or not 1 <= indent <= 8:
        raise YamlError('Indent width must be 1..8')
    _count = [0]
    active, _count[0] = (set(), 0)
    scalar_text = {}

    def string(text, key=False):
        if type(text) is not str or len(text) > 1024:
            return _string(text, key=key)
        identity = (text, key)
        if identity in scalar_text:
            return scalar_text[identity]
        rendered = _string(text, key=key)
        if len(scalar_text) < 128:
            scalar_text[identity] = rendered
        return rendered

    def render(item, level, depth):
        _count[0] += 1
        if depth > max_depth or _count[0] > max_nodes:
            raise YamlError('YAML nesting or item limit exceeded')
        prefix = ' ' * level
        if item is None:
            return [prefix + 'null']
        if type(item) is bool:
            return [prefix + ('true' if item else 'false')]
        if type(item) in _integer_types:
            return [prefix + str(item)]
        if type(item) is float:
            if not _isfinite(item):
                raise YamlError('Nonfinite numbers are not permitted')
            number = repr(item)
            if 'e' in number and '.' not in number.split('e')[0]:
                number = number.replace('e', '.0e', 1)
            return [prefix + number]
        if isinstance(item, _string_types):
            if depth > 0 and '\n' in item and ('\r' not in item) and (not any((ord(c) < 32 and c not in '\n\t' for c in item))):
                suffix = '+' if item.endswith('\n\n') or not item.strip('\n') else '' if item.endswith('\n') else '-'
                lines = item.split('\n')
                if item.endswith('\n'):
                    lines.pop()
                return [prefix + '|' + str(indent) + suffix] + list((' ' * (level + indent) + line for line in lines))
            return [prefix + string(item)]
        if type(item) not in (list, dict):
            raise YamlError('Unsupported YAML data type: ' + type(item).__name__)
        if id(item) in active:
            raise YamlError('Cyclic data is not permitted')
        active.add(id(item))
        try:
            if isinstance(item, list):
                if not item:
                    return [prefix + '[]']
                lines = []
                for child in item:
                    rows = render(child, level + indent, depth + 1)
                    if child and (isinstance(child, list) or (isinstance(child, dict) and indent != 2)):
                        lines.append(prefix + '-')
                        lines.extend(rows)
                        continue
                    lines.append(prefix + '- ' + rows[0][level + indent:])
                    if isinstance(child, _string_types):
                        lines.extend((row[indent:] for row in rows[1:]))
                    else:
                        lines.extend(rows[1:])
                return lines
            if not item:
                return [prefix + '{}']
            if any((not isinstance(key, _string_types) for key in item)):
                raise YamlError('Mapping keys must be strings')
            lines = []
            for key in sorted(item) if sort_keys else item:
                _count[0] += 1
                if _count[0] > max_nodes:
                    raise YamlError('YAML item limit exceeded')
                rendered_key = string(key, key=True)
                child = item[key]
                rows = render(child, level + indent, depth + 1)
                if type(child) in (dict, list) and child:
                    lines.append(prefix + rendered_key + ':')
                    lines.extend(rows)
                else:
                    lines.append(prefix + rendered_key + ': ' + rows[0][level + indent:])
                    lines.extend((row[indent:] for row in rows[1:]))
            return lines
        finally:
            active.remove(id(item))
    text = '\n'.join(render(value, 0, 0)) + '\n'
    if len(text.encode('utf-8')) > max_bytes:
        raise YamlError('YAML byte limit exceeded')
    return text
# END GENERATED CANONICAL IRONPYTHON YAML WRITER
import os
import time


def _required_environment(name):
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError("missing required native-canary environment: " + name)
    return value


def _write_new_yaml(path, payload):
    if not path.endswith(".yaml"):
        raise RuntimeError("native canary marker requires YAML")
    data = dumps(payload, sort_keys=True).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    stream = os.fdopen(descriptor, "wb")
    try:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    finally:
        stream.close()


run_id = _required_environment("METACLAW_NATIVE_CANARY_RUN_ID")
nonce = _required_environment("METACLAW_NATIVE_CANARY_NONCE")
manifest_sha256 = _required_environment("METACLAW_NATIVE_CANARY_MANIFEST_SHA256")
supervisor_sha256 = _required_environment("METACLAW_NATIVE_CANARY_SUPERVISOR_SHA256")
script_sha256 = _required_environment("METACLAW_NATIVE_CANARY_SCRIPT_SHA256")
started_path = _required_environment("METACLAW_NATIVE_CANARY_STARTED_PATH")
completed_path = _required_environment("METACLAW_NATIVE_CANARY_COMPLETED_PATH")
hold_seconds = float(_required_environment("METACLAW_NATIVE_CANARY_HOLD_SECONDS"))
if hold_seconds < 10.0 or hold_seconds > 60.0:
    raise RuntimeError("native-canary hold duration is outside the bounded contract")

desktop_process_id = int(oDesktop.GetProcessID())
process_id = int(os.getpid())
if desktop_process_id != process_id:
    raise RuntimeError("internal script PID disagrees with native oDesktop PID")

started_project_names = [str(item) for item in list(oDesktop.GetProjectList())]
if started_project_names:
    raise RuntimeError("native canary started with an open AEDT project")

base = {
    "schema": "metaclaw.hfss_native_internal_script_marker/2.0",
    "encoding": "metaclaw.hfss-native-yaml/3",
    "run_id": run_id,
    "nonce": nonce,
    "bound_input_manifest_sha256": manifest_sha256,
    "supervisor_sha256": supervisor_sha256,
    "internal_script_sha256": script_sha256,
    "process_id": process_id,
    "native_odesktop_process_id": desktop_process_id,
    "aedt_version": str(oDesktop.GetVersion()),
    "project_count": 0,
    "project_names": [],
    "hold_seconds": hold_seconds,
}
started = dict(base)
started["phase"] = "started_before_hold"
started["epoch"] = time.time()
_write_new_yaml(started_path, started)

time.sleep(hold_seconds)

completed_desktop_process_id = int(oDesktop.GetProcessID())
if completed_desktop_process_id != desktop_process_id:
    raise RuntimeError("native oDesktop PID changed during the canary hold")
completed_project_names = [str(item) for item in list(oDesktop.GetProjectList())]
if completed_project_names:
    raise RuntimeError("native canary created or opened an AEDT project")

completed = dict(base)
completed["phase"] = "completed_after_hold"
completed["epoch"] = time.time()
completed["native_odesktop_process_id"] = completed_desktop_process_id
completed["aedt_version"] = str(oDesktop.GetVersion())
completed["project_count"] = 0
completed["project_names"] = []
_write_new_yaml(completed_path, completed)
