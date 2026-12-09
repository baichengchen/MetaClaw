"""Typed, bounded SPICE topology subset with lossless ordered graph round trips.

The scalar/pin/model serialization follows rfdesign.whitebox._netlist. That
compiler is intentionally restricted to physical project cells, so this module
does not call it for standalone circuit fixtures or independent sources.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import PurePosixPath, PureWindowsPath
import re
import shlex

_TOKEN = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.]*\Z')
_NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z')
_PREFIXES = frozenset('RCLVIDQMNX')
_NODE_TAG = '* circuit_engine.nodes '


def _token(value, label):
    if not isinstance(value, str) or len(value) > 128 or not _TOKEN.fullmatch(value):
        raise ValueError('Invalid ' + label)
    return value


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Finite numeric SI value required')
    return format(value, '.17g')


def _parse_number(text):
    if not _NUMBER.fullmatch(text):
        raise ValueError('Only explicit numeric SI literals are supported: ' + text)
    value = float(text)
    _number(value)
    return value


def _ordered(values, label):
    if not isinstance(values, tuple) or len(values) > 4096:
        raise ValueError('Bounded ordered tuple required for ' + label)
    for value in values:
        _token(value, label)
    if len({value.casefold() for value in values}) != len(values):
        raise ValueError('Duplicate case-insensitive ' + label)


def _parameters(parameters):
    if not isinstance(parameters, tuple) or len(parameters) > 256:
        raise ValueError('Bounded ordered parameter tuple required')
    names = []
    for row in parameters:
        if not isinstance(row, tuple) or len(row) != 2:
            raise ValueError('Parameter must be a (name, numeric value) pair')
        _token(row[0], 'parameter')
        _number(row[1])
        names.append(row[0].casefold())
    if len(names) != len(set(names)):
        raise ValueError('Duplicate parameter')


def _path(path):
    path = str(path)
    if (len(path) > 2048 or any(c in path for c in '\n\r"\x00')
            or not (PureWindowsPath(path).is_absolute() or PurePosixPath(path).is_absolute())):
        raise ValueError('Absolute safe model path required')
    path.encode('ascii')
    return path


@dataclass(frozen=True)
class Device:
    name: str
    pins: tuple[str, ...]
    value: float | None = None
    model: str | None = None
    parameters: tuple[tuple[str, float], ...] = ()
    dc: float | None = None
    ac: tuple[float, float] | None = None
    pulse: tuple[float, float, float, float, float, float, float] | None = None

    def __post_init__(self):
        _token(self.name, 'device name')
        prefix = self.name[0].upper()
        if prefix not in _PREFIXES or len(self.name) < 2:
            raise ValueError('Unsupported device prefix')
        if not isinstance(self.pins, tuple):
            raise ValueError('Ordered pin tuple required')
        for pin in self.pins:
            _token(pin, 'node')
        counts = {'R': (2,), 'C': (2,), 'L': (2,), 'V': (2,), 'I': (2,),
                  'D': (2,), 'Q': (3, 4), 'M': (4,), 'N': (4,), 'X': tuple(range(1, 13))}
        if len(self.pins) not in counts[prefix]:
            raise ValueError('Wrong device pin count')
        _parameters(self.parameters)
        if self.model is not None:
            _token(self.model, 'model reference')
        if self.value is not None:
            _number(self.value)
        if prefix in 'RCL':
            if self.value is None or self.value <= 0 or self.model is not None:
                raise ValueError('Passive device needs a positive value and no model')
        if prefix in 'DQMNX':
            if self.model is None or self.value is not None:
                raise ValueError('Compact/subcircuit device needs a model reference')
        if prefix not in 'VI' and any(v is not None for v in (self.dc, self.ac, self.pulse)):
            raise ValueError('Source fields on non-source device')
        if prefix in 'VI':
            if self.model is not None or self.parameters:
                raise ValueError('Sources do not take model/parameter fields')
            if self.value is not None and self.dc is not None:
                raise ValueError('Specify DC as value or dc, not both')
            if self.dc is not None:
                _number(self.dc)
            if self.ac is not None:
                if not isinstance(self.ac, tuple) or len(self.ac) != 2:
                    raise ValueError('AC requires (magnitude, phase degrees)')
                for value in self.ac:
                    _number(value)
                if self.ac[0] < 0:
                    raise ValueError('Nonnegative AC magnitude required')
            if self.pulse is not None:
                if not isinstance(self.pulse, tuple) or len(self.pulse) != 7:
                    raise ValueError('PULSE needs seven numeric fields')
                for value in self.pulse:
                    _number(value)
                if min(self.pulse[2:]) < 0 or self.pulse[-1] <= 0:
                    raise ValueError('Invalid PULSE timing')
            if all(value is None for value in (self.value, self.dc, self.ac, self.pulse)):
                raise ValueError('Source requires a DC, AC or PULSE value')


@dataclass(frozen=True)
class Model:
    name: str
    kind: str
    parameters: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        _token(self.name, 'model name')
        _token(self.kind, 'model kind')
        _parameters(self.parameters)


def _scope(nodes, devices, models):
    _ordered(nodes, 'node')
    if not isinstance(devices, tuple) or len(devices) > 4096 or not all(isinstance(d, Device) for d in devices):
        raise ValueError('Bounded typed device tuple required')
    if not isinstance(models, tuple) or len(models) > 256 or not all(isinstance(m, Model) for m in models):
        raise ValueError('Typed model tuple required')
    for rows, label in ((devices, 'device'), (models, 'model')):
        names = [row.name.casefold() for row in rows]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate case-insensitive ' + label)
    known = {n.casefold() for n in nodes} | {'0'}
    if any(pin.casefold() not in known for device in devices for pin in device.pins):
        raise ValueError('Device pin references an undeclared node')


@dataclass(frozen=True)
class Subcircuit:
    name: str
    pins: tuple[str, ...]
    devices: tuple[Device, ...]
    nodes: tuple[str, ...] = ()
    models: tuple[Model, ...] = ()

    def __post_init__(self):
        _token(self.name, 'subcircuit')
        _ordered(self.pins, 'subcircuit pin')
        if not self.pins:
            raise ValueError('Subcircuit requires interface pins')
        _ordered(self.nodes, 'subcircuit internal node')
        if set(p.casefold() for p in self.pins) & set(n.casefold() for n in self.nodes):
            raise ValueError('Internal node duplicates interface pin')
        _scope(self.pins + self.nodes, self.devices, self.models)


@dataclass(frozen=True)
class Netlist:
    title: str
    nodes: tuple[str, ...]
    devices: tuple[Device, ...]
    models: tuple[Model, ...] = ()
    subcircuits: tuple[Subcircuit, ...] = ()
    includes: tuple[str, ...] = ()
    libraries: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if (not isinstance(self.title, str) or not self.title.strip() or len(self.title) > 256
                or any(c in self.title for c in '\r\n\x00')):
            raise ValueError('Single-line bounded title required')
        self.title.encode('ascii')
        _scope(self.nodes, self.devices, self.models)
        if (not isinstance(self.subcircuits, tuple) or len(self.subcircuits) > 256
                or not all(isinstance(s, Subcircuit) for s in self.subcircuits)):
            raise ValueError('Typed subcircuit tuple required')
        names = [s.name.casefold() for s in self.subcircuits]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate case-insensitive subcircuit')
        if (not isinstance(self.includes, tuple) or not isinstance(self.libraries, tuple)
                or len(self.includes) + len(self.libraries) > 256):
            raise ValueError('Ordered include/library tuples required')
        for path in self.includes:
            _path(path)
        for row in self.libraries:
            if not isinstance(row, tuple) or len(row) != 2:
                raise ValueError('Library needs absolute path and corner')
            _path(row[0])
            _token(row[1], 'library corner')
        subcircuits = {s.name.casefold(): s for s in self.subcircuits}
        for scope in (self, *self.subcircuits):
            for device in scope.devices:
                sub = subcircuits.get((device.model or '').casefold())
                if device.name[0].upper() == 'X' and sub is not None and len(device.pins) != len(sub.pins):
                    raise ValueError('Subcircuit instance pin count differs from interface')
        visiting, visited = set(), set()
        def visit(name):
            if name in visiting:
                raise ValueError('Recursive subcircuit hierarchy is unsupported')
            if name in visited:
                return
            visiting.add(name)
            for device in subcircuits[name].devices:
                ref = (device.model or '').casefold()
                if device.name[0].upper() == 'X' and ref in subcircuits:
                    visit(ref)
            visiting.remove(name)
            visited.add(name)
        for name in subcircuits:
            visit(name)


def _device_line(device):
    words = [device.name, *device.pins]
    if device.value is not None:
        words.append(_number(device.value))
    if device.model is not None:
        words.append(device.model)
    if device.dc is not None:
        words += ['DC', _number(device.dc)]
    if device.ac is not None:
        words += ['AC', *(_number(v) for v in device.ac)]
    if device.pulse is not None:
        words.append('PULSE(' + ' '.join(_number(v) for v in device.pulse) + ')')
    words += [name + '=' + _number(value) for name, value in device.parameters]
    return ' '.join(words)


def _model_line(model):
    return '.model ' + model.name + ' ' + model.kind + ' (' + ' '.join(
        name + '=' + _number(value) for name, value in model.parameters) + ')'


def serialize(netlist: Netlist) -> str:
    if not isinstance(netlist, Netlist):
        raise TypeError('Typed Netlist required')
    lines = [netlist.title, _NODE_TAG + ' '.join(netlist.nodes)]
    lines += ['.include "' + _path(p) + '"' for p in netlist.includes]
    lines += ['.lib "' + _path(p) + '" ' + corner for p, corner in netlist.libraries]
    lines += [_model_line(model) for model in netlist.models]
    for sub in netlist.subcircuits:
        lines += ['.subckt ' + sub.name + ' ' + ' '.join(sub.pins), _NODE_TAG + ' '.join(sub.nodes)]
        lines += [_model_line(model) for model in sub.models]
        lines += [_device_line(device) for device in sub.devices]
        lines.append('.ends ' + sub.name)
    lines += [_device_line(device) for device in netlist.devices]
    return '\n'.join(lines + ['.end', ''])


def _parse_parameters(words):
    result = []
    for word in words:
        if word.count('=') != 1:
            raise ValueError('Expected numeric name=value parameter')
        name, value = word.split('=')
        _token(name, 'parameter')
        result.append((name, _parse_number(value)))
    return tuple(result)


def _parse_device(line):
    words = line.split()
    if not words or words[0][0].upper() not in _PREFIXES:
        raise ValueError('Unsupported SPICE device')
    name, prefix = words[0], words[0][0].upper()
    if prefix in 'RCL':
        if len(words) < 4:
            raise ValueError('Incomplete passive card')
        return Device(name, tuple(words[1:3]), _parse_number(words[3]), parameters=_parse_parameters(words[4:]))
    if prefix in 'VI':
        if len(words) < 4:
            raise ValueError('Incomplete source card')
        pins, rest = tuple(words[1:3]), words[3:]
        value = dc = ac = pulse = None
        if _NUMBER.fullmatch(rest[0]):
            value, rest = _parse_number(rest[0]), rest[1:]
        if rest and rest[0].upper() == 'DC':
            if len(rest) < 2:
                raise ValueError('Incomplete DC source')
            dc, rest = _parse_number(rest[1]), rest[2:]
        if rest and rest[0].upper() == 'AC':
            if len(rest) < 3:
                raise ValueError('Incomplete AC source')
            ac, rest = tuple(_parse_number(v) for v in rest[1:3]), rest[3:]
        if rest:
            match = re.fullmatch(r'PULSE\(([^()]*)\)', ' '.join(rest), re.IGNORECASE)
            if match is None:
                raise ValueError('Unsupported source waveform or trailing card content')
            pulse = tuple(_parse_number(v) for v in match[1].split())
        return Device(name, pins, value=value, dc=dc, ac=ac, pulse=pulse)
    first_parameter = next((i for i, word in enumerate(words) if '=' in word), len(words))
    if first_parameter < 4:
        raise ValueError('Incomplete model device card')
    pins, model = tuple(words[1:first_parameter-1]), words[first_parameter-1]
    return Device(name, pins, model=model, parameters=_parse_parameters(words[first_parameter:]))


def parse(text: str) -> Netlist:
    """Parse only emitted topology syntax; refuse control cards and expressions."""
    if not isinstance(text, str) or len(text) > 2_000_000:
        raise ValueError('Bounded netlist text required')
    lines = text.splitlines()
    if not lines:
        raise ValueError('Empty netlist')
    title = lines[0]
    nodes = None
    devices, models, subs, includes, libraries = [], [], [], [], []
    current = None
    ended = False
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        if ended:
            raise ValueError('Content after .end')
        if line.startswith(_NODE_TAG.rstrip()):
            if not line.startswith(_NODE_TAG) and line != _NODE_TAG.rstrip():
                raise ValueError('Malformed node order declaration')
            declared = tuple(line[len(_NODE_TAG):].split())
            if current is None:
                if nodes is not None:
                    raise ValueError('Repeated node order declaration')
                nodes = declared
            else:
                if current['nodes'] is not None:
                    raise ValueError('Repeated subcircuit node declaration')
                current['nodes'] = declared
            continue
        if line.startswith('*'):
            continue
        if line.startswith('.'):
            words = shlex.split(line, posix=True)
            directive = words[0].lower()
            if directive == '.end' and len(words) == 1:
                if current is not None:
                    raise ValueError('Unclosed subcircuit')
                ended = True
            elif directive == '.subckt' and len(words) >= 3 and current is None:
                current = dict(name=words[1], pins=tuple(words[2:]), devices=[], models=[], nodes=None)
            elif directive == '.ends' and current is not None and len(words) == 2:
                if words[1] != current['name'] or current['nodes'] is None:
                    raise ValueError('Subcircuit end/name/node declaration mismatch')
                subs.append(Subcircuit(current['name'], current['pins'], tuple(current['devices']),
                                       current['nodes'], tuple(current['models'])))
                current = None
            elif directive == '.model':
                match = re.fullmatch(r'\.model\s+(\S+)\s+(\S+)\s+\(([^()]*)\)', line, re.IGNORECASE)
                if match is None:
                    raise ValueError('Unsupported model card syntax')
                model = Model(match[1], match[2], _parse_parameters(match[3].split()))
                (models if current is None else current['models']).append(model)
            elif directive == '.include' and len(words) == 2 and current is None:
                includes.append(_path(words[1]))
            elif directive == '.lib' and len(words) == 3 and current is None:
                libraries.append((_path(words[1]), words[2]))
            else:
                raise ValueError('Unsupported directive: ' + directive)
        else:
            (devices if current is None else current['devices']).append(_parse_device(line))
    if not ended or nodes is None:
        raise ValueError('Missing .end or ordered node declaration')
    return Netlist(title, nodes, tuple(devices), tuple(models), tuple(subs), tuple(includes), tuple(libraries))


def graph_identity(netlist: Netlist) -> tuple:
    """Ordered graph identity includes values, pins, models, sources and hierarchy."""
    if not isinstance(netlist, Netlist):
        raise TypeError('Typed Netlist required')
    return (netlist.nodes, netlist.devices, netlist.models, netlist.subcircuits,
            tuple(str(p) for p in netlist.includes),
            tuple((str(p), corner) for p, corner in netlist.libraries))
