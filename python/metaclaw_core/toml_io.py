"""Bounded TOML 1.0 data subset for MetaHz design files.

The owned writer is byte-identical to src/utils/toml-codec.mjs.
"""
from __future__ import annotations

from collections.abc import Mapping
import datetime
import math
import re
import tomllib


MAX_BYTES = 4 * 1024 * 1024
MAX_DEPTH = 32
MAX_NODES = 200_000
_MAX_SAFE_INTEGER = 2**53 - 1
_FORBIDDEN_KEYS = frozenset(('__proto__', 'constructor', 'prototype'))
_BARE_KEY = re.compile(r'[A-Za-z0-9_-]+')
_INDEX_KEY = re.compile(r'0|[1-9][0-9]{0,9}')
_SURROGATE = re.compile('[\ud800-\udfff]')
_ESCAPE = re.compile(r'["\\\x00-\x1f\x7f]')


class TomlError(ValueError):
    """Malformed TOML or data outside the supported subset."""


class _Budget:
    def __init__(self, max_bytes: int, max_depth: int, max_nodes: int):
        for name, limit in (('max_bytes', max_bytes), ('max_depth', max_depth), ('max_nodes', max_nodes)):
            if type(limit) is not int or not 0 <= limit <= _MAX_SAFE_INTEGER:
                raise TomlError(f'Invalid {name} limit')
        self.max_bytes = max_bytes
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.nodes = 0

    def check_bytes(self, size: int) -> None:
        if size > self.max_bytes:
            raise TomlError('TOML byte limit exceeded')

    def visit(self, parent_depth: int, *, container: bool) -> int:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise TomlError('TOML node limit exceeded')
        depth = parent_depth + container
        if depth > self.max_depth:
            raise TomlError('TOML depth limit exceeded')
        return depth


def _check_key(key: str) -> None:
    if not isinstance(key, str):
        raise TomlError('TOML keys must be strings')
    if key in _FORBIDDEN_KEYS:
        raise TomlError(f'Forbidden TOML key: {key}')
    if _SURROGATE.search(key):
        raise TomlError('Unpaired Unicode surrogate')


def _check_scalar(value: object) -> None:
    if type(value) is bool:
        return
    if type(value) is int:
        if abs(value) > _MAX_SAFE_INTEGER:
            raise TomlError('TOML integer exceeds the safe range (2^53 - 1)')
    elif type(value) is float:
        if not math.isfinite(value):
            raise TomlError('TOML non-finite numbers are not supported')
    elif isinstance(value, str):
        if _SURROGATE.search(value):
            raise TomlError('Unpaired Unicode surrogate')
    elif isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        raise TomlError('TOML date and time values are not supported')
    elif value is None:
        raise TomlError('TOML arrays cannot contain null')
    else:
        raise TomlError(f'Unsupported TOML data type: {type(value).__name__}')


def _check_parsed(root: dict, budget: _Budget) -> None:
    # Iterate over child iterators so the extra storage follows depth, even
    # for a wide table or array.
    stack = [(iter(((None, root),)), 0)]
    while stack:
        members, parent_depth = stack[-1]
        child = next(members, None)
        if child is None:
            stack.pop()
            continue
        key, value = child
        if key is not None:
            _check_key(key)
        depth = budget.visit(parent_depth, container=isinstance(value, (dict, list)))
        if isinstance(value, dict):
            stack.append((iter(value.items()), depth))
        elif isinstance(value, list):
            stack.append((((None, item) for item in value), depth))
        else:
            _check_scalar(value)


def loads(data: str | bytes, *, max_bytes=MAX_BYTES, max_depth=MAX_DEPTH, max_nodes=MAX_NODES) -> dict:
    """Parse one UTF-8 TOML document and check its data against the limits."""
    budget = _Budget(max_bytes, max_depth, max_nodes)
    try:
        if isinstance(data, bytes):
            budget.check_bytes(len(data))
            data = data.decode('utf-8')
        elif isinstance(data, str):
            budget.check_bytes(len(data))
            budget.check_bytes(len(data.encode('utf-8')))
        else:
            raise TomlError('TOML input must be text or UTF-8 bytes')
    except UnicodeDecodeError as exc:
        raise TomlError('UTF-8 TOML data required') from exc
    except UnicodeEncodeError as exc:
        raise TomlError('Unpaired Unicode surrogate') from exc
    if data.startswith('\ufeff'):
        raise TomlError('A leading TOML BOM is not supported')

    try:
        root = tomllib.loads(data)
    except tomllib.TOMLDecodeError as exc:
        raise TomlError(str(exc)) from exc
    except RecursionError as exc:
        raise TomlError('TOML parser nesting limit exceeded') from exc
    except ValueError as exc:
        # tomllib can propagate CPython's integer conversion limit.
        raise TomlError('TOML integer exceeds the safe range (2^53 - 1)') from exc
    _check_parsed(root, budget)
    return root


def _js_number_text(value: float) -> str:
    """Format the shortest decimal of a finite, nonzero binary64 as ECMAScript does."""
    mantissa, _, exponent = repr(abs(value)).partition('e')
    whole, _, fractional = mantissa.partition('.')
    raw_digits = whole + fractional
    significant = raw_digits.lstrip('0')
    n = len(whole) + int(exponent or '0') - (len(raw_digits) - len(significant))
    digits = significant.rstrip('0')
    k = len(digits)
    if k <= n <= 21:
        text = digits + '0' * (n - k)
    elif 0 < n <= 21:
        text = digits[:n] + '.' + digits[n:]
    elif -6 < n <= 0:
        text = '0.' + '0' * (-n) + digits
    else:
        fraction = '.' + digits[1:] if k > 1 else ''
        text = f'{digits[0]}{fraction}e{n - 1:+d}'
    return '-' + text if value < 0 else text


def _float_text(value: float) -> str:
    if value == 0 and math.copysign(1.0, value) < 0:
        return '-0.0'
    if value.is_integer() and abs(value) <= _MAX_SAFE_INTEGER:
        return str(int(value))
    text = _js_number_text(value)
    return text if '.' in text or 'e' in text else text + '.0'


class _Output:
    def __init__(self, budget: _Budget):
        self.budget = budget
        self.parts: list[str] = []
        self.size = 0

    def reserve(self, minimum_bytes: int) -> None:
        self.budget.check_bytes(self.size + minimum_bytes)

    def write(self, text: str) -> None:
        self.reserve(len(text))
        self.size += len(text.encode('utf-8'))
        self.budget.check_bytes(self.size)
        if text:
            self.parts.append(text)


def _write_quoted(output: _Output, text: str, *, key: bool = False) -> None:
    output.reserve(len(text))
    multiline = not key and '\n' in text

    def escape(match: re.Match[str]) -> str:
        char = match[0]
        if char in ('"', '\\'):
            return '\\' + char
        if char == '\n' and multiline:
            return char
        return f'\\u{ord(char):04X}'

    output.write('"""\n' if multiline else '"')
    for start in range(0, len(text), 8192):
        output.write(_ESCAPE.sub(escape, text[start:start + 8192]))
    output.write('"""' if multiline else '"')


def _write_key(output: _Output, key: str) -> None:
    if _BARE_KEY.fullmatch(key):
        output.write(key)
    else:
        _write_quoted(output, key, key=True)


def _key_order(key: str) -> int:
    # Ordinary JavaScript objects enumerate array-index keys before other keys.
    # The sort is stable, retaining insertion order for all other keys.
    non_index = 2**32 - 1
    return min(int(key), non_index) if _INDEX_KEY.fullmatch(key) else non_index


def _normalize(value: object, budget: _Budget, parent_depth: int, active: set[int]):
    container = isinstance(value, (Mapping, list, tuple))
    depth = budget.visit(parent_depth, container=container)
    if not container:
        _check_scalar(value)
        return value

    identity = id(value)
    if identity in active:
        raise TomlError('Cyclic TOML data is not supported')
    active.add(identity)
    try:
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                _check_key(key)
                if item is not None:
                    result[key] = _normalize(item, budget, depth, active)
            return {key: result[key] for key in sorted(result, key=_key_order)}
        return [_normalize(item, budget, depth, active) for item in value]
    finally:
        active.remove(identity)


def _write_assignment(output: _Output, key: str, value) -> None:
    _write_key(output, key)
    output.write(' = ')
    _write_inline(output, value)


def _write_inline(output: _Output, value) -> None:
    if isinstance(value, dict):
        if not value:
            output.write('{}')
            return
        output.write('{ ')
        for index, (key, item) in enumerate(value.items()):
            if index:
                output.write(', ')
            _write_assignment(output, key, item)
        output.write(' }')
    elif isinstance(value, list):
        output.write('[')
        for index, item in enumerate(value):
            if index:
                output.write(', ')
            _write_inline(output, item)
        output.write(']')
    elif isinstance(value, str):
        _write_quoted(output, value)
    elif type(value) is bool:
        output.write('true' if value else 'false')
    else:
        output.write(_float_text(value) if type(value) is float else str(value))


def _write_header(output: _Output, path: tuple[str, ...], *, array: bool) -> None:
    if output.parts:
        output.write('\n')
    output.write('[[' if array else '[')
    for index, key in enumerate(path):
        if index:
            output.write('.')
        _write_key(output, key)
    output.write(']]\n' if array else ']\n')


def _write_table(output: _Output, table: dict, path: tuple[str, ...]) -> None:
    sub_tables, table_arrays = [], []
    for key, value in table.items():
        if isinstance(value, dict) and value:
            sub_tables.append((key, value))
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            table_arrays.append((key, value))
        else:
            _write_assignment(output, key, value)
            output.write('\n')

    for key, child in sub_tables:
        child_path = (*path, key)
        _write_header(output, child_path, array=False)
        _write_table(output, child, child_path)
    for key, items in table_arrays:
        child_path = (*path, key)
        for item in items:
            _write_header(output, child_path, array=True)
            _write_table(output, item, child_path)


def dumps(value: Mapping, *, max_bytes=MAX_BYTES, max_depth=MAX_DEPTH, max_nodes=MAX_NODES) -> str:
    """Serialize a mapping using the canonical MetaHz TOML layout."""
    if not isinstance(value, Mapping):
        raise TomlError('The TOML root must be a mapping')
    budget = _Budget(max_bytes, max_depth, max_nodes)
    try:
        root = _normalize(value, budget, 0, set())
        output = _Output(budget)
        _write_table(output, root, ())
        return ''.join(output.parts)
    except TomlError:
        raise
    except RecursionError as exc:
        raise TomlError('TOML writer nesting limit exceeded') from exc
    except Exception as exc:
        raise TomlError('Unable to serialize TOML data') from exc
