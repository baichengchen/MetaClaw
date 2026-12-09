"""JSON codec only for mandatory external API and vendor-format boundaries.

Owned files, jobs, messages and exports use yaml_io. Callers must document the
external consumer; crossing an owned process or HTTP connection is insufficient.
"""
from __future__ import annotations

import json
import math


def _finite(number):
    number = float(number)
    if not math.isfinite(number):
        raise ValueError('External JSON contains a nonfinite number')
    return number


def _constant(value):
    raise ValueError('External JSON contains an invalid numeric constant')


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('External JSON contains duplicate fields')
        result[key] = value
    return result


def _validate(value, *, max_depth=64, max_nodes=1_000_000):
    queue, count = [(value, 0)], 0
    while queue:
        item, depth = queue.pop()
        count += 1
        if depth > max_depth or count > max_nodes:
            raise ValueError('External JSON exceeds its structure limit')
        if item is None or type(item) in (bool, int, str):
            continue
        if type(item) is float and math.isfinite(item):
            continue
        if type(item) is list:
            queue.extend((child, depth+1) for child in item)
        elif type(item) is dict and all(type(key) is str for key in item):
            queue.extend((child, depth+1) for child in item.values())
        else:
            raise ValueError('External JSON contains unsupported data')
    return value


def loads(text, *, max_bytes=8 * 1024 * 1024, max_depth=64, max_nodes=1_000_000):
    if isinstance(text, bytes):
        text = text.decode('utf-8')
    if not isinstance(text, str) or len(text.encode('utf-8')) > max_bytes:
        raise ValueError('External JSON exceeds its byte limit')
    try:
        value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_finite)
    except RecursionError as exc:
        raise ValueError('External JSON exceeds its nesting limit') from exc
    return _validate(value, max_depth=max_depth, max_nodes=max_nodes)


def dumps(value, *, max_bytes=8 * 1024 * 1024, max_depth=64, max_nodes=1_000_000):
    _validate(value, max_depth=max_depth, max_nodes=max_nodes)
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if len(text.encode('utf-8')) > max_bytes:
        raise ValueError('External JSON exceeds its byte limit')
    return text
