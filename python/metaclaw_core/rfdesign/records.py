"""Shared record primitives: issues, closed-shape checks and finite JSON.

No hashing: identity is carried by opaque IDs and revision counters.
"""
from __future__ import annotations

import json
import math
import re
from metaclaw_core import yaml_io

IDENTIFIER = re.compile(r'[A-Za-z][A-Za-z0-9_.:-]{0,119}\Z')
SEVERITIES = ('error', 'warning', 'info')

EVIDENCE_DOMAINS = ('analytical', 'surrogate', 'device_circuit', 'em_extracted',
                    'integrated_cosim', 'measured')
REQUIREMENT_OUTCOMES = ('pass', 'fail', 'not_evaluated', 'inconclusive', 'not_applicable')
METRIC_VALIDITY = ('valid', 'invalid', 'unavailable')
JOB_STATES = ('draft', 'validating', 'queued', 'running', 'cancelling', 'cancelled',
              'succeeded', 'failed', 'blocked')
ARCHITECTURES = ('monolithic_on_die', 'single_die_aip')


class RfDesignError(ValueError):
    """A typed contract violation; ``code`` and ``field_path`` are stable."""

    def __init__(self, code, message, field_path='', related_ids=()):
        super().__init__(f'{code}: {message}' + (f' [{field_path}]' if field_path else ''))
        self.code = code
        self.message = message
        self.field_path = field_path
        self.related_ids = tuple(related_ids)

    def issue(self, **extra):
        return issue(self.code, self.message, self.field_path,
                     related_ids=self.related_ids, **extra)


def issue(code, message, field_path='', *, severity='error', affected_commands=(),
          repair_action='', related_ids=()):
    if severity not in SEVERITIES:
        raise ValueError('unknown severity')
    return {'code': code, 'severity': severity, 'field_path': field_path, 'message': message,
            'affected_commands': list(affected_commands), 'repair_action': repair_action,
            'related_ids': list(related_ids)}


def has_errors(issues):
    return any(entry['severity'] == 'error' for entry in issues)


def sorted_issues(issues):
    order = {name: index for index, name in enumerate(SEVERITIES)}
    return sorted(issues, key=lambda e: (order[e['severity']], e['field_path'], e['code'], e['message']))


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def finite_number(value, path, *, code='NON_FINITE_NUMBER'):
    if type(value) not in (int, float):
        raise RfDesignError('INVALID_TYPE', 'expected a number, not ' + type(value).__name__, path)
    if not math.isfinite(value):
        raise RfDesignError(code, 'number must be finite', path)
    return float(value)


def identifier(value, path):
    if not isinstance(value, str) or not IDENTIFIER.match(value):
        raise RfDesignError('INVALID_IDENTIFIER', 'expected a stable identifier', path)
    return value


def closed(value, path, required, optional=()):
    """Reject misspelled or missing keys instead of ignoring them."""
    if not isinstance(value, dict):
        raise RfDesignError('INVALID_TYPE', 'expected an object', path)
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        raise RfDesignError('UNKNOWN_FIELD', 'unrecognized field(s): ' + ', '.join(map(str, unknown)), path)
    missing = sorted(set(required) - set(value))
    if missing:
        raise RfDesignError('MISSING_FIELD', 'missing field(s): ' + ', '.join(missing), path)
    return value


def _check_tree(value, path):
    if value is None or isinstance(value, (str, bool)):
        return
    if type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise RfDesignError('NON_FINITE_NUMBER', 'NaN/Infinity cannot be serialized; use a '
                                'null value with validity and reason', path)
        return
    if isinstance(value, (list, tuple)):
        for index, entry in enumerate(value):
            _check_tree(entry, f'{path}[{index}]')
        return
    if isinstance(value, dict):
        for key, entry in value.items():
            if not isinstance(key, str):
                raise RfDesignError('INVALID_TYPE', 'object keys must be strings', path)
            _check_tree(entry, f'{path}.{key}' if path else key)
        return
    raise RfDesignError('INVALID_TYPE', 'unsupported value type ' + type(value).__name__, path)


def dumps(record, *, indent=None):
    """Owned YAML: sorted keys, arrays in stored order, finite numbers only."""
    _check_tree(record, '')
    return yaml_io.dumps(record, sort_keys=True, indent=indent or 2, max_bytes=16*1024*1024)


def _no_constant(name):
    raise RfDesignError('NON_FINITE_NUMBER', f'{name} is not permitted in rfdesign JSON')


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RfDesignError('DUPLICATE_KEY', f'duplicate object key {key!r}')
        result[key] = value
    return result


def loads(text):
    if not isinstance(text, str):
        raise RfDesignError('INVALID_TYPE', 'expected YAML text')
    try:
        value = yaml_io.loads(text, max_bytes=16*1024*1024)
    except yaml_io.YamlError as error:
        raise RfDesignError('INVALID_YAML', str(error)) from None
    _check_tree(value, '')
    return value


def same(a, b):
    """Canonical equality used for replay/regeneration checks (no hashing)."""
    return dumps(a) == dumps(b)


def complex_record(value):
    return {'re': float(value.real), 'im': float(value.imag)}
