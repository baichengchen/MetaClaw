"""Small, path-free contract for a prepared whole-device response family."""
from __future__ import annotations

from copy import deepcopy
import math
import re

QUERY_SCHEMA = 'metaclaw.harp-whole-device-query/1'
RESULT_SCHEMA = 'metaclaw.harp-whole-device-result/1'
MODE = 'whole_device_rom'
LABEL = 'Whole-device reduced response'
POLICIES = ('diagnostic', 'engineering_validated_domain', 'certified_pointwise')


def validate_query(value):
    fields = {'schema', 'family_id', 'width_mm', 'frequencies_hz', 'accuracy_policy'}
    if not isinstance(value, dict) or set(value) != fields or value.get('schema') != QUERY_SCHEMA:
        raise ValueError('A reduced query requires only schema, family_id, width_mm, frequencies_hz and accuracy_policy; paths and code are deployment-owned')
    if not isinstance(value['family_id'], str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', value['family_id']):
        raise ValueError('Invalid prepared family ID')
    number = lambda item: type(item) in (int, float) and math.isfinite(item)
    if not number(value['width_mm']) or value['width_mm'] <= 0:
        raise ValueError('width_mm must be positive and finite')
    frequencies = value['frequencies_hz']
    if (not isinstance(frequencies, list) or not 1 <= len(frequencies) <= 10001
            or any(not number(f) or f <= 0 for f in frequencies)
            or any(a >= b for a, b in zip(frequencies, frequencies[1:]))):
        raise ValueError('frequencies_hz must be a strictly increasing positive finite grid')
    if value['accuracy_policy'] not in POLICIES:
        raise ValueError('Unsupported reduced accuracy policy')
    return deepcopy(value)


def validate_result(query, result):
    query = validate_query(query)
    if (not isinstance(result, dict) or result.get('schema') != RESULT_SCHEMA
            or result.get('query') != query or result.get('actual_mode') != MODE
            or result.get('frequencies_hz') != query['frequencies_hz']):
        raise ValueError('Reduced response does not bind the exact query and actual mode')
    n = len(query['frequencies_hz'])
    pairs = result.get('s11')
    if (not isinstance(pairs, list) or len(pairs) != n or any(not isinstance(p, list)
            or len(p) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in p) for p in pairs)):
        raise ValueError('Reduced response requires complete finite complex S11')
    poles, impedance = result.get('impedance_pole'), result.get('impedance_ohm')
    if not isinstance(poles, list) or len(poles) != n or any(type(v) is not bool for v in poles) or not isinstance(impedance, list) or len(impedance) != n:
        raise ValueError('Reduced impedance/pole roster is incomplete')
    for pole, pair in zip(poles, impedance):
        if pole:
            if pair is not None: raise ValueError('Impedance poles must be explicit null values')
        elif not isinstance(pair, list) or len(pair) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in pair):
            raise ValueError('Non-pole impedance must be finite')
    evidence = result.get('evidence', {})
    if (not isinstance(evidence, dict) or type(evidence.get('fresh_solve_count')) is not int
            or evidence['fresh_solve_count'] < 1):
        raise ValueError('Reduced response lacks a fresh solve counter')
    for key in ('full_grid_update_calls', 'full_grid_field_allocations', 'operational_reference_solves', 'basis_reconstructions'):
        if type(evidence.get(key)) is not int or evidence[key] != 0:
            raise ValueError('Whole-device online invariant violated: '+key)
    return deepcopy(result)
