"""Closed source-backed amplifier projects and result admission; no solver imports."""
from __future__ import annotations

from copy import deepcopy
import math
import re

PROJECT_SCHEMA = 'metahz.rfic-amplifier-project/v1'
RESULT_SCHEMA = 'metahz.rfic-amplifier-result/v1'
MODEL_SCHEMA = 'metahz.rfic-amplifier-model/v1'
PROJECT_ID = 'ihp_sg13g2_50ghz_mpa_reference'
IDENTIFIER = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}\Z')
RUN_ID = re.compile(r'[0-9a-f]{12}\Z')


def finite_tree(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return True
    if isinstance(value, list):
        return all(finite_tree(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and finite_tree(v) for k, v in value.items())
    return False


def _same_shape(value, template, path='project'):
    if isinstance(template, dict):
        if not isinstance(value, dict) or set(value) != set(template):
            raise ValueError(f'{path}: unsupported fields')
        for k, v in template.items():
            _same_shape(value[k], v, f'{path}.{k}')
    elif isinstance(template, list):
        if not isinstance(value, list) or len(value) != len(template):
            raise ValueError(f'{path}: unsupported shape')
        for a, b in zip(value, template):
            _same_shape(a, b, path)
    elif type(template) is bool:
        if type(value) is not bool:
            raise ValueError(f'{path}: expected boolean')
    elif isinstance(template, (int, float)):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{path}: expected finite number')
    elif type(value) is not type(template):
        raise ValueError(f'{path}: invalid type')


def validate_project(value, reference):
    """Validate against an admitted local source profile, never caller model paths."""
    preset = reference['project']
    _same_shape(value, preset)
    if value.get('schema') != PROJECT_SCHEMA or value.get('project_id') != PROJECT_ID:
        raise ValueError('Unsupported amplifier project')
    if type(value['revision']) is not int or not 1 <= value['revision'] <= 2147483647:
        raise ValueError('Invalid amplifier draft revision')
    expected = deepcopy(preset)
    expected['revision'] = value['revision']
    kind = value['analysis']['kind']
    if kind not in ('dc_ac', 'nonlinear'):
        raise ValueError('Unsupported amplifier analysis')
    expected['analysis']['kind'] = kind
    settings = reference.get('admitted_settings', {})
    for section in ('parameters', 'physical_parameters', 'analysis', 'source'):
        if section not in value:
            continue
        for key, entry in value[section].items():
            if section == 'analysis' and key == 'kind':
                continue
            bound = settings.get(f'{section}.{key}')
            if bound is None:
                if entry != preset[section][key]:
                    raise ValueError(f'{section}.{key} is fixed by the source model')
            elif bound.get('type') == 'boolean':
                if type(entry) is not bool:
                    raise ValueError(f'{section}.{key} requires a boolean')
            elif type(entry) not in (int, float) or not math.isfinite(entry) or not bound['min'] <= entry <= bound['max']:
                raise ValueError(f'{section}.{key} is outside the admitted source range')
            expected[section][key] = entry
    if expected != value:
        raise ValueError('Source/model/layout/technology identity or fixed topology mismatch')
    return deepcopy(expected)


def physics_inputs(project):
    """A direct immutable-data comparison, independent of revision/camera state."""
    return {k: deepcopy(v) for k, v in project.items() if k != 'revision'}


def validate_result(value, project, run_id, input_id):
    if not isinstance(value, dict) or value.get('schema') != RESULT_SCHEMA or not finite_tree(value):
        raise ValueError('Malformed or nonfinite amplifier result')
    if value.get('run_id') != run_id or value.get('input_id') != input_id or value.get('project') != project:
        raise ValueError('Amplifier result does not match its immutable request')
    if not isinstance(value.get('solver'), dict) or not value['solver'].get('engine') or not value['solver'].get('version'):
        raise ValueError('Missing native circuit engine identity')
    validation = value.get('validation', {})
    if validation.get('native_executed') is not True:
        raise ValueError('Native transistor execution is not established')
    if not isinstance(value.get('dc'), dict) or not value['dc']:
        raise ValueError('Missing native operating point')
    signal = value.get('small_signal')
    if project['analysis']['kind'] in ('dc_ac', 'nonlinear'):
        if not isinstance(signal, dict):
            raise ValueError('Missing native small-signal result')
        frequencies = signal.get('frequencies_Hz',[])
        matrices = signal.get('s_matrix',[])
        if (not isinstance(frequencies,list) or not 1 <= len(frequencies) <= 1001
                or any(type(f) not in (int,float) or f <= 0 for f in frequencies)
                or any(b <= a for a,b in zip(frequencies,frequencies[1:]))
                or not isinstance(matrices,list) or len(matrices) != len(frequencies)
                or signal.get('reference_resistances_ohm') != [50.,50.]):
            raise ValueError('Incomplete native two-port frequency/reference data')
        for matrix in matrices:
            if not isinstance(matrix,list) or len(matrix) != 2:
                raise ValueError('Incomplete native two-port matrix')
            for row in matrix:
                if not isinstance(row,list) or len(row) != 2 or any(not isinstance(z,dict) or set(z) != {'re','im'} or any(type(v) not in (int,float) for v in z.values()) for z in row):
                    raise ValueError('Incomplete native complex two-port matrix')
        carrier = signal.get('carrier',{})
        if carrier.get('frequency_Hz') != project['analysis']['frequency_Hz']:
            raise ValueError('Native selected frequency differs from requested carrier')
        devices = value['dc'].get('devices',[])
        if not devices or any(set(d.get('terminal_nodes',{})) != {'c','b','e','bn'} for d in devices):
            raise ValueError('Missing four-terminal native transistor operating point')
    if project['analysis']['kind'] == 'nonlinear':
        nonlinear = value.get('nonlinear')
        if (not isinstance(nonlinear, dict)
                or nonlinear.get('carrier_frequency_Hz') != project['analysis']['frequency_Hz']
                or nonlinear.get('harmonic_orders') != [1, 2, 3, 4, 5]
                or not isinstance(nonlinear.get('points'), list)
                or not 1 <= len(nonlinear['points']) <= 8):
            raise ValueError('Missing native nonlinear sweep or carrier/harmonic coverage')
        powers = []
        for point in nonlinear['points']:
            drive = point.get('available_source_power_dBm') if isinstance(point, dict) else None
            drive_valid = (type(drive) in (int, float) if project['source']['enabled']
                           else isinstance(point, dict) and drive is None and point.get('available_source_power_W') == 0)
            if (not isinstance(point, dict)
                    or not drive_valid
                    or not isinstance(point.get('output_harmonics'), list)
                    or [h.get('order') for h in point['output_harmonics'] if isinstance(h, dict)] != [1, 2, 3, 4, 5]
                    or any(type(point.get(k)) is not bool for k in ('model_limits_passed', 'settling_passed', 'performance_valid'))
                    or not isinstance(point.get('model_limit_violations'), list)):
                raise ValueError('Incomplete native nonlinear point or validity evidence')
            if point['performance_valid'] and (not point['model_limits_passed'] or not point['settling_passed'] or point['model_limit_violations']):
                raise ValueError('Nonlinear performance contradicts its native validity checks')
            powers.append(point['available_source_power_dBm'])
        if project['source']['enabled'] and (any(b <= a for a, b in zip(powers, powers[1:])) or powers[-1] != project['source']['available_power_dBm']):
            raise ValueError('Nonlinear sweep does not match the requested drive maximum')
    return value
