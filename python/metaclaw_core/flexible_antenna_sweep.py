"""Bounded port-only frequency sweep contracts; no broadband qualification.

The fixed project's 2.4 GHz field contract is deliberately unchanged. Frequency
is a separate sweep axis and every retained point is an independently solved
port response of one fixed model/bend.
"""
from copy import deepcopy
import json
import math
import re

from .flexible_antenna_contract import RUN_ID, MODEL_BACKENDS, MODEL_IDS, curvature, validate_project, validate_solver_progress

SCHEMA = 'metaclaw.flexible-frequency-sweep/1'
POINT_SCHEMA = 'metaclaw.flexible-frequency-point/1'
SCOPE = 'PORT_ONLY_BROADBAND_QUALIFICATION_PENDING'
MAX_BYTES = 2 * 1024**2
DEFAULT_FREQUENCIES_HZ = [float(2_000_000_000 + i * 100_000_000) for i in range(11)]
MAX_POINTS = 41
MIN_HZ, MAX_HZ = 1_000_000_000, 4_000_000_000
RESIDUAL_GATE = 1e-6


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _close(a, b):
    return math.isfinite(abs(a)) and math.isfinite(abs(b)) and abs(a-b) <= 1e-9 * max(1., abs(b))


def validate_request(value):
    _need(isinstance(value, dict) and set(value) == {'project', 'state_index', 'frequencies_hz'}, 'Expected fixed project, state index and sweep frequencies')
    project = validate_project(value['project'])
    curvature(value['state_index'])
    frequencies = value['frequencies_hz']
    _need(isinstance(frequencies, list) and 2 <= len(frequencies) <= MAX_POINTS, 'A sweep requires 2 to 41 frequency points')
    _need(all(_finite(f) and MIN_HZ <= f <= MAX_HZ for f in frequencies), 'Sweep frequencies must be finite numbers from 1 to 4 GHz')
    _need(all(a < b for a, b in zip(frequencies, frequencies[1:])), 'Sweep frequencies must be strictly increasing')
    return {'project': project, 'state_index': value['state_index'], 'frequencies_hz': deepcopy(frequencies)}


def request_from_job(job):
    return validate_request({key: job[key] for key in ('project', 'state_index', 'frequencies_hz')})


def _complex(value):
    _need(isinstance(value, list) and len(value) == 2 and all(_finite(v) for v in value), 'Expected a finite complex pair')
    result = complex(*value)
    _need(math.isfinite(abs(result)), 'Complex norm overflow')
    return result


def validate_sample(value, request, index):
    request = validate_request(request)
    keys = {'sample_id', 'model', 'state_index', 'curvature_m_inv', 'point_index', 'frequency_hz',
            'z_in_ohm', 's11', 'voltage_v', 'current_a', 's11_db', 'accepted_power_w',
            'true_relative_residual', 'solve_elapsed_s', 'solver_policy', 'status', 'converged', 'diagnostics'}
    _need(isinstance(value, dict) and set(value) == keys, 'Invalid sweep sample fields')
    _need(type(index) is int and 0 <= index < len(request['frequencies_hz']), 'Invalid sweep point index')
    _need(type(value['point_index']) is int and value['point_index'] == index and
          type(value['state_index']) is int and value['state_index'] == request['state_index'] and
          value['model'] == request['project']['model'], 'Sweep sample model/state/index mismatch')
    _need(_finite(value['frequency_hz']) and value['frequency_hz'] == request['frequencies_hz'][index] and
          _finite(value['curvature_m_inv']) and _close(value['curvature_m_inv'], curvature(request['state_index'])), 'Sweep sample frequency/bend mismatch')
    _need(isinstance(value['sample_id'], str) and re.fullmatch('[0-9a-f]{32}', value['sample_id']), 'Invalid sweep solution identity')
    _need(value['status'] == 'computed_unqualified' and value['converged'] is True, 'Broadband points must remain computed/unqualified and numerically converged')
    _need(_finite(value['true_relative_residual']) and 0 <= value['true_relative_residual'] <= RESIDUAL_GATE, 'Sweep point true residual exceeds its gate')
    _need(_finite(value['solve_elapsed_s']) and value['solve_elapsed_s'] >= 0, 'Invalid sweep solve duration')
    z, s, v, i = [_complex(value[k]) for k in ('z_in_ohm', 's11', 'voltage_v', 'current_a')]
    _need(abs(z+50) > 0 and _close(s, (z-50)/(z+50)), 'Sweep impedance and S11 disagree')
    _need(_close(v, 10*(1+s)) and _close(i, .2*(1-s)) and _close(v, z*i), 'Sweep peak port normalization disagrees')
    power = value['accepted_power_w']
    _need(_finite(power) and power >= 0 and _close(power, 1-abs(s)**2) and _close(power, .5*(v*i.conjugate()).real), 'Sweep accepted power disagrees')
    db = value['s11_db']
    _need(db is None if abs(s) == 0 else _finite(db) and _close(db, 20*math.log10(abs(s))), 'Sweep S11 dB disagrees')
    policy = value['solver_policy']
    _need(isinstance(policy, dict) and bool(policy), 'Sweep sample requires its numerical policy')
    model = request['project']['model']
    _need(policy.get('model') == model and policy.get('backend_id') == MODEL_BACKENDS[model]
          and policy.get('geometry_model_id') == MODEL_IDS[model] and policy.get('postprocessing') == 'port_only'
          and policy.get('scientifically_qualified') is False and policy.get('phasor_convention') == 'peak_exp(+j*omega*t)'
          and _finite(policy.get('reference_ohm')) and policy['reference_ohm'] == 50
          and _finite(policy.get('incident_power_w')) and policy['incident_power_w'] == 1,
          'Sweep numerical policy changes its physical normalization or qualification scope')
    _need(_finite(policy.get('true_residual_limit')) and 0 < policy['true_residual_limit'] <= RESIDUAL_GATE
          and value['true_relative_residual'] <= policy['true_residual_limit'], 'Sweep point exceeds its declared numerical residual limit')
    try:
        raw = json.dumps(policy, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError('Invalid sweep numerical policy') from exc
    _need(len(raw.encode()) <= 8192, 'Oversized sweep numerical policy')
    diagnostics = value['diagnostics']
    _need(isinstance(diagnostics, dict) and diagnostics.get('frequency_hz') == value['frequency_hz']
          and diagnostics.get('curvature_m_inv') == value['curvature_m_inv'] and diagnostics.get('postprocessing') == 'port_only'
          and diagnostics.get('fields_computed') is False and diagnostics.get('radiation_computed') is False, 'Unbound port-only sweep diagnostics')
    try:
        raw = json.dumps(diagnostics, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError('Invalid sweep diagnostics') from exc
    _need(len(raw.encode()) <= 16*1024, 'Oversized sweep diagnostics')
    return deepcopy(value)


def validate_samples(samples, request):
    _need(isinstance(samples, list) and len(samples) <= len(request['frequencies_hz']), 'Invalid completed sweep prefix')
    result = [validate_sample(sample, request, index) for index, sample in enumerate(samples)]
    _need(len({s['sample_id'] for s in result}) == len(result), 'Duplicate sweep solution identity')
    _need(not result or all(s['solver_policy'] == result[0]['solver_policy'] for s in result), 'Sweep points use different numerical policies')
    return result


def summarize(samples, total_points):
    best = None
    if samples:
        sample = min(samples, key=lambda p: abs(complex(*p['s11'])))
        best = {key: sample[key] for key in ('point_index', 'frequency_hz', 's11_db')}
        best.update(abs_s11=abs(complex(*sample['s11'])), at_sweep_boundary=sample['point_index'] in (0, total_points-1))
    crossings = []
    for sample in samples:
        if sample['z_in_ohm'][1] == 0:
            crossings.append({'kind': 'sample_zero', 'frequency_hz': sample['frequency_hz'],
                              'lower_frequency_hz': sample['frequency_hz'], 'upper_frequency_hz': sample['frequency_hz'],
                              'lower_point_index': sample['point_index'], 'upper_point_index': sample['point_index']})
    for lo, hi in zip(samples, samples[1:]):
        a, b = lo['z_in_ohm'][1], hi['z_in_ohm'][1]
        if a < 0 < b or b < 0 < a:
            scale = max(abs(a), abs(b))
            fraction = (abs(a)/scale)/(abs(a)/scale + abs(b)/scale)
            frequency = lo['frequency_hz'] + fraction*(hi['frequency_hz']-lo['frequency_hz'])
            crossings.append({'kind': 'linear_interpolation', 'frequency_hz': frequency,
                              'lower_frequency_hz': lo['frequency_hz'], 'upper_frequency_hz': hi['frequency_hz'],
                              'lower_point_index': lo['point_index'], 'upper_point_index': hi['point_index']})
    crossings.sort(key=lambda item: item['frequency_hz'])
    return {'best_sampled_match': best, 'reactance_zero_crossings': crossings,
            'sample_count': len(samples), 'complete': len(samples) == total_points}


def initial_sequence(request, run_id):
    request = validate_request(request)
    _need(isinstance(run_id, str) and RUN_ID.fullmatch(run_id), 'Invalid sweep run ID')
    return {'schema': SCHEMA, 'run_id': run_id, **request, 'curvature_m_inv': curvature(request['state_index']),
            'samples': [], 'point_source_run_ids': [], 'current_point_index': None,
            'current_frequency_hz': None, 'phase': 'queued', 'solver_progress': None,
            'qualified': False, 'scope': SCOPE, 'summary': summarize([], len(request['frequencies_hz']))}


def validate_sequence(value, request, run_id):
    request = validate_request(request)
    _need(isinstance(value, dict) and value.get('schema') == SCHEMA and value.get('run_id') == run_id, 'Sweep sequence identity mismatch')
    _need(request_from_job(value) == request and value.get('qualified') is False and value.get('scope') == SCOPE, 'Sweep request or qualification scope changed')
    _need(value.get('curvature_m_inv') == curvature(request['state_index']), 'Sweep curvature changed')
    samples = validate_samples(value.get('samples'), request)
    sources = value.get('point_source_run_ids')
    _need(isinstance(sources, list) and len(sources) == len(samples) and all(isinstance(s, str) and RUN_ID.fullmatch(s) for s in sources), 'Missing sweep point provenance')
    phase = value.get('phase')
    _need(phase in ('queued', 'reattaching', 'solving', 'complete', 'cancelled', 'error'), 'Invalid sweep phase')
    _need(phase != 'complete' or len(samples) == len(request['frequencies_hz']), 'Sweep ended without every requested point')
    index = value.get('current_point_index')
    _need(index is None or type(index) is int and 0 <= index < len(request['frequencies_hz']), 'Invalid active sweep point')
    _need(value.get('current_frequency_hz') == (None if index is None else request['frequencies_hz'][index]), 'Active sweep frequency disagrees')
    progress = value.get('solver_progress')
    if progress is not None:
        _need(phase == 'solving' and index is not None, 'Orphan sweep solver progress')
        validate_solver_progress(progress, request['state_index'])
    expected = summarize(samples, len(request['frequencies_hz']))
    _need(value.get('summary') == expected, 'Stored sweep summary differs from solved points')
    return deepcopy(value)


def validate_point(value, request, run_id, index):
    _need(isinstance(value, dict) and set(value) == {'schema', 'run_id', 'request', 'numerical_source_run_id', 'sample'}, 'Invalid durable sweep point envelope')
    _need(value['schema'] == POINT_SCHEMA and value['run_id'] == run_id and value['request'] == request, 'Durable point request/attempt mismatch')
    _need(isinstance(value['numerical_source_run_id'], str) and RUN_ID.fullmatch(value['numerical_source_run_id']), 'Invalid original sweep attempt identity')
    validate_sample(value['sample'], request, index)
    return deepcopy(value)
