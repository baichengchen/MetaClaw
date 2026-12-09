"""Exact-sample reports of an already recorded one-port solution; never a solver.

The portable definition retains the complete scene, candidate and complex arrays.
Equality is a lineage check, not authentication or scientific qualification.
"""
from copy import deepcopy
import json
import math
import re

from .antenna_scene import validate_scene, validate_candidate

SCHEMA = 'metaclaw.antenna-network-report/1'
QUANTITIES = ('s11_real', 's11_imag', 's11_magnitude', 's11_db', 's11_phase_deg',
              'zin_real_ohm', 'zin_imag_ohm', 'yin_real_s', 'yin_imag_s', 'vswr')
SOLVERS = ('harp_v1', 'witwin_maxwell', 'pngf', 'ansys_pyaedt')
SOURCE_FIELDS = {'job_id', 'scene', 'candidate', 'solver', 'frequencies_hz', 's11',
                 'impedance_ohm', 'reference_ohm', 'evidence', 'settings'}
MAX_BYTES = 16 * 1024 * 1024


def _object(value, fields, name):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(name + ': exact fields required')


def _bounded_data(value):
    remaining = [1_000_000]
    def visit(item, depth):
        remaining[0] -= 1
        if remaining[0] < 0 or depth > 64:
            raise ValueError('Report data exceeds nesting/node limit')
        if item is None or type(item) in (str, bool):
            return
        if type(item) in (int, float) and math.isfinite(item):
            return
        if type(item) is list:
            for child in item: visit(child, depth + 1)
            return
        if type(item) is dict and all(type(k) is str for k in item):
            for child in item.values(): visit(child, depth + 1)
            return
        raise ValueError('Report requires finite plain JSON/YAML data')
    visit(value, 0)
    if len(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')) > MAX_BYTES:
        raise ValueError('Report exceeds 16 MiB data limit')


def validate_source(value):
    _bounded_data(value)
    _object(value, SOURCE_FIELDS, 'source')
    if not isinstance(value['job_id'], str) or not re.fullmatch('[0-9a-f]{32}', value['job_id']):
        raise ValueError('source.job_id: recorded workspace job required')
    if value['solver'] not in SOLVERS:
        raise ValueError('source.solver: unsupported recorded solver')
    scene = validate_scene(value['scene'])
    validate_candidate(scene, value['candidate'])
    if value['frequencies_hz'] != scene['frequencies_hz'] or type(value['reference_ohm']) not in (int, float) or value['reference_ohm'] != 50:
        raise ValueError('source: exact scene frequencies and 50-ohm reference required')
    for name in ('s11', 'impedance_ohm'):
        rows = value[name]
        if not isinstance(rows, list) or len(rows) != len(scene['frequencies_hz']) or any(
                not isinstance(pair, list) or len(pair) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in pair) for pair in rows):
            raise ValueError('source.' + name + ': complete finite complex samples required')
    evidence = value['evidence']
    if (not isinstance(evidence, dict) or evidence.get('execution') != 'completed'
            or not isinstance(evidence.get('native_run_id'), str) or not 1 <= len(evidence['native_run_id']) <= 512):
        raise ValueError('source.evidence: completed native run identity required')
    if value['settings'] is not None and not isinstance(value['settings'], dict):
        raise ValueError('source.settings: recorded settings or null required')
    return deepcopy(value)


def validate_definition(value):
    _object(value, ('name', 'quantity', 'plot', 'unwrap_phase'), 'definition')
    if not isinstance(value['name'], str) or not value['name'].strip() or len(value['name']) > 120:
        raise ValueError('definition.name: 1..120 characters required')
    if value['quantity'] not in QUANTITIES or value['plot'] not in ('rectangular', 'smith') or type(value['unwrap_phase']) is not bool:
        raise ValueError('definition: supported quantity, plot and boolean unwrap_phase required')
    return deepcopy(value)


def validate_report(value, expected_source=None):
    _bounded_data(value)
    _object(value, ('schema', 'definition', 'source'), 'report')
    if value['schema'] != SCHEMA:
        raise ValueError('Unsupported network report schema')
    source = validate_source(value['source'])
    if expected_source is not None and source != validate_source(expected_source):
        raise ValueError('Report source differs from this exact recorded job, scene, candidate or complex arrays')
    return {'schema': SCHEMA, 'definition': validate_definition(value['definition']), 'source': source}


def create_report(job_id, result, *, settings=None, definition=None):
    source = {key: deepcopy(result[key]) for key in SOURCE_FIELDS - {'job_id', 'settings'}}
    source.update(job_id=job_id, settings=deepcopy(settings))
    return validate_report({'schema': SCHEMA, 'source': source, 'definition': definition or
        {'name': 'Network report', 'quantity': 's11_db', 'plot': 'rectangular', 'unwrap_phase': False}})


def calculate_report(value):
    """Return exact-frequency scalar samples; undefined values are null with reasons.

    No tolerance turns a non-passive value into a passive value. Phase unwrapping
    resets at an undefined zero reflection; no interpolation is performed.
    """
    report = validate_report(value)
    source = report['source']
    samples, previous = [], None
    for frequency, reflection, impedance in zip(source['frequencies_hz'], source['s11'], source['impedance_ohm']):
        real, imaginary = reflection
        resistance, reactance = impedance
        magnitude = math.hypot(real, imaginary)
        flags = []
        def finite(number, reason):
            if math.isfinite(number): return number
            flags.append(reason)
            return None
        mag = finite(magnitude, 's11_magnitude:overflow')
        if magnitude == 0:
            db, phase = None, None
            flags.extend(('s11_db:negative_infinity_at_zero', 's11_phase_deg:undefined_at_zero'))
            previous = None
        else:
            db = finite(20 * math.log10(magnitude), 's11_db:overflow')
            phase = math.degrees(math.atan2(imaginary, real))
            if report['definition']['unwrap_phase'] and previous is not None:
                while phase - previous > 180: phase -= 360
                while phase - previous < -180: phase += 360
            previous = phase
        if magnitude < 1:
            vswr = finite((1 + magnitude) / (1 - magnitude), 'vswr:overflow')
        else:
            vswr = None
            flags.append('vswr:pole_at_unit_reflection' if magnitude == 1 else 'vswr:non_passive_reflection')
        scale = max(abs(resistance), abs(reactance))
        if scale == 0:
            yr, yi = None, None
            flags.append('admittance:pole_at_zero_impedance')
        else:
            a, b = resistance / scale, reactance / scale
            denominator = a*a + b*b
            yr = finite((a / denominator) / scale, 'yin_real_s:overflow')
            yi = finite((-b / denominator) / scale, 'yin_imag_s:overflow')
        if resistance < 0: flags.append('impedance:negative_resistance')
        samples.append(dict(frequency_hz=frequency, s11_real=real, s11_imag=imaginary,
            s11_magnitude=mag, s11_db=db, s11_phase_deg=phase,
            zin_real_ohm=resistance, zin_imag_ohm=reactance,
            yin_real_s=yr, yin_imag_s=yi, vswr=vswr, flags=flags))
    return samples
