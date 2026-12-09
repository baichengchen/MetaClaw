"""Bounded, source-bound complex E/H samples from a caller-owned HFSS solve.

Uses the already native-proven scalar ExportToFile recipe. The fields are peak
phasors at the native one-watt, zero-phase incident source; no fitted scaling.
Large field arrays live in one sidecar, not in the primary RF response.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time

REQUEST_SCHEMA = 'metaclaw.hfss-antenna-field-samples-request/1'
RESULT_SCHEMA = 'metaclaw.hfss-antenna-field-samples/1'
MAX_POINT_FREQUENCIES = 20000


def require(ok, message):
    if not ok:
        raise ValueError('HFSS field samples: ' + message)


def controls(value):
    keys = {'schema', 'output_contract_id', 'point_ids', 'points_m', 'weights_m2',
            'region_ids', 'frequencies_hz', 'normalization', 'phasor'}
    require(isinstance(value, dict) and set(value) == keys and value['schema'] == REQUEST_SCHEMA,
            'closed request schema required')
    require(isinstance(value['output_contract_id'], str) and 0 < len(value['output_contract_id']) <= 256,
            'output contract identity required')
    points = value['points_m']; frequencies = value['frequencies_hz']
    require(isinstance(points, list) and 1 <= len(points) <= 100000, 'bounded point roster required')
    require(all(isinstance(p, list) and len(p) == 3 and all(type(x) in (int, float)
            and math.isfinite(x) for x in p) for p in points), 'finite SI XYZ points required')
    require(len({tuple(p) for p in points}) == len(points), 'duplicate sample locations')
    for key in ('point_ids', 'weights_m2', 'region_ids'):
        require(isinstance(value[key], list) and len(value[key]) == len(points), 'point roster differs: ' + key)
    require(all(isinstance(x, str) and 0 < len(x) <= 256 for x in value['point_ids'] + value['region_ids']),
            'bounded point/region identities required')
    require(len(set(value['point_ids'])) == len(points), 'duplicate point identities')
    require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in value['weights_m2']),
            'positive finite area weights required')
    require(isinstance(frequencies, list) and 1 <= len(frequencies) <= 121 and
            all(type(f) in (int, float) and math.isfinite(f) and f > 0 for f in frequencies)
            and all(a < b for a, b in zip(frequencies, frequencies[1:])), 'increasing positive frequencies required')
    require(len(points) * len(frequencies) <= MAX_POINT_FREQUENCIES,
            'field sidecar exceeds explicit point-frequency budget')
    require(value['normalization'] == 'one_watt_incident_phase_zero' and value['phasor'] == 'exp(+jwt)',
            'one-watt zero-phase exp(+jwt) contract required')
    return deepcopy(value)


def validate_points(request, scene, candidate, exterior):
    """Reject conductor/interface/source points; retain original roster unchanged."""
    request = controls(request)
    require(set(request['frequencies_hz']) <= set(scene['frequencies_hz']), 'field frequency not in RF request')
    require(len(exterior) == 6 and all(math.isfinite(x) for x in exterior), 'finite exterior required')
    selected = set(candidate['conductor_ids'])
    copper = [c for c in scene['conductors'] if c['role'] == 'fixed' or c['id'] in selected]
    eps = 1e-12
    def closed(p, b):
        return all(b[2*a]-eps <= p[a] <= b[2*a+1]+eps for a in range(3))
    media = []; regions = {}
    for point, region in zip(request['points_m'], request['region_ids']):
        require(all(exterior[2*a] < point[a] < exterior[2*a+1] for a in range(3)),
                'sample is not strictly inside the actual exterior')
        require(not any(closed(point, c['bounds_m']) for c in copper), 'sample intersects physical copper')
        require(not any(closed(point, p['sheet_bounds_m']) for p in scene['ports']), 'sample intersects source sheet')
        containing = []
        for dielectric in scene['dielectrics']:
            b = dielectric['bounds_m']
            if closed(point, b):
                require(all(b[2*a]+eps < point[a] < b[2*a+1]-eps for a in range(3)),
                        'sample lies on a material interface')
                containing.append(dielectric['material_id'])
        require(len(containing) <= 1, 'ambiguous material at sample')
        material = containing[0] if containing else 'exterior_vacuum'
        require(region not in regions or regions[region] == material, 'one region mixes physical materials')
        regions[region] = material; media.append(material)
    return {'sample_material_ids': media, 'region_materials': regions,
            'interface_coordinate_tolerance_m': eps, 'solver_dependent_mask_added': False}


def validate_request(request, scene, candidate, *, padding_m=None):
    bodies = [d['bounds_m'] for d in scene['dielectrics']] + [c['bounds_m'] for c in scene['conductors']
        if c['role'] == 'fixed' or c['id'] in candidate['conductor_ids']] + [p['sheet_bounds_m'] for p in scene['ports']]
    padding = scene['boundary']['padding_m'] if padding_m is None else padding_m
    exterior = [min(b[2*a] for b in bodies)-padding if side == 0 else max(b[2*a+1] for b in bodies)+padding
                for a in range(3) for side in (0, 1)]
    return validate_points(request, scene, candidate, exterior)


def export_from_request(hfss, simir, built, rf, output_dir, backend, *, project_path):
    from .antenna_port_fields import parse_scalar
    from .antenna_power import source_readback
    from .antenna_flux_surfaces import physical_and_exterior, UNIT_REFERENCE
    source = simir['metadata']['canonical_design']['request']
    request = controls(source['hfss_numerics']['field_samples'])
    require(set(request['frequencies_hz']) <= set(rf['frequencies_hz']), 'native RF frequency roster differs')
    _, exterior = physical_and_exterior(hfss, simir, built)
    classification = validate_points(request, source['scene'], source['candidate'], exterior)
    root = Path(output_dir).resolve(); root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic_ns(); files = []; recipes = []
    record = {'schema': RESULT_SCHEMA, 'request': request, 'scene_id': source['scene']['id'],
        'candidate_id': source['candidate']['id'], 'solution': rf['solution'], 'frequencies_hz': request['frequencies_hz'],
        'normalization': request['normalization'], 'phasor': request['phasor'], 'amplitude_convention': 'peak',
        'component_order': 'xyz', 'E_units': 'V/m', 'H_units': 'A/m',
        'units_evidence': {'basis': 'documented Fields Calculator SI output with PtInSI and Global reference',
            'reference': UNIT_REFERENCE, 'independent_native_units_getter': False},
        'actual_exterior_m': exterior, 'classification': classification, 'native_files': files,
        'native_recipes': recipes, 'scientifically_qualified': False}
    before_names = sorted(hfss.modeler.object_names)
    try:
        before = source_readback(hfss, project_path)
        require(before.get('verified') is True and before['incident_power_w'] == 1. and before['phase_deg'] == 0.,
                'native source is not one watt at zero phase')
        record['source_before'] = before
        pts = root/'sample-points.pts'
        with pts.open('x', encoding='utf-8') as stream:
            stream.write('Unit=meter\n' + '\n'.join(' '.join(format(x, '.17g') for x in p)
                                                   for p in request['points_m']) + '\n')
        files.append(str(pts)); calc = hfss.odesign.GetModule('FieldsReporter')
        for quantity in ('E', 'H'):
            frequency_values = []
            for fi, frequency in enumerate(request['frequencies_hz']):
                components = []
                for axis, selector in enumerate(('ScalarX', 'ScalarY', 'ScalarZ')):
                    parts = []
                    for part in ('Real', 'Imag'):
                        path = root/f'{fi:03d}-{quantity}{axis}-{part}.fld'
                        intrinsic = ['Freq:=', format(frequency, '.17g')+'Hz', 'Phase:=', '0deg']
                        options = ['NAME:ExportOption', 'IncludePtInOutput:=', True, 'RefCSName:=', 'Global',
                                   'PtInSI:=', True, 'FieldInRefCS:=', True]
                        began = time.monotonic_ns()
                        calc.CalcStack('clear'); calc.EnterQty(quantity); calc.CalcOp(selector); calc.CalcOp(part)
                        try:
                            calc.ExportToFile(str(path), str(pts), rf['solution'], intrinsic, options)
                        finally:
                            calc.CalcStack('clear')
                        files.append(str(path))
                        values = parse_scalar(path, request['points_m'], max_bytes=32*1024*1024)
                        parts.append(values)
                        recipes.append({'quantity': quantity, 'selector': selector, 'part': part,
                            'intrinsics': intrinsic, 'options': options, 'path': str(path),
                            'elapsed_seconds': (time.monotonic_ns()-began)/1e9})
                    components.append([[a, b] for a, b in zip(*parts)])
                frequency_values.append([[components[axis][i] for axis in range(3)]
                                         for i in range(len(request['points_m']))])
            record[quantity+'_ri'] = frequency_values
        record['source_after'] = source_readback(hfss, project_path)
        require(record['source_after'] == before, 'field export changed native source state')
        require(sorted(hfss.modeler.object_names) == before_names, 'field export changed native object roster')
        record.update(completed=True, source_unchanged=True, geometry_modified=False,
                      elapsed_seconds=(time.monotonic_ns()-start)/1e9)
        path = root/'field-samples.yaml'; files.append(str(path)); backend.write_json_create_once(path, record)
        return {'schema': 'metaclaw.hfss-antenna-field-samples-reference/1', 'path': str(path),
            'output_contract_id': request['output_contract_id'], 'point_count': len(request['points_m']),
            'frequencies_hz': request['frequencies_hz'], 'normalization': request['normalization'],
            'source_unchanged': True, 'completed': True, 'native_files': files,
            'elapsed_seconds': record['elapsed_seconds'], 'scientifically_qualified': False}
    except BaseException as exc:
        record.update(completed=False, error={'type': type(exc).__name__, 'message': str(exc)},
                      elapsed_seconds=(time.monotonic_ns()-start)/1e9)
        backend.write_json_create_once(root/'field-samples-failure.yaml', record)
        raise
