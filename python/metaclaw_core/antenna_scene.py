"""Preset-independent, inert physical inputs and RF admission for Antenna Studio.

This contract describes a numerical scene, not arbitrary CAD. Validation does
not establish native execution, convergence, mesh accuracy or fabrication.
"""
from __future__ import annotations

from copy import deepcopy
from metaclaw_core.yaml_io import dumps, YamlError
import math
import re

SCHEMA = 'metaclaw.antenna-scene/1'
SOLVERS = ('pngf', 'witwin_maxwell', 'harp_v1', 'ansys_pyaedt')
_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z')
_TOL = 1e-12
HFSS_SETUP_DEFAULTS = {
    'max_delta_s': .02, 'minimum_passes': 2, 'minimum_converged_passes': 2,
    'maximum_passes': 12, 'percent_refinement': 30, 'basis_order': 1,
}


def _object(value, fields, path, optional=()):
    if not isinstance(value, dict) or not set(fields) <= set(value) or set(value) - set(fields) - set(optional):
        raise ValueError(f'{path}: expected fields {", ".join(fields)}')


def _number(value, path, *, minimum=None, maximum=None, positive=False):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f'{path}: finite number required')
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum) or (positive and value <= 0):
        raise ValueError(f'{path}: number outside supported range')
    return float(value)


def _identifier(value, path):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f'{path}: bounded identifier required')
    return value


def _array(value, path, low=0, high=4096):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(f'{path}: expected {low}..{high} entries')
    return value


def _bounds(value, path, sheet=False):
    _array(value, path, 6, 6)
    for coordinate in value:
        _number(coordinate, path, minimum=-100, maximum=100)
    widths = [value[i+1] - value[i] for i in (0, 2, 4)]
    if any(width < 0 for width in widths) or sum(width == 0 for width in widths) != (1 if sheet else 0):
        raise ValueError(f'{path}: expected a {"rectangular sheet" if sheet else "positive-volume box"}')
    return value


def _inside(point, bounds):
    return all(bounds[2*i]-_TOL <= point[i] <= bounds[2*i+1]+_TOL for i in range(3))


def _line_crosses(line, bounds):
    """PEC intersecting the *interior* of the declared source integration line."""
    a, b = line
    axis = next(i for i in range(3) if a[i] != b[i])
    if any(not bounds[2*i]-_TOL <= a[i] <= bounds[2*i+1]+_TOL for i in range(3) if i != axis):
        return False
    lo, hi = sorted((a[axis], b[axis]))
    return max(lo + _TOL, bounds[2*axis]) < min(hi - _TOL, bounds[2*axis+1]) or (
        bounds[2*axis] == bounds[2*axis+1] and lo+_TOL < bounds[2*axis] < hi-_TOL)


def boundary_faces(scene):
    """Return the six explicit face conditions for a validated scene."""
    boundary = scene['boundary']
    if boundary['type'] == 'open':
        return {axis+side: 'pml' for axis in 'xyz' for side in ('_low', '_high')}
    return dict(boundary['faces'])


def validate_hfss_setup(value, *, frequencies_hz=None):
    """Closed Driven Modal adaptive controls, separate from the shared Yee mesh.

    This validates input only. Native readiness, construction, convergence and
    scientific validation remain the HFSS adapter's separate evidence layers.
    """
    _object(value, ('adaptive_frequency_hz', *HFSS_SETUP_DEFAULTS), 'hfss_setup')
    _number(value['adaptive_frequency_hz'], 'hfss_setup.adaptive_frequency_hz',
            positive=True, maximum=1e13)
    _number(value['max_delta_s'], 'hfss_setup.max_delta_s', positive=True, maximum=1)
    _number(value['percent_refinement'], 'hfss_setup.percent_refinement', positive=True, maximum=100)
    for field in ('minimum_passes', 'minimum_converged_passes', 'maximum_passes'):
        item = value[field]
        if type(item) is not int or not 1 <= item <= 100:
            raise ValueError(f'hfss_setup.{field}: integer in 1..100 required')
    if not value['minimum_converged_passes'] <= value['minimum_passes'] <= value['maximum_passes']:
        raise ValueError('hfss_setup: minimum_converged_passes <= minimum_passes <= maximum_passes required')
    if type(value['basis_order']) is not int or value['basis_order'] not in (1, 2):
        raise ValueError('hfss_setup.basis_order: native first or second order (1 or 2) required')
    if frequencies_hz is not None:
        _array(frequencies_hz, 'frequencies_hz', 1, 1024)
        for frequency in frequencies_hz:
            _number(frequency, 'frequency', positive=True, maximum=1e13)
        if any(a >= b for a, b in zip(frequencies_hz, frequencies_hz[1:])):
            raise ValueError('frequencies_hz: strictly increasing exact samples required')
        if not frequencies_hz[0] <= value['adaptive_frequency_hz'] <= frequencies_hz[-1]:
            raise ValueError('hfss_setup.adaptive_frequency_hz: must be within the requested frequency band')
    return deepcopy(value)


def default_hfss_setup(frequencies_hz):
    """Resolve the existing native defaults against the exact requested roster."""
    _array(frequencies_hz, 'frequencies_hz', 1, 1024)
    return validate_hfss_setup({'adaptive_frequency_hz': frequencies_hz[len(frequencies_hz)//2],
                               **HFSS_SETUP_DEFAULTS}, frequencies_hz=frequencies_hz)


def validate_scene(value, *, enforce_worker_limits=True):
    """Return an independent scene after strict physical/schema validation."""
    fields = ('schema', 'id', 'revision', 'name', 'units', 'provenance', 'materials', 'dielectrics',
              'conductors', 'initial_conductor_ids', 'ports', 'frequencies_hz', 'targets', 'mesh', 'boundary')
    _object(value, fields, 'scene', optional=('excitations',))
    # This also rejects nonfinite provenance and pathological/oversized snapshots.
    try:
        dumps(value, max_bytes=1024*1024)
    except (TypeError, RecursionError, YamlError) as exc:
        raise ValueError('scene: bounded finite YAML data required (1 MiB maximum)') from exc
    if value['schema'] != SCHEMA or value['units'] != 'm':
        raise ValueError('scene: expected metaclaw.antenna-scene/1 in metres')
    _identifier(value['id'], 'scene.id')
    if type(value['revision']) is not int or not 0 <= value['revision'] <= 2**31-1:
        raise ValueError('scene.revision: nonnegative integer required')
    if not isinstance(value['name'], str) or not 1 <= len(value['name']) <= 200:
        raise ValueError('scene.name: bounded nonempty text required')
    if not isinstance(value['provenance'], dict):
        raise ValueError('scene.provenance: object required')
    materials = {}
    for row in _array(value['materials'], 'materials', 0, 64):
        _object(row, ('id', 'loss'), 'material',
                optional=('epsilon_r', 'epsilon_r_diagonal', 'mu_r', 'mu_r_diagonal'))
        ident = _identifier(row['id'], 'material.id')
        if ident in materials:
            raise ValueError('materials: duplicate id')
        for scalar, diagonal in (('epsilon_r', 'epsilon_r_diagonal'),
                                 ('mu_r', 'mu_r_diagonal')):
            if (scalar in row) == (diagonal in row):
                raise ValueError(f'material: declare exactly one of {scalar} or {diagonal}')
            if scalar in row:
                _number(row[scalar], scalar, minimum=1, maximum=1000)
            else:
                for component in _array(row[diagonal], diagonal, 3, 3):
                    _number(component, diagonal, minimum=1, maximum=1000)
        loss = row['loss']
        kind = loss.get('kind') if isinstance(loss, dict) else None
        field = {'conductivity': 'sigma_s_m', 'loss_tangent': 'tan_delta'}.get(kind) if isinstance(kind, str) else None
        if field is None:
            raise ValueError('material.loss: conductivity or loss_tangent required')
        _object(loss, ('kind', field), 'material.loss')
        _number(loss[field], field, minimum=0, maximum=1e8 if kind == 'conductivity' else 10)
        materials[ident] = row
    geometry_ids = set()
    boxes = []
    for row in _array(value['dielectrics'], 'dielectrics', 0, 4096):
        _object(row, ('id', 'material_id', 'bounds_m'), 'dielectric')
        ident = _identifier(row['id'], 'dielectric.id')
        _identifier(row['material_id'], 'dielectric.material_id')
        if ident in geometry_ids or row['material_id'] not in materials:
            raise ValueError('dielectric: duplicate id or unknown material')
        geometry_ids.add(ident)
        bounds = _bounds(row['bounds_m'], 'dielectric.bounds_m')
        # No hidden precedence or replacement of one material with another.
        for other in boxes:
            if all(min(bounds[i+1], other[i+1])-max(bounds[i], other[i]) > _TOL for i in (0, 2, 4)):
                raise ValueError('dielectrics: overlapping material volumes require an explicit partition')
        boxes.append(bounds)
    conductors = {}
    for row in _array(value['conductors'], 'conductors', 2, 4096):
        _object(row, ('id', 'kind', 'role', 'bounds_m'), 'conductor',
                optional=('material_id', 'constitutive_model'))
        ident = _identifier(row['id'], 'conductor.id')
        if ident in geometry_ids or row['kind'] not in ('sheet', 'solid') or row['role'] not in ('fixed', 'design'):
            raise ValueError('conductor: duplicate id, unknown kind or role')
        geometry_ids.add(ident)
        _bounds(row['bounds_m'], 'conductor.bounds_m', sheet=row['kind'] == 'sheet')
        finite = 'material_id' in row or 'constitutive_model' in row
        if finite:
            if row.get('constitutive_model') != 'finite_conductivity' or row.get('material_id') not in materials:
                raise ValueError('conductor: finite_conductivity and a known material_id must be declared together')
            if row['kind'] != 'solid' or row['role'] != 'fixed':
                raise ValueError('conductor: finite conductivity currently requires an explicit fixed solid')
            material = materials[row['material_id']]
            if material['loss']['kind'] != 'conductivity' or material['loss']['sigma_s_m'] <= 0:
                raise ValueError('conductor: positive finite bulk conductivity is required')
            if material.get('epsilon_r') != 1 or material.get('mu_r') != 1:
                raise ValueError('conductor: finite conductivity requires isotropic epsilon_r=mu_r=1')
            bounds = row['bounds_m']
            if any(all(min(bounds[i+1], other[i+1])-max(bounds[i], other[i]) > _TOL
                       for i in (0, 2, 4)) for other in boxes):
                raise ValueError('conductor: finite metal and dielectric volumes must not overlap')
        bounds = row['bounds_m']
        for other in conductors.values():
            if (finite or other.get('constitutive_model') == 'finite_conductivity') and all(
                    min(bounds[i+1], other['bounds_m'][i+1])-max(bounds[i], other['bounds_m'][i]) > _TOL
                    for i in (0, 2, 4)):
                raise ValueError('conductor: finite metal volumes must not overlap another conductor')
        conductors[ident] = row
    _array(value['ports'], 'ports', 1, 1)
    port = value['ports'][0]
    _object(port, ('id', 'type', 'reference_ohm', 'positive_conductor_ids', 'negative_conductor_ids',
                   'sheet_bounds_m', 'integration_line_m', 'deembed_m'), 'port', optional=('representation',))
    if port.get('representation', 'uniform_current_profile_v1') not in (
            'uniform_current_profile_v1', 'uniform_tangential_electric_mode_v1', 'single_mode_tangential_trace_v1'):
        raise ValueError('port.representation: unsupported physical source space')
    _identifier(port['id'], 'port.id')
    if port['type'] != 'lumped' or type(port['reference_ohm']) not in (int, float) or port['reference_ohm'] != 50 or type(port['deembed_m']) not in (int, float) or port['deembed_m'] != 0:
        raise ValueError('port: one 50-ohm lumped port without deembedding is implemented')
    aperture = _bounds(port['sheet_bounds_m'], 'port.sheet_bounds_m', sheet=True)
    line = _array(port['integration_line_m'], 'port.integration_line_m', 2, 2)
    for point in line:
        _array(point, 'integration point', 3, 3)
        for coordinate in point:
            _number(coordinate, 'integration point')
        if not _inside(point, aperture):
            raise ValueError('port: integration line must lie within its aperture')
    if sum(a != b for a, b in zip(*line)) != 1:
        raise ValueError('port: nonzero axis-aligned integration line required')
    terminals = []
    # Line order is positive to negative, shared by every adapter.
    for field, point in zip(('positive_conductor_ids', 'negative_conductor_ids'), line):
        ids = _array(port[field], field, 1, 64)
        if any(not isinstance(i, str) for i in ids) or len(set(ids)) != len(ids) or any(i not in conductors or conductors[i]['role'] != 'fixed' for i in ids):
            raise ValueError('port: terminal ids must name distinct fixed conductors')
        if not any(_inside(point, conductors[i]['bounds_m']) for i in ids):
            raise ValueError('port: integration endpoint does not contact its declared terminal')
        terminals.append(set(ids))
    if terminals[0] & terminals[1]:
        raise ValueError('port: positive and negative terminals must differ')
    if any(_line_crosses(line, row['bounds_m']) for row in conductors.values() if row['role'] == 'fixed'):
        raise ValueError('port: fixed PEC intersects the source gap')
    if 'excitations' in value:
        # The source is distinct from the measurement port. Other excitation
        # families need their own observables and numerical route admission.
        drive = _array(value['excitations'], 'excitations', 1, 1)[0]
        if not isinstance(drive, dict) or drive.get('kind') not in ('lumped_voltage', 'lumped_current'):
            raise ValueError('excitation: lumped voltage or current drive required')
        amplitude = 'amplitude_v' if drive['kind'] == 'lumped_voltage' else 'amplitude_a'
        _object(drive, ('id', 'kind', 'port_id', amplitude, 'phase_rad'), 'excitation')
        _identifier(drive['id'], 'excitation.id')
        if drive['port_id'] != port['id']:
            raise ValueError('excitation: one lumped drive on the declared port is required')
        _number(drive[amplitude], 'excitation.'+amplitude, positive=True, maximum=1e6)
        phase = _number(drive['phase_rad'], 'excitation.phase_rad')
        if abs(phase) > math.pi:
            raise ValueError('excitation.phase_rad: expected -pi..pi')
    frequencies = _array(value['frequencies_hz'], 'frequencies_hz', 1, 1024)
    for f in frequencies:
        _number(f, 'frequency', positive=True, maximum=1e13)
    if any(a >= b for a, b in zip(frequencies, frequencies[1:])):
        raise ValueError('frequencies_hz: strictly increasing exact samples required')
    target_ids = set()
    for target in _array(value['targets'], 'targets', 1, 32):
        _object(target, ('id', 'start_hz', 'stop_hz', 'max_s11_db', 'weight'), 'target')
        ident = _identifier(target['id'], 'target.id')
        if ident in target_ids:
            raise ValueError('target: duplicate id')
        target_ids.add(ident)
        for key in ('start_hz', 'stop_hz'):
            _number(target[key], key, positive=True)
        _number(target['max_s11_db'], 'max_s11_db', minimum=-100, maximum=0)
        _number(target['weight'], 'weight', positive=True, maximum=1e6)
        if not frequencies[0] <= target['start_hz'] <= target['stop_hz'] <= frequencies[-1] or not any(target['start_hz'] <= f <= target['stop_hz'] for f in frequencies):
            raise ValueError('target: requested band must contain an explicit frequency sample')
    boundary = value['boundary']
    if not isinstance(boundary, dict) or boundary.get('type') not in ('open', 'faces'):
        raise ValueError('boundary: open or explicit faces required')
    if boundary['type'] == 'open':
        _object(boundary, ('type', 'padding_m'), 'boundary')
    else:
        _object(boundary, ('type', 'padding_m', 'faces'), 'boundary')
        faces = boundary['faces']
        _object(faces, ('x_low', 'x_high', 'y_low', 'y_high', 'z_low', 'z_high'), 'boundary.faces')
        for axis in 'xyz':
            low, high = faces[axis+'_low'], faces[axis+'_high']
            if low not in ('pml', 'mur', 'pec', 'pmc', 'periodic') or high not in ('pml', 'mur', 'pec', 'pmc', 'periodic'):
                raise ValueError('boundary.faces: unsupported face type')
            if (low == 'periodic') != (high == 'periodic'):
                raise ValueError('boundary.faces: periodic faces must form opposite pairs')
    _number(boundary['padding_m'], 'boundary.padding_m', positive=True, maximum=100)
    faces = boundary_faces(value)
    _object(value['mesh'], ('axes_m', 'pml_cells'), 'mesh')
    _object(value['mesh']['axes_m'], ('x', 'y', 'z'), 'mesh.axes_m')
    pml = value['mesh']['pml_cells']
    if type(pml) is not int or pml < 1 or (enforce_worker_limits and pml > 32):
        raise ValueError('mesh.pml_cells: expected integer 1..32')
    cell_count = 1
    all_bounds = boxes + [row['bounds_m'] for row in conductors.values()] + [aperture]
    for dim, axis in enumerate(('x', 'y', 'z')):
        nodes = _array(value['mesh']['axes_m'][axis], 'mesh.'+axis, 2*pml+3,
                       1025 if enforce_worker_limits else len(value['mesh']['axes_m'][axis]))
        for node in nodes:
            _number(node, 'mesh node', minimum=-100, maximum=100)
        if any(a >= b for a, b in zip(nodes, nodes[1:])):
            raise ValueError('mesh: nodes must strictly increase')
        low_margin = pml if faces[axis+'_low'] == 'pml' else 1
        high_margin = pml if faces[axis+'_high'] == 'pml' else 1
        if any(bounds[2*dim] < nodes[low_margin]-_TOL or bounds[2*dim+1] > nodes[-high_margin-1]+_TOL for bounds in all_bounds):
            raise ValueError('mesh: physical geometry must lie outside PML cells and outer boundary')
        cell_count *= len(nodes)-1
    if enforce_worker_limits and cell_count > 64_000_000:
        raise ValueError('mesh: exceeds shared 64-million-cell admission ceiling')
    validate_candidate(value, {'id': 'initial', 'conductor_ids': value['initial_conductor_ids']})
    return deepcopy(value)


def validate_candidate(scene, value):
    """Validate membership and actual source-gap preservation without repair."""
    _object(value, ('id', 'conductor_ids'), 'candidate')
    _identifier(value['id'], 'candidate.id')
    ids = _array(value['conductor_ids'], 'candidate.conductor_ids')
    if any(not isinstance(i, str) for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('candidate: distinct conductor identifiers required')
    elements = {row['id']: row for row in scene['conductors'] if row['role'] == 'design'}
    if any(i not in elements for i in ids):
        raise ValueError('candidate: unknown or fixed element cannot be selected')
    line = scene['ports'][0]['integration_line_m']
    if any(_line_crosses(line, elements[i]['bounds_m']) for i in ids):
        raise ValueError('candidate: selected PEC intersects the source gap')
    return deepcopy(value)


def validate_result(scene, candidate, solver, result):
    """Reject stale pairs and malformed RF; native evidence stays solver-owned."""
    if solver not in SOLVERS or not isinstance(result, dict):
        raise ValueError('result: unknown solver or malformed result')
    if result.get('scene') != scene or result.get('candidate') != candidate or result.get('solver') != solver:
        raise ValueError('result: physical scene, candidate or solver binding differs')
    frequencies = scene['frequencies_hz']
    if result.get('frequencies_hz') != frequencies or result.get('reference_ohm') != 50:
        raise ValueError('result: requested frequencies or reference impedance differ')
    complex_arrays = []
    for field in ('s11', 'impedance_ohm'):
        values = _array(result.get(field), 'result.'+field, len(frequencies), len(frequencies))
        for pair in values:
            _array(pair, field+' pair', 2, 2)
            for number in pair:
                _number(number, field)
        complex_arrays.append([complex(*pair) for pair in values])
    for s, z in zip(*complex_arrays):
        if abs(s) > 1.001 or z.real < -.05 or abs(z+50) < 1e-12:
            raise ValueError('result: passive one-port RF check failed')
        expected = (z-50)/(z+50)
        if abs(s-expected) > 1e-5*max(1., abs(expected)):
            raise ValueError('result: complex S11 and impedance disagree')
    evidence = result.get('evidence')
    if not isinstance(evidence, dict) or not evidence.get('native_run_id') or evidence.get('execution') != 'completed':
        raise ValueError('result: completed native execution evidence required')
    if not isinstance(result.get('resources'), dict):
        raise ValueError('result: resource receipt required')
    return deepcopy(result)


def score_result(scene, result):
    """Minimize weighted mean dB excess over the exact declared target samples."""
    db = [20*math.log10(max(abs(complex(*pair)), 1e-15)) for pair in result['s11']]
    rows, total, weight = [], 0., 0.
    for target in scene['targets']:
        selected = [v for f, v in zip(scene['frequencies_hz'], db) if target['start_hz'] <= f <= target['stop_hz']]
        penalty = sum(max(0., v-target['max_s11_db']) for v in selected)/len(selected)
        rows.append({'id': target['id'], 'samples': len(selected), 'worst_s11_db': max(selected), 'mean_excess_db': penalty})
        total += penalty*target['weight']
        weight += target['weight']
    return {'objective': 'weighted_mean_s11_excess_db', 'value': total/weight, 'minimize': True, 'targets': rows}
