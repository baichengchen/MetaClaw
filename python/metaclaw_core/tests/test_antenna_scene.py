"""Contract tests only; the numerical values below are not native evidence."""
from copy import deepcopy

import pytest

from metaclaw_core.antenna_scene import validate_scene, validate_candidate, validate_result, score_result


def scene_fixture():
    return {'schema': 'metaclaw.antenna-scene/1', 'id': 'contract-fixture', 'revision': 1, 'name': 'Contract fixture', 'units': 'm',
        'provenance': {'preset': 'custom', 'assumptions': ['PEC and nondispersive dielectric']},
        'materials': [{'id': 'board', 'epsilon_r': 3.2, 'mu_r': 1, 'loss': {'kind': 'conductivity', 'sigma_s_m': 0}}],
        'dielectrics': [{'id': 'substrate', 'material_id': 'board', 'bounds_m': [-.004, .004, -.003, .003, -.001, 0]}],
        'conductors': [
            {'id': 'positive', 'kind': 'sheet', 'role': 'fixed', 'bounds_m': [-.003, -.001, -.001, 0, 0, 0]},
            {'id': 'negative', 'kind': 'sheet', 'role': 'fixed', 'bounds_m': [.001, .003, -.001, 0, 0, 0]},
            {'id': 'left', 'kind': 'sheet', 'role': 'design', 'bounds_m': [-.004, -.003, -.001, 0, 0, 0]},
            {'id': 'right', 'kind': 'sheet', 'role': 'design', 'bounds_m': [.003, .004, -.001, 0, 0, 0]},
        ], 'initial_conductor_ids': ['left'],
        'ports': [{'id': 'P1', 'type': 'lumped', 'reference_ohm': 50, 'positive_conductor_ids': ['positive'],
                   'negative_conductor_ids': ['negative'], 'sheet_bounds_m': [-.001, .001, -.001, 0, 0, 0],
                   'integration_line_m': [[-.001, -.0005, 0], [.001, -.0005, 0]], 'deembed_m': 0}],
        'frequencies_hz': [2.4e9, 2.45e9, 2.5e9],
        'targets': [{'id': 'wifi', 'start_hz': 2.4e9, 'stop_hz': 2.5e9, 'max_s11_db': -10, 'weight': 1}],
        'mesh': {'axes_m': {axis: [i*.001 for i in range(-10, 11)] for axis in ('x', 'y', 'z')}, 'pml_cells': 2},
        'boundary': {'type': 'open', 'padding_m': .004}}


def rf_fixture(scene, candidate, solver='pngf', reflection=.5):
    return {'scene': deepcopy(scene), 'candidate': deepcopy(candidate), 'solver': solver,
            'frequencies_hz': scene['frequencies_hz'], 'reference_ohm': 50,
            's11': [[reflection, 0] for _ in scene['frequencies_hz']],
            'impedance_ohm': [[50*(1+reflection)/(1-reflection), 0] for _ in scene['frequencies_hz']],
            'evidence': {'native_run_id': 'unit-test-only', 'execution': 'completed', 'convergence': 'test-double'}, 'resources': {}}


def test_scene_is_preset_independent_and_copied_without_material_reinterpretation():
    scene = scene_fixture()
    scene['provenance']['preset'] = 'any-future-preset'
    scene['materials'][0]['loss'] = {'kind': 'loss_tangent', 'tan_delta': .02}
    result = validate_scene(scene)
    assert result == scene and result is not scene
    result['conductors'][0]['bounds_m'][0] = -5
    assert scene['conductors'][0]['bounds_m'][0] == -.003


@pytest.mark.parametrize('finite_first',[False,True])
def test_finite_and_pec_solid_overlap_rejected_independent_of_record_order(finite_first):
    scene=scene_fixture()
    scene['materials'].append(dict(id='copper',epsilon_r=1.,mu_r=1.,
        loss=dict(kind='conductivity',sigma_s_m=58e6)))
    bounds=[-.003,-.002,-.002,-.001,.001,.002]
    metal=dict(id='finite',kind='solid',role='fixed',bounds_m=bounds,
        material_id='copper',constitutive_model='finite_conductivity')
    pec=dict(id='pec',kind='solid',role='fixed',bounds_m=bounds)
    scene['conductors'].extend([metal,pec] if finite_first else [pec,metal])
    with pytest.raises(ValueError,match='finite metal volumes must not overlap'):
        validate_scene(scene)


def test_diagonal_materials_and_independent_voltage_excitation_are_bound_to_scene():
    scene = scene_fixture()
    material = scene['materials'][0]
    material['epsilon_r_diagonal'] = [2.8, 3.2, 3.7]
    material['mu_r_diagonal'] = [1.0, 1.2, 1.5]
    del material['epsilon_r'], material['mu_r']
    scene['excitations'] = [{'id': 'drive-voltage', 'kind': 'lumped_voltage',
                             'port_id': 'P1', 'amplitude_v': 2.0, 'phase_rad': .25}]
    assert validate_scene(scene) == scene
    current = deepcopy(scene)
    current['excitations'][0] = {'id': 'drive-current', 'kind': 'lumped_current',
                                 'port_id': 'P1', 'amplitude_a': .04, 'phase_rad': .25}
    assert validate_scene(current) == current
    for change, reason in [
        (lambda s: s['materials'][0].update(epsilon_r=3.2), 'exactly one'),
        (lambda s: s['materials'][0]['mu_r_diagonal'].__setitem__(1, .5), 'supported range'),
        (lambda s: s['excitations'][0].update(port_id='other'), 'declared port'),
        (lambda s: s['excitations'][0].update(phase_rad=4), 'phase_rad'),
    ]:
        changed = deepcopy(scene)
        change(changed)
        with pytest.raises(ValueError, match=reason):
            validate_scene(changed)


def test_boundary_faces_are_explicit_and_periodic_pairs_are_complete():
    scene = scene_fixture()
    scene['boundary'] = {'type': 'faces', 'padding_m': .004, 'faces': {
        'x_low': 'pml', 'x_high': 'pec', 'y_low': 'periodic', 'y_high': 'periodic',
        'z_low': 'mur', 'z_high': 'pmc'}}
    assert validate_scene(scene)['boundary'] == scene['boundary']
    changed = deepcopy(scene)
    changed['boundary']['faces']['y_high'] = 'pml'
    with pytest.raises(ValueError, match='opposite pairs'):
        validate_scene(changed)
    changed = deepcopy(scene)
    changed['boundary']['faces']['x_low'] = 'impedance'
    with pytest.raises(ValueError, match='unsupported face type'):
        validate_scene(changed)


@pytest.mark.parametrize('change,reason', [
    (lambda s: s['dielectrics'].append({**s['dielectrics'][0], 'id': 'duplicate-volume'}), 'overlapping'),
    (lambda s: s['materials'][0]['loss'].update(sigma_s_m=float('nan')), 'bounded finite YAML data required'),
    (lambda s: s['ports'][0]['positive_conductor_ids'].append('left'), 'fixed conductors'),
    (lambda s: s['ports'][0]['integration_line_m'][0].__setitem__(0, -.0005), 'contact'),
    (lambda s: s['frequencies_hz'].reverse(), 'strictly increasing'),
    (lambda s: s['mesh']['axes_m']['x'].reverse(), 'strictly increase'),
])
def test_ambiguous_or_changed_physics_is_rejected(change, reason):
    scene = scene_fixture()
    change(scene)
    with pytest.raises(ValueError, match=reason):
        validate_scene(scene)


def test_candidate_cannot_modify_fixed_feed_or_short_declared_gap():
    scene = validate_scene(scene_fixture())
    with pytest.raises(ValueError, match='fixed'):
        validate_candidate(scene, {'id': 'a', 'conductor_ids': ['positive']})
    scene['conductors'].append({'id': 'short', 'kind': 'sheet', 'role': 'design', 'bounds_m': [-.001, .001, -.001, 0, 0, 0]})
    with pytest.raises(ValueError, match='source gap'):
        validate_candidate(scene, {'id': 'b', 'conductor_ids': ['short']})


def test_result_admission_binds_actual_scene_candidate_solver_and_complex_rf():
    scene = validate_scene(scene_fixture())
    candidate = {'id': 'c000000', 'conductor_ids': ['left']}
    result = rf_fixture(scene, candidate)
    assert validate_result(scene, candidate, 'pngf', result) == result
    assert score_result(scene, result)['value'] == pytest.approx(3.9794000867)
    for mutation in ('scene', 'candidate', 'solver', 'rf', 'frequencies'):
        changed = deepcopy(result)
        if mutation == 'scene':
            changed['scene']['revision'] += 1
        elif mutation == 'candidate':
            changed['candidate']['conductor_ids'] = ['right']
        elif mutation == 'solver':
            changed['solver'] = 'ansys_pyaedt'
        elif mutation == 'rf':
            changed['s11'][0] = [0, .5]
        else:
            changed['frequencies_hz'] = [2.4e9, 2.45e9, 2.51e9]
        with pytest.raises(ValueError):
            validate_result(scene, candidate, 'pngf', changed)
