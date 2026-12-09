"""Source-only controls for the explicit HFSS exterior truncation override.

Every native object here is a synthetic mock: nothing imports PyAEDT, opens a
Desktop or solves. Passing tests establish source capability only. They are
not native execution, convergence or scientific qualification evidence.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.test_antenna_hfss_copper import compiled
from simulation.test_antenna_hfss_evidence import fixture as baseline_fixture
from simulation.test_antenna_hfss_recovery import inputs as recovery_inputs
from simulation.simir.antenna_scene import (
    build_antenna_scene, exterior_envelope, physical_envelope, validate_hfss_numerics)
from simulation.adapters.hfss_construction import antenna_flux_surfaces as flux
from simulation.adapters.hfss_construction import antenna_recovery as recovery
from simulation.adapters.hfss_construction.antenna_evidence import validate_equal_accuracy_native_readback

CREATED = '2026-10-10T00:00:00.000-07:00'
PADDING_A, PADDING_B = .004, .006
# Envelope of the exterior_request() scene: slab x, port aperture y, slab/copper z.
PHYSICAL = [-.02, .02, -.0015, .0015, -.001, 18e-6]
BOX = {'id': 'monitor', 'bounds_m': [-.022, .022, -.0035, .0035, -.003, .002], 'samples_per_axis': [16]}
NESTED = {**BOX, 'samples_per_axis': [8, 16]}
SECTIONS = ['geometry', 'materials', 'conductors', 'port', 'source_normalization']


def exterior_request(**numerics):
    """Exact 60 GHz finite copper/PLA request whose port aperture overhangs every body in y."""
    value = deepcopy(compiled()['request'])
    scene = value['scene']
    scene['dielectrics'][0]['bounds_m'] = [-.02, .02, -.001, .001, -.001, 0]
    scene['ports'][0]['sheet_bounds_m'] = [-.001, .001, -.0015, .0015, 0, 0]
    value['hfss_numerics'] = {**value['hfss_numerics'], **numerics}
    return value


def build(value):
    return build_antenna_scene(value, created_at=CREATED)


def radiation(doc):
    rows = [b for b in doc['boundaries'] if b['kind'] == 'radiation']
    assert len(rows) == 1 and rows[0]['id'] == 'open_radiation'
    return rows[0]


def strip_identity(doc):
    """Everything except the request-digest identity and the radiation boundary."""
    doc = deepcopy(doc)
    for key in ('id', 'source_refs', 'canonical_design'):
        doc['metadata'].pop(key)
    doc['boundaries'] = [b for b in doc['boundaries'] if b['id'] != 'open_radiation']
    return doc


def native_order(e):
    """Per-axis [lo, hi] bounds to native bounding-box order [xmin, ymin, zmin, xmax, ymax, zmax]."""
    return [e[0], e[2], e[4], e[1], e[3], e[5]]


def region_mm(doc, padding):
    """Native bounding-box order in millimetres for the compiled document's own bodies."""
    req = doc['metadata']['canonical_design']['request']
    return [v*1000 for v in native_order(exterior_envelope(physical_envelope(req['scene'], req['candidate']), padding))]


def patch_source(monkeypatch):
    from metaclaw_core.aedt_edit import modal_sources
    def source_check(value, *args):
        if value != {'fixture_incident_w': 1.}:
            raise ValueError('fixture source mismatch')
        return {'saved_state': {'values': {'P1:1': [1., 0.]}}}
    monkeypatch.setattr(modal_sources, 'validate_observation', source_check)


def native_report(doc, region_bounds_mm):
    """Synthetic raw readback for one compiled document; only the Region varies."""
    req = doc['metadata']['canonical_design']['request']; scene = req['scene']
    objects = {f'dielectric_{i}': row for i, row in enumerate(scene['dielectrics'])}
    objects.update({f'conductor_{i}': row for i, row in enumerate(scene['conductors'])})
    mats = {m['id']: m for m in scene['materials']}
    def raw(name, er, mu, sigma, loss):
        return ['NAME:'+name, 'permittivity:=', str(er), 'permeability:=', str(mu),
                'conductivity:=', str(sigma), 'dielectric_loss_tangent:=', str(loss)]
    def bounds(b):
        return [[b[0]*1000, b[2]*1000, b[4]*1000], [b[1]*1000, b[3]*1000, b[5]*1000]]
    geometry = [{'object_names': [name], 'model_units': 'mm', 'actual_bounds': bounds(row['bounds_m'])}
                for name, row in objects.items()]
    geometry.append({'object_names': ['port_aperture'], 'model_units': 'mm',
                     'actual_bounds': bounds(scene['ports'][0]['sheet_bounds_m'])})
    assignments = []
    for name, obj in objects.items():
        m = mats[obj['material_id']]; native = 'native_'+name
        assignments.append({'assignment': name, 'raw_material_readback': '"'+native+'"', 'native_name': native,
            'raw_solve_inside_readback': 'true', 'native_definition_raw': raw(native, m['epsilon_r'], m['mu_r'],
                m['loss'].get('sigma_s_m', 0), m['loss'].get('tan_delta', 0))})
    vacuum = doc['metadata']['antenna_finite_conductivity']['exterior_material_id']
    pid = {'process_id': 456, 'creation_time': 1234., 'executable': r'C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe',
           'parent_process_id': 123, 'windows_session_id': 1, 'identity_readable': True}
    report = {'construction': {'model_units': 'mm', 'perfect_boundaries': [],
        'node_object_map': {n['id']: [n['id']] for n in doc['nodes']},
        'open_region_boundaries': [{'native_boundary_type': 'Radiation', 'region_object_name': 'Region',
                                    'region_bounding_box': list(region_bounds_mm)}]},
        'native_reopen': {'geometry': geometry, 'materials': {'assignments': assignments},
            'antenna_power': {'source': {'observation': {'fixture_incident_w': 1.}}, 'exterior': {
                'raw_material': vacuum, 'raw_solve_inside': True, 'region': 'Region',
                'native_definition_raw': raw(vacuum, 1, 1, 0, 0)}},
            'antenna_ports': {'model_unit': 'mm', 'native_registry': ['P1:1', 'Lumped Port'],
                'native_flags': {'values': {'Type': 'Lumped Port', 'Num Modes': '1', 'Impedance': '50ohm',
                                            'Renorm Imped': '50ohm', 'Renorm All Modes': True, 'Deembed': False}},
                'ordered_endpoints': [{'contact_role': role, 'edge_id': i+1, 'native_midpoint': [v*1000 for v in p],
                    'saved_coordinates': [v*1000 for v in p]} for i, (role, p) in enumerate(
                        zip(('signal', 'reference'), scene['ports'][0]['integration_line_m']))]}},
        'process_ownership': {'process': pid, 'runner_process_id': 123, 'baseline_aedt_processes': []},
        'release_desktop': {'post_grpc_listeners': [], 'post_aedt_processes': [],
            'owned_process_states': [{'process_id': 456, 'creation_time': 1234., 'state': 'exited'}]}}
    result = {'scene': scene, 'candidate': req['candidate'], 'frequencies_hz': [60e9]}
    return scene, report, result


@pytest.mark.parametrize('value', [True, False, '0.004', b'4', None, [.004], {'value': .004},
                                   0, 0., -.004, float('nan'), float('inf'), -float('inf')])
def test_override_rejects_non_numeric_nonfinite_zero_or_negative(value):
    with pytest.raises(ValueError, match='radiation_padding_m'):
        validate_hfss_numerics({'radiation_padding_m': value})


def test_override_normalizes_to_float_and_is_never_defaulted():
    assert validate_hfss_numerics({'radiation_padding_m': .004}) == {'conductor_model': 'volume', 'radiation_padding_m': .004}
    normalized = validate_hfss_numerics({'radiation_padding_m': 1})['radiation_padding_m']
    assert normalized == 1. and type(normalized) is float
    assert validate_hfss_numerics({}) == {'conductor_model': 'volume'}
    assert 'radiation_padding_m' not in compiled()['request']['hfss_numerics']
    with pytest.raises(ValueError, match='Unknown'):
        validate_hfss_numerics({'radiation_padding_mm': 4})


def test_physical_envelope_includes_port_aperture_and_only_selected_design_conductors():
    value = exterior_request(); scene = value['scene']
    assert physical_envelope(scene, value['candidate']) == PHYSICAL
    scene['conductors'].append({'id': 'wing', 'kind': 'sheet', 'role': 'design',
                                'bounds_m': [-.03, -.025, -.001, .001, .001, .001]})
    assert physical_envelope(scene, {'id': 'x', 'conductor_ids': []})[0] == -.02
    assert physical_envelope(scene, {'id': 'x', 'conductor_ids': ['wing']})[0] == -.03
    assert exterior_envelope(PHYSICAL, PADDING_A) == pytest.approx([-.024, .024, -.0055, .0055, -.005, .004018])


def test_omitted_override_keeps_scene_padding_request_shape_and_reader_behaviour(monkeypatch):
    baseline = compiled()
    assert radiation(baseline['simir'])['properties'] == {'all_sides': True, 'padding': {'value': 32., 'unit': 'mm'}}
    assert set(baseline['request']) == {'scene', 'candidate', 'hfss_numerics'}
    assert baseline['simir'] == compiled()['simir']
    scene, report, result, doc = baseline_fixture(monkeypatch)
    output = validate_equal_accuracy_native_readback(scene, report, result, source_capture=doc)
    assert output['verified_sections'] == SECTIONS
    truncation = output['exterior_truncation']
    assert truncation['basis'] == 'scene.boundary.padding_m' and truncation['padding_m'] == .032
    assert truncation['expected_region_bounding_box_m'] == pytest.approx([-.052, -.042, -.033, .052, .042, .032018])


def test_override_compiles_deterministically_without_touching_source_bytes():
    from simulation.adapters.hfss_construction import canonical_design
    value = exterior_request(radiation_padding_m=PADDING_A, radiation_flux_box=BOX); frozen = deepcopy(value)
    first, second = build(value), build(value)
    assert value == frozen
    assert first['simir'] == second['simir'] and first['simir_sha256'] == second['simir_sha256']
    assert first['request_sha256'] == second['request_sha256']
    assert first['request']['scene'] == frozen['scene'] and first['request']['scene']['boundary']['padding_m'] == .032
    numerics = first['request']['hfss_numerics']
    assert numerics['radiation_padding_m'] == PADDING_A and type(numerics['radiation_padding_m']) is float
    assert numerics['radiation_flux_box'] == BOX
    properties = radiation(first['simir'])['properties']
    assert properties['all_sides'] is True and properties['padding']['unit'] == 'mm'
    assert properties['padding']['value'] == pytest.approx(PADDING_A*1000)
    # Normal deterministic reconstruction binds the override through the request.
    assert canonical_design.validate_design(first['simir'], rebuild=True)['kind'] == 'antenna_scene'
    drift = deepcopy(first['simir']); radiation(drift)['properties']['padding']['value'] = .032*1000
    with pytest.raises(ValueError, match='exact parameterized'):
        canonical_design.validate_design(drift, rebuild=True)


def test_two_paddings_change_only_the_region_envelope():
    base = build(exterior_request(radiation_flux_box=BOX))['simir']
    a = build(exterior_request(radiation_padding_m=PADDING_A, radiation_flux_box=BOX))['simir']
    b = build(exterior_request(radiation_padding_m=PADDING_B, radiation_flux_box=BOX))['simir']
    # Nodes, frames, materials, excitation, setup/mesh, finite-conductor metadata
    # and every other boundary are identical; only the Region padding differs.
    assert strip_identity(a) == strip_identity(b) == strip_identity(base)
    assert [radiation(d)['properties']['padding']['value'] for d in (base, a, b)] == pytest.approx([32., 4., 6.])
    ra, rb = (d['metadata']['canonical_design']['request'] for d in (a, b))
    assert ra['scene'] == rb['scene'] and ra['candidate'] == rb['candidate']
    assert {k for k in ra['hfss_numerics'] if ra['hfss_numerics'][k] != rb['hfss_numerics'][k]} == {'radiation_padding_m'}
    assert ra['hfss_numerics']['radiation_flux_box'] == rb['hfss_numerics']['radiation_flux_box'] == BOX
    assert a['metadata']['canonical_design']['request_sha256'] != b['metadata']['canonical_design']['request_sha256']


@pytest.mark.parametrize('bounds', [
    pytest.param([exterior_envelope(PHYSICAL, PADDING_A)[0], .022, -.0035, .0035, -.003, .002], id='touches-exterior'),
    pytest.param([-.0245, .022, -.0035, .0035, -.003, .002], id='outside-exterior'),
    pytest.param([-.022, .022, -.0015, .0035, -.003, .002], id='touches-port-aperture'),
    pytest.param([-.022, .022, -.0012, .0012, -.003, .002], id='excludes-port-aperture'),
    pytest.param([-.022, .022, -.0035, .0035, -.0005, .002], id='cuts-dielectric-slab'),
])
def test_override_rejects_incompatible_monitor_boxes_before_native_launch(bounds):
    for key, control in (('radiation_flux_box', {**BOX, 'bounds_m': bounds}),
                         ('nested_flux_boxes', [{**NESTED, 'bounds_m': bounds}])):
        with pytest.raises(ValueError, match='wholly in vacuum'):
            build(exterior_request(radiation_padding_m=PADDING_A, **{key: control}))


def test_historical_requests_without_override_are_not_checked_at_compile_time():
    wild = {**BOX, 'bounds_m': [-.06, .06, -.0035, .0035, -.003, .002]}
    # Outside the scene exterior, yet unchanged historical behaviour: only the
    # measured native Region decides at extraction time.
    doc = build(exterior_request(radiation_flux_box=wild))['simir']
    assert doc['metadata']['canonical_design']['request']['hfss_numerics']['radiation_flux_box'] == wild
    with pytest.raises(ValueError, match='wholly in vacuum'):
        build(exterior_request(radiation_padding_m=PADDING_A, radiation_flux_box=wild))


def test_reader_accepts_region_from_captured_override_and_rejects_old_or_shifted_bounds(monkeypatch):
    patch_source(monkeypatch)
    doc = build(exterior_request(radiation_padding_m=PADDING_A))['simir']
    scene, report, result = native_report(doc, region_mm(doc, PADDING_A))
    output = validate_equal_accuracy_native_readback(scene, report, result, source_capture=doc)
    assert output['verified_sections'] == SECTIONS
    truncation = output['exterior_truncation']
    assert truncation['basis'] == 'hfss_numerics.radiation_padding_m' and truncation['padding_m'] == PADDING_A
    assert truncation['expected_region_bounding_box_m'] == pytest.approx(native_order(exterior_envelope(PHYSICAL, PADDING_A)))
    for stale in (region_mm(doc, scene['boundary']['padding_m']), region_mm(doc, PADDING_B)):
        _, bad, _ = native_report(doc, stale)
        with pytest.raises(ValueError, match='Radiation exterior geometry'):
            validate_equal_accuracy_native_readback(scene, bad, result, source_capture=doc)
    shifted = region_mm(doc, PADDING_A); shifted[3] += 1e-6
    _, bad, _ = native_report(doc, shifted)
    with pytest.raises(ValueError, match='Radiation exterior geometry'):
        validate_equal_accuracy_native_readback(scene, bad, result, source_capture=doc)


@pytest.mark.parametrize('padding', [None, PADDING_A])
def test_reader_encloses_port_aperture_when_deriving_exterior(monkeypatch, padding):
    patch_source(monkeypatch)
    doc = build(exterior_request() if padding is None else exterior_request(radiation_padding_m=padding))['simir']
    effective = doc['metadata']['canonical_design']['request']['scene']['boundary']['padding_m'] if padding is None else padding
    scene, report, result = native_report(doc, region_mm(doc, effective))
    output = validate_equal_accuracy_native_readback(scene, report, result, source_capture=doc)
    assert output['exterior_truncation']['padding_m'] == effective
    without_port = region_mm(doc, effective); without_port[1] += .5; without_port[4] -= .5
    _, bad, _ = native_report(doc, without_port)
    with pytest.raises(ValueError, match='Radiation exterior geometry'):
        validate_equal_accuracy_native_readback(scene, bad, result, source_capture=doc)


@pytest.mark.parametrize('value', [True, '0.004', 0, -.004, float('nan'), float('inf')])
def test_reader_rejects_invalid_captured_override(monkeypatch, value):
    patch_source(monkeypatch)
    doc = build(exterior_request(radiation_padding_m=PADDING_A))['simir']
    scene, report, result = native_report(doc, region_mm(doc, PADDING_A))
    doc['metadata']['canonical_design']['request']['hfss_numerics']['radiation_padding_m'] = value
    with pytest.raises(ValueError, match='radiation_padding_m'):
        validate_equal_accuracy_native_readback(scene, report, result, source_capture=doc)


@pytest.mark.parametrize('edit', ['request_override', 'lowered_padding', 'dropped_override'])
def test_reader_rejects_stale_capture_whose_lowered_padding_disagrees(monkeypatch, edit):
    patch_source(monkeypatch)
    doc = build(exterior_request(radiation_padding_m=PADDING_A))['simir']
    scene, report, result = native_report(doc, region_mm(doc, PADDING_A))
    numerics = doc['metadata']['canonical_design']['request']['hfss_numerics']
    if edit == 'request_override':
        numerics['radiation_padding_m'] = PADDING_B
    elif edit == 'lowered_padding':
        radiation(doc)['properties']['padding']['value'] = PADDING_B*1000
    else:
        numerics.pop('radiation_padding_m')
    with pytest.raises(ValueError, match='Captured radiation padding'):
        validate_equal_accuracy_native_readback(scene, report, result, source_capture=doc)


@pytest.mark.parametrize('mutation', ['vacuum', 'dielectric', 'copper', 'source'])
def test_reader_still_rejects_vacuum_material_and_source_mutations_with_override(monkeypatch, mutation):
    patch_source(monkeypatch)
    doc = build(exterior_request(radiation_padding_m=PADDING_A))['simir']
    scene, report, result = native_report(doc, region_mm(doc, PADDING_A))
    report['verified'] = True; native = report['native_reopen']
    if mutation == 'vacuum':
        native['antenna_power']['exterior']['native_definition_raw'][2] = '1.0006'
    elif mutation == 'dielectric':
        native['materials']['assignments'][0]['native_definition_raw'][2] = '4.4'
    elif mutation == 'copper':
        native['materials']['assignments'][1]['raw_solve_inside_readback'] = 'false'
    else:
        native['antenna_power']['source']['observation']['fixture_incident_w'] = 2.
    with pytest.raises(ValueError):
        validate_equal_accuracy_native_readback(scene, report, result, source_capture=doc)


def test_extraction_uses_observed_region_and_keeps_monitor_geometry_exact():
    doc = build(exterior_request(radiation_padding_m=PADDING_A, radiation_flux_box=BOX))['simir']
    built = {'open_region_boundaries': [{'readback_verified': True, 'region_bounding_box': region_mm(doc, PADDING_A)}]}
    hfss = SimpleNamespace(oeditor=SimpleNamespace(GetModelUnits=lambda: 'mm'))
    physical, exterior = flux.physical_and_exterior(hfss, doc, built)
    req = doc['metadata']['canonical_design']['request']
    assert physical == physical_envelope(req['scene'], req['candidate']) == PHYSICAL
    assert exterior == pytest.approx(exterior_envelope(PHYSICAL, PADDING_A))
    assert exterior != pytest.approx(exterior_envelope(PHYSICAL, req['scene']['boundary']['padding_m']))
    accepted = flux.validate_boxes([req['hfss_numerics']['radiation_flux_box']], physical, exterior, minimum_levels=1)
    assert accepted == [BOX]
    # Admissible under the scene padding, but outside the observed Region: the
    # measured exterior governs and no monitor is moved to make it fit.
    with pytest.raises(ValueError, match='wholly in vacuum'):
        flux.validate_boxes([{**BOX, 'bounds_m': [-.03, .03, -.0035, .0035, -.003, .002]}],
                            physical, exterior, minimum_levels=1)


def coupon_request(padding=None):
    from metaclaw_core.antenna_coupon_contract import coupon_scene
    numerics = {'conductor_model': 'volume', 'execution_policy': 'isolated_readonly_dso_v1', 'port_profile': True}
    if padding is not None:
        numerics['radiation_padding_m'] = padding
    return dict(scene=coupon_scene(), candidate={'id': 'coupon', 'conductor_ids': []}, hfss_numerics=numerics)


def test_retained_recovery_refuses_changed_or_dropped_exterior_padding():
    assert 'radiation_padding_m' not in recovery.RETAINED_DIAGNOSTIC_KEYS
    report = recovery_inputs()[2]
    original = build(coupon_request(PADDING_A))['simir']
    def recovered(padding, present=True):
        doc = deepcopy(original); numerics = doc['metadata']['canonical_design']['request']['hfss_numerics']
        numerics['retained_export'] = {'action': 'reopen_existing_solution_only',
                                       'source_run_root': str(Path('tmp/original').resolve())}
        if present:
            numerics['radiation_padding_m'] = padding
        else:
            numerics.pop('radiation_padding_m')
        return doc
    recovery.validate_proofs(recovered(PADDING_A), original, report)
    for doc in (recovered(PADDING_B), recovered(None, present=False)):
        with pytest.raises(ValueError, match='solve numerical'):
            recovery.validate_proofs(doc, original, report)
    plain = build(coupon_request())['simir']
    with pytest.raises(ValueError, match='solve numerical'):
        recovery.validate_proofs(recovered(PADDING_A), plain, report)
