"""T21 scene lowering and anchored native power/flux extraction with fake calculators; no AEDT."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_core import patch_eng_v2_contract as contract
from simulation.adapters.hfss_construction import antenna_conductor_union as union
from simulation.adapters.hfss_construction import antenna_flux_surfaces as flux
from simulation.adapters.hfss_construction import antenna_power
from simulation.adapters.hfss_construction.data_protocol import require_yaml_path, document_bytes
from simulation.simir.antenna_scene import build_antenna_scene, validate_hfss_numerics
from simulation.test_antenna_hfss_conductor_union import retained

CREATED = '2026-10-11T00:00:00.000+00:00'
RF = [57e9 + i*300e6 for i in range(21)]
ANCHORS = [57e9, 60e9, 63e9]
BOX = {'id': 'production', 'bounds_m': [-.004, .004, -.004, .004, -.0012, .0022], 'samples_per_axis': [8]}
SOLUTION = 'study_design : DesignSweep'


def t21_request(design='D0', **overrides):
    fc = contract.field_contract('T21')
    numerics = {'conductor_model': 'volume', 'copper_union': 'face_connected_v1', 'field_samples': fc['hfss_request'],
                'power_frequencies_hz': list(ANCHORS), 'radiation_flux_box': deepcopy(BOX)}
    numerics.update(overrides)
    return dict(scene=contract.build_scene(design, workload='T21'), candidate={'id': design, 'conductor_ids': []},
                hfss_numerics=numerics)


def t1_request(design='D0', **overrides):
    fc = contract.field_contract('T1')
    numerics = {'conductor_model': 'volume', 'copper_union': 'face_connected_v1', 'field_samples': fc['hfss_request']}
    numerics.update(overrides)
    return dict(scene=contract.build_scene(design), candidate={'id': design, 'conductor_ids': []}, hfss_numerics=numerics)


def test_t21_scene_lowers_exact_discrete_roster_anchors_and_fixed_physics():
    request = t21_request(); frozen = deepcopy(request)
    compiled = build_antenna_scene(request, created_at=CREATED)
    assert request == frozen
    simir, canonical = compiled['simir'], compiled['request']
    assert canonical['scene']['frequencies_hz'] == RF and len(RF) == 21
    assert canonical['hfss_numerics']['power_frequencies_hz'] == ANCHORS
    assert canonical['hfss_numerics']['field_samples']['frequencies_hz'] == ANCHORS
    assert len(canonical['hfss_numerics']['field_samples']['points_m']) == 5038
    study = simir['studies'][0]; sweep = study['sweeps'][0]
    assert sweep['name'] == 'DesignSweep' and sweep['sweep_type'] == 'Discrete'
    assert [f['value'] for f in sweep['frequencies']] == RF and all(f['unit'] == 'Hz' for f in sweep['frequencies'])
    assert sweep['save_fields'] is True and sweep['save_rad_fields'] is True
    assert study['frequency'] == {'value': 60., 'unit': 'GHz'}
    em = [m['domains']['em'] for m in simir['materials']]
    pla = [v for v in em if v['relative_permittivity']['value'] == 2.57]
    assert pla and all(v['loss_tangent']['value'] == .015 and v['conductivity']['value'] == 0. for v in pla)
    copper = [v for v in em if v['conductivity']['value'] == 58e6]
    assert copper and all(v['loss_tangent']['value'] == 0. and v['relative_permittivity']['value'] == 1. for v in copper)
    finite = simir['metadata']['antenna_finite_conductivity']
    assert finite['representation'] == 'volume' and len(finite['objects']) == len(canonical['scene']['conductors'])
    assert finite['required_outputs'] == ['complex_s11', 'radiation_power', 'copper_loss', 'dielectric_loss']
    port = simir['excitations'][0]
    assert port['kind'] == 'lumped_port' and port['power'] == {'value': 1, 'unit': 'W'}
    assert port['modal_contract'] == {'phase': {'value': 0, 'unit': 'deg'}}
    assert port['waveform']['impedance'] == {'value': 50, 'unit': 'ohm'} and port['waveform']['renormalize'] is True
    assert port['waveform']['deembed'] is False
    normalization = simir['metadata']['antenna_source_normalization']
    assert normalization['native_incident_power_w'] == 1. and normalization['native_phase_deg'] == 0.
    baseline = contract.build_scene('D0')
    for key in ('materials', 'dielectrics', 'conductors', 'ports', 'excitations', 'boundary', 'mesh'):
        assert canonical['scene'][key] == baseline[key]


def test_t1_default_lowering_is_unchanged_by_the_optional_anchor_control():
    request = t1_request(); frozen = deepcopy(request)
    compiled = build_antenna_scene(request, created_at=CREATED)
    assert request == frozen
    assert 'power_frequencies_hz' not in compiled['request']['hfss_numerics']
    assert set(compiled['request']['hfss_numerics']) == {'conductor_model', 'copper_union', 'field_samples'}
    sweep = compiled['simir']['studies'][0]['sweeps'][0]
    assert [f['value'] for f in sweep['frequencies']] == [60e9] and sweep['save_fields'] is True
    assert validate_hfss_numerics({'conductor_model': 'volume'}) == {'conductor_model': 'volume'}
    again = build_antenna_scene(t1_request(), created_at=CREATED)
    assert compiled['request'] == again['request']
    assert compiled['simir'] == again['simir']


@pytest.mark.parametrize('value', [[], [True], [float('nan')], [float('inf')], [60e9, 60e9], [63e9, 57e9], [-57e9], [0.],
                                   '57e9', [57e9, '60e9'], {'anchors': [60e9]}, [57e9 + i for i in range(122)]])
def test_power_anchor_control_rejects_malformed_values(value):
    with pytest.raises(ValueError):
        validate_hfss_numerics({'power_frequencies_hz': value})


def test_power_anchor_control_accepts_exact_roster_members_only():
    assert validate_hfss_numerics({'power_frequencies_hz': ANCHORS})['power_frequencies_hz'] == ANCHORS
    for anchors in ([58e9], [57e9, 60e9, 63e9, 64e9], [57.15e9], [60e9 + 1e-3]):
        with pytest.raises(ValueError, match='exact members'):
            build_antenna_scene(t21_request(power_frequencies_hz=anchors), created_at=CREATED)
    with pytest.raises(ValueError, match='exact members'):
        build_antenna_scene(t1_request(power_frequencies_hz=[57e9, 60e9, 63e9]), created_at=CREATED)
    single = build_antenna_scene(t1_request(power_frequencies_hz=[60e9]), created_at=CREATED)
    assert single['request']['hfss_numerics']['power_frequencies_hz'] == [60e9]


def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


class FluxCalculator:
    """Fake Fields Calculator: P = (f/60GHz)(x,y,z), so E scales with the exported frequency.

    Both complex parts carry (1+j); only the conjugated peak-phasor Poynting
    with the factor 1/2 recovers exactly P. Divergence 3 over the box gives
    192 W at 60 GHz; inward faces contribute with their actual signs.
    """
    def __init__(self): self.exports = []
    def CalcStack(self, _): pass
    def EnterQty(self, value): self.quantity = value
    def CalcOp(self, value):
        if value.startswith('Scalar'): self.axis = ('ScalarX', 'ScalarY', 'ScalarZ').index(value)
        else: self.part = value
    def ExportToFile(self, path, points, solution, intrinsics, options):
        assert solution == SOLUTION and intrinsics[0] == 'Freq:=' and intrinsics[2:] == ['Phase:=', '0deg']
        assert options == flux.EXPORT_OPTIONS
        frequency = float(intrinsics[1][:-2]); scale = frequency/60e9
        self.exports.append((frequency, str(path)))
        rows = []
        for line in Path(points).read_text().splitlines()[1:]:
            p = [float(v) for v in line.split()]; e = [-p[1], p[0], 0.]
            h = [-v/(p[0]**2+p[1]**2) for v in cross(e, p)]
            value = ([scale*c for c in e] if self.quantity == 'E' else h)[self.axis]
            rows.append(line+' '+format(value, '.17g'))
        Path(path).write_text('\n'.join(rows))


def fake_backend():
    return SimpleNamespace(write_json_create_once=lambda p, r: require_yaml_path(p).write_bytes(document_bytes(r)))


def fake_hfss(calc):
    return SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda _: calc),
                           modeler=SimpleNamespace(object_names=['Cu', 'PLA', 'Region']))


def test_anchored_closed_flux_runs_its_own_native_exports_per_anchor(tmp_path, monkeypatch):
    calc = FluxCalculator(); hfss = fake_hfss(calc)
    box = {'id': 'frozen', 'bounds_m': [-2, 2, -2, 2, -2, 2], 'samples_per_axis': [4, 8]}
    monkeypatch.setattr(flux, 'physical_and_exterior', lambda *a: ([-1, 1]*3, [-10, 10]*3))
    simir = {'metadata': {'canonical_design': {'request': {'hfss_numerics': {'radiation_flux_box': box}}}}}
    rf = {'frequencies_hz': list(RF), 'solution': SOLUTION}
    result = flux.export_production_anchors(hfss, simir, {}, rf, ANCHORS, tmp_path/'out', fake_backend())
    assert result['schema'] == flux.ANCHORS_SCHEMA and result['method'] == flux.METHOD and result['solution'] == SOLUTION
    assert result['frequencies_hz'] == ANCHORS and result['rf_indices'] == [0, 10, 20] and result['rf_frequencies_hz'] == RF
    assert result['radiated_power_w'] == pytest.approx([182.4, 192., 201.6])
    assert [a['frequency_hz'] for a in result['anchors']] == ANCHORS
    assert [a['rf_index'] for a in result['anchors']] == [0, 10, 20]
    # Every anchor executed its own 2 levels x 6 faces x 4 components x 2 parts native exports.
    counts = {f: sum(1 for g, _ in calc.exports if g == f) for f in ANCHORS}
    assert counts == {57e9: 96, 60e9: 96, 63e9: 96} and len(calc.exports) == 288
    files = result['native_files']
    assert len(files) == len(set(files)) == 3*(2*6*9+1)+1 and all(Path(p).is_file() for p in files)
    for anchor, frequency in zip(result['anchors'], ANCHORS):
        assert anchor['schema'] == flux.SCHEMA and anchor['solution'] == SOLUTION and anchor['box'] == box
        assert anchor['radiated_power_w'] == pytest.approx(192.*frequency/60e9)
        assert anchor['production_samples_per_axis'] == 8 and set(anchor['native_files']) <= set(files)
        for quadrature in anchor['quadratures']:
            assert quadrature['outward_power_w'] == pytest.approx(192.*frequency/60e9)
            for face in quadrature['faces']:
                assert face['signed_power_w'] == pytest.approx(32.*frequency/60e9)
                for component in face['components'].values():
                    assert component['export_real']['intrinsics'] == component['export_imag']['intrinsics'] == flux.intrinsics(frequency)
                    assert component['export_real']['intrinsics'][1] == format(frequency, '.17g')+'Hz'
                    assert component['export_real']['solution'] == SOLUTION
    first = [a['quadratures'][0]['faces'][0]['components']['E1']['real_file'] for a in result['anchors']]
    assert len(set(first)) == 3
    assert not result['geometry_modified'] and not result['fresh_solve_performed'] and not result['qualified']


def test_legacy_single_frequency_flux_route_is_exact_60ghz_only(tmp_path, monkeypatch):
    assert flux.intrinsics(60e9) == ['Freq:=', '60000000000Hz', 'Phase:=', '0deg']
    assert flux.intrinsics(57e9) == ['Freq:=', '57000000000Hz', 'Phase:=', '0deg']
    for bad in (float('nan'), -60e9, 0., True):
        with pytest.raises(ValueError):
            flux.intrinsics(bad)
    calc = FluxCalculator(); hfss = fake_hfss(calc)
    box = {'id': 'frozen', 'bounds_m': [-2, 2, -2, 2, -2, 2], 'samples_per_axis': [4]}
    monkeypatch.setattr(flux, 'physical_and_exterior', lambda *a: ([-1, 1]*3, [-10, 10]*3))
    simir = {'metadata': {'canonical_design': {'request': {'hfss_numerics': {'radiation_flux_box': box}}}}}
    with pytest.raises(ValueError, match='single60GHz'):
        flux.export_production(hfss, simir, {}, {'frequencies_hz': list(RF), 'solution': SOLUTION}, tmp_path/'legacy', fake_backend())
    assert calc.exports == [] and not (tmp_path/'legacy').exists()
    legacy = flux.export_production(hfss, simir, {}, {'frequencies_hz': [60e9], 'solution': SOLUTION}, tmp_path/'legacy', fake_backend())
    assert legacy['schema'] == flux.SCHEMA and legacy['frequency_hz'] == 60e9 and 'rf_index' not in legacy
    assert legacy['radiated_power_w'] == pytest.approx(192.) and len(legacy['native_files']) == 6*9+1
    assert {f for f, _ in calc.exports} == {60e9} and len(calc.exports) == 48
    for face in legacy['quadratures'][0]['faces']:
        for component in face['components'].values():
            assert component['export_real']['intrinsics'] == ['Freq:=', '60000000000Hz', 'Phase:=', '0deg']


@pytest.mark.parametrize('anchors', [[58e9], [63e9, 57e9], [60e9, 60e9], [], [57e9, 64e9], (57e9, 60e9, 63e9)])
def test_anchored_closed_flux_rejects_off_roster_reordered_or_duplicate_anchors(tmp_path, monkeypatch, anchors):
    calc = FluxCalculator(); hfss = fake_hfss(calc)
    box = {'id': 'frozen', 'bounds_m': [-2, 2, -2, 2, -2, 2], 'samples_per_axis': [4]}
    monkeypatch.setattr(flux, 'physical_and_exterior', lambda *a: ([-1, 1]*3, [-10, 10]*3))
    simir = {'metadata': {'canonical_design': {'request': {'hfss_numerics': {'radiation_flux_box': box}}}}}
    with pytest.raises(ValueError):
        flux.export_production_anchors(hfss, simir, {}, {'frequencies_hz': list(RF), 'solution': SOLUTION},
                                       anchors, tmp_path/'out', fake_backend())
    assert calc.exports == [] and not (tmp_path/'out').exists()


def power_fixture(request):
    simir = build_antenna_scene(request, created_at=CREATED)['simir']
    proof = retained(simir); mapping = union.member_map(union.plan(simir))
    names = {n['id']: [mapping.get(n['id'], n['id'])] for n in simir['nodes']}
    built = {'node_object_map': names, 'antenna_conductor_union': proof,
             'open_region_boundaries': [{'readback_verified': True, 'native_boundary_type': 'Radiation',
                                         'region_object_name': 'Region',
                                         'region_bounding_box': [-5.5, -5.5, -2.518, 5.5, 5.5, 2.718]}]}
    return simir, built


def fake_integral(records):
    def integral(hfss, **kwargs):
        records.append(kwargs); f = kwargs['frequency_hz']
        if kwargs['quantity'] == 'Poynting': value = .8
        else: value = (.03 if kwargs['object_name'].startswith('dielectric') else .01)*f/60e9
        return {'quantity': kwargs['quantity'], 'object': kwargs['object_name'], 'surface': kwargs['surface'],
                'value_w': value, 'frequency_hz': f, 'solution': kwargs['solution'], 'raw_path': str(kwargs['destination'])}
    return integral


def test_power_export_integrates_declared_anchors_only_with_their_own_s11(tmp_path, monkeypatch):
    simir, built = power_fixture(t21_request())
    copper = union.unique_copper_names(simir, built)
    records = []; faces = []; anchored_calls = []
    def outer(hfss, **kwargs):
        faces.append(kwargs); return {'faces': [], 'signed_cartesian_sum_w': .7}
    def anchored(hfss, simir_, built_, rf, anchors, out, backend):
        anchored_calls.append((anchors, out)); indices = [rf['frequencies_hz'].index(f) for f in anchors]
        return {'schema': flux.ANCHORS_SCHEMA, 'box': BOX, 'frequencies_hz': list(anchors), 'rf_indices': indices,
                'anchors': [{'frequency_hz': f, 'rf_index': i, 'radiated_power_w': .6*f/60e9} for f, i in zip(anchors, indices)],
                'radiated_power_w': [.6*f/60e9 for f in anchors], 'native_files': [str(out/'fixture.yaml')]}
    monkeypatch.setattr(antenna_power, 'scalar_integral', fake_integral(records))
    monkeypatch.setattr(antenna_power, 'outer_face_integrals', outer)
    monkeypatch.setattr(flux, 'export_production_anchors', anchored)
    monkeypatch.setattr(flux, 'export_production', lambda *a, **k: pytest.fail('anchored export must not use the legacy scalar route'))
    s11 = [[.1+.02*i, 0.] for i in range(21)]
    rf = {'frequencies_hz': list(RF), 's11': s11, 'solution': SOLUTION}
    out = antenna_power.export(None, simir, built, rf, tmp_path/'power-integrals',
                               source={'verified': True, 'incident_power_w': 1.}, backend=object())
    assert out['frequencies_hz'] == ANCHORS and out['rf_indices'] == [0, 10, 20] and out['rf_frequencies_hz'] == RF
    assert out['power_frequency_selection'] == 'explicit_power_frequencies_hz'
    assert out['incident_power_w'] == [1.]*3
    assert out['accepted_power_w'] == pytest.approx([1-.1**2, 1-.3**2, 1-.5**2])
    assert out['radiated_power_w'] == pytest.approx([.57, .6, .63])
    assert out['closed_vacuum_flux'] is None and out['closed_vacuum_flux_anchors']['frequencies_hz'] == ANCHORS
    assert out['copper_loss_w'] == pytest.approx([len(copper)*.01*f/60e9 for f in ANCHORS])
    assert out['dielectric_loss_w'] == pytest.approx([.03*f/60e9 for f in ANCHORS])
    expected_residual = [abs(1-abs(complex(*s11[i]))**2-out['prad_over_pinc'][k]-out['pcu_over_pinc'][k]-out['pdiel_over_pinc'][k])
                         for k, i in enumerate([0, 10, 20])]
    assert out['power_balance_residual_over_pinc'] == pytest.approx(expected_residual)
    assert [kw['frequency_hz'] for kw in faces] == ANCHORS and [kw['prefix'] for kw in faces] == ['000-', '010-', '020-']
    assert {kw['frequency_hz'] for kw in records} == set(ANCHORS) and len(records) == 3*(len(copper)+2)
    for f in ANCHORS:
        rows = [kw for kw in records if kw['frequency_hz'] == f and kw['quantity'] == 'VolumeLossDensity']
        assert sorted(kw['object_name'] for kw in rows) == sorted([*copper, 'dielectric_0'])
        assert all(kw['solution'] == SOLUTION for kw in rows)
        assert [kw['object_name'] for kw in records if kw['frequency_hz'] == f and kw['quantity'] == 'Poynting'] == ['Region']
    assert all(r['frequency_hz'] in ANCHORS for r in out['native_integrals'])
    assert out['radiation_extraction_method'] == 'closed_vacuum_box_sampled_complex_e_cross_h_v1'
    assert anchored_calls == [(ANCHORS, tmp_path/'closed-vacuum-flux')]
    assert out['native_files'] == [str(tmp_path/'closed-vacuum-flux'/'fixture.yaml')]
    assert out['radiation_surface']['id'] == BOX['id'] and out['scientific_qualification'] is False


def test_power_export_default_keeps_full_roster_and_scalar_closed_flux(tmp_path, monkeypatch):
    simir, built = power_fixture(t1_request(radiation_flux_box=deepcopy(BOX)))
    copper = union.unique_copper_names(simir, built)
    records = []; faces = []
    def outer(hfss, **kwargs):
        faces.append(kwargs); return {'faces': [], 'signed_cartesian_sum_w': .7}
    legacy = {'schema': flux.SCHEMA, 'box': BOX, 'frequency_hz': 60e9, 'radiated_power_w': .6, 'native_files': []}
    monkeypatch.setattr(antenna_power, 'scalar_integral', fake_integral(records))
    monkeypatch.setattr(antenna_power, 'outer_face_integrals', outer)
    monkeypatch.setattr(flux, 'export_production', lambda *a, **k: legacy)
    monkeypatch.setattr(flux, 'export_production_anchors', lambda *a, **k: pytest.fail('default export must not use the anchored route'))
    rf = {'frequencies_hz': [60e9], 's11': [[.5, 0.]], 'solution': SOLUTION}
    out = antenna_power.export(None, simir, built, rf, tmp_path/'power-integrals',
                               source={'verified': True, 'incident_power_w': 1.}, backend=object())
    assert out['frequencies_hz'] == [60e9] and out['rf_indices'] == [0]
    assert out['power_frequency_selection'] == 'all_native_rf_samples'
    assert out['closed_vacuum_flux'] is legacy and out['closed_vacuum_flux_anchors'] is None
    assert out['radiated_power_w'] == [.6] and out['accepted_power_w'] == [.75]
    assert out['copper_loss_w'] == pytest.approx([len(copper)*.01]) and out['dielectric_loss_w'] == pytest.approx([.03])
    assert faces[0]['prefix'] == '' and faces[0]['frequency_hz'] == 60e9 and len(records) == len(copper)+2
    assert out['radiation_extraction_method'] == 'closed_vacuum_box_sampled_complex_e_cross_h_v1'
