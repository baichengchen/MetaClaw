from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_field_samples as sample
from metaclaw_core.patch_eng_v2_contract import build_scene, field_contract
from simulation.simir.antenna_scene import build_antenna_scene


def request():
    return field_contract('T1')['hfss_request']


def source():
    return build_antenna_scene({'scene': build_scene(), 'candidate': {'id': 'D0', 'conductor_ids': []},
        'hfss_numerics': {'field_samples': request(), 'global_length_m': .00025}},
        created_at='2026-10-11T00:00:00.000+00:00')['simir']


@pytest.mark.parametrize('change', [
    lambda r: r.update(unknown=True),
    lambda r: r['points_m'].__setitem__(0, [float('nan'), 0, 0]),
    lambda r: r['point_ids'].__setitem__(1, r['point_ids'][0]),
    lambda r: r['weights_m2'].__setitem__(0, 0),
    lambda r: r.update(phasor='exp(-jwt)'),
    lambda r: r.update(normalization='one_volt'),
    lambda r: r.update(frequencies_hz=[60e9, 60e9]),
    lambda r: r['region_ids'].pop(),
])
def test_bad_rosters_fail_closed(change):
    r = request(); change(r)
    with pytest.raises(ValueError): sample.controls(r)


def test_actual_5038_roster_and_materials_compile_unchanged():
    simir = source(); r = simir['metadata']['canonical_design']['request']; controls = r['hfss_numerics']['field_samples']
    assert controls == request() and len(controls['points_m']) == 5038
    result = sample.validate_request(controls, r['scene'], r['candidate'])
    assert result['region_materials'] == {'air_near': 'exterior_vacuum', 'air_far': 'exterior_vacuum',
        'substrate_mid': 'PLA_custom_2p57_tand0p015'}


@pytest.mark.parametrize('point', [[0, 0, .000218], [0, -.0025, .0001], [0, 0, 0], [0, 0, .006]])
def test_copper_port_interface_exterior_reject(point):
    r = request(); r['points_m'][0] = point
    with pytest.raises(ValueError): sample.validate_request(r, build_scene(), {'id': 'D0', 'conductor_ids': []})


class Calculator:
    def __init__(self): self.calls = []; self.bad = None
    def CalcStack(self, value): pass
    def EnterQty(self, value): self.quantity = value
    def CalcOp(self, value):
        if value.startswith('Scalar'): self.component = value
        else: self.part = value
    def ExportToFile(self, path, points, solution, intrinsic, options):
        self.calls.append((self.quantity, self.component, self.part, solution, intrinsic, options))
        # Independent explicit native values for six complex components.
        values = {('E','ScalarX'): (1, 2), ('E','ScalarY'): (3, 4), ('E','ScalarZ'): (5, 6),
                  ('H','ScalarX'): (7, 8), ('H','ScalarY'): (9, 10), ('H','ScalarZ'): (11, 12)}
        v = values[(self.quantity, self.component)][self.part == 'Imag']
        rows = Path(points).read_text().splitlines()[1:]
        if self.bad == 'missing': return
        if self.bad == 'coordinate': rows[0] = '100 100 100'
        if self.bad == 'nan': v = 'NaN'
        Path(path).write_text('header\n' + '\n'.join(p+' '+str(v) for p in rows)+'\n')


def native(tmp_path, monkeypatch, *, bad=None, mutate=False):
    from simulation.adapters.hfss_construction import antenna_power
    calc = Calculator(); calc.bad = bad
    hfss = SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda name: calc),
        oeditor=SimpleNamespace(GetModelUnits=lambda: 'mm'), modeler=SimpleNamespace(object_names=['ground','signal','PLA','Region']))
    calls = []
    def source_readback(*args):
        calls.append(1)
        return {'verified': True, 'incident_power_w': 1., 'phase_deg': 90. if mutate and len(calls)>1 else 0.}
    monkeypatch.setattr(antenna_power, 'source_readback', source_readback)
    def write(path, record):
        with Path(path).open('x') as stream: json.dump(record, stream)
    built = {'open_region_boundaries': [{'readback_verified': True,
        'region_bounding_box': [-5.5,-5.5,-2.518,5.5,5.5,2.718]}]}
    return calc, lambda: sample.export_from_request(hfss, source(), built,
        {'solution': 'study_design : DesignSweep', 'frequencies_hz': [60e9]}, tmp_path/'fields',
        SimpleNamespace(write_json_create_once=write), project_path=tmp_path/'owned.aedt')


def test_actual_roster_twelve_exports_no_field_array_duplication(tmp_path, monkeypatch):
    calc, run = native(tmp_path, monkeypatch); result = run()
    assert len(calc.calls) == 12
    assert all(c[4] == ['Freq:=','60000000000Hz','Phase:=','0deg'] for c in calc.calls)
    assert all(c[5] == ['NAME:ExportOption','IncludePtInOutput:=',True,'RefCSName:=','Global',
                      'PtInSI:=',True,'FieldInRefCS:=',True] for c in calc.calls)
    assert 'E_ri' not in result and result['point_count'] == 5038 and len(result['native_files']) == 14
    raw = json.loads(Path(result['path']).read_text())
    assert raw['E_ri'][0][0] == [[1,2],[3,4],[5,6]]
    assert raw['H_ri'][0][-1] == [[7,8],[9,10],[11,12]]
    assert raw['source_unchanged'] and raw['request'] == request()
    assert raw['scientifically_qualified'] is False


@pytest.mark.parametrize('bad', ['missing','coordinate','nan'])
def test_bad_native_output_keeps_failure(tmp_path, monkeypatch, bad):
    _, run = native(tmp_path, monkeypatch, bad=bad)
    with pytest.raises(ValueError): run()
    assert not json.loads((tmp_path/'fields/field-samples-failure.yaml').read_text())['completed']


def test_changed_source_rejects_completed_fields(tmp_path, monkeypatch):
    _, run = native(tmp_path, monkeypatch, mutate=True)
    with pytest.raises(ValueError, match='source state'): run()
    assert not (tmp_path/'fields/field-samples.yaml').exists()
