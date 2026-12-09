"""Independent phase cancellation, frame invariants and cross-language parity."""
import cmath
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

from metaclaw_core.ris_phase import design


def definition(frequency=5.8e9, rows=7, cols=9):
    spacing = 299792458/frequency/2
    return {"frequencyHz": frequency,
            "ris": {"rows": rows, "columns": cols, "sizeM": [cols*spacing, rows*spacing],
                    "positionM": [0., 0., 0.], "normal": [1., 0., 0.], "angleLimitDeg": 60},
            "transmitter": {"positionM": [5., -3., 1.]}, "receiver": {"positionM": [3., 2., .4]}}


def phasors(result):
    for points, phases in zip(result['cellPositionsM'], result['phaseProfileRad'][0]):
        for p, phase in zip(points, phases):
            # Complex outgoing Green functions evaluated independently per leg.
            first = cmath.exp(-1j*result['wavenumberRadPerM']*math.dist(p,result['transmitterM']))
            second = cmath.exp(-1j*result['wavenumberRadPerM']*math.dist(p,result['receiverM']))
            yield cmath.exp(1j*phase)*first*second


@pytest.mark.parametrize('frequency',[900e6,5.8e9,60e9])
def test_all_cell_contributions_align_and_attain_triangle_bound(frequency):
    d = definition(frequency)
    before = copy.deepcopy(d)
    result = design(d)
    values = list(phasors(result))
    assert max(abs(z-values[0]) for z in values) < 6e-12
    # Unequal positive illumination weights do not change the phase-only optimum.
    weights = [1/(i+2) for i in range(len(values))]
    channel = sum(a*z for a,z in zip(weights,values))
    assert abs(channel) == pytest.approx(sum(weights),rel=1e-12)
    assert result['phaseProfileRad'][0][3][4] == 0
    assert all(0 <= p < 2*math.pi for row in result['phaseWrappedRad'] for p in row)
    assert d == before


def test_normal_incidence_symmetry_and_cell_extent():
    d = definition(rows=8,cols=8)
    d['transmitter']['positionM']=[4.,0.,0.]
    d['receiver']['positionM']=[6.,0.,0.]
    r=design(d);p=r['phaseProfileRad'][0]
    assert p == [list(reversed(row)) for row in p] == list(reversed(p))
    assert p[0][0] > p[3][3] > 0
    assert r['incidentAngleDeg'] == r['reflectionAngleDeg'] == 0
    assert r['cellPositionsM'][0][0] == pytest.approx([0,-3.5*r['spacingM'],3.5*r['spacingM']])
    assert max(abs(q[1]) for row in r['cellPositionsM'] for q in row)+r['spacingM']/2 == pytest.approx(d['ris']['sizeM'][0]/2)


def test_rigid_rotation_translation_and_reciprocity():
    d=definition();first=design(d);yaw=.713
    def turn(p,translate=True):
        return [math.cos(yaw)*p[0]-math.sin(yaw)*p[1]+(12 if translate else 0),
                math.sin(yaw)*p[0]+math.cos(yaw)*p[1]+(-7 if translate else 0),p[2]+(4 if translate else 0)]
    for name in ['ris','transmitter','receiver']:d[name]['positionM']=turn(d[name]['positionM'])
    d['ris']['normal']=turn(d['ris']['normal'],False)
    second=design(d)
    for a,b in zip(first['phaseProfileRad'][0],second['phaseProfileRad'][0]):assert a == pytest.approx(b,abs=1e-11)
    d['transmitter'],d['receiver']=d['receiver'],d['transmitter']
    assert design(d)['phaseProfileRad'] == second['phaseProfileRad']


def test_far_field_limit_has_generalized_reflection_gradient():
    d=definition(rows=3,cols=3)
    outgoing_tx=[.8,-.6,0.];outgoing_ue=[.6,.8,0.]
    d['transmitter']['positionM']=[v*10000 for v in outgoing_tx]
    d['receiver']['positionM']=[v*12000 for v in outgoing_ue]
    r=design(d);row=r['phaseProfileRad'][0][1]
    gradient=(row[2]-row[0])/(2*r['spacingM'])
    assert gradient == pytest.approx(-r['wavenumberRadPerM']*(outgoing_tx[1]+outgoing_ue[1]),rel=2e-8)


def test_frequency_and_geometric_scaling_preserve_electrical_design():
    a=definition(5.8e9);b=copy.deepcopy(a);factor=60/5.8
    b['frequencyHz']*=factor
    for name in ['ris','transmitter','receiver']:b[name]['positionM']=[v/factor for v in b[name]['positionM']]
    b['ris']['sizeM']=[v/factor for v in b['ris']['sizeM']]
    for x,y in zip(design(a)['phaseProfileRad'][0],design(b)['phaseProfileRad'][0]):assert x == pytest.approx(y,abs=1e-11)


@pytest.mark.parametrize('mutation',[
    lambda d:d.update(frequencyHz=0),lambda d:d.update(frequencyHz=True),
    lambda d:d['ris'].update(rows=129),lambda d:d['ris'].update(columns=2.5),
    lambda d:d['ris'].update(normal=[0,0,1]),lambda d:d['ris'].update(normal=[2,0,0]),
    lambda d:d['ris'].update(sizeM=[1,1]),lambda d:d['ris'].update(angleLimitDeg=61),
    lambda d:d['transmitter'].update(positionM=[0,0,0]),lambda d:d['receiver'].update(positionM=[float('nan'),0,0]),
])
def test_invalid_design_fails_closed(mutation):
    d=definition();mutation(d)
    with pytest.raises(ValueError):design(d)


def test_python_javascript_design_parity(tmp_path):
    cases=[]
    for frequency in (900e6,5.8e9,60e9):
        for yaw in (0,math.pi/2,.617,-2.73):
            d=definition(frequency,32,32)
            d['ris']['normal']=[math.cos(yaw),math.sin(yaw),0.]
            cases.append({'definition':d,'expected':design(d)})
    path=tmp_path/'phase-parity.json';path.write_text(json.dumps(cases),encoding='utf-8')
    module=Path(__file__).resolve().parents[2]/'simulation/static/scene-house-phase.js'
    result=subprocess.run([shutil.which('node'),'-e',r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={};vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
function close(a,b,path=''){
 if(typeof a==='number'){assert.equal(typeof b,'number');assert.ok(Math.abs(a-b)<=2e-10+1e-12*Math.max(Math.abs(a),Math.abs(b)),path+': '+a+' != '+b);return;}
 if(a&&typeof a==='object'){assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort());for(const k of Object.keys(a))close(a[k],b[k],path+'/'+k);return;}
 assert.equal(a,b,path);
}
for(const test of JSON.parse(fs.readFileSync(process.argv[2],'utf8')))close(test.expected,sandbox.MetaClawHousePhase.design(test.definition));
''',str(module),str(path)],text=True,capture_output=True,timeout=30)
    assert result.returncode == 0,result.stdout+result.stderr


# --- Independent known-answer checks for placement-dependent design ---------

def two_leg_channel(result, weights=None):
    """Sum of exp(-j k d_tx)*exp(+j phase)*exp(-j k d_ue) over cells with free-space propagation phasors."""
    values = list(phasors(result))
    weights = weights or [1.0] * len(values)
    return sum(w * z for w, z in zip(weights, values)), values


def test_designed_phase_makes_every_cell_add_in_phase_at_the_target_only():
    d = definition(60e9, 32, 32)
    result = design(d)
    total, values = two_leg_channel(result)
    assert abs(total) == pytest.approx(len(values), rel=1e-12)  # coherent sum attains the triangle bound
    # A displaced observation point (2 m from the designed target, far outside the
    # 8 cm aperture's beam) loses coherence under the same cell phases.
    displaced = copy.deepcopy(d)
    displaced['receiver']['positionM'] = [3., 4., .4]
    off_target = sum(cmath.exp(1j*p)*cmath.exp(-1j*result['wavenumberRadPerM']*(math.dist(c, result['transmitterM'])+math.dist(c, displaced['receiver']['positionM'])))
                     for row_c, row_p in zip(result['cellPositionsM'], result['phaseProfileRad'][0]) for c, p in zip(row_c, row_p))
    assert abs(off_target) < .5 * len(values)


def test_reference_cell_centre_has_zero_relative_phase_and_symmetric_grid_is_centre_relative():
    result = design(definition(60e9, 7, 9))
    assert result['phaseProfileRad'][0][3][4] == 0 and result['phaseWrappedRad'][3][4] == 0
    assert result['cellPositionsM'][3][4] == pytest.approx(result['centerM'])
    even = design(definition(60e9, 8, 8))
    centre_cells = [even['cellPositionsM'][r][c] for r in (3, 4) for c in (3, 4)]
    assert all(math.dist(p, even['centerM']) == pytest.approx(even['spacingM']/math.sqrt(2)) for p in centre_cells)
    assert even['reference'] == 'panel_center' and all(min(abs(v) for v in row) >= 0 for row in even['phaseProfileRad'][0])


def test_moving_or_rotating_the_panel_changes_incidence_reflection_and_every_cell_phase():
    d = definition(60e9, 7, 7)
    first = design(d)
    moved = copy.deepcopy(d)
    moved['ris']['positionM'] = [.3, .2, .1]
    second = design(moved)
    assert second['incidentAngleDeg'] != pytest.approx(first['incidentAngleDeg'])
    assert second['reflectionAngleDeg'] != pytest.approx(first['reflectionAngleDeg'])
    changed = [abs(a-b) > 1e-6 for ra, rb in zip(first['phaseProfileRad'][0], second['phaseProfileRad'][0]) for a, b in zip(ra, rb)]
    assert sum(changed) == len(changed) - 1  # only the centre reference cell stays at zero
    rotated = copy.deepcopy(d)
    yaw = .4
    rotated['ris']['normal'] = [math.cos(yaw), math.sin(yaw), 0.]
    third = design(rotated)
    assert third['incidentAngleDeg'] != pytest.approx(first['incidentAngleDeg'])
    assert third['tangent'] == pytest.approx([-math.sin(yaw), math.cos(yaw), 0.])
    # Yaw rotates the panel about its vertical centre axis: the seven centre-column
    # cells do not move, every other cell (42 of 49) changes position and phase.
    assert sum(abs(a-b) > 1e-6 for ra, rb in zip(first['phaseProfileRad'][0], third['phaseProfileRad'][0]) for a, b in zip(ra, rb)) == 42
    assert all(abs(first['phaseProfileRad'][0][r][3]-third['phaseProfileRad'][0][r][3]) <= 1e-9 for r in range(7))
    # Each new design still focuses at its own target.
    for result in (second, third):
        total, values = two_leg_channel(result)
        assert abs(total) == pytest.approx(len(values), rel=1e-12)


def test_moving_the_target_changes_the_profile_but_keeps_focus():
    d = definition(60e9, 5, 5)
    first = design(d)
    d['receiver']['positionM'] = [2., 3., 1.1]
    second = design(d)
    assert first['phaseProfileRad'] != second['phaseProfileRad'] and first['cellPositionsM'] == second['cellPositionsM']
    total, values = two_leg_channel(second)
    assert abs(total) == pytest.approx(len(values), rel=1e-12)


# --- Realizable-state layer ------------------------------------------------

from metaclaw_core import ris_phase


def library_for(result, amplitude=.8, bits=2, **overrides):
    states = [{'id': f's{k}', 'coefficient': [amplitude*math.cos(k*2*math.pi/2**bits), amplitude*math.sin(k*2*math.pi/2**bits)]} for k in range(2**bits)]
    library = {'schema': ris_phase.LIBRARY_SCHEMA, 'id': 'synthetic-test-library', 'qualified': True,
               'provenance': {'source': 'synthetic test record; not a measured or simulated cell'},
               'frequencyHz': result['frequencyHz'], 'polarization': 'V', 'latticeSpacingM': result['spacingM'],
               'incidenceAngleDegRange': [0., 70.], 'states': states}
    library.update(overrides)
    return library


def test_ideal_realization_is_explicit_and_never_relabelled():
    result = design(definition(60e9, 4, 4))
    ideal = ris_phase.realize(result)
    assert ideal['state'] == ris_phase.IDEAL_STATE and ideal['realizable'] is False and ideal['libraryIdentity'] is None
    assert 'No qualified unit-cell library' in ideal['label'] and ideal['amplitudeProfile'] == [[1.]*4]*4
    assert ideal['phaseProfileRad'] == result['phaseProfileRad']


@pytest.mark.parametrize('bits', [1, 2, 3])
def test_quantized_design_keeps_unit_amplitude_and_bounded_error(bits):
    result = design(definition(60e9, 6, 6))
    quantized = ris_phase.quantize_phase(result, bits)
    step = 2*math.pi/2**bits
    assert quantized['state'] == ris_phase.QUANTIZED_STATE and quantized['realizable'] is False
    assert quantized['maxQuantizationErrorRad'] <= step/2 + 1e-12 and quantized['levels'] == 2**bits
    assert all(i in range(2**bits) for row in quantized['levelIndices'] for i in row)
    for row_q, row_i in zip(quantized['phaseProfileRad'][0], quantized['levelIndices']):
        assert row_q == [i*step for i in row_i]
    assert quantized['amplitudeProfile'] == [[1.]*6]*6 and 'not a measured device state' in quantized['label']
    total, _ = two_leg_channel(dict(result, phaseProfileRad=quantized['phaseProfileRad']))
    assert 36*math.cos(step/2) - 1e-9 <= abs(total) <= 36  # quantization loss is bounded by the level half-step
    with pytest.raises(ValueError):
        ris_phase.quantize_phase(result, 0)


def test_qualified_library_states_apply_with_amplitude_and_refuse_out_of_domain_use():
    result = design(definition(60e9, 4, 4))
    library = library_for(result)
    applied = ris_phase.apply_physical_states(result, library)
    assert applied['state'] == ris_phase.PHYSICAL_STATE and applied['realizable'] is True
    assert applied['meanAmplitude'] == pytest.approx(.8) and applied['maxPhaseErrorRad'] <= math.pi/4 + 1e-12
    assert applied['libraryIdentity']['provenance']['source'].startswith('synthetic')
    assert all(math.hypot(*c) == pytest.approx(.8) for row in applied['coefficientProfile'] for c in row)
    assert ris_phase.realize(result, library=library) == applied
    refusals = [
        (dict(frequencyHz=5.8e9), 'frequency'), (dict(polarization='H'), 'polarization'), (dict(latticeSpacingM=result['spacingM']*1.01), 'lattice'),
        (dict(incidenceAngleDegRange=[0., 10.]), 'outside the qualified library domain'), (dict(qualified=False), 'not marked qualified'),
        (dict(provenance={}), 'provenance'), (dict(schema='other'), 'must declare'),
        (dict(states=[{'id': 'a', 'coefficient': [1.2, 0.]}, {'id': 'b', 'coefficient': [0., 1.]}]), 'passive'),
        (dict(states=[{'id': 'a', 'coefficient': [1., 0.], 'phaseRad': 1.}, {'id': 'b', 'coefficient': [0., 1.]}]), 'disagrees'),
    ]
    for overrides, message in refusals:
        with pytest.raises(ValueError, match=message):
            ris_phase.apply_physical_states(result, library_for(result, **overrides))
    # With no library the realization is ideal, never a unit-amplitude "device".
    assert ris_phase.realize(result, library=None)['state'] == ris_phase.IDEAL_STATE


def test_python_javascript_realization_parity(tmp_path):
    result = design(definition(60e9, 8, 8))
    library = library_for(result)
    cases = {'design': result, 'ideal': ris_phase.realize(result), 'quantized2': ris_phase.quantize_phase(result, 2), 'quantized3': ris_phase.quantize_phase(result, 3),
             'library': library, 'physical': ris_phase.apply_physical_states(result, library),
             'refusals': [dict(frequencyHz=5.8e9), dict(polarization='H'), dict(qualified=False), dict(incidenceAngleDegRange=[0., 10.])]}
    path = tmp_path/'realization.json'
    path.write_text(json.dumps(cases), encoding='utf-8')
    module = Path(__file__).resolve().parents[2]/'simulation/static/scene-house-phase.js'
    completed = subprocess.run([shutil.which('node'), '-e', r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={};vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),sandbox);
const api=sandbox.MetaClawHousePhase,cases=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
function close(a,b,path=''){
 if(typeof a==='number'){assert.equal(typeof b,'number',path);assert.ok(Math.abs(a-b)<=2e-10+1e-12*Math.max(Math.abs(a),Math.abs(b)),path+': '+a+' != '+b);return;}
 if(a===null||typeof a!=='object'){assert.equal(a,b,path);return;}
 assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort(),path);for(const k of Object.keys(a))close(a[k],b[k],path+'/'+k);
}
close(api.realize(cases.design),cases.ideal,'ideal');
close(api.quantizePhase(cases.design,2),cases.quantized2,'q2');close(api.realize(cases.design,{bits:3}),cases.quantized3,'q3');
close(api.applyPhysicalStates(cases.design,cases.library),cases.physical,'physical');
for(const overrides of cases.refusals)assert.throws(()=>api.applyPhysicalStates(cases.design,{...cases.library,...overrides}));
console.log('realization parity ok');
""", str(module), str(path)], text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
