"""Known-answer checks for the analytical wall-penetration baseline; no solver."""
import cmath
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

from metaclaw_core import wall_penetration as wp
from metaclaw_core.wall_penetration import design, free_space_channel, material_values, slab_transmission

STATIC = Path(__file__).resolve().parents[2] / 'simulation/static'


def house():
    from metaclaw_solvers.sionna_ris import house_scene
    from metaclaw_solvers.sionna_ris.house_configuration import effective_definition
    source = effective_definition({'scenePreset': 'house_reference', 'frequencyHz': 60e9, 'maxCandidates': 1,
                                   'phaseDesign': 'closed_form_focus_v1', 'angleLimitDeg': 60}, house_scene.load_source())
    return source, house_scene.geometry_boxes(source), house_scene.receiver_grid(source, 1.)


def open_room(frequency=60e9):
    spacing = 299792458 / frequency / 2
    return {'schema': 'metaclaw.house-scene/1', 'frequencyHz': frequency, 'roomSizeM': [10., 10., 3.],
            'coordinateSystem': 'right-handed: x east, y north, z up; metres', 'walls': [], 'volumes': [],
            'transmitter': {'positionM': [1., 5., 1.2], 'powerDbm': 20}, 'receiver': {'positionM': [9., 5., 1.2]},
            'ris': {'positionM': [5., 9.9, 1.2], 'normal': [0., -1., 0.], 'angleLimitDeg': 60, 'rows': 4, 'columns': 4, 'sizeM': [4 * spacing, 4 * spacing]}}


def slab_room(thickness=.12, material='itu_plasterboard', frequency=60e9):
    source = open_room(frequency)
    source['walls'] = [{'id': 'partition', 'startM': [5., 0.], 'endM': [5., 10.], 'thicknessM': thickness, 'heightM': 3., 'material': material, 'openings': []}]
    return source


def boxes_for(source):
    from metaclaw_solvers.sionna_ris.house_scene import geometry_boxes
    return geometry_boxes(source, include_boundaries=False)


def test_no_wall_reproduces_free_space_closed_form():
    source = open_room()
    tx, rx = source['transmitter']['positionM'], [4., 7.5, 1.9]
    out = design(source, [rx], boxes=[])
    r = math.dist(tx, rx)
    wavelength = 299792458 / 60e9
    expected = wavelength / (4 * math.pi * r) * cmath.exp(-2j * math.pi * r / wavelength) * (1 - ((rx[2] - tx[2]) / r) ** 2)
    assert out['status'] == ['clear'] and out['excessLossDb'] == [0.]
    assert complex(*out['channel'][0]) == pytest.approx(expected, rel=1e-12)
    assert complex(*out['freeSpaceChannel'][0]) == pytest.approx(expected, rel=1e-12)
    assert out['paths'][0]['wallSegments'] == [] and out['model'] == 'analytical_wall_penetration_v1'


@pytest.mark.parametrize('n,thickness', [(2., .01), (1.5, .0173), (3.2, .004)])
def test_single_lossless_slab_matches_airy_transmission(n, thickness):
    f = 60e9
    k0 = 2 * math.pi * f / 299792458
    value = slab_transmission(f, thickness, n * n, 0., 0.)
    reflectance = ((1 - n) / (1 + n)) ** 2
    finesse = 4 * reflectance / (1 - reflectance) ** 2
    assert abs(value) ** 2 == pytest.approx(1 / (1 + finesse * math.sin(n * k0 * thickness) ** 2), rel=1e-12)
    # A half-wave slab is transparent; TE and TM coincide at normal incidence.
    half_wave = math.pi / (n * k0)
    assert abs(slab_transmission(f, half_wave, n * n, 0., 0.)) == pytest.approx(1., rel=1e-12)
    assert slab_transmission(f, thickness, n * n, .3, 0., 'TE') == pytest.approx(slab_transmission(f, thickness, n * n, .3, 0., 'TM'))


def test_lossy_slab_attenuates_and_oblique_te_tm_differ():
    f = 60e9
    lossy = slab_transmission(f, .12, 2.73, .398, 0.)
    lossless = slab_transmission(f, .12, 2.73, 0., 0.)
    assert abs(lossy) < abs(lossless) <= 1
    te, tm = slab_transmission(f, .12, 2.73, .398, math.radians(40), 'TE'), slab_transmission(f, .12, 2.73, .398, math.radians(40), 'TM')
    assert abs(te) != pytest.approx(abs(tm))
    for bad in [dict(incidence_rad=math.pi / 2), dict(thickness_m=0.), dict(relative_permittivity=0.), dict(conductivity_s_per_m=-1.), dict(polarization='circular')]:
        arguments = dict(frequency_hz=f, thickness_m=.12, relative_permittivity=2.73, conductivity_s_per_m=.398, incidence_rad=0., polarization='TE')
        arguments.update(bad)
        with pytest.raises(ValueError):
            slab_transmission(**arguments)


def test_single_slab_channel_is_free_space_times_insertion_coefficient_and_reciprocal():
    source = slab_room()
    boxes = boxes_for(source)
    tx, rx = source['transmitter']['positionM'], [9., 8., 1.2]
    forward = design(source, [rx], boxes=boxes)
    assert forward['status'] == ['penetration']
    segment = forward['paths'][0]['wallSegments'][0]
    direction = [(b - a) / math.dist(tx, rx) for a, b in zip(tx, rx)]
    incidence = math.acos(abs(direction[0]))
    assert segment['incidenceAngleDeg'] == pytest.approx(math.degrees(incidence))
    materials = material_values(source, 'itu_plasterboard')
    te = slab_transmission(60e9, .12, materials['relativePermittivity'], materials['conductivitySPerM'], incidence, 'TE')
    free, _, _ = free_space_channel(60e9, tx, rx)
    # Horizontal segment through a vertical wall: the vertical field is exactly TE.
    assert complex(*forward['channel'][0]) == pytest.approx(free * te, rel=1e-12)
    assert forward['excessLossDb'][0] == pytest.approx(-20 * math.log10(abs(te)))
    backward = design(source, [tx], transmitter=rx, boxes=boxes)
    assert complex(*backward['channel'][0]) == pytest.approx(complex(*forward['channel'][0]), rel=1e-12)


def test_vertical_segment_component_mixes_te_and_tm_but_stays_reciprocal():
    source = slab_room()
    boxes = boxes_for(source)
    source['walls'].append({'id': 'second', 'startM': [0., 7.], 'endM': [10., 7.], 'thicknessM': .16, 'heightM': 3., 'material': 'itu_concrete', 'openings': []})
    boxes = boxes_for(source)
    tx, rx = [1., 5., .4], [9., 8., 2.6]  # crosses x=5 (t=0.5) before y=7 (t=2/3)
    forward = design(source, [rx], transmitter=tx, boxes=boxes)
    backward = design(source, [tx], transmitter=rx, boxes=boxes)
    assert forward['status'] == ['penetration'] and [s['wallId'] for s in forward['paths'][0]['wallSegments']] == ['partition', 'second']
    assert complex(*backward['channel'][0]) == pytest.approx(complex(*forward['channel'][0]), rel=1e-11)
    te_only = 1
    for segment in forward['paths'][0]['wallSegments']:
        te_only *= complex(*segment['transmissionTeComplex'])
    free, _, _ = free_space_channel(60e9, tx, rx)
    actual = complex(*forward['channel'][0])
    assert abs(actual - free * te_only) / abs(actual) > 1e-3  # TM admixture is material, not roundoff


def test_frequency_outside_itu_validity_is_rejected_and_explicit_materials_are_used():
    source = slab_room(material='itu_concrete', frequency=900e6)
    with pytest.raises(ValueError, match='outside declared ITU interval'):
        design(source, [[9., 8., 1.2]], boxes=boxes_for(source))
    source['materials'] = {'itu_concrete': {'relativePermittivity': 5., 'conductivitySPerM': .01}}
    out = design(source, [[9., 8., 1.2]], boxes=boxes_for(source))
    assert out['status'] == ['penetration'] and out['materials'] == {'itu_concrete': {'relativePermittivity': 5., 'conductivitySPerM': .01}}
    with pytest.raises(ValueError, match='Unsupported RF material'):
        material_values({'frequencyHz': 60e9}, 'granite')
    assert material_values({'frequencyHz': 60e9}, 'itu_wood')['conductivitySPerM'] == pytest.approx(.0047 * 60 ** 1.0718)


def test_non_wall_solids_and_end_face_traversal_are_outside_the_model():
    source = slab_room()
    source['volumes'] = [{'id': 'cabinet', 'boundsM': [[6., 7.], [4., 6.], [0., 2.]], 'material': 'itu_wood', 'role': 'furniture', 'rfGeometry': True}]
    boxes = boxes_for(source)
    out = design(source, [[9., 5., 1.2], [9., 8., 1.2], [5., .5, 1.2]], boxes=boxes)
    assert out['status'][0] == 'blocked_by_solid' and out['paths'][0]['blockerIds'] == ['cabinet'] and out['channel'][0] == [0., 0.] and out['excessLossDb'][0] is None
    assert out['status'][1] == 'penetration'
    # Entering the partition through its end face (receiver at the wall's south end) is outside the slab model.
    end = design(source, [[5., -1e-9 + .1, 1.2]], transmitter=[5.04, 3., 1.2], boxes=boxes)
    assert end['status'] == ['outside_slab_model'] and end['channel'] == [[0., 0.]]


def test_house_grid_penetration_is_coherent_bounded_and_target_crosses_bathroom_wall():
    source, boxes, receivers = house()
    out = design(source, receivers, boxes=boxes)
    target = receivers.index(source['receiver']['positionM'])
    assert set(out['status']) <= {'clear', 'penetration', 'outside_slab_model'}
    assert out['status'][target] == 'penetration'
    assert [s['boxId'] for s in out['paths'][target]['wallSegments']] == ['bathroom-east-0']
    for index, status in enumerate(out['status']):
        value = complex(*out['channel'][index])
        free = complex(*out['freeSpaceChannel'][index])
        if status in ('clear', 'penetration'):
            assert abs(value) <= abs(free) * (1 + 1e-12)
            assert out['excessLossDb'][index] == pytest.approx(-20 * math.log10(abs(value) / abs(free)))
        else:
            assert value == 0 and out['excessLossDb'][index] is None
    assert out['excessLossDb'][target] > 20  # 0.12 m ITU plasterboard at 60 GHz is strongly attenuating
    assert out['receiverCount'] == len(receivers) and out['materials'].keys() == {'itu_plasterboard'}


def test_python_javascript_penetration_parity(tmp_path):
    source, boxes, receivers = house()
    cases = [{'definition': source, 'receivers': receivers, 'expected': design(source, receivers, boxes=boxes)}]
    slab = slab_room()
    slab['walls'].append({'id': 'second', 'startM': [0., 7.], 'endM': [10., 7.], 'thicknessM': .16, 'heightM': 3., 'material': 'itu_concrete', 'openings': []})
    cases.append({'definition': slab, 'receivers': [[9., 8., 1.2], [9., 8., 2.6]], 'expected': design(slab, [[9., 8., 1.2], [9., 8., 2.6]], boxes=boxes_for(slab))})
    fixture = tmp_path / 'penetration-parity.json'
    fixture.write_text(json.dumps(cases), encoding='utf-8')
    completed = subprocess.run([shutil.which('node'), '-e', r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const sandbox={window:{},structuredClone,TextEncoder,TextDecoder,Uint8Array};
for(const name of ['yaml-data.js','scene-house-configuration.js','scene-house-penetration.js'])vm.runInNewContext(fs.readFileSync(process.argv[1]+'/'+name,'utf8'),sandbox);
const api=sandbox.window.MetaClawWallPenetration;
function close(a,b,path=''){
 if(typeof a==='number'){assert.equal(typeof b,'number',path);assert.ok(Math.abs(a-b)<=1e-9+1e-9*Math.max(Math.abs(a),Math.abs(b)),path+': '+a+' != '+b);return;}
 if(a===null||typeof a!=='object'){assert.equal(a,b,path);return;}
 assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort(),path);
 for(const k of Object.keys(a))close(a[k],b[k],path+'/'+k);
}
let receivers=0;
for(const test of JSON.parse(fs.readFileSync(process.argv[2],'utf8'))){
 const actual=api.design(test.definition,test.receivers);
 for(const key of ['channel','freeSpaceChannel','excessLossDb','status','materials','receiverCount','model','schema'])close(actual[key],test.expected[key],key);
 actual.paths.forEach((p,i)=>{const e=test.expected.paths[i];close(p.status,e.status,'status');close(p.blockerIds,e.blockerIds,'blockers');close(p.wallSegments.map(s=>[s.boxId,s.incidenceAngleDeg,s.transmissionTeComplex,s.transmissionTmComplex,s.insertionLossTeDb]),e.wallSegments.map(s=>[s.boxId,s.incidenceAngleDeg,s.transmissionTeComplex,s.transmissionTmComplex,s.insertionLossTeDb]),'segments '+i);});
 receivers+=test.receivers.length;
}
console.log('penetration parity receivers '+receivers);
''', str(STATIC), str(fixture)], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert 'penetration parity receivers 129' in completed.stdout


def test_input_validation_fails_closed():
    source = open_room()
    with pytest.raises(ValueError, match='receiver'):
        design(source, [], boxes=[])
    with pytest.raises(ValueError):
        design({**source, 'frequencyHz': -1}, [[2., 2., 1.]], boxes=[])
    with pytest.raises(ValueError):
        free_space_channel(60e9, [1., 1., 1.], [1., 1., 1.])
    with pytest.raises(ValueError):
        design(source, [[float('nan'), 1., 1.]], boxes=[])
