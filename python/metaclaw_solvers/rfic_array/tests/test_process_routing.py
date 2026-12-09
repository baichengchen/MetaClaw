"""Geometry connectivity fixtures, plus actual retained source candidate audit."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import process_routing as routing


@pytest.fixture(autouse=True)
def geometry_api():pytest.importorskip('pya')


def stack():
    return {'stack_id':'synthetic_stack','fabrication_grid_m':5e-9,'layers':[
        {'id':'process:M1','name':'M1','gds_layer':8,'datatype':0,'role':'conductor','z_min_m':0.,'thickness_m':1e-6},
        {'id':'process:V1','name':'Via1','gds_layer':19,'datatype':0,'role':'via','z_min_m':1e-6,'thickness_m':1e-6},
        {'id':'process:M2','name':'M2','gds_layer':10,'datatype':0,'role':'conductor','z_min_m':2e-6,'thickness_m':1e-6}]}


def rectangle(identity,mask,x0=0,y0=0,x1=2,y1=2):
    return {'id':identity,'layer_id':f'gds:{mask}:0','outer_um':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],
        'holes_um':[],'ownership':'passive_em_pending'}


def pin(identity,layer,net,x0=.5,y0=.5,x1=1.5,y1=1.5):
    return {'id':identity,'physical_layer_id':'process:'+layer,
        'polygon_um':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'circuit_binding':{'net':net}}


def audit(shapes,pins,**kwargs):
    return routing.audit_geometry(stack(),shapes,pins,geometry_precision_m=1e-9,**kwargs)


def test_overlapping_layers_are_not_connected_without_actual_via():
    shapes=[rectangle('a',8),rectangle('b',10)]
    pins=[pin('a','M1','net'),pin('b','M2','net')]
    assert audit(shapes,pins)['nets'][0]['status']=='open'
    shapes.append(rectangle('via',19,.7,.7,1.3,1.3))
    result=audit(shapes,pins)
    assert result['nets'][0]['status']=='geometrically_connected'
    assert result['via_continuity'][0]['continuity']=='both_faces_covered'


def test_a_signal_via_into_ground_is_a_real_short_not_ideal_route():
    shapes=[rectangle('ground',8),rectangle('signal',10),rectangle('via',19,.7,.7,1.3,1.3)]
    result=audit(shapes,[pin('return','M1','0'),pin('signal','M2','RF')])
    assert result['unexpected_multinet_groups'][0]['net_labels']==['0','RF']


def test_hole_and_partial_via_contact_cannot_be_promoted_to_continuity():
    bottom=rectangle('bottom',8);bottom['holes_um']=[[[.6,.6],[1.4,.6],[1.4,1.4],[.6,1.4]]]
    shapes=[bottom,rectangle('top',10),rectangle('via',19,.7,.7,1.3,1.3)]
    result=audit(shapes,[pin('a','M1','n'),pin('b','M2','n')])
    assert result['terminal_contacts'][0]['contact_status']=='missing_or_ambiguous'
    assert result['via_continuity'][0]['continuity']=='incomplete_face_coverage'
    bottom['holes_um']=[];shapes[2]=rectangle('via',19,1.5,1.5,2.5,2.5)
    assert audit(shapes,[])['via_continuity'][0]['continuity']=='incomplete_face_coverage'


def test_source_precision_is_not_rounded_to_fabrication_grid():
    shape=rectangle('exact',8,x1=2.001)
    assert audit([shape],[pin('end','M1','n',1.999,.1,2.001,.9)])['terminal_contacts'][0]['contact_status']=='resolved'
    shape['outer_um'][1][0]=2.0014
    with pytest.raises(ValueError,match='source GDS precision'):audit([shape],[])


def test_zero_area_kissing_corner_is_not_conductive_route():
    shapes=[rectangle('a',8,0,0,2,2),rectangle('b',8,2,2,4,4)]
    pins=[pin('a','M1','n'),pin('b','M1','n',2.5,2.5,3.5,3.5)]
    assert audit(shapes,pins)['nets'][0]['status']=='open'


def test_distributed_inductor_continuity_never_becomes_zero_ohm_rf_equation():
    shape=rectangle('inductor_fixture',10)
    pins=[pin('L.a','M2','A',.1,.1,.3,.3),pin('L.b','M2','B',1.7,1.7,1.9,1.9)]
    result=audit([shape],pins,continuous_elements=[{'terminal_ids':['L.a','L.b']}])
    assert result['distributed_element_dc_paths'] and not result['unexpected_multinet_groups']
    pins.append(pin('return','M2','0',.9,.9,1.1,1.1))
    assert audit([shape],pins,continuous_elements=[{'terminal_ids':['L.a','L.b']}])['unexpected_multinet_groups']


def test_retained_process_audit_resolves_ports_and_preserves_real_blockers():
    root=Path(__file__).resolve().parents[4]
    artifact=root/'research/artifacts/rfic-array4x4-process-design-20261002/worker-02-stack-pins/geometry/process-geometry.json'
    if not artifact.is_file():pytest.skip('Retained process candidate absent')
    candidate=json.loads(artifact.read_text());before=deepcopy(candidate)
    phase=routing.audit_component(candidate,'pc_ch_00')
    assert len(phase['terminal_contacts'])==40
    assert all(pin['contact_status']=='resolved' for pin in phase['terminal_contacts'])
    assert {n['net'] for n in phase['nets'] if n['status']=='open'}=={'0','DLY_A','DLY_B','REF_A','REF_B','RF_IN','RF_OUT','SEL','SEL_N'}
    assert not phase['unexpected_multinet_groups']
    assert all(v['continuity']=='both_faces_covered' for v in phase['via_continuity'])
    ids={p['id'] for p in phase['lowering']['device_terminals']}
    for port in phase['lowering']['line_characterization_ports']:
        assert port['signal_terminal_id'] in ids and port['return_terminal_id'] in ids
        assert port['solver_admission']=='blocked'
    pa=routing.audit_component(candidate,'pa_ch_00')
    assert any(b['code']=='DEVICE_TERMINAL_GEOMETRY_MISSING' and b['object_ids']==['pa_ch_00.npn13G3.bn'] for b in pa['blockers'])
    assert pa['new_conductors_generated']==0 and not pa['lowering']['solver_dispatch_permitted']
    assert candidate==before
