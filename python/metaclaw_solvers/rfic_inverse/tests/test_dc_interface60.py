"""Static construction and synthetic algebra checks, without native jobs."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60,compile_candidate60
from metaclaw_solvers.rfic_inverse.bulk_calibration60 import prospective_descriptor
from metaclaw_solvers.rfic_inverse.interface60 import compile_parent_ownership
from metaclaw_solvers.rfic_inverse.dc_interface60 import physical_inputs,bind_reductions,validate_reduction,compile_dc_deck,validate_native_point,component_preflight,SCHEMA
from metaclaw_solvers.rfic_inverse.coupling60 import candidate_binding
from metaclaw_solvers.rfic_inverse.native60 import compile_deck as compile_linearization
from metaclaw_solvers.rfic_inverse.dc60 import native_operating_point
from metaclaw_solvers.rfic_inverse.contract60 import _box_overlap_volume

STAMP='2026-09-25T08:00:00.000+00:00'


def mock_reduction(expected):
    # Deliberately synthetic complete graph, used only to test stamping/binding.
    names=[r['id'] for r in expected['electrodes']];n=len(names)
    g=n*np.eye(n)-np.ones((n,n));branches=[]
    for i in range(n):
        for j in range(i+1,n):branches.append(dict(kind='R',p=names[i],n=names[j],value=1.,method='qualified_static_conduction'))
    return dict(geometry_input=deepcopy(expected),terminals=names,G_S=g.tolist(),dc_branches=branches,
        coverage=dict(region_scope='exterior_bulk',physical_interface_qualified=False)
        if names==['Q1_BN','RSTAB_BN','TAP_SUB'] else {})


def test_no_array_union_preflight_matches_independent_small_occupied_cell_enumeration():
    from metaclaw_solvers.rfic_inverse.dc_spreading import mesh_preflight
    box=lambda name,x,y,w,h:dict(object_id=name,outer_um=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]],
        holes_um=[],z_min_um=0.,thickness_um=1.,conductivity_S_m=5.)
    conductors=[box('a',0,0,2,2),box('b',1,1,2,2),box('c',2,1,2,3)]
    electrodes=[dict(id='a',boxes_um=[[0,0,0,0,2,1]]),dict(id='b',boxes_um=[[4,1,0,4,4,1]])]
    component=dict(conductors=conductors,electrodes=electrodes)
    expected=mesh_preflight(conductors,electrodes,max_step_um=.3)
    actual=component_preflight(component,max_step_um=.3)
    assert actual['occupied_cells']==expected['occupied_cells']
    assert actual['axis_cells']==expected['axis_cells']


@pytest.fixture(scope='module')
def fixture():
    scene=compile_local_access_candidate60();selected={k:[] for k in ('Q1','RSTAB','TAP')}
    for index,s in enumerate(scene['layout']['flattened_shapes']):
        name=s.get('instance_id')
        if name not in selected or (name=='Q1' and s['layer_id']!='gds:26:0') or (name=='TAP' and s['layer_id']!='gds:1:0'):continue
        selected[name].append(dict(layout_index=index,object_id=s['id'],layer_id=s['layer_id']))
    ownership=compile_parent_ownership(scene,prospective_descriptor(scene,selected,created_at=STAMP))
    inputs=physical_inputs(scene,ownership)
    reduction=bind_reductions(scene,ownership,mock_reduction(inputs['metal']),mock_reduction(inputs['bulk']))
    return scene,ownership,inputs,reduction


def test_full_unchanged_metal_and_distinct_external_bulk_faces(fixture):
    scene,ownership,inputs,reduction=fixture
    assert inputs['metal']['conductors']==scene['numerical_geometry']['conductors']
    names=[r['id'] for r in inputs['metal']['electrodes']]
    assert len(names)==24 and len(reduction['terminals'])==27
    assert {f'LOCAL_RETURN_{n}' for n in ('RF_IN','RF_OUT','VBIAS','VCC')}<=set(names)
    assert [r['id'] for r in inputs['bulk']['electrodes']]==['Q1_BN','RSTAB_BN','TAP_SUB']
    assert 'BN' not in reduction['terminals']
    for electrode in inputs['bulk']['electrodes']:
        assert all(_box_overlap_volume(body,electrode['boxes_um'][0])==0. for body in inputs['bulk']['conductors'])
    volume=lambda b:abs(sum(a[0]*c[1]-a[1]*c[0] for a,c in zip(b['outer_um'],b['outer_um'][1:]+b['outer_um'][:1])))/2*b['thickness_um']
    original=sum(volume(b) for b in scene['numerical_geometry']['background_volumes'] if b['conductivity_S_m']>0)
    excluded=sum(np.prod(np.array(e['boxes_um'][0])[3:]-e['boxes_um'][0][:3]) for e in inputs['bulk']['electrodes'])
    assert sum(volume(b) for b in inputs['bulk']['conductors'])==pytest.approx(original-excluded)


def test_native_deck_never_replaces_bulk_spreading_with_a_shared_node(fixture):
    scene,ownership,inputs,reduction=fixture;deck=compile_dc_deck(scene,reduction)
    assert 'VS_Q1_BN Q1_BN I_Q1_BN 0' in deck
    assert 'VS_RSTAB_BN RSTAB_BN I_RSTAB_BN 0' in deck
    assert 'VS_TAP_SUB TAP_SUB I_TAP_SUB 0' in deck
    assert 'VVCC VCC LOCAL_RETURN_VCC 1.2' in deck
    assert 'VVBIAS VBIAS LOCAL_RETURN_VBIAS 1.05' in deck
    assert 'RPORT1 RF_IN LOCAL_RETURN_RF_IN 50' in deck
    assert 'R=81.666666666666657' in deck or 'R=81.666666666666671' in deck
    assert len([line for line in deck.splitlines() if line.startswith('X')])==6
    assert reduction['physical_eligibility'] is False


@pytest.mark.parametrize('edit',['branch','bulk_node','sigma','proof','bulk_scope'])
def test_foreign_geometry_modified_branch_or_fake_qualification_cannot_bind(fixture,edit):
    scene,_,_,original=fixture;changed=deepcopy(original)
    if edit=='branch':changed['bulk']['dc_branches'][0]['value']*=2
    if edit=='bulk_node':changed['bulk']['terminals'][0]='BN'
    if edit=='sigma':changed['geometry_input']['bulk']['conductors'][0]['conductivity_S_m']=0.
    if edit=='proof':changed['physical_eligibility']=True
    if edit=='bulk_scope':changed['bulk']['coverage']={}
    with pytest.raises(ValueError):validate_reduction(scene,changed)


@pytest.mark.parametrize('nx',[8,10])
def test_native_current_limit_uses_actual_emitter_count_exactly_and_above(nx):
    scene=dict(partition=dict(devices=[dict(id='Q1',parameters=dict(Nx=nx))]))
    point=dict(terminal_voltages_V=dict(B=.85,C=1.,E=0.,BN=0.),
        terminal_currents_into_A=dict(C=.003*nx-1e-8),temperature_C=27.)
    assert native_operating_point(scene,{'Q1':point})[1]==[]
    point['terminal_currents_into_A']['C']=.003*nx
    assert native_operating_point(scene,{'Q1':point})[1]
    point['terminal_currents_into_A']['C']=.003*nx+1e-8
    assert native_operating_point(scene,{'Q1':point})[1]


def synthetic_native_point(scene,reduction):
    """Fabricated numerical admission fixture; never native physical evidence."""
    nodes={n:0. for n in reduction['terminals']}
    nodes.update(B=.85,C=1.,VCC=1.2,VBIAS=1.05,Q1_BN=.01,RSTAB_BN=.02,TAP_SUB=.03)
    devices={d['id']:dict(terminal_voltages_V={t:nodes[n] for t,n in d['terminals'].items()},
        terminal_currents_into_A={t:0. for t in d['terminals']},temperature_C=27.) for d in scene['partition']['devices']}
    devices['Q1']['terminal_currents_into_A'].update(C=.008,B=.00008,E=-.00808)
    ports={p['id']:p for p in scene['ports']}
    supplies={n:dict(positive_node=ports[n]['positive_node'],negative_node=ports[n]['negative_node'],
        voltage_V=nodes[ports[n]['positive_node']]-nodes[ports[n]['negative_node']],current_into_source_A=-.001)
        for n in ('VCC','VBIAS')}
    op,violations=native_operating_point(scene,devices)
    return dict(schema=SCHEMA,binding=candidate_binding(scene),candidate_id=scene['candidate_id'],
        parameters=deepcopy(scene['parameters']),bias=deepcopy(scene['bias']),geometry_input=deepcopy(reduction['geometry_input']),
        solver=dict(native_executed=True),node_voltages_V=nodes,devices=devices,supplies=supplies,
        total_supply_power_W=.00225,gauge_reference=dict(node='RETURN_PAD',voltage_V=0.,current_A=0.),
        operating_point=op,operating_point_violations=violations)


def test_new_linearization_preserves_three_distinct_actual_bulk_biases(fixture):
    scene,_,_,reduction=fixture;point=synthetic_native_point(scene,reduction)
    deck,regular=compile_linearization(scene,reduction,point,[58e9,60e9,62e9])
    assert regular and deck.count('\nac lin 3 ')==18
    assert 'VC_Q1_BN I_Q1_BN 0 DC 0.01' in deck
    assert 'VC_RSTAB_BN I_RSTAB_BN 0 DC 0.02' in deck
    assert 'VC_TAP_SUB I_TAP_SUB 0 DC 0.029999999999999999' in deck
    assert '\nRDC_' not in deck


@pytest.mark.parametrize('change',['missing_solver','KCL','voltage','model_limit','temperature','source_return','power','gauge'])
def test_new_native_admission_rejects_incoherent_point_before_dispatch(fixture,change):
    scene,_,_,reduction=fixture;point=synthetic_native_point(scene,reduction)
    if change=='missing_solver':point['solver']=None
    if change=='KCL':point['devices']['Q1']['terminal_currents_into_A']['BN']=.001
    if change=='voltage':point['devices']['Q1']['terminal_voltages_V']['BN']=0.
    if change=='model_limit':
        point['devices']['Q1']['terminal_currents_into_A'].update(C=.003*scene['partition']['devices'][0]['parameters']['Nx'],E=-.03008)
    if change=='temperature':point['devices']['Q1']['temperature_C']=126.
    if change=='source_return':point['supplies']['VCC']['negative_node']='RETURN_PAD'
    if change=='power':point['total_supply_power_W']=0.
    if change=='gauge':point['gauge_reference']['node']='Q1_BN'
    with pytest.raises(ValueError):validate_native_point(scene,reduction,point)
