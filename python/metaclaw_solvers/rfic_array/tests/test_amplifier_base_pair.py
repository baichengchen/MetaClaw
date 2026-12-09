"""Both real base routes and disjoint controls; all ten native roles preserved."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_two_stage_routes as routes
from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage_routes import fixture,native_fixture


def pair_fixture():
    scene,record,stack,rule=fixture();second=deepcopy(scene['flattened_shapes']);pins=deepcopy(record['terminals'])
    for shape in second:
        shape['id']='second_'+shape['id']
        for point in shape['outer_um']:point[1]+=20.
        for hole in shape.get('holes_um',[]):
            for point in hole:point[1]+=20.
    for pin in pins:
        pin['id']=pin['id'].replace('XS1','XS2');pin['device_id']=pin['device_id'].replace('XS1','XS2')
        pin['circuit_binding']['net']='S2_BASE';pin['anchor_um'][1]+=20.
        for point in pin['polygon_um']:point[1]+=20.
    scene['flattened_shapes']+=second;record['terminals']+=pins;record['reservation_bounds_um']=[0.,0.,20.,40.]
    return scene,record,stack,rule


def test_pair_production_planner_preserves_each_other_route_and_independent_gap():
    import pya
    scene,record,stack,rule=pair_fixture();before=deepcopy((scene,record))
    positive=routes.plan_base_pair(scene,record,stack,rule=rule)
    assert positive['status']=='screened_local_metal_only'
    for stage in (1,2):
        control=routes.plan_base_pair(scene,record,stack,rule=rule,open_stage=stage)
        assert control['status']=='screened_local_metal_only'
        assert control['routes'][2-stage]==positive['routes'][2-stage]
        assert control['routes'][stage-1]['path']==positive['routes'][stage-1]['path']
        old=pya.Region();new=pya.Region()
        for shape in positive['new_polygons']:old+=routes._region(shape,.005)
        for shape in control['new_polygons']:new+=routes._region(shape,.005)
        assert (new-old).is_empty() and not (old-new).is_empty()
        groups=routes._groups(routes._audit(dict(scene,flattened_shapes=scene['flattened_shapes']+control['new_polygons']),record,stack))
        for number in (1,2):
            a,b=[p['id'] for p in routes.endpoints(record,number)]
            assert (groups[a]==groups[b])==(number!=stage)
    assert (scene,record)==before
    assert len({s['id'] for s in positive['new_polygons']})==len(positive['new_polygons'])


def pair_native():
    original,_,part=native_fixture()
    for index,(identity,roles) in enumerate([('XS2_R1',['rhigh_1','rhigh_2','rhigh_sub']),('XS2_npn13G3',['C','B','E','S'])],2):
        original['saved_inventory']['devices'][index]['terminals']=[dict(role=r,net_id=f'n{index}_{r}') for r in roles]
        original['assessment']['occurrence_matches'][index]['source_occurrence_id']=identity
    ids=['pa_ch_00.XS2_R1.MINUS0','pa_ch_00.XS2_npn13G3.B']
    for identity,net in zip(ids,['n2_rhigh_2','n3_B']):original['pin_observations'][identity]=dict(full_pin_net_ids=[net])
    parts=[part,dict(stage=2,terminal_ids=ids,conductor_open=False)]
    return original,dict(schema=routes.PAIR_SCHEMA,stage=[1,2],conductor_open=[False,False],terminal_ids=part['terminal_ids']+ids,routes=parts)


@pytest.mark.parametrize('gap',[None,1,2])
def test_native_exact_both_stage_unions_or_one_gap_preserve_all_remaining_roles(gap):
    original,plan=pair_native();current=deepcopy(original)
    for stage in (1,2):
        part=plan['routes'][stage-1];part['conductor_open']=stage==gap;plan['conductor_open'][stage-1]=stage==gap
        if stage!=gap:
            a,b=part['terminal_ids'];net=current['pin_observations'][a]['full_pin_net_ids'][0]
            current['pin_observations'][b]['full_pin_net_ids']=[net]
            device=current['saved_inventory']['devices'][1 if stage==1 else 3]
            next(t for t in device['terminals'] if t['role']=='B')['net_id']=net
    result=routes.assess_native(original,current,plan)
    assert result['expected_topology_observed'] and result['base_pairs_same_saved_net']==[gap!=1,gap!=2]
    # Additional merge across the two base nets is forbidden, even in positive.
    a,b=plan['routes'][0]['terminal_ids'][0],plan['routes'][1]['terminal_ids'][0]
    current['pin_observations'][b]['full_pin_net_ids']=current['pin_observations'][a]['full_pin_net_ids']
    assert not routes.assess_native(original,current,plan)['expected_topology_observed']


def test_actual_two_stage_source_pair_has_no_partial_native_admission():
    repo=Path(__file__).resolve().parents[4];task=Path((repo/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    original=task/'pa-two-stage-layout-01';scene=json.loads((original/'scene.json').read_text());record=json.loads((original/'physical.json').read_text())
    pdk=repo/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    actual=routes.plan_base_pair(scene,record,routes.process_stack.manifest(pdk),rule=routes.phase_return_join.rules(pdk))
    assert actual['stage']==[1,2] and actual['terminal_ids']==[p['id'] for stage in (1,2) for p in routes.endpoints(record,stage)]
    assert actual['private_bounds_um']==pytest.approx([0.,0.,300.,150.],rel=0,abs=1e-9)
    if actual['status']=='blocked':assert actual['diagnostics'] and not actual['new_polygons']
    else:assert len(actual['routes'])==2 and all(p['status']=='screened_local_metal_only' for p in actual['routes'])


def test_emitter_consumer_preserves_both_declared_base_routes_without_extra_waivers():
    from metaclaw_solvers.rfic_array import amplifier_emitter_access as emitter
    from metaclaw_solvers.rfic_array.tests.test_amplifier_emitter_access import native_fixture as emitter_fixture
    before,plan=pair_native();_,template,record=emitter_fixture()
    before['pin_observations']['pa_ch_00.XS1_npn13G3.E']={'full_pin_net_ids':['n1_E']}
    current=deepcopy(before);current['landing_observation']=deepcopy(template['landing_observation'])
    for stage,index in ((1,1),(2,3)):
        a,b=plan['routes'][stage-1]['terminal_ids'];net=current['pin_observations'][a]['full_pin_net_ids'][0]
        current['pin_observations'][b]['full_pin_net_ids']=[net]
        next(t for t in current['saved_inventory']['devices'][index]['terminals'] if t['role']=='B')['net_id']=net
    record['prior_base_route']=dict(schema=routes.PAIR_SCHEMA,version=routes.PAIR_VERSION,stage=[1,2],conductor_open=[False,False],plan=plan)
    assert emitter.assess_native(before,current,record)['expected_topology_observed']
    record['prior_base_route']['conductor_open'][1]=True
    assert not emitter.assess_native(before,current,record)['expected_topology_observed']
    record['prior_base_route']=None
    assert not emitter.assess_native(before,current,record)['expected_topology_observed']

