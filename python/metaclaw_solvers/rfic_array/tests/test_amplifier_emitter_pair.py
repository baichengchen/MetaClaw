"""Cumulative finite emitter faces; independent gaps and full native partition."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_emitter_access as subject
from metaclaw_solvers.rfic_array.tests.test_amplifier_emitter_access import fixture,union
from metaclaw_solvers.rfic_array.tests.test_amplifier_base_pair import pair_native


def geometry():
    scene,record,stack,rule=fixture();s2,r2,_,_=fixture(2)
    for row in s2['flattened_shapes']:
        row['id']='stage2_'+row['id']
        for p in row['outer_um']:p[1]+=10.
    for pin in r2['terminals']:
        for p in pin['polygon_um']:p[1]+=10.
        pin['anchor_um'][1]+=10.
    scene['flattened_shapes']+=s2['flattened_shapes'];record['terminals']+=r2['terminals'];record['reservation_size_dbu']=[4000,6000]
    return scene,record,stack,rule


@pytest.mark.parametrize('gap',[None,1,2])
def test_cumulative_pair_is_exact_source_metal_with_one_independent_gap(gap):
    scene,record,stack,rule=geometry();before=deepcopy((scene,record))
    positive=subject.plan_pair(scene,record,stack,rule=rule)
    value=subject.plan_pair(scene,record,stack,rule=rule,open_stage=gap)
    assert value['status']==positive['status']=='screened_local_emitter_access'
    assert (scene,record)==before and [p['stage'] for p in value['parts']]==[1,2]
    assert len({p['id'] for p in value['new_polygons']})==len(value['new_polygons'])
    assert (union(value['new_polygons'])-union(positive['new_polygons'])).is_empty()
    for stage in (1,2):
        part=value['parts'][stage-1];original=positive['parts'][stage-1]
        assert part['landing']==original['landing'] and part['source_terminal']==record['terminals'][stage-1]
        assert part['conductor_open'] is (stage==gap)
        if stage!=gap:assert part==original
    if gap is not None:
        removed=union(positive['new_polygons'])-union(value['new_polygons'])
        assert not removed.is_empty() and (removed&union(scene['flattened_shapes'])).is_empty()
    audit=subject.base._audit(dict(scene,flattened_shapes=scene['flattened_shapes']+value['new_polygons']),
        dict(record,terminals=record['terminals']+[p['landing'] for p in value['parts']]),stack)
    groups=subject.base._groups(audit)
    for part in value['parts']:
        assert (groups[part['source_terminal']['id']]==groups[part['landing']['id']])==(part['stage']!=gap)
    assert groups[value['parts'][0]['landing']['id']]!=groups[value['parts'][1]['landing']['id']]


def test_blocked_second_stage_never_admits_partial_pair():
    from metaclaw_solvers.rfic_array.tests.test_process_routing import rectangle
    scene,record,stack,rule=geometry()
    for name,box in [('left',(4.8,14.8,4.995,17.2)),('right',(11.005,14.8,11.2,17.2)),
                     ('bottom',(4.8,14.8,11.2,14.995)),('top',(4.8,17.,11.2,17.2))]:
        scene['flattened_shapes'].append(rectangle(name,19,*box))
    result=subject.plan_pair(scene,record,stack,rule=rule)
    assert result['status']=='blocked' and result['new_polygons']==[] and result['parts']==[]
    assert result['diagnostics'][0]['stage']==2


def native(gap=None):
    before,base_plan=pair_native()
    for stage,index in ((1,1),(2,3)):
        before['pin_observations'][f'pa_ch_00.XS{stage}_npn13G3.E']={'full_pin_net_ids':[f'n{index}_E']}
    scene,source,stack,rule=geometry();planned=subject.plan_pair(scene,source,stack,rule=rule,open_stage=gap)
    prior=dict(schema=subject.base.PAIR_SCHEMA,version=subject.base.PAIR_VERSION,stage=[1,2],conductor_open=[False,False],plan=base_plan)
    record=dict(schema=subject.PAIR_SCHEMA,version=subject.PAIR_VERSION,plan=planned,prior_base_route=prior)
    current=deepcopy(before);current['request_binding']={'request_id':'fresh_pair'};current['landing_observations']={}
    for stage,index in ((1,1),(2,3)):
        a,b=base_plan['routes'][stage-1]['terminal_ids'];net=current['pin_observations'][a]['full_pin_net_ids'][0]
        current['pin_observations'][b]['full_pin_net_ids']=[net]
        next(p for p in current['saved_inventory']['devices'][index]['terminals'] if p['role']=='B')['net_id']=net
        current['landing_observations'][str(stage)]=dict(source_terminal=deepcopy(planned['parts'][stage-1]['landing']),
            support_status='OBSERVED',full_pin_net_ids=[f'independent_s{stage}' if gap==stage else f'n{index}_E'])
    return before,current,record


def base_variant(record,finite_access):
    """Synthetic prior declaration; real source admission still replays GDS."""
    prior=record['prior_base_route']
    if finite_access:
        prior['version']=subject.base.PAIR_ACCESS_VERSION
        for part in prior['plan']['routes']:
            part.update(version=subject.base.ACCESS_VERSION,path={'access_policy':'finite_full_width_source_island_overlap_v2'})
    return record


@pytest.mark.parametrize('finite_access',[False,True])
@pytest.mark.parametrize('gap',[None,1,2])
def test_native_pair_carries_both_base_unions_and_separate_emitter_controls(gap,finite_access):
    before,current,record=native(gap);base_variant(record,finite_access);result=subject.assess_native(before,current,record)
    assert result['expected_topology_observed'] and result['device_count']==10
    assert [r['emitter_landing_same_saved_net'] for r in result['stages']]==[gap!=1,gap!=2]
    assert all(result[k] is False for k in ('external_return_connected','body_access_qualified','full_lvs','physical_qualified','rf_qualified','adopted'))
    assert result['extracted_resistance_ohm'] is result['extracted_inductance_H'] is None


@pytest.mark.parametrize('fault',['unknown_version','wrong_child','missing_access_policy','gap','endpoint','body','lost_base2'])
def test_finite_base_access_never_waives_emitter_native_partition(fault):
    before,current,record=native();base_variant(record,True);prior=record['prior_base_route']
    assert subject.assess_native(before,current,record)['expected_topology_observed']
    if fault=='unknown_version':prior['version']='unreviewed-v3'
    elif fault=='wrong_child':prior['plan']['routes'][1]['version']=subject.base.VERSION
    elif fault=='missing_access_policy':prior['plan']['routes'][0]['path'].pop('access_policy')
    elif fault=='gap':prior['conductor_open'][1]=True
    elif fault=='endpoint':prior['plan']['routes'][0]['terminal_ids'][0]='foreign_pin'
    elif fault=='body':current['saved_inventory']['devices'][3]['terminals'][-1]['net_id']='n1_E'
    else:next(p for p in current['saved_inventory']['devices'][3]['terminals'] if p['role']=='B')['net_id']='n3_B'
    assert not subject.assess_native(before,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['missing_s2','wrong_face','unknown_s1','joined_emitters','body','parameters','lost_role','count','lost_base2','extra_face','foreign_gap'])
def test_missing_or_changed_native_support_fails_full_pair(mutation):
    before,current,record=native(2 if mutation=='foreign_gap' else None)
    if mutation=='missing_s2':current['landing_observations'].pop('2')
    elif mutation=='wrong_face':current['landing_observations']['2']['source_terminal']['polygon_um'][0][0]+=.005
    elif mutation=='unknown_s1':current['landing_observations']['1']['full_pin_net_ids']=[]
    elif mutation=='joined_emitters':current['landing_observations']['2']['full_pin_net_ids']=['n1_E']
    elif mutation=='body':current['saved_inventory']['devices'][3]['terminals'][-1]['net_id']='n1_E'
    elif mutation=='parameters':current['saved_inventory']['devices'][3]['parameters'][0]['value']=42.
    elif mutation=='lost_role':current['saved_inventory']['devices'][3]['terminals'].pop()
    elif mutation=='count':current['saved_inventory']['devices'].pop()
    elif mutation=='lost_base2':next(p for p in current['saved_inventory']['devices'][3]['terminals'] if p['role']=='B')['net_id']='n3_B'
    elif mutation=='extra_face':current['landing_observations']['3']=deepcopy(current['landing_observations']['2'])
    else:current['landing_observations']['2']['full_pin_net_ids']=['n1_E']
    result=subject.assess_native(before,current,record)
    assert not result['expected_topology_observed'] and result['diagnostics']


@pytest.mark.parametrize('gap',[1,2])
def test_cut_cumulative_source_is_not_a_downstream_positive_parent(gap):
    _,_,record=native(gap)
    with pytest.raises(ValueError,match='positive'):subject.access_plans(record,positive_only=True)


def test_actual_base_pair_then_both_emitter_plans_have_no_partial_acceptance():
    repo=Path(__file__).resolve().parents[4];task=Path((repo/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    original=task/'pa-two-stage-layout-01';scene=json.loads((original/'scene.json').read_text());record=json.loads((original/'physical.json').read_text())
    pdk=repo/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    stack=subject.base.process_stack.manifest(pdk)
    base_plan=subject.base.plan_base_pair(scene,record,stack,rule=subject.base.phase_return_join.rules(pdk),finite_access=True,source_rule_spacing=True)
    assert base_plan['version']==subject.base.PAIR_SPACING_VERSION
    assert base_plan['status']=='screened_local_metal_only',base_plan['diagnostics']
    scene['flattened_shapes']+=deepcopy(base_plan['new_polygons'])
    value=subject.plan_pair(scene,record,stack,rule=subject.process_repair.gate_metal2_rules(pdk))
    if value['status']=='blocked':assert value['diagnostics'] and not value['parts'] and not value['new_polygons']
    else:assert [p['stage'] for p in value['parts']]==[1,2]
    assert not value['physical_qualified'] and not value['external_return_connected']


@pytest.mark.parametrize('fault',[None,'spacing_policy','child_version','access_policy','gap','body','lost_base2'])
def test_explicit_v3_base_prior_preserves_emitter_consumer_gates(fault):
    before,current,record=native();base_variant(record,True);prior=record['prior_base_route']
    prior['version']=subject.base.PAIR_SPACING_VERSION
    for part in prior['plan']['routes']:
        part['version']=subject.base.SPACING_VERSION
        part['rule']={'spacing_policy':{'id':subject.base.SPACING_POLICY}}
        part['path']['endpoint_union_screen']='complete_island_plus_access_tile_width_and_notch'
    assert subject.assess_native(before,current,record)['expected_topology_observed']
    if fault=='spacing_policy':prior['plan']['routes'][0]['rule']['spacing_policy']['id']='unreviewed'
    elif fault=='child_version':prior['plan']['routes'][1]['version']=subject.base.ACCESS_VERSION
    elif fault=='access_policy':prior['plan']['routes'][0]['path']['access_policy']='waived'
    elif fault=='gap':prior['conductor_open'][1]=True
    elif fault=='body':current['saved_inventory']['devices'][3]['terminals'][-1]['net_id']='n1_E'
    elif fault=='lost_base2':next(p for p in current['saved_inventory']['devices'][3]['terminals'] if p['role']=='B')['net_id']='n3_B'
    result=subject.assess_native(before,current,record)
    assert result['expected_topology_observed'] is (fault is None)
    assert result['physical_qualified'] is False and result['rf_qualified'] is False


def test_reopened_cumulative_masks_preserve_exact_primitive_occurrences(tmp_path):
    import pya
    scene,record,stack,rule=geometry();planned=subject.plan_pair(scene,record,stack,rule=rule)
    layout=pya.Layout();layout.dbu=.005;top=layout.create_cell(subject.base.source.TOP)
    for i,row in enumerate(scene['flattened_shapes']):
        cell=layout.create_cell(f'emitter_source_{i}');cell.shapes(layout.layer(10,0)).insert(subject.process_routing._polygon(row['outer_um'],[],layout.dbu))
        cell.shapes(layout.layer(10,25)).insert(pya.Text(f'original_{i}',pya.Trans()))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    old=tmp_path/'original.gds';new=tmp_path/'pair.gds';layout.write(str(old))
    added=layout.create_cell(subject.CELL)
    for row in planned['new_polygons']:added.shapes(layout.layer(10,0)).insert(subject.process_routing._polygon(row['outer_um'],row['holes_um'],layout.dbu))
    top.insert(pya.CellInstArray(added.cell_index(),pya.Trans()));layout.write(str(new))
    subject._verify_gds(old,new,{'plan':planned})
    layout.cell('emitter_source_1').shapes(layout.layer(10,25)).insert(pya.Text('changed annotation',pya.Trans()));layout.write(str(new))
    with pytest.raises(ValueError):subject._verify_gds(old,new,{'plan':planned})


@pytest.mark.parametrize('finite_access',[False,True])
@pytest.mark.parametrize('mutation',[None,'missing_s2','wrong_s2','unknown_s1','control_parent','body_merge','unknown_base_version','wrong_base_child','missing_access_policy'])
def test_selected_eleven_device_matching_keeps_both_emitter_faces(mutation,finite_access):
    from metaclaw_solvers.rfic_array import amplifier_matching_layout as matching
    from metaclaw_solvers.rfic_array.tests.test_amplifier_matching_layout import native_fixture
    old,new,record=native_fixture(False);pair_old,pair_new,pair=native();base_variant(pair,finite_access)
    for target,source in ((old,pair_old),(new,pair_new)):
        for index in range(4):
            target['saved_inventory']['devices'][index]=deepcopy(source['saved_inventory']['devices'][index])
            target['assessment']['occurrence_matches'][index]=deepcopy(source['assessment']['occurrence_matches'][index])
        target['pin_observations'].update(deepcopy(source['pin_observations']))
        target['pin_observations'][matching.assembly.COLLECTOR]={'full_pin_net_ids':['n3_C']}
    new['saved_inventory']['devices'][-1]['terminals'][0]['net_id']='n3_C'
    new['pin_observations'][matching.assembly.PLUS]={'full_pin_net_ids':['n3_C']}
    new['prior_emitter_landings']=deepcopy(pair_new['landing_observations']);record['prior_routes']=pair
    if mutation=='missing_s2':new['prior_emitter_landings'].pop('2')
    elif mutation=='wrong_s2':new['prior_emitter_landings']['2']['full_pin_net_ids']=['n1_E']
    elif mutation=='unknown_s1':new['prior_emitter_landings']['1']['support_status']='UNKNOWN'
    elif mutation=='control_parent':
        pair['plan']['open_stage']=2;pair['plan']['conductor_open']=True;pair['plan']['parts'][1]['conductor_open']=True
    elif mutation=='body_merge':new['saved_inventory']['devices'][3]['terminals'][-1]['net_id']='n1_E'
    elif mutation=='unknown_base_version':pair['prior_base_route']['version']='unreviewed-v3'
    elif mutation in ('wrong_base_child','missing_access_policy'):
        base_variant(pair,True)
        part=pair['prior_base_route']['plan']['routes'][0]
        if mutation=='wrong_base_child':part['version']=subject.base.VERSION
        else:part['path'].pop('access_policy')
    result=matching.assess_native(old,new,record)
    assert result['expected_topology_observed'] is (mutation is None)
    assert not result['physical_qualified'] and not result['rf_qualified']


def test_pair_native_producer_real_signature_and_two_frozen_faces(tmp_path,monkeypatch):
    from unittest.mock import create_autospec
    from metaclaw_core import yaml_io
    _,_,record=native();record.update(status='screened_local_emitter_access',artifact_id='actual_pair',source_binding={'design_revision_id':'rev8'})
    class Witness:
        checks=0
        def current(self):self.checks+=1
    witness=Witness();source=tmp_path/'source';source.mkdir();out=tmp_path/'native';out.mkdir()
    profile={'profile_id':'baseline_profile'};original={'actual':'source'}
    monkeypatch.setattr(subject,'_verify_inputs',lambda root:(record,original,{'positive':{}},witness))
    monkeypatch.setattr(subject,'_baseline_profile',lambda rows:deepcopy(profile))
    monkeypatch.setattr(subject.base,'_destination',lambda root,witness:root)
    monkeypatch.setattr(subject.base.reader,'context',lambda original:{'source':'context'})
    monkeypatch.setattr(subject.base.reader,'expected',lambda original:{'actual_ten_devices':'oracle'})
    producer=create_autospec(subject.base.extraction_request.prepare,return_value={'request_id':'fresh'})
    monkeypatch.setattr(subject.base.extraction_request,'prepare',producer)
    assert subject.prepare_native(source,out,profile=profile)=={'request_id':'fresh'}
    producer.assert_called_once_with('emitter-access.gds','intended.sp',input_root=source.resolve(),top_cell=subject.base.source.TOP,
        profile=profile,destination=out,context=subject._context(record,original),source_binding=record['source_binding'],
        geometry_artifact_id='actual_pair',component_id='pa_ch_00',required_families=subject.base.reader.FAMILIES)
    expected=yaml_io.read_yaml(out/'source-expectation.yaml')
    assert expected['external_landings']==[p['landing'] for p in record['plan']['parts']] and len(expected['external_landings'])==2
    assert witness.checks==1
