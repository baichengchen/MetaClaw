"""Independent process-bound geometry and saved-readback boundary regressions.

Synthetic specimens are deliberately independent of a campaign directory.
They do not constitute a native extraction or physical RF result.
"""
from copy import deepcopy
from pathlib import Path
import pytest

from metaclaw_solvers.rfic_array import amplifier_bias_routes as subject


def process():
    return Path(__file__).resolve().parents[4]/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def rect(name,owner,mask,box,dbu=.005):
    import pya
    region=pya.Region(pya.Box(*[round(v/dbu) for v in box]))
    return [dict(row,instance_id=owner) for row in subject._shape(name,mask,region,dbu)]


def specimen():
    """Real-rule test geometry: narrow old collector, finite coil port/core."""
    from metaclaw_solvers.rfic_array.tests.test_amplifier_bias_feed_matching import fixture
    _,_,_,parent=fixture(); rule=subject.rules(process()); dbu=.005
    lower=rect('old.collector',subject.assembly.CELL,rule['masks']['TopMetal1'],[10.,19.18,20.82,20.82])
    prior=rect('old.via',subject.assembly.CELL,rule['masks']['TopVia1'],[19.79,19.79,20.21,20.21])
    prior[0]['id']='output_stack.TopVia1.0'
    winding=rect('coil.stem',subject.COIL,rule['masks']['TopMetal2'],[59.,19.,61.,31.])
    winding+=rect('coil.top',subject.COIL,rule['masks']['TopMetal2'],[49.,29.,61.,31.])
    core=rect('coil.core',subject.COIL,'gds:27:0',[48.,19.,61.,32.])
    pin=dict(id=subject.LB,device_id='pa_ch_00.LS2_L8',terminal='LB',layer='TopMetal2',datatype=2,
             polygon_um=[[59.,19.],[61.,19.],[61.,21.],[59.,21.]],holes_um=[],anchor_um=[60.,20.],
             circuit_binding={'net':'S2_COLLECTOR','pin':'LB'})
    parent.update(dbu_um=dbu,reservation_size_dbu=[16000,10000],terminals=[pin],marker_authority={'layer':[27,0]})
    parent['parent_source']['record']['plan'].update(stack_center_um=[20.,20.],new_polygons=deepcopy(lower+prior))
    return parent,lower+prior+winding+core,rule


def test_topvia2_enlarges_retained_narrow_collector_and_has_exact_cut():
    import pya
    parent,shapes,rule=specimen(); dbu=parent['dbu_um']
    value=subject.landing([20.,20.],rule,dbu)
    assert value['TopMetal1'].bbox().width()*dbu==pytest.approx(1.9,rel=0,abs=1e-12)
    assert value['TopVia2'].bbox().width()*dbu==pytest.approx(.9,rel=0,abs=1e-12)
    assert value['TopMetal2'].bbox().width()*dbu==pytest.approx(2.,rel=0,abs=1e-12)
    lower,_,_,_,cuts=subject._parts(shapes,parent['terminals'][0],parent,rule,dbu)
    assert not subject._screen_landing(value,shapes,lower=lower,old_cuts=cuts,rule=rule,dbu=dbu,bounds=parent['reservation_size_dbu'],marker_mask='gds:27:0')
    value['TopMetal1']=pya.Region(pya.Box(3836,3836,4164,4164))
    errors=subject._screen_landing(value,shapes,lower=lower,old_cuts=cuts,rule=rule,dbu=dbu,bounds=parent['reservation_size_dbu'],marker_mask='gds:27:0')
    assert 'TOPVIA2_LOWER_ENCLOSURE' in errors


@pytest.mark.parametrize('case',subject.CASES)
def test_three_causal_cases_preserve_sources_and_do_not_short_the_spiral(case):
    import pya
    parent,shapes,rule=specimen(); before=deepcopy((parent,shapes,rule))
    result=subject.plan(parent,shapes,rule=rule,case=case)
    assert result['status']=='screened_bias_collector_access',result
    assert (parent,shapes,rule)==before
    assert result['source_terminal']==parent['terminals'][0]
    vias=[s for s in result['new_polygons'] if s['layer_id']==rule['masks']['TopVia2']]
    assert len(vias)==(case!='missing_topvia2')
    wires=subject._union([s for s in result['new_polygons'] if s['id'].startswith('bias2.wire.')],.005)
    _,coil,face,marker,_=subject._parts(shapes,parent['terminals'][0],parent,rule,.005)
    assert (wires&(coil-face)).is_empty()
    assert (wires&(marker-face)).is_empty()
    assert wires.count()==(2 if case=='wire_gap' else 1)
    assert len(result['native_queries'])==(3 if case=='wire_gap' else 2)
    if case=='wire_gap':
        gap=subject._union(result['control_polygon'],.005)
        assert (gap&subject._union(shapes,.005)).is_empty()
        assert {q['expected_endpoint'] for q in result['native_queries']}=={subject.COLLECTOR,subject.LB}
    assert result['physical_qualified'] is result['rf_qualified'] is result['external_supply_connected'] is False


@pytest.mark.parametrize('layer',['TopMetal1','TopMetal1_filler','TopMetal2','TopMetal2_filler','TopVia2','TopVia1','Vmim','Cont'])
def test_foreign_landing_masks_never_receive_same_net_waivers(layer):
    parent,shapes,rule=specimen()
    extra=rect('foreign','other_device',rule['masks'][layer],[19.8,19.8,20.2,20.2])
    extra[0]['net']='S2_COLLECTOR'
    result=subject.plan(parent,shapes+extra,rule=rule)
    assert result['status']=='blocked' and result['diagnostics'] and not result['new_polygons']


@pytest.mark.parametrize('kind',['metal','filler','cut','recognition_core'])
def test_complete_foreign_barrier_blocks_routing(kind):
    parent,shapes,rule=specimen()
    mask={'metal':rule['masks']['TopMetal2'],'filler':rule['masks']['TopMetal2_filler'],
          'cut':rule['masks']['Vmim'],'recognition_core':'gds:27:0'}[kind]
    shapes+=rect('barrier','foreign',mask,[38.,0.,42.,50.])
    result=subject.plan(parent,shapes,rule=rule)
    assert result['status']=='blocked' and not result['new_polygons']


@pytest.mark.parametrize('mutation',['pin_hole','pin_thin','pin_outside','duplicate_id','wrong_stage','wrong_layer','wrong_pin_purpose','missing_collector','missing_marker','marker_control'])
def test_exact_source_pins_holes_and_ancestry_are_required(mutation):
    parent,shapes,rule=specimen(); pin=parent['terminals'][0]
    if mutation=='pin_hole':pin['holes_um']=[[[59.5,19.5],[60.5,19.5],[60.5,20.5],[59.5,20.5]]]
    elif mutation=='pin_thin':pin['polygon_um']=[[59.,19.],[60.99,19.],[60.99,21.],[59.,21.]]
    elif mutation=='pin_outside':pin['polygon_um']=[[58.,19.],[61.,19.],[61.,21.],[58.,21.]]
    elif mutation=='duplicate_id':shapes.append(deepcopy(shapes[0]))
    elif mutation=='wrong_stage':pin['id']='pa_ch_00.LS1_L8.LB'
    elif mutation=='wrong_layer':pin['layer']='TopMetal1'
    elif mutation=='wrong_pin_purpose':pin['datatype']=0
    elif mutation=='missing_collector':shapes=[s for s in shapes if s['instance_id']!=subject.assembly.CELL]
    elif mutation=='missing_marker':shapes=[s for s in shapes if s['layer_id']!='gds:27:0']
    elif mutation=='marker_control':parent['omitted_marker_stage']=1
    try: result=subject.plan(parent,shapes,rule=rule)
    except ValueError:return
    assert result['status']=='blocked' and not result['new_polygons']


def test_injected_shortcut_cannot_cross_coil_core_or_other_original_winding(monkeypatch):
    parent,shapes,rule=specimen()
    monkeypatch.setattr(subject.base.process_repair,'plan_metal2_path',lambda *a,**k:
                        dict(status='proposed',centerline_um=[[20.,20.],[60.,20.]]))
    result=subject.plan(parent,shapes,rule=rule)
    assert result['status']=='blocked'
    assert any('FOREIGN_ROUTE_CONTACT' in row['diagnostics'] for row in result['attempts'])


def native_specimen(case='positive'):
    from metaclaw_solvers.rfic_array.tests.test_amplifier_bias_feed_matching import fixture
    _,_,before,_=fixture(); current=deepcopy(before)
    oldnet=before['pin_observations'][subject.LB]['full_pin_net_ids'][0]
    target=before['pin_observations'][subject.COLLECTOR]['full_pin_net_ids'][0]
    if case=='positive':
        for device in current['saved_inventory']['devices']:
            for terminal in device['terminals']:
                if terminal['net_id']==oldnet:terminal['net_id']=target
        for pin in current['pin_observations'].values():
            pin['full_pin_net_ids']=[target if n==oldnet else n for n in pin['full_pin_net_ids']]
    queries=[dict(id='lower',symbol='topmetal1_con',expected_endpoint=subject.COLLECTOR,outer_um=[[0.,0.],[2.,0.],[2.,2.],[0.,2.]],holes_um=[]),
             dict(id='upper',symbol='topmetal2_con',expected_endpoint=subject.LB,outer_um=[[3.,0.],[5.,0.],[5.,2.],[3.,2.]],holes_um=[])]
    if case=='wire_gap':queries.append(dict(queries[0],id='upper_collector',symbol='topmetal2_con'))
    record=dict(case=case,plan={'native_queries':queries})
    current['route_observations']=[dict(query=deepcopy(q),support=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',
        net_ids=deepcopy(current['pin_observations'][q['expected_endpoint']]['full_pin_net_ids']))) for q in queries]
    return before,current,record


@pytest.mark.parametrize('case',subject.CASES)
def test_independent_saved_partitions_distinguish_each_same_thirteen_device_control(case):
    before,current,record=native_specimen(case); retained=deepcopy((before,current,record))
    result=subject.assess_native(before,current,record)
    assert result['expected_topology_observed'],result
    assert result['device_count']==13 and result['stage2_collector_LB_connected']==(case=='positive')
    assert (before,current,record)==retained
    assert all(result[k] is False for k in ('physical_qualified','rf_qualified','adopted','full_lvs','body_access_qualified','external_supply_connected','external_return_connected'))
    assert result['extracted_spiral_impedance'] is None
    record['case']='wire_gap' if case=='positive' else 'positive'
    assert not subject.assess_native(before,current,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['lost_device','changed_dimension','changed_body','other_coil','short_LA','unknown_pin','unknown_conductor',
    'wrong_query','missing_query','point_only','wrong_wire_net','lost_output','lost_emitter','changed_output_face'])
def test_native_counts_and_labels_do_not_replace_complete_connectivity(mutation):
    before,current,record=native_specimen()
    if mutation=='lost_device':current['saved_inventory']['devices'].pop()
    elif mutation=='changed_dimension':current['saved_inventory']['devices'][-1]['parameters'][0]['value']=99.
    elif mutation=='changed_body':current['saved_inventory']['devices'][-1]['terminals'][-1]['net_id']=current['pin_observations'][subject.COLLECTOR]['full_pin_net_ids'][0]
    elif mutation=='other_coil':current['saved_inventory']['devices'][-2]['terminals'][0]['net_id']=current['pin_observations'][subject.LB]['full_pin_net_ids'][0]
    elif mutation=='short_LA':
        net=current['pin_observations'][subject.LB]['full_pin_net_ids'][0]
        current['saved_inventory']['devices'][-1]['terminals'][0]['net_id']=net
        current['pin_observations']['pa_ch_00.LS2_L8.LA']['full_pin_net_ids']=[net]
    elif mutation=='unknown_pin':current['pin_observations'][subject.LB]['full_pin_net_ids']=[]
    elif mutation=='unknown_conductor':current['unavailable_conductor_symbols']=['topmetal2_con']
    elif mutation=='wrong_query':current['route_observations'][0]['query']['symbol']='ind_pin'
    elif mutation=='missing_query':current['route_observations'].pop()
    elif mutation=='point_only':current['route_observations'][0]['support']['status']='STRICT_INTERIOR_ONE_NATIVE_NET'
    elif mutation=='wrong_wire_net':current['route_observations'][1]['support']['net_ids']=['unrelated']
    elif mutation=='lost_output':current['output_observation']['full_pin_net_ids']=[]
    elif mutation=='lost_emitter':current['prior_emitter_landings']['1']['full_pin_net_ids']=[]
    elif mutation=='changed_output_face':current['output_observation']['source_terminal']['id']='wrong'
    result=subject.assess_native(before,current,record)
    assert not result['expected_topology_observed'] and result['diagnostics']


def test_whole_external_metal_query_rejects_one_dbu_hole_and_missing_layer():
    query=dict(id='external',symbol='topmetal2_con',expected_endpoint=subject.LB,
               outer_um=[[0.,0.],[2.,0.],[2.,2.],[0.,2.]],holes_um=[])
    row=dict(net_id='actual',native_layer_symbol='topmetal2_con',coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001,
             polygons=[dict(outer_dbu=[[0,0],[2000,0],[2000,2000],[0,2000]],holes_dbu=[])])
    args=dict(source_dbu_um=.005,native_dbu_um=.001)
    assert subject.observe_route({'native_queries':[query]},[row],**args)[0]['support']['status']=='FULL_POLYGON_SINGLE_NATIVE_NET'
    row['polygons'][0]['holes_dbu']=[[[999,999],[1000,999],[1000,1000],[999,1000]]]
    assert subject.observe_route({'native_queries':[query]},[row],**args)[0]['support']['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'
    row['native_layer_symbol']='ind_pin'
    assert subject.observe_route({'native_queries':[query]},[row],**args)[0]['support']['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'


def admission_specimen(tmp_path,monkeypatch):
    from metaclaw_core import yaml_io
    from metaclaw_solvers.rfic_array import process_rule_check
    from metaclaw_solvers.rfic_array.amplifier_two_stage_physical import _Witness
    parent,_,_=specimen(); source=tmp_path/'positive'; source.mkdir(); (source/'original.txt').write_text('AAAA')
    # This source/admission specimen supplements the independent geometry
    # fixture with the placement record retained by the real source producer.
    # Coordinates below are synthetic fixture data, not process authority.
    parent['placement']=dict(status='placed_unrouted_bias_feeds',placements={
        'LS1_L8':dict(rotation_deg=0,mirror=False,translation_dbu=[1000,2000]),
        'LS2_L8':dict(rotation_deg=0,mirror=False,translation_dbu=[3000,2000])})
    readback=tmp_path/'readback'; readback.mkdir(); calls=[]; reports={}; profile={'id':'independent_profile'}
    def verify(path):
        assert Path(path)==source
        witness=_Witness(); witness.tree(source)
        return deepcopy(parent),{}, {},witness
    monkeypatch.setattr(subject.bias,'_verify_inputs',verify)
    summaries=[]
    for case,stage in [('positive',None),('missing_marker_stage1',1),('missing_marker_stage2',2)]:
        candidate=source if stage is None else tmp_path/case
        if candidate!=source:candidate.mkdir()
        native=tmp_path/('native_'+case); native.mkdir()
        yaml_io.write_yaml(native/'extraction-plan.yaml',{'profile':profile})
        record=deepcopy(parent); record['omitted_marker_stage']=stage; record['artifact_id']=case
        if stage is None: parent['artifact_id']=case
        record['expected_recognized_device_count']=13-(stage is not None)
        summary=dict(expected_recognition_observed=True,device_count=13-(stage is not None))
        binding={k:case+'_'+k for k in ('request_id','attempt_id','nonce','geometry_artifact_id')}
        value=dict(source=record,summary=summary,observation=dict(native_root=str(native),source_root=str(candidate),request_binding=binding))
        reports[case]=value; yaml_io.write_yaml(readback/(case+'.yaml'),value)
        summaries.append(dict(case=case,**summary))
    def inspect(native,candidate):
        case=Path(native).name.removeprefix('native_'); calls.append(case)
        return deepcopy(reports[case])
    monkeypatch.setattr(subject.bias,'inspect_native',inspect)
    job=tmp_path/'rules'; job.mkdir(); (job/'execution.yaml').write_text('receipt')
    deck=tmp_path/'deck'; deck.mkdir(); (deck/'rules.txt').write_text('actual captured synthetic authority')
    tech=tmp_path/'tech.json'; tech.write_text('{}'); versions=tmp_path/'versions.json'; versions.write_text('{}')
    plan=dict(job_dir=str(job),source_layout=str(source/'bias-feed-parent.gds'),rule_set='main_core',scope='rfic_component',top_cell=subject.base.source.TOP,
              profile=profile,source_binding=dict(parent['source_binding'],artifact_id=parent['artifact_id'],component_id='pa_ch_00'),
              source_deck=str(deck),source_technology=str(tech),source_versions=str(versions))
    yaml_io.write_yaml(job/'process-rule-plan.yaml',plan)
    selected=dict(raw_refs={'execution':str(job/'execution.yaml')},rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    yaml_io.write_yaml(job/'process-rule-result.yaml',selected)
    monkeypatch.setattr(process_rule_check,'collect',lambda unused:deepcopy(selected))
    yaml_io.write_yaml(readback/'summary.yaml',dict(cases=summaries,selected_process=selected,physical_qualified=False,rf_qualified=False,adopted=False))
    return source,readback,reports,calls


def test_real_producer_admission_reopens_both_marker_controls_and_selected_source_rules(tmp_path,monkeypatch):
    source,readback,_,calls=admission_specimen(tmp_path,monkeypatch)
    value=subject._admit(source,readback)
    assert value[0]['artifact_id']=='positive'
    assert calls==['positive','missing_marker_stage1','missing_marker_stage2']
    assert value[4]['source_root']==str(source)


@pytest.mark.parametrize('mutation',['reported_count','control_source','same_attempt','failed_rule','wrong_rule_source','changed_profile',
                                   'saved_verdict','source_bytes_mid_read','source_membership_mid_read'])
def test_producer_never_uses_serialized_success_as_current_admission(tmp_path,monkeypatch,mutation):
    from metaclaw_core import yaml_io
    source,readback,reports,_=admission_specimen(tmp_path,monkeypatch)
    # Admit the complete unchanged specimen before every negative mutation;
    # an unrelated missing fixture field must never satisfy the rejection.
    assert subject._admit(source,readback)[0]['artifact_id']=='positive'
    if mutation in ('reported_count','control_source','same_attempt'):
        row=reports['missing_marker_stage1']
        if mutation=='reported_count':row['summary']['device_count']=13
        elif mutation=='control_source':row['source']['source_root']='unrelated_original'
        else:row['observation']['request_binding']['attempt_id']=reports['positive']['observation']['request_binding']['attempt_id']
        yaml_io.write_yaml(readback/'missing_marker_stage1.yaml',row,overwrite=True)
    elif mutation=='failed_rule':
        row=yaml_io.read_yaml(readback/'summary.yaml'); row['selected_process']['violation_count']=1
        yaml_io.write_yaml(readback/'summary.yaml',row,overwrite=True)
    elif mutation=='wrong_rule_source':
        path=tmp_path/'rules/process-rule-plan.yaml'; row=yaml_io.read_yaml(path); row['source_layout']=str(tmp_path/'wrong.gds'); yaml_io.write_yaml(path,row,overwrite=True)
    elif mutation=='changed_profile':
        path=tmp_path/'native_missing_marker_stage1/extraction-plan.yaml'; yaml_io.write_yaml(path,{'profile':{'id':'other'}},overwrite=True)
    elif mutation=='saved_verdict':
        path=readback/'positive.yaml'; row=yaml_io.read_yaml(path); row['summary']['expected_recognition_observed']=False; yaml_io.write_yaml(path,row,overwrite=True)
    else:
        original=subject.bias.inspect_native
        def inspect(*args):
            result=original(*args)
            if Path(args[0]).name=='native_positive':
                if mutation=='source_bytes_mid_read':(source/'original.txt').write_text('BBBB')
                else:(source/'added.txt').write_text('new')
            return result
        monkeypatch.setattr(subject.bias,'inspect_native',inspect)
    with pytest.raises(ValueError):
        subject._admit(source,readback)
