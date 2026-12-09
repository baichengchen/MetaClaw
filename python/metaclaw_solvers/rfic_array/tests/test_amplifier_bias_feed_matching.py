"""Synthetic cumulative-source contracts, not native execution evidence."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject,amplifier_matching_layout as matching
from metaclaw_solvers.rfic_array.tests.test_amplifier_bias_feed_native import record as bias_record


def fixture(stage=None):
    from metaclaw_solvers.rfic_array.tests.test_amplifier_emitter_pair import native as emitters
    from metaclaw_solvers.rfic_array.tests.test_amplifier_matching_layout import native_fixture as selected
    original,parent,prior=emitters();_,eleven,source=selected(False)
    for report,width in ((original,5.1),(parent,6.0)):
        report['assessment']['occurrence_matches'][4]['source_occurrence_id']=matching.CQ
        report['saved_inventory']['devices'][4]=deepcopy(eleven['saved_inventory']['devices'][4])
        for parameter in report['saved_inventory']['devices'][4]['parameters']:
            if parameter['name'] in ('w','l'):parameter['value']=width
        for pin,net in [('PLUS','cq_plus'),('MINUS','cq_minus')]:report['pin_observations'][f'pa_ch_00.{matching.CQ}.{pin}']={'full_pin_net_ids':[net]}
        report['pin_observations'][matching.assembly.COLLECTOR]={'full_pin_net_ids':['n3_C']}
    capacitor=deepcopy(eleven['saved_inventory']['devices'][-1]);capacitor['terminals'][0]['net_id']='n3_C'
    parent['saved_inventory']['devices'].append(capacitor)
    parent['assessment']['occurrence_matches'].append(deepcopy(eleven['assessment']['occurrence_matches'][-1]))
    parent['pin_observations'][matching.assembly.PLUS]={'full_pin_net_ids':['n3_C']}
    parent['pin_observations'][matching.assembly.MINUS]={'full_pin_net_ids':['cap_minus']}
    parent['output_observation']=deepcopy(eleven['output_observation'])
    parent['prior_emitter_landings']=parent.pop('landing_observations')
    source.update(schema=matching.SCHEMA,version=matching.FINITE_COLLECTOR_VERSION,source_rule_spacing=True,
        status='screened_selected_matching',prior_routes=prior)
    source['plan']['version']=matching.assembly.FINITE_COLLECTOR_VERSION
    r=bias_record(stage);r.update(version=subject.MATCHING_VERSION,parent_source={'kind':'selected_matching','root':'synthetic_matching','record':source},
        parent_readback_root='synthetic_matching_readback',expected_recognized_device_count=13-(stage is not None))
    current=deepcopy(parent);current['request_binding']={'request_id':'synthetic_bias_current'}
    for number,identity in enumerate(subject.IDS,1):
        if number==stage:continue
        device=dict(id='coil'+str(number),family='inductor',parameters=[dict(name=k,value=v,unit=u) for k,v,u in
            [('w',2.,'um'),('s',2.1,'um'),('d',15.48,'um'),('nr_r',1.,'1')]],
            terminals=[dict(role=role,net_id=f'coil{number}_{role}') for role in subject.base.reader.ALL_ROLES['inductor']])
        current['saved_inventory']['devices'].append(device)
        current['assessment']['occurrence_matches'].append(dict(source_occurrence_id=identity,native_device_ids=[device['id']]))
        for pin,role in [('LA','inductor_1'),('LB','inductor_2')]:current['pin_observations'][f'pa_ch_00.{identity}.{pin}']={'full_pin_net_ids':[f'coil{number}_{role}']}
    return original,parent,current,r


@pytest.mark.parametrize('stage',[None,1,2])
def test_thirteen_or_independent_twelve_retain_selected_cq_output_and_both_routes(stage):
    original,parent,current,r=fixture(stage);before=deepcopy((original,parent,current,r))
    value=subject.assess_native(parent,current,r,original_baseline=original)
    assert value['expected_recognition_observed'],value
    assert value['device_count']==value['expected_device_count']==13-(stage is not None)
    assert value['parent_observation']['expected_topology_observed']
    assert value['parent_observation']['selected_input_dimensions_current']
    assert value['supplies_connected'] is value['collectors_connected'] is value['physical_qualified'] is value['rf_qualified'] is False
    assert (original,parent,current,r)==before


@pytest.mark.parametrize('mutation',['old_cq','old_ten','missing_output','missing_original','lost_base','lost_emitter','wrong_output_face',
    'joined_body','coil_to_supply','shared_coils','unknown_port','bool_control','old_version','missing_emitter_parent','promote','wrong_coil'])
def test_cumulative_matching_never_reverts_selected_devices_or_drops_parent_obligations(mutation):
    original,parent,current,r=fixture()
    if mutation=='old_cq':current['saved_inventory']['devices'][4]['parameters']=deepcopy(original['saved_inventory']['devices'][4]['parameters'])
    elif mutation=='old_ten':parent=deepcopy(original)
    elif mutation=='missing_output':current['saved_inventory']['devices'].pop(10)
    elif mutation=='missing_original':original=None
    elif mutation=='lost_base':current['saved_inventory']['devices'][3]['terminals'][1]['net_id']='n3_B'
    elif mutation=='lost_emitter':current['prior_emitter_landings']['2']['full_pin_net_ids']=[]
    elif mutation=='wrong_output_face':current['output_observation']['source_terminal']['explicit']='changed'
    elif mutation=='joined_body':current['saved_inventory']['devices'][1]['terminals'][-1]['net_id']='n0_rhigh_sub'
    elif mutation in ('coil_to_supply','shared_coils'):
        net='n3_C' if mutation=='coil_to_supply' else 'coil1_inductor_1'
        current['saved_inventory']['devices'][-1]['terminals'][0]['net_id']=net
        current['pin_observations']['pa_ch_00.LS2_L8.LA']['full_pin_net_ids']=[net]
    elif mutation=='unknown_port':current['pin_observations']['pa_ch_00.LS1_L8.LB']['full_pin_net_ids']=[]
    elif mutation=='bool_control':r['omitted_marker_stage']=True
    elif mutation=='old_version':r['version']=subject.NATIVE_VERSION
    elif mutation=='missing_emitter_parent':r['parent_source']['record']['prior_routes']=None
    elif mutation=='promote':r['supply_interfaces_connected']=True
    else:current['saved_inventory']['devices'][-1]['parameters'][0]['value']=2.005
    assert not subject.assess_native(parent,current,r,original_baseline=original)['expected_recognition_observed']


def matching_gate(tmp_path,monkeypatch):
    """Synthetic reader boundary with the complete shared source field set.

    The graph uses the production pure topology builder; native inspection and
    rule collection below remain mocked and are not physical evidence.
    """
    from metaclaw_solvers.rfic_array.tests.test_amplifier_bias_feed_native import parent_gate_fixture
    from metaclaw_solvers.rfic_array.tests.test_amplifier_cap_match import graph_and_input
    source,old_readback,_,_,selected,rule=parent_gate_fixture(tmp_path,monkeypatch)
    root=tmp_path/'matching_readback';root.mkdir();_,_,_,r=fixture();src=r['parent_source']['record']
    src.update(artifact_id='synthetic_positive',source_binding={'project_id':'synthetic'},source_root='original',source_readback_root='original_readback',
        pdk_source='synthetic_pdk',selected_root='synthetic_selected',route_root='synthetic_emitters',selected_execution_receipt={'id':'selected'},
        historical_native_request={'id':'original'},current_primitives={'selected_cq':'current'},input_change={'retained':'exact'},placement={'synthetic':'same'})
    seed,part=graph_and_input()
    src['topology']=matching.match.topology(seed,part,compact_output=True)
    src['selected_request'].update(schema=matching.match.SCHEMA,version=matching.match.COMPACT_VERSION,
        case='cmim_input_output',topology=deepcopy(src['topology']))
    records={};summaries=[]
    for case,omitted in [('positive',False),('missing_via1',True)]:
        candidate=source if not omitted else tmp_path/case
        if omitted:candidate.mkdir()
        job=tmp_path/('matching_'+case);job.mkdir();yaml_io.write_yaml(job/'extraction-plan.yaml',{'profile':{'synthetic':True}})
        current=deepcopy(src);current.update(artifact_id='synthetic_'+case,omit_via1=omitted)
        binding={key:case+'_'+key for key in ('request_id','attempt_id','nonce','geometry_artifact_id')}
        value=dict(source=current,observation=dict(native_root=str(job),source_root=str(candidate),request_binding=binding),
            summary=dict(expected_topology_observed=True,device_count=11))
        records[str(job.resolve())]=deepcopy(value);yaml_io.write_yaml(root/(case+'.yaml'),value);summaries.append(dict(case=case,**value['summary']))
    plan=yaml_io.read_yaml(rule/'process-rule-plan.yaml');plan['source_layout']=str(source/matching.GDS)
    (rule/'process-rule-plan.yaml').unlink();yaml_io.write_yaml(rule/'process-rule-plan.yaml',plan)
    yaml_io.write_yaml(root/'summary.yaml',dict(cases=summaries,selected_process=selected,physical_qualified=False,rf_qualified=False,adopted=False))
    monkeypatch.setattr(matching,'inspect_native',lambda job,candidate:deepcopy(records[str(Path(job).resolve())]))
    # Every subsequent mutation starts from an independently admitted baseline;
    # a missing fixture field must not masquerade as the intended refusal.
    admitted=subject._admit_matching_parent(source,root,src,subject.base.reader._Witness())
    assert admitted==records[str((tmp_path/'matching_positive').resolve())]['observation']
    return source,root,src,records,selected,rule


def test_matching_admission_freshly_rechecks_both_native_cases_and_selected_rules(tmp_path,monkeypatch):
    source,root,src,records,_,_=matching_gate(tmp_path,monkeypatch)
    result=subject._admit_matching_parent(source,root,src,subject.base.reader._Witness())
    assert result==records[str((tmp_path/'matching_positive').resolve())]['observation']


@pytest.mark.parametrize('location',['caller','native_control'])
def test_matching_admission_missing_shared_topology_is_explicit_malformed_source(tmp_path,monkeypatch,location):
    source,root,src,records,_,_=matching_gate(tmp_path,monkeypatch)
    if location=='caller':
        src.pop('topology')
    else:
        path=root/'missing_via1.yaml';row=yaml_io.read_yaml(path)
        row['source'].pop('topology');records[row['observation']['native_root']]=deepcopy(row)
        path.unlink();yaml_io.write_yaml(path,row)
    with pytest.raises(ValueError,match='Matching source missing shared fields: topology'):
        subject._admit_matching_parent(source,root,src,subject.base.reader._Witness())


def test_missing_matching_readback_blocks_before_new_pcell_generation_or_output(tmp_path,monkeypatch):
    source,_,src,_,_,_=matching_gate(tmp_path,monkeypatch)
    monkeypatch.setattr(matching,'_verify',lambda root:(deepcopy(src),{}, {},subject.base.reader._Witness()))
    def forbidden(*args,**kwargs):raise AssertionError('Unadmitted matching parent reached PCell generation')
    monkeypatch.setattr(subject.process_terminals,'generate_pcell',forbidden)
    with pytest.raises(ValueError,match='Matching parent requires independent'):
        subject.build_matching_source(src['source_root'],src['source_readback_root'],tmp_path/'unadmitted',pdk_source=src['pdk_source'],
            artifact_id='unadmitted_bias',matching_root=source,matching_readback_root=None)
    assert not (tmp_path/'unadmitted').exists()


@pytest.mark.parametrize('mutation',['missing_control','fresh_disagrees','changed_cq','changed_prior','old_policy','bool_count','failed_native',
    'duplicate_attempt','wrong_control','wrong_profile','rule_nonzero','wrong_rule_source','summary_promotion'])
def test_matching_admission_rejects_stale_incomplete_or_different_sources(tmp_path,monkeypatch,mutation):
    source,root,src,records,selected,rule=matching_gate(tmp_path,monkeypatch)
    path=root/'missing_via1.yaml';row=yaml_io.read_yaml(path);key=row['observation']['native_root']
    if mutation=='missing_control':path.unlink()
    elif mutation=='fresh_disagrees':records[key]['summary']['device_count']=10
    elif mutation=='wrong_profile':
        p=Path(key)/'extraction-plan.yaml';p.unlink();yaml_io.write_yaml(p,{'profile':{'synthetic':'other'}})
    elif mutation=='rule_nonzero':selected['violation_count']=1
    elif mutation=='wrong_rule_source':
        p=rule/'process-rule-plan.yaml';value=yaml_io.read_yaml(p);value['source_layout']=str(source/'sibling.gds');p.unlink();yaml_io.write_yaml(p,value)
    elif mutation=='summary_promotion':
        p=root/'summary.yaml';value=yaml_io.read_yaml(p);value['physical_qualified']=True;p.unlink();yaml_io.write_yaml(p,value)
    else:
        if mutation=='changed_cq':row['source']['current_primitives']['selected_cq']='historical'
        elif mutation=='changed_prior':row['source']['prior_routes']=None
        elif mutation=='old_policy':row['source']['version']=matching.VERSION
        elif mutation=='bool_count':row['summary']['device_count']=True
        elif mutation=='failed_native':row['summary']['expected_topology_observed']=False
        elif mutation=='duplicate_attempt':row['observation']['request_binding']['attempt_id']='positive_attempt_id'
        else:row['source']['omit_via1']=False
        records[key]=deepcopy(row);path.unlink();yaml_io.write_yaml(path,row)
    with pytest.raises((ValueError,FileNotFoundError)):
        subject._admit_matching_parent(source,root,src,subject.base.reader._Witness())


def test_cumulative_oracle_uses_current_matching_source_not_historical_ten(monkeypatch):
    _,_,_,r=fixture();r['physical_candidate_fit']=False
    current={'devices':[{'id':str(n)} for n in range(11)],'expected_device_count':11};seen=[]
    def oracle(parent,original):seen.append(deepcopy(parent));return deepcopy(current)
    monkeypatch.setattr(matching,'oracle',oracle)
    monkeypatch.setattr(subject.base.reader,'expected',lambda original:(_ for _ in ()).throw(AssertionError('Historical oracle used')))
    value=subject._oracle(r,{})
    assert value['devices']==current['devices'] and value['expected_device_count']==11
    assert seen==[r['parent_source']['record']]


@pytest.mark.parametrize('stage',[None,1,2])
def test_cumulative_oracle_appends_only_active_spirals_and_keeps_current_eleven(stage,monkeypatch):
    _,_,_,r=fixture(stage)
    eleven=[{'id':'current_'+str(n),'parameters':{'selected_dimension':n+1}} for n in range(11)]
    monkeypatch.setattr(matching,'oracle',lambda parent,original:dict(devices=deepcopy(eleven),expected_device_count=11))
    r['placement']={'placements':{identity:dict(rotation_deg=0,translation_dbu=[100*number,0]) for number,identity in enumerate(subject.IDS)}}
    r['terminals']=[]
    for part in r['primitives']:
        part['source_bounds_dbu']=[0,0,100,100]
        for pin in ('LA','LB'):r['terminals'].append(dict(device_id='pa_ch_00.'+part['id'],terminal=pin,id=f'pa_ch_00.{part["id"]}.{pin}'))
    value=subject._oracle(r,{})
    assert value['devices'][:11]==eleven and value['expected_device_count']==13-(stage is not None)
    assert [d['id'] for d in value['devices'][11:]]==[i for n,i in enumerate(subject.IDS,1) if n!=stage]
    assert subject._oracle(r,{},include_omitted=True)['expected_device_count']==13


def test_explicit_builder_retains_both_circuit_sources_and_replays_policy(tmp_path,monkeypatch):
    _,_,_,r=fixture();original=tmp_path/'original';parent=tmp_path/'matching';original.mkdir();parent.mkdir()
    (original/'intended.sp').write_bytes(b'* original historical fixture\n')
    (parent/'intended.sp').write_bytes(b'* selected CQ and actual output capacitor\n')
    r.update(source_root=str(original),source_readback_root=str(tmp_path),pdk_source=str(tmp_path))
    r['parent_source']['root']=str(parent);calls=[]
    class Cell:
        def write(self,path):Path(path).write_bytes(b'synthetic boundary geometry')
    def inputs(*args,**kwargs):
        calls.append(deepcopy(kwargs));w=subject.base.reader._Witness();w.tree(original);w.tree(parent)
        return deepcopy(r),{}, {},w,None,Cell(),Cell()
    monkeypatch.setattr(subject,'_inputs',inputs);monkeypatch.setattr(subject,'_compare_top',lambda *a:None)
    monkeypatch.setattr(subject,'_structural_reference',lambda *a:'* synthetic thirteen-device recognition only\n')
    out=tmp_path/'new';subject.build_matching_source(original,tmp_path,out,pdk_source=tmp_path,artifact_id=r['artifact_id'],matching_root=parent,matching_readback_root=tmp_path)
    assert (out/'historical-intended.sp').read_bytes()==(original/'intended.sp').read_bytes()
    assert (out/'parent-intended.sp').read_bytes()==(parent/'intended.sp').read_bytes()
    assert subject.verify(out)==r
    assert all(c['matching_parent'] is True and c['native_policy'] is True for c in calls)
    (out/'parent-intended.sp').write_bytes((original/'intended.sp').read_bytes())
    with pytest.raises(ValueError,match='Selected matching circuit changed'):subject.verify(out)


def test_new_policy_is_explicit_and_cannot_be_inferred_from_legacy_record():
    _,_,_,r=fixture();options=subject._native_options(r)
    assert options['matching_parent'] is True and options['base_route_root']=='synthetic_matching'
    r['version']=subject.NATIVE_VERSION
    with pytest.raises(ValueError):subject._native_options(r)
    assert 'matching_parent' not in subject._native_options(bias_record())
    with pytest.raises(ValueError,match='MISSING_EXTRACTED_SPIRAL_IMPEDANCE'):subject.lower_circuit(r)
