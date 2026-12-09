"""Synthetic workflow boundaries; no native/PDK execution or authority."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import create_autospec
import pytest
from metaclaw_core import rfdesign,yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.rfdesign.process_geometry import source_input
from metaclaw_solvers.rfic_array import phase_repair as subject
from metaclaw_solvers.rfic_array.tests.test_engineering_campaign import case


@pytest.fixture
def source(case,monkeypatch):
    ledger,authority,_,root=case;root.mkdir();project=rfdesign.create_project()
    refs={k:str(root/k) for k in subject.REFS}
    value=dict(stage='delay_branch',request={'source_binding':dict(project_id=project['project_id'],design_id=project['design_id'],
        design_revision_id='rev_0001',architecture=project['architecture'])},projection={'artifact_id':'source11','z_translation_m':0.},
        project=project,master={'manifest':{'delay_branch_routes':{}}},execution_id='synthetic_native',
        baseline_execution_id='synthetic_baseline',rule_execution_id='synthetic_rules',
        rule={'execution_status':'PROCESS_COMPLETED','rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE','violation_count':0})
    monkeypatch.setattr(subject,'_inspect',lambda *a,**k:deepcopy(value))
    monkeypatch.setattr(subject,'_scope',lambda *a:root)
    row=subject.register_source(ledger,authority['id'],'synthetic_source',refs=refs,pdk_source='SYNTHETIC')
    return ledger,authority,root,refs,value,row


def test_registration_is_idempotent_and_plan_reopens_source_every_time(source,monkeypatch):
    ledger,authority,root,refs,value,row=source;calls=[]
    monkeypatch.setattr(subject,'_inspect',lambda *a,**k:(calls.append(a),deepcopy(value))[1])
    assert subject.register_source(ledger,authority['id'],row['id'],refs=refs,pdk_source='SYNTHETIC')==row
    plan=subject.plan(ledger,authority['id'],row['id'],'return_join',pdk_source='SYNTHETIC')
    assert len(calls)==2 and plan['status']=='ready_for_geometry_preparation'
    assert plan['geometric_feasibility']=='not_evaluated' and plan['native_dispatch'] is False
    assert len(ledger.store.events(row['id']))==1 and not ledger.snapshot()['executions']


@pytest.mark.parametrize('field,value',[('stage','input_bus'),('geometry_artifact_id','changed'),('physical_qualified',True)])
def test_revised_source_registration_rejected(source,field,value):
    ledger,authority,_,_,_,row=source
    changed=deepcopy(row);changed[field]=value
    ledger.store.save('phase_repair_source',changed,1,'SYNTHETIC_TAMPER')
    with pytest.raises(ValueError,match='immutable'):subject.plan(ledger,authority['id'],row['id'],'return_join',pdk_source='SYNTHETIC')


def test_reopened_evidence_mutation_cannot_use_cached_verdict(source,monkeypatch):
    ledger,authority,_,_,_,row=source
    def fail(*a,**k):raise ValueError('Actual source native evidence changed')
    monkeypatch.setattr(subject,'_inspect',fail)
    with pytest.raises(ValueError,match='evidence changed'):subject.plan(ledger,authority['id'],row['id'],'return_join',pdk_source='SYNTHETIC')


@pytest.mark.parametrize('rule',[{'execution_status':'FAILED','rule_status':'NOT_EVALUATED','violation_count':None},
    {'execution_status':'PROCESS_COMPLETED','rule_status':'VIOLATIONS_FOUND','violation_count':1},
    {'execution_status':'PROCESS_COMPLETED','rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE','violation_count':False}])
def test_failed_or_untyped_rules_block_before_geometry_creation(source,rule):
    ledger,authority,root,_,value,row=source;value['rule']=rule
    result=subject.prepare(ledger,authority['id'],row['id'],'return_join',root/'new','new_geometry',pdk_source='SYNTHETIC')
    assert result['status']=='blocked_process_rules' and not (root/'new').exists()


def test_wrong_stage_and_stale_project_not_silently_repaired(source):
    ledger,authority,root,_,value,row=source
    assert subject.plan(ledger,authority['id'],row['id'],'output_bus',pdk_source='SYNTHETIC')['status']=='blocked_wrong_stage'
    changed=deepcopy(value['project']);changed['revision']['design_revision_id']='rev_9999'
    with pytest.raises(ValueError,match='project differs'):
        subject.prepare(ledger,authority['id'],row['id'],'return_join',root/'new','new_geometry',pdk_source='SYNTHETIC',project=changed)
    with pytest.raises(ValueError,match='alignment'):
        subject.prepare(ledger,authority['id'],row['id'],'return_join',root/'new','new_geometry',pdk_source='SYNTHETIC',z_translation_m=.001)
    assert not (root/'new').exists()


def test_scope_escape_and_unsupported_operation_rejected(source):
    ledger,authority,root,_,_,row=source
    with pytest.raises(ValueError,match='escapes'):
        subject.prepare(ledger,authority['id'],row['id'],'return_join',root.parent/'outside','new_geometry',pdk_source='SYNTHETIC')
    with pytest.raises(ValueError,match='Unsupported'):subject.plan(ledger,authority['id'],row['id'],'invent_coordinates',pdk_source='SYNTHETIC')


def test_actual_retained_input13_rule_violation_is_not_output_ready():
    repo=Path(__file__).resolve().parents[4];pointer=repo/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Optional retained local rule evidence unavailable')
    root=Path(pointer.read_text().strip());matches=list(root.glob('process-phase-rf-input*13/process-rule-result.yaml'))
    if len(matches)!=1:pytest.skip('Exact local input13 rule record unavailable')
    rule=yaml_io.read_yaml(matches[0],max_bytes=64*1024**2)
    if rule.get('violation_count')!=1:pytest.skip('Retained designated failing input13 record differs')
    result=subject._plan({'id':'local_readonly','geometry_artifact_id':rule['source_binding']['artifact_id'],
        'source_binding':rule['source_binding']},{'stage':'input_bus','rule':rule,'master':{'manifest':{}}},'output_bus')
    assert result['status']=='blocked_process_rules' and result['native_dispatch'] is False


def test_geometry_worker_accepts_only_closed_repair_selector():
    from metaclaw_solvers.rfic_array.process_geometry_worker import validate_request
    request={'job_id':'synthetic_job','project':rfdesign.create_project(),'geometry_engine':{},
        'geometry':{'component_ids':['pc_ch_00'],'z_translation_m':0.,'repair':{'source_id':'synthetic_source','operation':'return_join'}}}
    assert validate_request(request)==request
    for key,value in [('path','C:/unowned'),('verdict','PASS'),('coordinates',[[0,0]])]:
        changed=deepcopy(request);changed['geometry']['repair'][key]=value
        with pytest.raises(ValueError):validate_request(changed)


def test_blocked_geometric_proposal_retains_diagnosis_without_native_plans(source,monkeypatch):
    ledger,authority,root,_,value,row=source
    value.update(root=root/'original',candidate={'masters':{}},observed={},assessment={})
    value['master'].update(id='m',scene={},gds_path='phase-cell.gds')
    value['candidate']['masters']['m']=value['master']
    def copy(master,source,destination):
        (destination/'phase-cell.gds').write_bytes(b'SYNTHETIC');return deepcopy(master)
    monkeypatch.setattr(subject.physical_design,'copy_master',copy)
    def operator(scene,manifest,*a,**k):
        assert k['conductor_open'] is False
        out=deepcopy(manifest);out[subject.returns.KEY]={'source_geometry_modified':False,'status':'blocked','reason':'FOREIGN_METAL'}
        return scene,out
    monkeypatch.setitem(subject.OPERATIONS,'return_join',(subject.returns.KEY,operator))
    monkeypatch.setattr(subject.extraction_backend,'prepare',lambda *a,**k:pytest.fail('Blocked geometry cannot prepare native'))
    result=subject.prepare(ledger,authority['id'],row['id'],'return_join',root/'new','new_geometry',pdk_source='SYNTHETIC')
    assert result['status']=='blocked_geometry' and result['repair']['reason']=='FOREIGN_METAL'
    assert yaml_io.read_yaml(root/'new/preparation.yaml')['native_execution']=='not_dispatched'
    assert not (root/'new/native-prepared').exists()


def test_existing_cli_dispatches_typed_plan_and_reports_blocked(source,monkeypatch,tmp_path,capsys):
    from metaclaw_solvers.rfic_array import __main__ as cli
    ledger,authority,_,_,value,row=source
    value['rule'].update(rule_status='VIOLATIONS_FOUND',violation_count=1)
    request=tmp_path/'plan.yaml';yaml_io.write_yaml(request,{'source_id':row['id'],'operation':'return_join'})
    code=cli.main(['phase-repair-plan','--request',str(request),'--campaign-root',str(ledger.store.root),
        '--authority-ref',authority['id'],'--pdk-source',str(tmp_path)])
    assert code==2 and 'blocked_process_rules' in capsys.readouterr().out


@pytest.fixture
def output_evidence(case,monkeypatch):
    """Synthetic I/O only: exercise actual workflow control-binding decisions."""
    ledger,authority,_,root=case;root.mkdir();project=rfdesign.create_project()
    refs={k:str(root/k) for k in subject.REFS+subject.CONTROL_REFS}
    source_binding=dict(project_id=project['project_id'],design_id=project['design_id'],
        design_revision_id='rev_0001',architecture=project['architecture'])
    rows={}
    observations={}
    for name in ('geometry_root','baseline_geometry_root','control_geometry_root'):
        native=Path(refs[{'geometry_root':'native_job','baseline_geometry_root':'baseline_native_job',
            'control_geometry_root':'control_native_job'}[name]])
        binding=dict(geometry_artifact_id=name,source_revision_id='rev_0001',component_id='pc_ch_00')
        rows[name]=dict(root=Path(refs[name]),native=native,request={'source_binding':source_binding},
            profile={'synthetic':True},project=project,projection={'artifact_id':name},
            master={'manifest':{subject.outputs.KEY:{}},'scene':{}},execution_id='synthetic_'+name)
        observations[str(native)]={'request_binding':binding}
    baseline_binding=observations[refs['baseline_native_job']]['request_binding']
    assessments={name:dict(schema='metahz.phase-common-rf-output-observation/1',
        diagnostic_open=name=='control_geometry_root',expected_topology_observed=True,device_count=48,
        output_sources_same_saved_net=name!='control_geometry_root',request_binding=observations[str(row['native'])]['request_binding'],
        baseline_request_binding=deepcopy(baseline_binding)) for name,row in rows.items()}
    rule={'source_binding':dict(source_binding,artifact_id='geometry_root',component_id='pc_ch_00'),
        'rule_set':'main_core','execution_status':'PROCESS_COMPLETED','rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE','violation_count':0}
    monkeypatch.setattr(subject,'_scope',lambda *a:root)
    monkeypatch.setattr(subject,'_source',lambda ledger,root,geometry,native:deepcopy(rows[Path(geometry).name]))
    monkeypatch.setattr(subject.access,'inspect',lambda native,*a,**k:deepcopy(observations[str(native)]))
    monkeypatch.setattr(subject.outputs,'assess',lambda observed,*a,**k:deepcopy(assessments[observed['request_binding']['geometry_artifact_id']]))
    monkeypatch.setattr(subject,'_contained',lambda root,path,**k:Path(path))
    monkeypatch.setattr(subject,'_read',lambda path:{'job_dir':str(root)})
    monkeypatch.setattr(subject,'_owned',lambda *a:'synthetic_rule_execution')
    monkeypatch.setattr(subject.process_rule_check,'collect',lambda *a:deepcopy(rule))
    return ledger,authority,root,refs,rows,assessments,rule


def test_output_selector_requires_independent_gap_and_reopens_its_identity(output_evidence):
    ledger,authority,root,refs,rows,assessments,_=output_evidence
    old_refs={key:refs[key] for key in subject.REFS}
    old=subject.register_source(ledger,authority['id'],'old_output',refs=old_refs,pdk_source='SYNTHETIC')
    assert len(old['execution_ids'])==3
    blocked=subject.prepare(ledger,authority['id'],old['id'],'selector_input_pair',root/'not_created','candidate',pdk_source='SYNTHETIC')
    assert blocked['status']=='blocked_control_evidence' and not (root/'not_created').exists()
    row=subject.register_source(ledger,authority['id'],'output_with_gap',refs=refs,pdk_source='SYNTHETIC')
    assert len(row['execution_ids'])==4 and row['execution_ids'][-1]=='synthetic_control_geometry_root'
    plan=subject.plan(ledger,authority['id'],row['id'],'selector_input_pair',pdk_source='SYNTHETIC')
    assert plan['status']=='ready_for_geometry_preparation' and plan['native_dispatch'] is False
    assert plan['physical_qualified'] is False and plan['adopted'] is False
    rows['control_geometry_root']['execution_id']='synthetic_different_execution'
    with pytest.raises(ValueError,match='evidence changed'):
        subject.plan(ledger,authority['id'],row['id'],'selector_input_pair',pdk_source='SYNTHETIC')


@pytest.mark.parametrize('mutation',['partial_refs','extra_ref','positive_control','failed_topology','joined_control',
    'wrong_count','wrong_baseline','wrong_request','same_artifact','same_execution','wrong_project','wrong_profile'])
def test_output_control_mutations_refused_before_selector_preparation(output_evidence,mutation):
    ledger,authority,_,refs,rows,assessments,_=output_evidence
    gap=assessments['control_geometry_root'];record=rows['control_geometry_root']
    if mutation=='partial_refs':refs.pop('control_native_job')
    elif mutation=='extra_ref':refs['control_verdict']='PASS'
    elif mutation=='positive_control':gap['diagnostic_open']=False
    elif mutation=='failed_topology':gap['expected_topology_observed']=False
    elif mutation=='joined_control':gap['output_sources_same_saved_net']=True
    elif mutation=='wrong_count':gap['device_count']=47
    elif mutation=='wrong_baseline':gap['baseline_request_binding']={}
    elif mutation=='wrong_request':gap['request_binding']={}
    elif mutation=='same_artifact':record['projection']['artifact_id']='geometry_root'
    elif mutation=='same_execution':record['execution_id']=rows['geometry_root']['execution_id']
    elif mutation=='wrong_project':record['project']=deepcopy(record['project']);record['project']['architecture']='different'
    elif mutation=='wrong_profile':record['profile']={'different':True}
    with pytest.raises(ValueError):subject.register_source(ledger,authority['id'],'bad_output',refs=refs,pdk_source='SYNTHETIC')


def test_selector_failed_rules_block_and_operator_receives_recomputed_gap(output_evidence,monkeypatch):
    ledger,authority,root,refs,rows,assessments,rule=output_evidence
    row=subject.register_source(ledger,authority['id'],'output_with_gap',refs=refs,pdk_source='SYNTHETIC')
    rule.update(rule_status='VIOLATIONS_FOUND',violation_count=1)
    result=subject.prepare(ledger,authority['id'],row['id'],'selector_input_pair',root/'blocked','candidate',pdk_source='SYNTHETIC')
    assert result['status']=='blocked_process_rules' and not (root/'blocked').exists()
    rule.update(rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    current=rows['geometry_root'];current['candidate']={'masters':{}}
    current['master'].update(id='m',gds_path='phase.gds')
    def copy(master,source,destination):
        (destination/'phase.gds').write_bytes(b'SYNTHETIC');return deepcopy(master)
    monkeypatch.setattr(subject.physical_design,'copy_master',copy)
    def operator(scene,manifest,*a,**kwargs):
        assert kwargs['control_assessment']==assessments['control_geometry_root']
        assert kwargs['conductor_open'] is False
        out=deepcopy(manifest);out[subject.selectors.KEY]={'source_geometry_modified':False,'reason':'FOREIGN_METAL'}
        return scene,out
    monkeypatch.setitem(subject.OPERATIONS,'selector_input_pair',(subject.selectors.KEY,operator))
    result=subject.prepare(ledger,authority['id'],row['id'],'selector_input_pair',root/'fresh','candidate',pdk_source='SYNTHETIC')
    assert result['status']=='blocked_geometry' and result['native_execution']=='not_dispatched'
    assert result['prepared_extraction'] is None


@pytest.fixture
def complement_evidence(output_evidence,monkeypatch):
    from metaclaw_core.rfdesign.process_evidence import COMPLEMENT_PREDICATES
    ledger,authority,root,old_refs,rows,_,rule=output_evidence
    refs={k:old_refs[k] for k in subject.REFS};refs['complement_controls']=[]
    for name in ('geometry_root','baseline_geometry_root'):
        rows[name]['request']['attempt_id']='attempt_'+name
    assessments={};baseline={'geometry_artifact_id':'baseline_geometry_root','source_revision_id':'rev_0001','component_id':'pc_ch_00'}
    def setup(name,control):
        row=rows[name];row['master']['manifest']={subject.complement.KEY:{}};row['master']['gds_path']='mask.gds'
        binding={'geometry_artifact_id':name,'source_revision_id':'rev_0001','component_id':'pc_ch_00'}
        assessments[name]=dict(schema='metahz.phase-sel-complement-observation/1',request_binding=binding,
            baseline_request_binding=baseline,control=control,diagnostic_open=control is not None,device_count=48,
            **{k:True for k in COMPLEMENT_PREDICATES},expected_endpoint_groups=subject.complement.expected_groups(control),
            diagnostics=[],physical_qualified=False,body_access_verified=False,external_ground_connected=False,rf_node_merge=False)
        assessments[name]['selector_complement_all_four_same_saved_net']=control is None
    setup('geometry_root',None)
    for kind,index in subject.COMPLEMENT_CONTROLS:
        name=f'control_{kind}_{index}';row=deepcopy(rows['geometry_root'])
        row.update(root=root/name,native=root/(name+'_native'),projection={'artifact_id':name},execution_id='execution_'+name)
        row['request']['attempt_id']='attempt_'+name;rows[name]=row
        refs['complement_controls'].append(dict(kind=kind,index=index,geometry_root=str(row['root']),native_job=str(row['native'])))
        setup(name,{'kind':kind,'index':index})
    monkeypatch.setattr(subject.access,'inspect',lambda native,*a,**k:{'request_binding':assessments[next(name for name,row in rows.items() if row['native']==native)]['request_binding']}
        if native!=rows['baseline_geometry_root']['native'] else {'request_binding':baseline})
    monkeypatch.setattr(subject.complement,'assess',lambda ob,*a,**k:deepcopy(assessments[ob['request_binding']['geometry_artifact_id']]))
    monkeypatch.setattr(subject,'_read',lambda path:{'job_dir':str(root),'profile':deepcopy(rows['geometry_root']['profile']),
        'source_layout':str(rows['geometry_root']['root']/'mask.gds')})
    return ledger,authority,root,refs,rows,assessments,rule


def test_complement_registration_retains_all_seven_controls_and_no_next_step(complement_evidence):
    ledger,authority,_,refs,_,_,_=complement_evidence
    row=subject.register_source(ledger,authority['id'],'complete_complement',refs=refs,pdk_source='SYNTHETIC')
    assert row['stage']=='selector_complement' and len(row['execution_ids'])==10
    assert len(row['refs']['complement_controls'])==7 and row['physical_qualified'] is False
    assert subject.NEXT_OPERATIONS.get(row['stage']) is None
    assert subject.register_source(ledger,authority['id'],row['id'],refs=refs,pdk_source='SYNTHETIC')==row
    assert not ledger.snapshot()['executions']


def test_complement_completed_registration_requires_positive_selected_rules(complement_evidence):
    ledger,authority,_,refs,_,_,rule=complement_evidence
    rule.update(rule_status='VIOLATIONS_FOUND',violation_count=1)
    with pytest.raises(ValueError,match='main_core zero'):
        subject.register_source(ledger,authority['id'],'failed_process',refs=refs,pdk_source='SYNTHETIC')


@pytest.mark.parametrize('mutation',['missing','duplicate','wrong_kind','wrong_index','extra_field','joined_control',
    'wrong_groups','wrong_baseline','same_attempt','same_execution','same_artifact','wrong_profile','wrong_source',
    'missing_inherited','promoted','wrong_positive','lost_full_record'])
def test_any_missing_or_changed_complement_control_blocks_registration(complement_evidence,mutation):
    ledger,authority,_,refs,rows,assessments,_=complement_evidence
    ref=refs['complement_controls'][0];row=rows['control_via1_0'];ob=assessments['control_via1_0']
    if mutation=='missing':refs['complement_controls'].pop()
    elif mutation=='duplicate':refs['complement_controls'][-1]=deepcopy(ref)
    elif mutation=='wrong_kind':ref['kind']='via2'
    elif mutation=='wrong_index':ref['index']=True
    elif mutation=='extra_field':ref['verdict']='PASS'
    elif mutation=='joined_control':ob['selector_complement_all_four_same_saved_net']=True
    elif mutation=='wrong_groups':ob['expected_endpoint_groups']=[[0,1],[2,3]]
    elif mutation=='wrong_baseline':ob['baseline_request_binding']={}
    elif mutation=='same_attempt':row['request']['attempt_id']=rows['geometry_root']['request']['attempt_id']
    elif mutation=='same_execution':row['execution_id']=rows['geometry_root']['execution_id']
    elif mutation=='same_artifact':row['projection']['artifact_id']='geometry_root'
    elif mutation=='wrong_profile':row['profile']={'wrong':True}
    elif mutation=='wrong_source':row['request']['source_binding']={'wrong':True}
    elif mutation=='missing_inherited':ob['prior_sel_bus_preserved_and_separate']=False
    elif mutation=='promoted':ob['physical_qualified']=True
    elif mutation=='wrong_positive':assessments['geometry_root']['selector_complement_all_four_same_saved_net']=False
    elif mutation=='lost_full_record':ob['diagnostics']=[{'code':'PARTIAL_SUPPORT'}]
    with pytest.raises(ValueError):subject.register_source(ledger,authority['id'],'bad_complement',refs=refs,pdk_source='SYNTHETIC')


def test_indexed_control_is_internal_closed_complement_only(source):
    ledger,authority,root,_,_,row=source
    for operation,conductor,control in [('return_join',False,{'kind':'via1','index':0}),
        ('selector_complement',True,None),('selector_complement',False,{'kind':'via1','index':4}),
        ('selector_complement',False,{'kind':'edge','index':True}),('selector_complement',False,{'kind':'edge','index':0,'path':'unowned'})]:
        with pytest.raises(ValueError):subject.prepare(ledger,authority['id'],row['id'],operation,root/'unused','candidate',
            pdk_source='SYNTHETIC',conductor_open=conductor,diagnostic_control=control)
    assert not (root/'unused').exists()


def test_existing_cli_transports_explicit_complement_control_without_new_command(source,monkeypatch,tmp_path,capsys):
    from metaclaw_solvers.rfic_array import __main__ as cli
    ledger,authority,_,_,_,row=source;seen=[]
    monkeypatch.setattr(subject,'prepare',lambda *a,**k:seen.append((a,k)) or {'status':'blocked_geometry','native_execution':'not_dispatched'})
    request=tmp_path/'control.yaml';yaml_io.write_yaml(request,{'source_id':row['id'],'operation':'selector_complement',
        'conductor_open':False,'diagnostic_control':{'kind':'via1','index':2}})
    code=cli.main(['phase-repair-prepare','--request',str(request),'--campaign-root',str(ledger.store.root),
        '--authority-ref',authority['id'],'--pdk-source',str(tmp_path),'--run-dir',str(tmp_path/'new'),'--artifact-id','new_control'])
    assert code==2 and seen[0][1]['diagnostic_control']=={'kind':'via1','index':2}
    assert seen[0][1]['conductor_open'] is False and 'blocked_geometry' in capsys.readouterr().out
    bad=tmp_path/'other_operator.yaml';yaml_io.write_yaml(bad,{'source_id':row['id'],'operation':'return_join',
        'conductor_open':False,'diagnostic_control':None})
    assert cli.main(['phase-repair-prepare','--request',str(bad),'--campaign-root',str(ledger.store.root),
        '--authority-ref',authority['id'],'--pdk-source',str(tmp_path),'--run-dir',str(tmp_path/'bad'),'--artifact-id','bad_control'])==1
    assert len(seen)==1


@pytest.fixture(params=['selector_input_pair','selector_output_pair','selector_stem'])
def selector_evidence(output_evidence,monkeypatch,request):
    ledger,authority,root,refs,rows,assessments,rule=output_evidence
    stage=request.param
    contracts={
        'selector_input_pair':(subject.selectors,'assess',subject.selectors.KEY,'metahz.phase-sel-input-pair-observation/1','selector_pair_same_saved_net'),
        'selector_output_pair':(subject.selectors,'assess_output',subject.selectors.OUTPUT_KEY,'metahz.phase-sel-output-pair-observation/1','selector_pair_same_saved_net'),
        'selector_stem':(subject.stem,'assess',subject.stem.KEY,'metahz.phase-sel-stem-observation/1','selector_all_four_same_saved_net'),
    }
    module,function,key,schema,joined=contracts[stage]
    inherited=('primitive_inventory_preserved','terminal_statuses_preserved','expected_partition_observed',
        'full_original_native_polygons_preserved','prior_common_input_bus_preserved','prior_common_output_bus_preserved',
        'prior_joined_local_return_preserved','separate_native_body_net_preserved','prior_gate_body_finger_relations_preserved',
        'inherited_distributed_classifications_current')
    if stage=='selector_output_pair':inherited+=('prior_selector_input_pair_preserved',)
    if stage=='selector_stem':inherited+=('source_selector_pairs_preserved','gate_outputs_separate_from_selector')
    for name in ('geometry_root','control_geometry_root'):
        # Retained parent stage keys must not cause dispatch to the older input assessor.
        rows[name]['master']['manifest'].update({subject.selectors.KEY:{},key:{}})
        if stage=='selector_stem':rows[name]['master']['manifest'][subject.selectors.OUTPUT_KEY]={}
        assessments[name].pop('output_sources_same_saved_net')
        assessments[name].update(schema=schema,**{joined:name!='control_geometry_root'},
            **{k:True for k in inherited},diagnostics=[],physical_qualified=False,body_access_verified=False,
            external_ground_connected=False,rf_node_merge=False)
    monkeypatch.setattr(module,function,lambda observed,*a,**k:deepcopy(assessments[observed['request_binding']['geometry_artifact_id']]))
    return output_evidence,stage,joined,inherited


def test_registered_selector_chain_has_only_explicit_next_operation(selector_evidence):
    data,stage,_,_=selector_evidence;ledger,authority,root,refs,_,_,_=data
    row=subject.register_source(ledger,authority['id'],'selector_source',refs=refs,pdk_source='SYNTHETIC')
    assert row['stage']==stage and len(row['execution_ids'])==4 and row['physical_qualified'] is False
    operation=subject.NEXT_OPERATIONS.get(stage)
    if operation is not None:
        assert subject.plan(ledger,authority['id'],row['id'],operation,pdk_source='SYNTHETIC')['status']=='ready_for_geometry_preparation'
        old=subject.register_source(ledger,authority['id'],'without_control',refs={k:refs[k] for k in subject.REFS},pdk_source='SYNTHETIC')
        result=subject.prepare(ledger,authority['id'],old['id'],operation,root/'must_not_exist','candidate',pdk_source='SYNTHETIC')
        assert result['status']=='blocked_control_evidence' and not (root/'must_not_exist').exists()
    assert not ledger.snapshot()['executions']


@pytest.mark.parametrize('mutation',['wrong_schema','joined_control','lost_inherited','false_positive',
    'wrong_baseline','wrong_request','same_execution','wrong_profile','promoted','diagnostics'])
def test_selector_registration_rechecks_exact_positive_and_independent_control(selector_evidence,mutation):
    data,_,joined,inherited=selector_evidence;ledger,authority,_,refs,rows,assessments,_=data
    gap=assessments['control_geometry_root'];positive=assessments['geometry_root']
    if mutation=='wrong_schema':gap['schema']='metahz.unknown/1'
    elif mutation=='joined_control':gap[joined]=True
    elif mutation=='lost_inherited':gap[inherited[-1]]=False
    elif mutation=='false_positive':positive[joined]=False
    elif mutation=='wrong_baseline':gap['baseline_request_binding']={}
    elif mutation=='wrong_request':gap['request_binding']={}
    elif mutation=='same_execution':rows['control_geometry_root']['execution_id']=rows['geometry_root']['execution_id']
    elif mutation=='wrong_profile':rows['control_geometry_root']['profile']={'wrong':True}
    elif mutation=='promoted':positive['physical_qualified']=True
    elif mutation=='diagnostics':gap['diagnostics']=[{'code':'UNRESOLVED'}]
    with pytest.raises(ValueError):subject.register_source(ledger,authority['id'],'bad_selector',refs=refs,pdk_source='SYNTHETIC')


def test_selector_new_operators_get_recomputed_control_and_block_before_native(selector_evidence,monkeypatch):
    data,stage,_,_=selector_evidence;ledger,authority,root,refs,rows,assessments,rule=data
    operation=subject.NEXT_OPERATIONS.get(stage)
    assert operation is not None
    row=subject.register_source(ledger,authority['id'],'source_for_prepare',refs=refs,pdk_source='SYNTHETIC')
    rule.update(rule_status='VIOLATIONS_FOUND',violation_count=1)
    blocked=subject.prepare(ledger,authority['id'],row['id'],operation,root/'failed_rule','candidate',pdk_source='SYNTHETIC')
    assert blocked['status']=='blocked_process_rules' and not (root/'failed_rule').exists()
    rule.update(rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    current=rows['geometry_root'];current['candidate']={'masters':{}};current['master'].update(id='m',gds_path='phase.gds')
    def copy(master,source,destination):
        (destination/'phase.gds').write_bytes(b'SYNTHETIC');return deepcopy(master)
    monkeypatch.setattr(subject.physical_design,'copy_master',copy)
    key=subject.OPERATIONS[operation][0]
    def operator(scene,manifest,*args,**kwargs):
        assert kwargs['control_assessment']==assessments['control_geometry_root']
        assert kwargs['prior_assessment']==assessments['geometry_root']
        out=deepcopy(manifest);out[key]={'source_geometry_modified':False,'reason':'SYNTHETIC_BLOCKED'}
        return scene,out
    monkeypatch.setitem(subject.OPERATIONS,operation,(key,create_autospec(subject.OPERATIONS[operation][1],side_effect=operator)))
    monkeypatch.setattr(subject.extraction_backend,'prepare',lambda *a,**k:pytest.fail('Blocked source must not prepare native'))
    result=subject.prepare(ledger,authority['id'],row['id'],operation,root/'blocked_geometry','candidate',pdk_source='SYNTHETIC')
    assert result['status']=='blocked_geometry' and result['native_execution']=='not_dispatched'
