"""Operation-local lifecycle tests; geometry/native kernels have separate tests.

Only the expensive admission/geometry kernels are substituted here. The real
batch context, byte witnesses, identities, per-case ordering, cancellation and
partial-output behavior execute. These tests do not assert physical validity.
"""
from copy import deepcopy
from pathlib import Path
import inspect
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import driver_output_access as subject


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix=='.json':path.write_text(json.dumps(value),encoding='utf-8')
    else:yaml_io.write_yaml(path,value,overwrite=path.exists())


@pytest.fixture
def batch_fixture(tmp_path,monkeypatch):
    parent=tmp_path/'parent';native=tmp_path/'parent-native';readback=tmp_path/'parent-readback'
    rules=tmp_path/'parent-rules/result.yaml';pdk=tmp_path/'pdk'
    for path in (parent,native,readback,pdk):path.mkdir()
    rules.parent.mkdir();rules.write_text('rule source')
    profile={'profile_id':'profile_original','profile_root':str(pdk),'semantics':'original'}
    write(native/'extraction-plan.yaml',{'profile':profile})
    dependencies={}
    for name in ('source','native','rule','model','profile','deck','raw','database','receipt'):
        path=tmp_path/(name+'.input');path.write_text('original '+name);dependencies[name]=path
    observed={'request_binding':{'profile_id':profile['profile_id']},'expected_unrouted_baseline_observed':True}
    source_record={'source_binding':{'design_revision_id':'rev_0008'},'top_cell':'PARENT','artifact_id':'parent_original'}
    write(parent/'phase-driver-parent.yaml',source_record)
    (parent/'parent.gds').write_text('original parent')
    selected={'rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE'}
    write(readback/'native-observation.json',dict(observed,selected_process_result=selected))
    deck=tmp_path/'parent-deck';deck.mkdir();(deck/'rules.drc').write_text('source rules')
    write(rules.parent/'process-rule-plan.yaml',{'profile':profile,'source_deck':str(deck),
        'source_layout':str(parent/'parent.gds'),'source_technology':str(dependencies['profile']),
        'source_versions':str(dependencies['model'])})
    state={'captures':0,'admissions':0,'generated':[],'verified':[],'prepared':[],'read':[],
        'after_generate':None,'after_read':None,'before_prepare_write':None,'collect':[]}
    def closure(*args):
        state['captures']+=1
        inputs=subject._Inputs()
        for root in (parent,native,pdk):inputs.tree(root)
        for path in dependencies.values():inputs.add(path)
        state['witness']=inputs
        return inputs
    def admit(*args,**kwargs):
        state['admissions']+=1
        assert state['witness'].files.get(readback/'native-observation.json') is not None
        return deepcopy(observed)
    def profile_capture(self,value):
        # No process profile is fabricated as valid: this fixture substitutes
        # its semantic verifier and retains its explicit model/profile bytes.
        self.add(dependencies['profile']);self.add(dependencies['model'])
    monkeypatch.setattr(subject.baseline,'_inspection_inputs',closure)
    monkeypatch.setattr(subject.baseline,'_inspect_native_current',admit)
    monkeypatch.setattr(subject.baseline,'inspect_native',lambda *a,**k:pytest.fail('Nested public parent capture'))
    monkeypatch.setattr(subject._Inputs,'profile',profile_capture)
    def generate(parent_root,destination,**kwargs):
        assert kwargs['admission']==(source_record,observed)
        out=Path(destination);out.mkdir()
        record={'status':'generated_driver_output_access','artifact_id':kwargs['artifact_id'],
            'omit_via1':kwargs['omit_via1'],'source_parent':str(parent),
            'source_native_job':str(native),'source_readback':str(readback),'source_rules':str(rules),
            'source_binding':source_record['source_binding'],'top_cell':'TEST'}
        write(out/'output-access.yaml',record)
        for name in ('parent.gds','intended-parent.cir','project.json'):(out/name).write_text('fixture '+name)
        state['generated'].append(out)
        if state['after_generate']:state['after_generate'](len(state['generated']),out)
        return record
    def verify(root,*,pdk_source,admission):
        assert admission==(source_record,observed)
        state['verified'].append(Path(root))
        return subject.baseline._yaml(Path(root)/'output-access.yaml'),deepcopy(observed)
    def prepare(root,record,old,*,profile,destination):
        out=Path(destination);out.mkdir();index=len(state['prepared'])
        request={'request_id':'request_'+str(index),'attempt_id':'attempt_'+str(index),'nonce':'nonce_'+str(index),
            'inputs':{kind:{'source_path':str(Path(root)/name)} for kind,name in
                [('layout','parent.gds'),('intended','intended-parent.cir')]}}
        if state['before_prepare_write']:state['before_prepare_write'](index,request)
        write(out/'request.yaml',request);write(out/'extraction-plan.yaml',{'profile':profile,'request':request})
        state['prepared'].append(out)
        return {'request':request,'profile':profile}
    def read(job_dir,source_root,*,pdk_source,verified):
        assert verified[1]==observed
        request=subject.baseline._yaml(Path(job_dir)/'request.yaml')
        record=verified[0];state['read'].append(Path(source_root))
        report={'omit_via1':record['omit_via1'],'device_count':56,'expected_topology_observed':True,
            'all_original_native_partitions_preserved':True,'landings':[],'diagnostics':[]}
        result={'request_binding':{'request_id':request['request_id'],'attempt_id':request['attempt_id']},'assessment':report}
        if state['after_read']:state['after_read'](len(state['read']),result)
        return result
    def collect(path,**kwargs):
        state['collect'].append((path,kwargs));return {'rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE'}
    monkeypatch.setattr(subject,'_generate',generate);monkeypatch.setattr(subject,'_verify',verify)
    monkeypatch.setattr(subject,'_prepare_native',prepare);monkeypatch.setattr(subject,'_inspect_native',read)
    monkeypatch.setattr(subject.baseline,'_collect_rule_result',collect)
    cases=[{'name':name,'omit_via1':control,'source':str(tmp_path/(name+'-source')),
        'native':str(tmp_path/(name+'-native')),'artifact_id':'artifact_'+name}
        for name,control in zip(('positive','missing_via1_sel','missing_via1_sel_n'),subject.CONTROLS)]
    kwargs=dict(native_job=native,readback=readback,rule_result=rules,pdk_source=pdk,profile=profile,cases=cases,
        receipt_path=tmp_path/'prepare-receipt.yaml')
    return dict(parent=parent,kwargs=kwargs,state=state,dependencies=dependencies,root=tmp_path)


def prepare(f):return subject.prepare_batch(f['parent'],**f['kwargs'])


def read_kwargs(f):
    rule=f['root']/'selected/process-rule-result.yaml';rule.parent.mkdir()
    rule.write_text('selected result');deck=f['root']/'selected-source-deck';deck.mkdir();(deck/'rules.drc').write_text('rules')
    for name in ('technology','versions'):(f['root']/name).write_text(name)
    write(rule.parent/'process-rule-plan.yaml',{'profile':f['kwargs']['profile'],'source_deck':str(deck),
        'source_layout':str(Path(f['kwargs']['cases'][0]['source'])/'parent.gds'),
        'source_technology':str(f['root']/'technology'),'source_versions':str(f['root']/'versions')})
    return dict(pdk_source=f['kwargs']['pdk_source'],destination=f['root']/'readback',selected_rule_result=rule)


def test_three_case_prepare_and_readback_each_admit_once(batch_fixture):
    f=batch_fixture;rows=prepare(f);s=f['state']
    assert s['captures']==s['admissions']==1 and len(s['generated'])==len(s['verified'])==len(s['prepared'])==3
    assert rows==f['kwargs']['cases']
    result=subject.inspect_batch(rows,**read_kwargs(f))
    assert s['captures']==s['admissions']==2 and len(s['read'])==3 and len(s['verified'])==6
    assert len(s['collect'])==3 and len(result['cases'])==3
    assert subject.baseline._yaml(f['root']/'readback/batch-receipt.yaml')['status']=='COMPLETED'


@pytest.mark.parametrize('mutate_output',[False,True])
def test_optional_projection_uses_same_complete_admission_and_final_witness(batch_fixture,monkeypatch,mutate_output):
    from metaclaw_solvers.rfic_array import parent_projection
    f=batch_fixture;rows=prepare(f);state=f['state'];kwargs=read_kwargs(f)
    path=Path(rows[0]['source'])/'output-access.yaml'
    record=subject.baseline._yaml(path);record['installed']=[];write(path,record)
    def project(record,base,root,*,additions):
        assert len(state['read'])==3 and state['admissions']==2 and len(state['collect'])==3
        assert record['artifact_id']==rows[0]['artifact_id'] and additions==[]
        return {'projection':{'synthetic':'only a lifecycle fixture'},'binding':{'synthetic':True}}
    monkeypatch.setattr(parent_projection,'_source_projection',project)
    original_add=subject._Inputs.add
    def add(self,path):
        result=original_add(self,path)
        if mutate_output and Path(path).name=='geometry-binding.json':
            (Path(path).parent/'geometry-projection.json').write_text('{"changed":true}')
        return result
    monkeypatch.setattr(subject._Inputs,'add',add)
    if mutate_output:
        with pytest.raises(ValueError,match='changed'):subject.inspect_batch(rows,**kwargs,include_projection=True)
        assert subject.baseline._yaml(f['root']/'readback/batch-receipt.yaml')['status']=='FAILED'
    else:
        result=subject.inspect_batch(rows,**kwargs,include_projection=True)
        assert len(result['cases'])==3 and 'projection' not in result
        assert json.loads((f['root']/'readback/geometry-binding.json').read_text())=={'synthetic':True}
        assert subject.baseline._yaml(f['root']/'readback/batch-receipt.yaml')['status']=='COMPLETED'
    assert state['captures']==state['admissions']==2


@pytest.mark.parametrize('value',[None,0,1,'true',{}])
def test_projection_switch_cannot_trigger_implicit_work(batch_fixture,value):
    f=batch_fixture
    with pytest.raises(ValueError,match='boolean'):
        subject.inspect_batch(f['kwargs']['cases'],**read_kwargs(f),include_projection=value)
    assert f['state']['captures']==0


def test_second_public_batch_repeats_fresh_parent_admission(batch_fixture):
    f=batch_fixture;prepare(f)
    for row in f['kwargs']['cases']:
        row['artifact_id']+='_second';row['source']+='-second';row['native']+='-second'
    f['kwargs']['receipt_path']=f['root']/'prepare-second.yaml'
    prepare(f)
    assert f['state']['captures']==f['state']['admissions']==2 and len(f['state']['generated'])==6


@pytest.mark.parametrize('kind',['source','native','rule','model','profile','deck','raw','database','receipt'])
def test_prepare_rejects_mutation_between_cases_and_retains_partial(batch_fixture,kind):
    f=batch_fixture
    def mutate(index,out):
        if index==2:
            path=f['dependencies'][kind];path.write_bytes(b'X'*len(path.read_bytes()))
    f['state']['after_generate']=mutate
    with pytest.raises(ValueError,match='changed'):prepare(f)
    receipt=subject.baseline._yaml(f['kwargs']['receipt_path'])
    assert receipt['status']=='FAILED' and len(receipt['completed_cases'])==1
    assert len(f['state']['prepared'])==1 and len(f['state']['generated'])==2
    assert (f['state']['generated'][1]/'output-access.yaml').is_file()


def test_prepare_preserves_first_case_output_currentness(batch_fixture):
    f=batch_fixture
    def mutate(index,out):
        if index==2:(f['state']['generated'][0]/'parent.gds').write_text('changed')
    f['state']['after_generate']=mutate
    with pytest.raises(ValueError,match='changed'):prepare(f)
    assert len(f['state']['prepared'])==1


def test_prepare_kernel_failure_retains_partial_without_continuing(batch_fixture):
    f=batch_fixture
    def fail(index,out):
        if index==2:raise ValueError('independent reopened-mask guard failed')
    f['state']['after_generate']=fail
    with pytest.raises(ValueError,match='reopened-mask'):prepare(f)
    assert len(f['state']['generated'])==2 and len(f['state']['prepared'])==1
    assert (f['state']['generated'][1]/'parent.gds').exists()
    assert subject.baseline._yaml(f['kwargs']['receipt_path'])['status']=='FAILED'


@pytest.mark.parametrize('mutation',['artifact','path','overlap','boolean_control'])
def test_duplicate_or_wrong_case_identity_refuses_before_admission(batch_fixture,mutation):
    f=batch_fixture;cases=f['kwargs']['cases']
    if mutation=='artifact':cases[1]['artifact_id']=cases[0]['artifact_id']
    if mutation=='path':cases[1]['source']=cases[0]['source']
    if mutation=='overlap':cases[1]['source']=str(Path(cases[0]['source'])/'child')
    if mutation=='boolean_control':cases[1]['omit_via1']=False
    with pytest.raises(ValueError):prepare(f)
    assert f['state']['admissions']==0 and not f['state']['generated']


@pytest.mark.parametrize('where',['parent','profile','parent_native','parent_readback','planned_source','planned_native','input_file'])
def test_prepare_receipt_cannot_mutate_any_input_or_case_namespace(batch_fixture,where):
    f=batch_fixture
    destinations={'parent':f['parent']/'new.yaml','profile':f['kwargs']['pdk_source']/'new.yaml',
        'parent_native':f['kwargs']['native_job']/'new.yaml','parent_readback':f['kwargs']['readback']/'new.yaml',
        'planned_source':Path(f['kwargs']['cases'][0]['source'])/'new.yaml',
        'planned_native':Path(f['kwargs']['cases'][0]['native'])/'new.yaml',
        'input_file':f['dependencies']['model']/'new.yaml'}
    target=destinations[where];f['kwargs']['receipt_path']=target
    original={path:path.read_bytes() for path in f['root'].rglob('*') if path.is_file()}
    with pytest.raises(ValueError,match='disjoint'):prepare(f)
    assert not target.exists() and f['state']['admissions']==0 and not f['state']['generated']
    assert {path:path.read_bytes() for path in f['root'].rglob('*') if path.is_file()}==original


@pytest.mark.parametrize('key',['source','native'])
def test_prepare_case_cannot_be_created_within_captured_parent(batch_fixture,key):
    f=batch_fixture;f['kwargs']['cases'][0][key]=str(f['parent']/('new-'+key))
    with pytest.raises(ValueError,match='disjoint'):prepare(f)
    assert not (f['parent']/('new-'+key)).exists() and f['state']['admissions']==0


def test_wrong_profile_same_id_refuses_before_parent_replay(batch_fixture):
    f=batch_fixture;f['kwargs']['profile']['semantics']='changed'
    with pytest.raises(ValueError,match='complete admitted parent profile'):prepare(f)
    assert f['state']['admissions']==0 and not f['state']['generated']


@pytest.mark.parametrize('key',['request_id','attempt_id','nonce'])
def test_prepared_duplicate_native_identity_fails_and_preserves_both_plans(batch_fixture,key):
    f=batch_fixture
    def duplicate(index,request):
        if index==1:request[key]=subject.baseline._yaml(f['state']['prepared'][0]/'request.yaml')[key]
    f['state']['before_prepare_write']=duplicate
    with pytest.raises(ValueError,match='native case identity'):prepare(f)
    receipt=subject.baseline._yaml(f['kwargs']['receipt_path'])
    assert receipt['status']=='FAILED' and len(receipt['completed_cases'])==1
    assert len(f['state']['prepared'])==2 and all((path/'extraction-plan.yaml').exists() for path in f['state']['prepared'])


def test_cancel_between_cases_keeps_completed_and_partial_inputs(batch_fixture):
    f=batch_fixture;cancel=[False]
    def stop(index,out):
        if index==2:
            (out/'cancel.requested').write_text('cancel');cancel[0]=True
    f['state']['after_generate']=stop;f['kwargs']['cancelled']=lambda:cancel[0]
    with pytest.raises(InterruptedError):prepare(f)
    receipt=subject.baseline._yaml(f['kwargs']['receipt_path'])
    assert receipt['status']=='CANCELLED' and len(receipt['completed_cases'])==1
    assert (f['state']['generated'][1]/'cancel.requested').is_file()


@pytest.mark.parametrize('kind',['source','native','rule','model','profile','deck','raw','database','receipt'])
@pytest.mark.parametrize('stage',[2,3])
def test_readback_rejects_late_dependency_mutation_with_retained_observation(batch_fixture,kind,stage):
    f=batch_fixture;rows=prepare(f);kwargs=read_kwargs(f)
    def mutate(index,result):
        if index==stage:f['dependencies'][kind].write_text('changed during saved readback')
    f['state']['after_read']=mutate
    with pytest.raises(ValueError,match='changed|Bounded immutable inspection input required'):subject.inspect_batch(rows,**kwargs)
    assert len(f['state']['read'])==stage
    assert (kwargs['destination']/(rows[stage-1]['name']+'-native-observation.json')).exists()
    assert subject.baseline._yaml(kwargs['destination']/'batch-receipt.yaml')['status']=='FAILED'
    assert not (kwargs['destination']/'summary.yaml').exists()


def test_readback_captures_future_cases_before_first_database(batch_fixture):
    f=batch_fixture;rows=prepare(f);kwargs=read_kwargs(f)
    def mutate(index,result):
        if index==1:(Path(rows[2]['source'])/'parent.gds').write_text('future case changed')
    f['state']['after_read']=mutate
    with pytest.raises(ValueError,match='changed|Bounded immutable inspection input required'):subject.inspect_batch(rows,**kwargs)
    assert len(f['state']['read'])==1


@pytest.mark.parametrize('where',['parent','profile','case_source','case_native','selected_rules','input_file'])
def test_readback_output_disjoins_all_inputs_before_mkdir(batch_fixture,where):
    f=batch_fixture;rows=prepare(f);kwargs=read_kwargs(f)
    destinations={'parent':f['parent']/'new','profile':f['kwargs']['pdk_source']/'new',
        'case_source':Path(rows[0]['source'])/'new','case_native':Path(rows[2]['native'])/'new',
        'selected_rules':Path(kwargs['selected_rule_result']).parent/'new',
        'input_file':f['dependencies']['model']/'new'}
    target=destinations[where];kwargs['destination']=target
    original={path:path.read_bytes() for path in f['root'].rglob('*') if path.is_file()}
    with pytest.raises(ValueError,match='disjoint'):subject.inspect_batch(rows,**kwargs)
    assert not target.exists() and f['state']['admissions']==1 and not f['state']['read']
    assert {path:path.read_bytes() for path in f['root'].rglob('*') if path.is_file()}==original


def test_readback_cancellation_retains_case_and_blocks_later_database(batch_fixture):
    f=batch_fixture;rows=prepare(f);kwargs=read_kwargs(f);cancel=[False]
    def stop(index,result):
        if index==1:cancel[0]=True
    f['state']['after_read']=stop
    with pytest.raises(InterruptedError):subject.inspect_batch(rows,**kwargs,cancelled=lambda:cancel[0])
    assert len(f['state']['read'])==1
    assert (kwargs['destination']/'positive-native-observation.json').exists()
    assert subject.baseline._yaml(kwargs['destination']/'batch-receipt.yaml')['status']=='CANCELLED'


@pytest.mark.parametrize('kind',['request_id','attempt_id','nonce','profile','parent','artifact','control'])
def test_readback_rejects_cross_case_identity_and_context(batch_fixture,kind):
    f=batch_fixture;rows=prepare(f);kwargs=read_kwargs(f);target=Path(rows[1]['native'])/'extraction-plan.yaml'
    plan=subject.baseline._yaml(target)
    if kind in ('request_id','attempt_id','nonce'):
        plan['request'][kind]=subject.baseline._yaml(Path(rows[0]['native'])/'extraction-plan.yaml')['request'][kind]
        write(target,plan)
    elif kind=='profile':
        plan['profile']['semantics']='wrong';write(target,plan)
    else:
        target=Path(rows[1]['source'])/'output-access.yaml';record=subject.baseline._yaml(target)
        if kind=='parent':record['source_parent']=str(f['kwargs']['readback'])
        if kind=='artifact':record['artifact_id']='different_artifact'
        if kind=='control':record['omit_via1']=1
        write(target,record)
    with pytest.raises(ValueError):subject.inspect_batch(rows,**kwargs)
    assert len(f['state']['read'])==1


def test_nonpassing_actual_case_is_retained_and_stops_batch(batch_fixture):
    f=batch_fixture;rows=prepare(f);kwargs=read_kwargs(f)
    def failed(index,result):
        if index==2:
            result['assessment']['expected_topology_observed']=False
            result['assessment']['diagnostics']=[{'code':'ORIGINAL_X_SUPPORT_UNAVAILABLE'}]
    f['state']['after_read']=failed
    with pytest.raises(ValueError,match='topology failed'):subject.inspect_batch(rows,**kwargs)
    receipt=subject.baseline._yaml(kwargs['destination']/'batch-receipt.yaml')
    assert receipt['status']=='FAILED' and len(receipt['completed_cases'])==2
    assert not receipt['completed_cases'][-1]['expected_topology_observed']
    assert len(f['state']['read'])==2 and not (kwargs['destination']/'summary.yaml').exists()


def test_witness_bounds_tree_membership_and_same_length_mutation(tmp_path):
    root=tmp_path/'inputs';root.mkdir();path=root/'model.sp';path.write_bytes(b'abcd')
    inputs=subject._Inputs();inputs.tree(root);inputs.current()
    path.write_bytes(b'abce')
    with pytest.raises(ValueError,match='changed'):inputs.current()
    path.write_bytes(b'abcd');extra=root/'extra';extra.write_bytes(b'x')
    with pytest.raises(ValueError,match='membership'):inputs.current()
    extra.unlink();inputs.current();inputs.MAX_BYTES=4
    with pytest.raises(ValueError,match='[Bb]ound'):
        extra.write_bytes(b'x');inputs.add(extra)


def test_standalone_public_apis_expose_no_admission_or_cache_parameter():
    for function in (subject.generate,subject.verify,subject.prepare_native,subject.inspect_native):
        assert not {'admission','verified','context','cache'}&set(inspect.signature(function).parameters)


def test_standalone_admission_still_calls_public_complete_reader(batch_fixture,monkeypatch):
    f=batch_fixture;calls=[]
    def public(native,parent,*,pdk_source):
        calls.append((native,parent,pdk_source))
        return {'request_binding':{'profile_id':'profile_original'},'expected_unrouted_baseline_observed':True}
    monkeypatch.setattr(subject.baseline,'inspect_native',public)
    monkeypatch.setattr(subject.baseline,'_inspect_native_current',lambda *a,**k:pytest.fail('Standalone private bypass'))
    source,report=subject._admit(f['parent'],f['kwargs']['native_job'],f['kwargs']['readback'],f['kwargs']['rule_result'],f['kwargs']['pdk_source'])
    assert len(calls)==1 and report['expected_unrouted_baseline_observed'] is True
    assert source['artifact_id']=='parent_original'


@pytest.mark.parametrize('mutation',['report','rules','false_baseline'])
def test_complete_retained_admission_must_match_current_reader(batch_fixture,mutation):
    f=batch_fixture;path=f['kwargs']['readback']/'native-observation.json'
    value=json.loads(path.read_text())
    if mutation=='report':value['extra_claim']=True
    elif mutation=='rules':value['selected_process_result']['unexpected']='forged'
    else:value['expected_unrouted_baseline_observed']=False
    write(path,value)
    with pytest.raises(ValueError,match='Exact'):prepare(f)
    assert f['state']['captures']==f['state']['admissions']==1 and not f['state']['generated']


def test_currentness_surrounds_private_parent_reader(batch_fixture,monkeypatch):
    f=batch_fixture;original=subject.baseline._inspect_native_current
    def mutate(*args,**kwargs):
        result=original(*args,**kwargs)
        path=f['dependencies']['database'];path.write_bytes(b'X'*len(path.read_bytes()))
        return result
    monkeypatch.setattr(subject.baseline,'_inspect_native_current',mutate)
    with pytest.raises(ValueError,match='changed'):prepare(f)
    assert not f['state']['generated'] and not f['state']['collect']


def test_future_native_case_captured_before_parent_admission(batch_fixture,monkeypatch):
    f=batch_fixture;rows=prepare(f);kwargs=read_kwargs(f)
    target=Path(rows[2]['native'])/'database.l2n';target.write_bytes(b'original')
    original=subject.baseline._inspect_native_current
    def mutate(*args,**kw):
        result=original(*args,**kw);target.write_bytes(b'changed!');return result
    monkeypatch.setattr(subject.baseline,'_inspect_native_current',mutate)
    with pytest.raises(ValueError,match='changed'):subject.inspect_batch(rows,**kwargs)
    assert not f['state']['read'] and not kwargs['destination'].exists()


def test_selected_rule_recollection_stays_inside_same_witness(batch_fixture,monkeypatch):
    f=batch_fixture;original=subject.baseline._collect_rule_result
    def mutate(*args,**kwargs):
        result=original(*args,**kwargs)
        (f['root']/'parent-deck/rules.drc').write_bytes(b'changed rule')
        return result
    monkeypatch.setattr(subject.baseline,'_collect_rule_result',mutate)
    with pytest.raises(ValueError,match='changed'):prepare(f)
    assert f['state']['captures']==1 and not f['state']['generated']


@pytest.mark.parametrize('mutation',['add','remove','empty_directory'])
def test_batch_checks_complete_membership_between_cases(batch_fixture,mutation):
    f=batch_fixture
    def mutate(index,out):
        if index!=2:return
        if mutation=='add':(f['parent']/'new-source').write_bytes(b'new')
        elif mutation=='remove':(f['parent']/'parent.gds').unlink()
        else:(f['parent']/'empty').mkdir()
    f['state']['after_generate']=mutate
    with pytest.raises((ValueError,FileNotFoundError)):prepare(f)
    assert len(f['state']['prepared'])==1


def test_augmented_closure_is_bounded_before_parent_replay(batch_fixture,monkeypatch):
    f=batch_fixture;original=subject.baseline._inspection_inputs
    def capacity(*args):
        witness=original(*args);witness.MAX_BYTES=witness.retained_size
        return witness
    monkeypatch.setattr(subject.baseline,'_inspection_inputs',capacity)
    with pytest.raises(ValueError,match='[Bb]ound'):prepare(f)
    assert f['state']['captures']==1 and not f['state']['admissions'] and not f['state']['generated']


def test_receipt_reports_actual_augmented_capture_not_estimate(batch_fixture):
    f=batch_fixture;prepare(f)
    receipt=subject.baseline._yaml(f['kwargs']['receipt_path']);inputs=f['state']['witness']
    assert receipt['input_witness']=={'captured_bytes':inputs.size,'retained_bytes':inputs.retained_size,'file_count':len(inputs.files),
        'tree_count':len(inputs.trees),'maximum_bytes':640*1024**2}
    assert subject._Inputs is subject.baseline._InspectionInputs


def test_cancel_marker_in_captured_tree_stops_without_next_case(batch_fixture):
    f=batch_fixture;marker=f['kwargs']['native_job']/'cancel.requested'
    def stop(index,out):
        if index==2:marker.write_text('cancel')
    f['state']['after_generate']=stop;f['kwargs']['cancelled']=marker.exists
    with pytest.raises(InterruptedError) as error:prepare(f)
    assert len(f['state']['prepared'])==1
    assert any('membership' in note for note in error.value.__notes__)
    assert subject.baseline._yaml(f['kwargs']['receipt_path'])['status']=='CANCELLED'


@pytest.mark.parametrize('where',['source','receipt'])
def test_batch_refuses_lexical_parent_traversal_before_capture(batch_fixture,where):
    f=batch_fixture;path=f['root']/'child'/'..'/'output'
    if where=='source':f['kwargs']['cases'][0]['source']=str(path)
    else:f['kwargs']['receipt_path']=path
    with pytest.raises(ValueError,match='traversal'):prepare(f)
    assert f['state']['captures']==0 and not f['state']['generated']


@pytest.mark.parametrize('scope',['worker','campaign','codesign','source','native','rules'])
def test_native20_runner_cancellation_scope(tmp_path,scope,monkeypatch):
    """Execute only the runner's pure cancellation predicate, never its dispatch."""
    import ast
    repo=Path(__file__).resolve().parents[4]
    path=repo/'tmp/rfic-codesign08/run_driver_outputs_20.py'
    if not path.exists():pytest.skip('Root-only local execution helper is not distributed')
    tree=ast.parse(path.read_text(encoding='utf-8'))
    definition=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cancellation_requested')
    namespace={'Path':Path}
    exec(compile(ast.Module(body=[definition],type_ignores=[]),str(path),'exec'),namespace)
    worker=tmp_path/'owned-software';worker.mkdir();monkeypatch.chdir(worker)
    root=tmp_path/'campaign'/'codesign';source=root/'source';native=root/'native';rules=root/'rules'
    for directory in (source,native,rules):directory.mkdir(parents=True)
    check=lambda:namespace['cancellation_requested'](root,(source,native),rules)
    assert check() is False
    locations={'worker':worker,'campaign':root.parent,'codesign':root,'source':source,'native':native,'rules':rules}
    (locations[scope]/'cancel.requested').write_text('synthetic cancellation')
    assert check() is True
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
        and n.func.attr in ('run_prepared','run')]
    assert len(calls)==2
    assert all(any(k.arg=='cancelled' and isinstance(k.value,ast.Name) and k.value.id=='cancelled'
        for k in call.keywords) for call in calls)


@pytest.mark.parametrize('helper',['prepare_driver_outputs_20.py','read_driver_outputs_20.py'])
@pytest.mark.parametrize('scope',['worker','campaign','codesign','source','native','rules'])
def test_software_helpers_observe_same_cancellation_scope(tmp_path,monkeypatch,helper,scope):
    import ast
    path=Path(__file__).resolve().parents[4]/'tmp/rfic-codesign08'/helper
    if not path.exists():pytest.skip('Root-only local execution helper is not distributed')
    tree=ast.parse(path.read_text(encoding='utf-8'))
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='cancelled' for t in n.targets))
    worker=tmp_path/'worker';worker.mkdir();monkeypatch.chdir(worker)
    root=tmp_path/'campaign'/'codesign';source=root/'source';native=root/'native'
    rules=root/'process-driver-output-access-main_core-20';out=root/'readback'
    for directory in (source,native,rules,out):directory.mkdir(parents=True)
    namespace={'Path':Path,'root':root,'out':out,'cases':[{'source':str(source),'native':str(native)}]}
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),str(path),'exec'),namespace)
    check=namespace['cancelled'];assert check() is False
    locations={'worker':worker,'campaign':root.parent,'codesign':root,'source':source,'native':native,'rules':rules}
    (locations[scope]/'cancel.requested').write_text('synthetic cancel')
    assert check() is True


def test_baseline_closure_retains_fixture_file_models_views_and_canonical_sources(tmp_path,monkeypatch):
    """Fixture paths are actual record FILES, as in driver03 preparation.json."""
    from metaclaw_solvers.rfic_amplifier import layout as layout_io
    root=tmp_path/'campaign';root.mkdir();parent=root/'parent';parent.mkdir()
    pdk_repo=tmp_path/'pdk'
    pdk=pdk_repo/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib';pdk.mkdir(parents=True)
    model=pdk.parents[2]/'ngspice/models/device.lib';model.parent.mkdir(parents=True);model.write_text('actual model signature')
    (pdk/'tech.json').write_text('{}');asset=tmp_path/'assets';asset.mkdir();(asset/'SG13G2.xml').write_text('layers')
    monkeypatch.setattr(layout_io,'ASSETS',asset)
    def source(name):
        path=root/name;path.mkdir();(path/'cell.gds').write_text('finite original')
        write(path/'process-geometry.json',{'masters':{'m':{'gds_path':'cell.gds'}}})
        for filename in ('geometry-projection.json','project.json','pc_ch_00.sp'):(path/filename).write_text('{}')
        return path
    phase=source('phase-sel-complement-positive-18c');old=source('phase-sel-stem-positive-17')
    phase_read=root/'phase-sel-complement-readback-18c';phase_read.mkdir();(phase_read/'summary.yaml').write_text('retained')
    (root/'phase-sel-stem-readback-17').mkdir()
    native=root/'native-phase-sel-complement-positive-18c';native.mkdir();(native/'receipt').write_text('receipt')
    (root/'native-phase-sel-stem-positive-17').mkdir()
    rule=root/'selected.yaml';rule.write_text('selected actual')
    readback=root/'readback';readback.mkdir()
    driver=root/'driver';driver.mkdir();view=pdk_repo/'ihp-sg13g2/libs.ref/cell.spice';view.parent.mkdir(parents=True);view.write_text('primitive models')
    write(driver/'driver.json',{'source_files':{'spice':str(view.relative_to(pdk_repo))}})
    prep=root/'driver-prepared';prep.mkdir();(prep/'job').mkdir()
    fixture=root/'fixture';fixture.mkdir();write(fixture/'fixture.json',{'oracle':'fixed'});(fixture/'layout.gds').write_text('fixture masks')
    write(prep/'preparation.json',{'pdk_source':str(pdk_repo),'capability':{'positive':{'job':str(native),'fixture':str(fixture/'fixture.json')}}})
    write(parent/'phase-driver-parent.yaml',{'source_phase_root':str(phase),'source_driver_root':str(driver),
        'phase_evidence':{'readback':str(phase_read),'main_core_result':str(rule)},
        'driver_evidence':{'preparation':str(prep),'main_core_result':str(rule)}})
    write(root/'phase-sel-complement-cases-18c.yaml',{'cases':[{'case':'positive','source':str(phase),'native':str(native)}]})
    monkeypatch.setattr(subject._Inputs,'native',lambda self,path:self.tree(path))
    monkeypatch.setattr(subject._Inputs,'rules',lambda self,path:self.add(path))
    inputs=subject._baseline_inputs(parent,native,readback,rule,pdk)
    for path in (model,view,fixture/'fixture.json',fixture/'layout.gds',phase/'process-geometry.json',old/'cell.gds',rule):
        assert path.resolve() in inputs.files
    model.write_text('different model signature')
    with pytest.raises(ValueError,match='changed|Bounded immutable inspection input required'):inputs.current()
