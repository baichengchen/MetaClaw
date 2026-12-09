"""Synthetic policy/adapter regressions; these tests launch no native process."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import component_campaign as search
from metaclaw_solvers.rfic_array import component_execution as execution
from metaclaw_solvers.rfic_array import component_campaign_worker as worker
from metaclaw_solvers.rfic_array.tests.test_engineering_campaign import case
from metaclaw_solvers.rfic_array.tests.test_codesign_scope import complete,expand
from metaclaw_solvers.rfic_array.tests.test_component_campaign import project,request,FixtureEvaluator


class MathematicalEvaluator(FixtureEvaluator):
    def evaluate(self,req,path,*,ledger,cancel_check=None):
        self.calls.append(deepcopy(req));path.mkdir(parents=True)
        result=self.result(req);yaml_io.write_yaml(path/'fixture.yaml',result)
        return result


def test_completion_exceeds_old_budgets_but_preserves_search_and_original_ledger(case):
    bank,authority=case[:2];complete(case);expand(case)
    allocation=deepcopy(bank.allocation);root=Path(authority['execution_root'])/'search'
    req=request(count=1);req['budget']['wall_seconds']=1
    search.create_campaign(root,project(),req,ledger=bank,execution_authority=authority['id'])
    evaluator=MathematicalEvaluator()
    result=search.run_campaign(root,ledger=bank,execution_authority=authority['id'],
        evaluator=evaluator,max_new_candidates=3)
    assert result['status']=='paused' and len(result['candidates'])==3
    assert [r['parameters']['cq_ff'] for r in result['candidates']]==[40.,41.,42.]
    assert result['requested_budget_superseded']==req['budget']
    assert result['ledger_root']==str(bank.store.root) and bank.allocation==allocation
    assert result['physical_qualified'] is False and result['evidence_domain']=='fixture'
    assert search.replay_campaign(root)['status']=='verified'
    with pytest.raises(ValueError):search.run_campaign(root,ledger=bank,evaluator=evaluator)


def test_completion_cannot_be_enabled_by_argument_without_persisted_authority(case):
    with pytest.raises(ValueError):execution.NativeCompletionExecution(case[0],case[1]['id'])
    complete(case)
    with pytest.raises(ValueError):execution.NativeCompletionExecution(case[0],case[1]['id'])


def test_unknown_prior_worker_blocks_component_context(case):
    complete(case);expand(case)
    with case[0].run(family='channel_rf',case='synthetic_unknown',engine='none',timeout_seconds=None) as charge:
        charge['worker_completion_status']='unknown'
    with pytest.raises(RuntimeError):execution.NativeCompletionExecution(case[0],case[1]['id'])


def test_native_supervisor_counts_identity_and_solve_and_keeps_none_deadline(case,monkeypatch):
    complete(case);expand(case);context=execution.NativeCompletionExecution(case[0],case[1]['id'])
    root=Path(case[1]['execution_root'])/'candidate';root.mkdir(parents=True)
    calls=[]
    def run(ledger,**kwargs):
        calls.append(kwargs);path=Path(kwargs['job_dir']);path.mkdir(exist_ok=True)
        if kwargs['family']=='software':
            (path/'stdout.log').write_text('ngspice-47 : synthetic test',encoding='utf-8')
            (path/'stderr.log').write_text('',encoding='utf-8')
        return {'ledger_receipt':{'id':'synthetic','status':'process_completed'},'exit_code':0,'pid':1}
    monkeypatch.setattr(execution.campaign,'run_command',run)
    result=context.execute(['synthetic-ngspice','-n','-b'],root,{})
    assert [c['family'] for c in calls]==['software','channel_rf']
    assert all(c['timeout_seconds'] is None and c['memory_bytes']==2*1024**3 for c in calls)
    assert calls[1]['operation']=='component_dc_ac'
    assert result['receipt_id']=='synthetic'


def test_native_identity_failure_never_reaches_solve(case,monkeypatch):
    complete(case);expand(case);context=execution.NativeCompletionExecution(case[0],case[1]['id'])
    root=Path(case[1]['execution_root'])/'candidate';root.mkdir(parents=True)
    calls=[]
    def run(ledger,**kwargs):
        calls.append(kwargs);path=Path(kwargs['job_dir']);path.mkdir()
        (path/'stdout.log').write_text('wrong executable',encoding='utf-8');(path/'stderr.log').touch()
        return {}
    monkeypatch.setattr(execution.campaign,'run_command',run)
    with pytest.raises(ValueError,match='ngspice-47'):context.execute(['fake'],root,{})
    assert len(calls)==1 and not (root/'native-receipt.yaml').exists()


def test_worker_creates_pointer_not_new_allocation_and_preserves_resume(case,monkeypatch,tmp_path):
    complete(case);expand(case);bank,authority=case[:2]
    case[3].mkdir(exist_ok=True)
    runtime=tmp_path/'runtime';original=runtime/'aabbccddeeff';original.mkdir(parents=True)
    doc={'job_id':original.name,'project':project(),'campaign':request(count=1),
        'completion_engine':{'campaign_ledger':str(bank.store.root),'authority_ref':authority['id']}}
    yaml_io.write_yaml(original/'request.yaml',doc)
    monkeypatch.setattr(worker.component_campaign,'run_campaign',lambda *a,**k:None)
    worker.run_completion(original,doc)
    pointer=yaml_io.read_yaml(original/'campaign-location.yaml')
    assert pointer['ledger_root']==str(bank.store.root)
    assert not (original/'allocation.yaml').exists() and not (original/'allocation').exists()
    second=runtime/'112233445566';second.mkdir()
    resumed=dict(doc,job_id=second.name,campaign_owner_run_id=original.name)
    worker.run_completion(second,resumed)
    assert yaml_io.read_yaml(original/'campaign-location.yaml')==pointer
    changed=deepcopy(resumed);changed['campaign']['initial_step']=2
    with pytest.raises(ValueError,match='original'):worker.run_completion(second,changed)


def test_cancelled_worker_does_not_allocate_or_search(case,monkeypatch,tmp_path):
    complete(case);expand(case)
    case[3].mkdir(exist_ok=True)
    root=tmp_path/'aabbccddeeff';root.mkdir();(root/'cancel.requested').touch()
    doc={'job_id':root.name,'project':project(),'campaign':request(),
        'completion_engine':{'campaign_ledger':str(case[0].store.root),'authority_ref':case[1]['id']}}
    yaml_io.write_yaml(root/'request.yaml',doc)
    monkeypatch.setattr(worker.component_campaign,'create_campaign',lambda *a,**k:pytest.fail('Cancelled'))
    assert worker.run_completion(root,doc)==0
    assert case[0].snapshot()['executions']==[]


def test_switch_completion_delegates_without_old_timeout_or_unrecorded_version(case,monkeypatch):
    from metaclaw_solvers.rfic_array import switch_native,component_mapping
    complete(case);expand(case)
    context=execution.NativeCompletionExecution(case[0],case[1]['id'])
    req=component_mapping.native_request(project('phase_cell'),'pc_ch_05',[60e9],state=0)
    root=Path(case[1]['execution_root'])/'switch';calls=[]
    monkeypatch.setattr(switch_native,'_snapshot_models',lambda p:Path('SYNTHETIC.exe'))
    monkeypatch.setattr(switch_native,'native_version',lambda:pytest.fail('Unrecorded version probe'))
    monkeypatch.setattr(switch_native.subprocess,'Popen',lambda *a,**k:pytest.fail('Old timer supervisor'))
    def execute(command,path,env):
        calls.append(command);(path/'native.log').write_text('synthetic parse fixture',encoding='utf-8')
    monkeypatch.setattr(context,'execute',execute)
    monkeypatch.setattr(context,'validated',lambda path,request:calls.append(request))
    monkeypatch.setattr(switch_native,'replay',lambda *a:{'execution':{}})
    result=switch_native.evaluate(req,root,ledger=case[0],execution_context=context)
    assert result['execution']['native_launches']==1 and len(calls)==2


def test_failed_switch_parse_never_writes_success_marker(case,monkeypatch):
    from metaclaw_solvers.rfic_array import switch_native,component_mapping
    complete(case);expand(case)
    context=execution.NativeCompletionExecution(case[0],case[1]['id'])
    req=component_mapping.native_request(project('phase_cell'),'pc_ch_05',[60e9],state=0)
    root=Path(case[1]['execution_root'])/'failed-switch'
    monkeypatch.setattr(switch_native,'_snapshot_models',lambda p:Path('SYNTHETIC.exe'))
    monkeypatch.setattr(context,'execute',lambda command,path,env:(path/'native.log').write_text('doAnalyses: failed',encoding='utf-8'))
    monkeypatch.setattr(context,'validated',lambda *a:pytest.fail('Failed analysis cannot be marked parsed'))
    with pytest.raises(RuntimeError,match='analysis failed'):
        switch_native.evaluate(req,root,ledger=case[0],execution_context=context)
    assert not (root/'native-analysis-validation.yaml').exists()


def test_amplifier_completion_preserves_request_and_delegates_typed_context(case,monkeypatch):
    from metaclaw_solvers.rfic_array import amplifier,component_mapping
    complete(case);expand(case)
    context=execution.NativeCompletionExecution(case[0],case[1]['id'])
    req=component_mapping.native_request(project(),'pa_ch_05',[60e9])
    root=Path(case[1]['execution_root'])/'amp';seen=[]
    monkeypatch.setattr(amplifier.native_boundary,'run_reference_fixture',
        lambda *a,**k:seen.append(k) or {'solver':{'synthetic':True}})
    monkeypatch.setattr(amplifier,'_dc',lambda *a:{})
    monkeypatch.setattr(amplifier,'_result',lambda *a,**k:{'physical_qualified':False})
    monkeypatch.setattr(context,'validated',lambda *a:None)
    result=amplifier.evaluate(req,root,ledger=case[0],execution_context=context)
    assert seen[0]['execution_context'] is context and seen[0]['ledger'] is case[0]
    assert result['physical_qualified'] is False
