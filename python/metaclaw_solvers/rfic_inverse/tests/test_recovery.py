"""Recovery artifact selection tests; no synthetic native proof is promoted."""
import pytest
from copy import deepcopy
from types import SimpleNamespace

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse.evaluator import CandidateEvaluator,native_readiness_detail
from metaclaw_solvers.rfic_inverse.recovery import reconcile
from metaclaw_core.ado.controller import domain_feedback_controller
from metaclaw_core.ado.persistence import ArtifactStore


class RetryDomain:
    """Software-only fault injection, never solver qualification evidence."""
    def __init__(self,failure):
        self.failure=failure;self.failed=False;self.baselines=0;self.perturbations=0
        self.model_calls=0;self.evaluation_calls=[];self.fresh_calls=[];self.causality_calls=0;self.verifications=0
    def readiness(self):return {'ready':True}
    def baseline(self):
        self.baselines+=1
        return {'id':'baseline_'+str(self.baselines),'parameters':{'w':1},'proposal_source':'physical_baseline'}
    def deliberate_perturbation(self,baseline):
        self.perturbations+=1
        return {'id':'perturb_'+str(self.perturbations),'parameters':{'w':2},'proposal_source':'deliberate_geometry_perturbation'}
    def _fail(self,kind):
        if kind==self.failure and not self.failed:
            self.failed=True;raise RuntimeError('injected '+kind)
    def evaluate(self,candidate,*,fresh=False):
        self.evaluation_calls.append(candidate['id'])
        self.fresh_calls.append(fresh)
        self._fail(candidate['proposal_source'])
        return {'id':'eval_'+candidate['id'],'candidate_id':candidate['id'],'eligible':True,
            'status':'completed_infeasible','metrics':{'feasible':False,'score':1.}}
    def propose(self,parent,history,round_index,repair):
        self.model_calls+=1;self._fail('model')
        return {'w':3},{'source':'software-only'}
    def compile(self,parent,proposal):return {'id':'round_candidate','parameters':proposal,'proposal_source':'live_ADO'}
    def rank(self,result):return (result['metrics']['score'],)
    def verify_perturbation(self,*args):self.causality_calls+=1;return {'scope':'software-only'}
    def verification(self,*args):
        self.verifications+=1;self._fail('verification');return {'scope':'software-only'}
    def cancelled(self):return False


@pytest.mark.parametrize('failure',['physical_baseline','deliberate_geometry_perturbation','live_ADO','model'])
def test_explicit_retry_reuses_candidate_and_unfinished_round(tmp_path,failure):
    campaign={'id':'retry_test','search':{'maximum_rounds':1,'minimum_live_rounds':1,
        'stagnation_rounds':1,'improvement_resolution':.2,'maximum_finalists':1}}
    store=ArtifactStore(tmp_path);domain=RetryDomain(failure)
    controller=domain_feedback_controller(store,campaign,domain)
    with pytest.raises(RuntimeError,match='injected'):controller.run()
    interrupted=domain_feedback_controller(store,campaign,domain).run()
    assert interrupted['status']=='interrupted'
    assert interrupted['live_feedback_rounds']==0 and domain.verifications==0
    receipt=dict(schema='metahz.rfic-inverse-reconciliation/1',campaign_id=campaign['id'],
        state_revision=interrupted['revision'],operation=interrupted['pending'],
        action='retry_failed_operation',reason='Software-only stopped-operation fixture')
    ledger=SimpleNamespace(store=store,snapshot=lambda:{'executions':[]})
    recovered=reconcile(campaign,ledger,tmp_path,receipt)
    assert recovered['retry_operation']==interrupted['pending']
    result=domain_feedback_controller(store,campaign,domain).run()
    assert result['status']=='completed' and result['live_feedback_rounds']==1
    assert len(result['rounds'])==1 and result['rounds'][0]['completed_at']
    assert len(result['rounds'][0]['evaluation_ids'])==1
    assert domain.baselines==domain.perturbations==domain.causality_calls==domain.verifications==1
    assert len(result['candidates'])==3
    assert domain.model_calls==(2 if failure=='model' else 1)


def test_verification_failure_needs_explicit_retry_and_preserves_completed_round(tmp_path):
    campaign={'id':'verify_retry','search':{'maximum_rounds':1,'minimum_live_rounds':1,
        'stagnation_rounds':1,'improvement_resolution':.2,'maximum_finalists':1}}
    store=ArtifactStore(tmp_path);domain=RetryDomain('verification')
    with pytest.raises(RuntimeError,match='injected verification'):
        domain_feedback_controller(store,campaign,domain).run()
    interrupted=domain_feedback_controller(store,campaign,domain).run()
    assert domain.verifications==1 and interrupted['live_feedback_rounds']==1
    assert interrupted['pending']==dict(kind='verification',baseline_id='baseline_1',finalist_ids=['perturb_1'])
    receipt=dict(schema='metahz.rfic-inverse-reconciliation/1',campaign_id=campaign['id'],
        state_revision=interrupted['revision'],operation=interrupted['pending'],
        action='retry_failed_operation',reason='Software-only explicit verification retry')
    reconcile(campaign,SimpleNamespace(store=store,snapshot=lambda:{'executions':[]}),tmp_path,receipt)
    final=domain_feedback_controller(store,campaign,domain).run()
    assert final['status']=='completed' and final['live_feedback_rounds']==1
    assert domain.verifications==2 and domain.model_calls==1


def test_explicit_fresh_retry_precedes_existing_baseline_result(tmp_path):
    campaign={'id':'fresh_retry','search':{}}
    store=ArtifactStore(tmp_path);domain=RetryDomain(None)
    controller=domain_feedback_controller(store,campaign,domain)
    candidate=domain.baseline()
    controller.state['candidates']=[candidate]
    controller.state['evaluations']=[domain.evaluate(candidate)]
    controller.state['retry_operation']=dict(kind='evaluation',candidate_id=candidate['id'],fresh=True)
    controller._initial_evaluation('physical_baseline',domain.baseline)
    assert domain.baselines==1 and domain.fresh_calls==[False,True]
    assert controller.state['retry_operation'] is None


def test_compiled_candidate_and_pending_operation_are_one_reservation(tmp_path):
    campaign={'id':'atomic_round','search':{'maximum_rounds':1,'minimum_live_rounds':1,
        'stagnation_rounds':1,'improvement_resolution':.2,'maximum_finalists':1}}
    store=ArtifactStore(tmp_path);domain=RetryDomain(None)
    original=domain.evaluate
    def observe(candidate,*,fresh=False):
        state=store.get(campaign['id'])
        assert any(c['id']==candidate['id'] for c in state['candidates'])
        assert state['pending']['candidate_id']==candidate['id']
        if candidate['proposal_source']=='live_ADO':assert state['rounds'][-1]['candidate_id']==candidate['id']
        return original(candidate,fresh=fresh)
    domain.evaluate=observe
    assert domain_feedback_controller(store,campaign,domain).run()['status']=='completed'


def evaluator_at(root):
    evaluator=CandidateEvaluator.__new__(CandidateEvaluator)
    evaluator.root=root
    evaluator.campaign={'id':'receipt_test'}
    evaluator.seed={'revision':'geometry_test','partition':{'revision':'partition_test'}}
    evaluator.ledger=None
    return evaluator


def test_frozen_source_mismatch_rejects_evaluation_before_geometry_read(tmp_path):
    evaluator=evaluator_at(tmp_path);evaluator.source_matches=False
    with pytest.raises(RuntimeError,match='frozen campaign'):
        evaluator.evaluate({'geometry_path':str(tmp_path/'absent.yaml')})


@pytest.mark.parametrize('changed',['conductor','port','qualification'])
def test_saved_candidate_cannot_override_canonical_physics_or_gate(tmp_path,monkeypatch,changed):
    # Admission-only synthetic data; no native worker or numerical result.
    canonical=dict(parameters={'w':1},revision='geometry_test',
        qualification={'ready':False},conductor={'width':1},port={'reference':'return'})
    saved=deepcopy(canonical)
    if changed=='conductor':saved['conductor']['width']=2
    elif changed=='port':saved['port']['reference']='arbitrary_ground'
    else:saved['qualification']['ready']=True
    path=tmp_path/'geometry.yaml';yaml_io.write_yaml(path,saved)
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.evaluator.compile_candidate',lambda _:canonical)
    evaluator=evaluator_at(tmp_path);evaluator.source_matches=True
    with pytest.raises(ValueError,match='canonical physical geometry'):
        evaluator.evaluate(dict(parameters={'w':1},geometry_revision='geometry_test',geometry_path=str(path)))


def test_current_qualification_is_checked_before_any_bundle_or_dc_launch(tmp_path,monkeypatch):
    canonical=dict(parameters={'w':1},revision='geometry_test',qualification={'ready':True})
    path=tmp_path/'geometry.yaml';yaml_io.write_yaml(path,canonical)
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.evaluator.compile_candidate',lambda _:canonical)
    evaluator=evaluator_at(tmp_path);evaluator.source_matches=True
    evaluator.readiness=lambda:dict(ready=False,blockers=['expired physical qualification'])
    with pytest.raises(RuntimeError,match='expired physical qualification'):
        evaluator.evaluate(dict(parameters={'w':1},geometry_revision='geometry_test',geometry_path=str(path)))


def test_missing_ngspice_blocks_otherwise_qualified_candidate_before_dc_dispatch(tmp_path,monkeypatch):
    canonical=dict(parameters={'w':1},revision='geometry_test',qualification={'ready':True})
    path=tmp_path/'geometry.yaml';yaml_io.write_yaml(path,canonical)
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.evaluator.compile_candidate',lambda _:canonical)
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.evaluator.native_executable',lambda:None)
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.evaluator.native_readiness_detail',lambda *args:None)
    evaluator=evaluator_at(tmp_path);evaluator.source_matches=True
    evaluator.seed['qualification']={'ready':True}
    evaluator.qualification_receipt=lambda:dict(passed=True,fields_qualified=True,
        geometry_revision='geometry_test',partition_revision='partition_test')
    readiness=evaluator.readiness()
    assert readiness['ready'] is False and readiness['capabilities']['native_transistor']['ready'] is False
    with pytest.raises(RuntimeError,match='ngspice executable is unavailable'):
        evaluator.evaluate(dict(parameters={'w':1},geometry_revision='geometry_test',geometry_path=str(path)))


def test_explicit_requalification_retains_original_failed_receipt(tmp_path,monkeypatch):
    evaluator=evaluator_at(tmp_path)
    historical={'passed':False,'reason':'historical memory denial'}
    yaml_io.write_yaml(tmp_path/'qualification.yaml',historical)
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.pngf_adapter.qualify_rfic',
        lambda *args:dict(passed=False,reason='current physical boundary remains unqualified'))
    proof=evaluator.qualify(recovery_reason='New native execution mode was implemented')
    assert yaml_io.read_yaml(tmp_path/'qualification.yaml')==historical
    assert evaluator.qualification_receipt()==proof
    assert not proof['passed']
    pointer=yaml_io.read_yaml(tmp_path/'qualification-current.yaml')
    assert pointer['recorded_at']
    assert (tmp_path/pointer['proof']).is_file()
    evaluator.qualify(recovery_reason='Another explicitly recorded test attempt')
    assert (tmp_path/pointer['proof']).is_file()
    assert len(list((tmp_path/'qualification-recovery').glob('*/qualification.yaml')))==2


@pytest.mark.parametrize('proof',['../outside.yaml','','/outside.yaml'])
def test_recovery_pointer_cannot_escape_campaign(tmp_path,proof):
    evaluator=evaluator_at(tmp_path)
    yaml_io.write_yaml(tmp_path/'qualification-current.yaml',dict(schema='metahz.rfic-qualification-pointer/1',
        campaign_id='receipt_test',proof=proof))
    with pytest.raises(ValueError,match='owned campaign'):
        evaluator.qualification_receipt()


def test_recovery_pointer_cannot_select_another_campaign(tmp_path):
    evaluator=evaluator_at(tmp_path)
    yaml_io.write_yaml(tmp_path/'qualification-current.yaml',dict(schema='metahz.rfic-qualification-pointer/1',
        campaign_id='another',proof='qualification.yaml'))
    with pytest.raises(ValueError,match='another campaign'):
        evaluator.qualification_receipt()


def test_current_native_status_supersedes_historical_estimate_only_for_bound_campaign(tmp_path):
    directory=tmp_path/'docs/rfic-studio/inverse-design/pngf';directory.mkdir(parents=True)
    yaml_io.write_yaml(directory/'readiness.yaml',dict(geometry_revision='geometry_test',physical_bank_completed=False,
        estimated_device_bytes=160*2**30,physical_gpu_MiB=96*1024,
        current_recovery_pointer='docs/rfic-studio/inverse-design/pngf/current.yaml'))
    yaml_io.write_yaml(directory/'current.yaml',dict(schema='metahz.rfic-pngf-recovery-readiness/1',
        campaign_id='receipt_test',geometry_revision='geometry_test',reason='Memory admitted; residual remains open'))
    assert native_readiness_detail(tmp_path,'receipt_test','geometry_test')=='Memory admitted; residual remains open'
    assert native_readiness_detail(tmp_path,'other','geometry_test').startswith('Historical native')
