from copy import deepcopy

from metaclaw_core.ado.controller import domain_feedback_controller
from metaclaw_core.ado.persistence import ArtifactStore


class ProtocolOnlyDomain:
    """Software-only fixture; no solver or live-model evidence is claimed."""
    def __init__(self):self.calls=[];self.proposals=0;self.fail=False
    def readiness(self):return {'ready':True}
    def baseline(self):return {'id':'baseline','parameters':{'width':1.},'proposal_source':'physical_baseline'}
    def deliberate_perturbation(self,baseline):return {'id':'perturb','parameters':{'width':2.},'proposal_source':'deliberate_geometry_perturbation'}
    def propose(self,parent,history,round_index,repair):
        self.calls.append([h['id'] for h in history]);self.proposals+=1
        return {'width':3.+round_index},{'model':'protocol-test-only','feedback_ids':self.calls[-1]}
    def compile(self,parent,proposal):return {'id':f"candidate_{proposal['width']}",'parameters':proposal,'proposal_source':'protocol-test-only'}
    def evaluate(self,candidate,*,fresh=False):
        if self.fail:raise RuntimeError('injected infrastructure failure')
        return {'id':'evaluation_'+candidate['id'],'candidate_id':candidate['id'],'eligible':True,
                'status':'completed_infeasible','metrics':{'feasible':False,'score':1.}}
    def rank(self,evaluation):return (1,evaluation['metrics']['score'])
    def verification(self,baseline,finalists):return {'scope':'software-fixture-only','baseline_id':baseline['id'],'finalists':[c['id'] for c in finalists]}
    def cancelled(self):return False


def campaign():
    return {'id':'controller_test','search':{'maximum_rounds':6,'minimum_live_rounds':3,
        'stagnation_rounds':4,'improvement_resolution':.2,'maximum_finalists':2}}


def test_feedback_receipts_persist_and_model_receives_prior_evaluations(tmp_path):
    domain=ProtocolOnlyDomain();store=ArtifactStore(tmp_path)
    state=domain_feedback_controller(store,campaign(),domain).run()
    assert state['status']=='completed' and state['live_feedback_rounds']==4
    assert len(domain.calls[0])==2 and len(domain.calls[3])==5
    assert all(len(row['proposals'])==1 and len(row['evaluation_ids'])==1 for row in state['rounds'])
    restored=domain_feedback_controller(store,campaign(),domain).run()
    assert restored==state and domain.proposals==4
    assert store.replay('controller_test')['model_calls']==0


def test_incomplete_external_work_does_not_replay_or_become_success(tmp_path):
    domain=ProtocolOnlyDomain();store=ArtifactStore(tmp_path)
    controller=domain_feedback_controller(store,campaign(),domain)
    controller.state['pending']={'kind':'evaluation','candidate_id':'missing'}
    controller._save('software_crash_fixture')
    restored=domain_feedback_controller(store,campaign(),domain).run()
    assert restored['status']=='interrupted' and not domain.calls


def test_changed_campaign_cannot_resume_existing_context(tmp_path):
    import pytest
    store=ArtifactStore(tmp_path);domain_feedback_controller(store,campaign(),ProtocolOnlyDomain())
    edited=deepcopy(campaign());edited['search']['stagnation_rounds']=3
    with pytest.raises(ValueError,match='exact frozen campaign'):
        domain_feedback_controller(store,edited,ProtocolOnlyDomain())


def test_two_proposal_domain_counts_rejected_calls_and_cannot_reset_on_resume(tmp_path):
    import pytest
    domain=ProtocolOnlyDomain();domain.maximum_proposal_attempts=2
    def reject(parent,proposal):raise ValueError('illegal physical edit')
    domain.compile=reject
    store=ArtifactStore(tmp_path)
    with pytest.raises(RuntimeError,match='bounded proposal attempts rejected'):
        domain_feedback_controller(store,campaign(),domain).run()
    assert domain.proposals==2
    saved=store.get('controller_test')
    assert saved['live_feedback_rounds']==0 and len(saved['rounds'][0]['proposals'])==2
    with pytest.raises(RuntimeError,match='bounded proposal attempts rejected'):
        domain_feedback_controller(store,campaign(),domain).run()
    assert domain.proposals==2
    domain.maximum_proposal_attempts=3
    with pytest.raises(ValueError,match='proposal attempt limit'):
        domain_feedback_controller(store,campaign(),domain)


def test_invalid_proposal_limits_rejected_before_creating_campaign(tmp_path):
    import pytest
    store=ArtifactStore(tmp_path)
    for limit in (True,0,4,2.0):
        domain=ProtocolOnlyDomain();domain.maximum_proposal_attempts=limit
        with pytest.raises(ValueError,match='proposal attempt limit'):
            domain_feedback_controller(store,campaign(),domain)
        with pytest.raises(KeyError):store.get('controller_test')


class IneligibleRoundDomain(ProtocolOnlyDomain):
    """Round evaluations are recorded outcomes without an eligible result."""
    def evaluate(self,candidate,*,fresh=False):
        if candidate['proposal_source']=='protocol-test-only':
            return {'id':'evaluation_'+candidate['id'],'candidate_id':candidate['id'],'eligible':False,
                    'status':'no_eligible_trial','metrics':{'feasible':False}}
        return super().evaluate(candidate,fresh=fresh)


def test_undeclared_domain_still_fails_on_unlisted_ineligible_status(tmp_path):
    import pytest
    store=ArtifactStore(tmp_path)
    with pytest.raises(RuntimeError,match='numerical qualification failed'):
        domain_feedback_controller(store,campaign(),IneligibleRoundDomain()).run()
    saved=store.get('controller_test')
    assert saved['status']=='failed' and 'feedback_failure_statuses' not in saved


def test_declared_feedback_statuses_complete_rounds_and_persist_sorted(tmp_path):
    domain=IneligibleRoundDomain();domain.feedback_failure_statuses=frozenset({'no_eligible_trial','other_status'})
    store=ArtifactStore(tmp_path)
    state=domain_feedback_controller(store,campaign(),domain).run()
    assert state['status']=='completed' and state['feedback_failure_statuses']==['no_eligible_trial','other_status']
    # Equal fixture ranks keep the first eligible evaluation; ineligible rounds never select.
    assert state['selected_id']=='baseline' and state['live_feedback_rounds']==4
    assert all(not e['eligible'] for e in state['evaluations'][2:])


def test_declared_statuses_cannot_change_or_appear_on_resume(tmp_path):
    import pytest
    declared=ProtocolOnlyDomain();declared.feedback_failure_statuses={'no_eligible_trial'}
    store=ArtifactStore(tmp_path/'declared')
    domain_feedback_controller(store,campaign(),declared)
    changed=ProtocolOnlyDomain();changed.feedback_failure_statuses={'model_limit_violation'}
    with pytest.raises(ValueError,match='feedback failure statuses'):
        domain_feedback_controller(store,campaign(),changed)
    with pytest.raises(ValueError,match='feedback failure statuses'):
        domain_feedback_controller(store,campaign(),ProtocolOnlyDomain())
    legacy=ArtifactStore(tmp_path/'legacy')
    domain_feedback_controller(legacy,campaign(),ProtocolOnlyDomain())
    with pytest.raises(ValueError,match='feedback failure statuses'):
        domain_feedback_controller(legacy,campaign(),declared)
    assert domain_feedback_controller(legacy,campaign(),ProtocolOnlyDomain()).state['status']=='created'


def test_invalid_status_declarations_are_rejected_before_state_creation(tmp_path):
    import pytest
    store=ArtifactStore(tmp_path)
    for value in ('no_eligible_trial',set(),{''},{1},{None}):
        domain=ProtocolOnlyDomain();domain.feedback_failure_statuses=value
        with pytest.raises(ValueError,match='feedback failure statuses'):
            domain_feedback_controller(store,campaign(),domain)
        with pytest.raises(KeyError):store.get('controller_test')


class ExhaustingDomain(ProtocolOnlyDomain):
    def __init__(self,after):
        super().__init__();self.after=after;self.checks=0;self.verified=[]
    def search_exhausted(self):
        self.checks+=1
        return {'reason':'search_exhausted','unspent_attempts':7} if self.proposals>=self.after else None
    def verification(self,baseline,finalists):
        self.verified.append([c['id'] for c in finalists]);return super().verification(baseline,finalists)


def test_typed_exhaustion_verifies_with_actual_round_count_and_invents_nothing(tmp_path):
    domain=ExhaustingDomain(after=2);store=ArtifactStore(tmp_path)
    state=domain_feedback_controller(store,campaign(),domain).run()
    assert state['status']=='completed' and state['live_feedback_rounds']==2
    assert state['exhaustion']['reason']=='search_exhausted' and state['exhaustion']['unspent_attempts']==7
    assert state['exhaustion']['live_feedback_rounds']==2 and state['exhaustion']['next_round_index']==3
    assert len(state['rounds'])==2 and len(state['evaluations'])==4 and domain.verified==[['perturb','candidate_3.0']]
    restored=domain_feedback_controller(store,campaign(),domain).run()
    assert restored==state and domain.checks==3


def test_exhaustion_is_recorded_once_and_resume_skips_straight_to_verification(tmp_path):
    import pytest
    domain=ExhaustingDomain(after=1);store=ArtifactStore(tmp_path)
    original=domain.verification
    def crash(baseline,finalists):raise RuntimeError('verification interrupted')
    domain.verification=crash
    with pytest.raises(RuntimeError,match='verification interrupted'):
        domain_feedback_controller(store,campaign(),domain).run()
    saved=store.get('controller_test')
    assert saved['exhaustion']['reason']=='search_exhausted' and saved['live_feedback_rounds']==1
    recorded=saved['exhaustion'];domain.verification=original;checks=domain.checks
    retry=saved['pending'];saved.update(status='interrupted',pending=None,retry_operation=retry)
    store.save('domain_campaign',saved,saved['revision'],'test_reconcile_fixture')
    state=domain_feedback_controller(store,campaign(),domain).run()
    assert state['status']=='completed' and state['exhaustion']==recorded and domain.checks==checks


def test_legacy_minimum_round_rule_is_unchanged_without_exhaustion(tmp_path):
    import pytest
    short=campaign();short['search'].update(maximum_rounds=2)
    for domain in (ProtocolOnlyDomain(),ExhaustingDomain(after=99)):
        store=ArtifactStore(tmp_path/type(domain).__name__)
        with pytest.raises(RuntimeError,match='Minimum completed physical feedback rounds'):
            domain_feedback_controller(store,short,domain).run()


def test_cancellation_takes_precedence_over_exhaustion(tmp_path):
    domain=ExhaustingDomain(after=0);domain.cancelled=lambda:True
    state=domain_feedback_controller(ArtifactStore(tmp_path),campaign(),domain).run()
    assert state['status']=='cancelled' and 'exhaustion' not in state and domain.checks==0


def test_invalid_exhaustion_record_fails_instead_of_completing(tmp_path):
    import pytest
    domain=ProtocolOnlyDomain();domain.search_exhausted=lambda:{'unspent_attempts':3}
    with pytest.raises(ValueError,match='explicit reason'):
        domain_feedback_controller(ArtifactStore(tmp_path),campaign(),domain).run()
