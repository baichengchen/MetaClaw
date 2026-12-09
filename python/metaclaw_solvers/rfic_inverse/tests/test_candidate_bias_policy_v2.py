"""Separate prospective search and aggregate spent-budget controls; no native."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_inverse import candidate_native60 as c,candidate_native_stage60 as s
from metaclaw_solvers.rfic_inverse import routing60
from metaclaw_solvers.rfic_inverse.tests.test_candidate_native60 import observed


@pytest.fixture
def protocol():return routing60.frozen_protocol(created_at='2026-09-29T10:00:00.000+00:00')


def row(protocol,index,voltage,current,**kwargs):
    value=observed(protocol,index,voltage,current,**kwargs)
    value.update(policy=c.POLICY_V2,trial_id=f'root_002_bias_{index+2:02d}')
    return value


def test_original_default_policy_and_failed_probe_remain_unchanged(protocol):
    assert c.search_policy(protocol)['first_supply_V']==.70
    assert c.search_policy(protocol)['maximum_evaluations']==12
    assert 'prior_issued_evaluations' not in c.search_policy(protocol)
    old=observed(protocol,0,.70,.0000366,numerical=False);before=deepcopy(old)
    assert c.suggest_next_bias(protocol,[old])['status']=='stop' and old==before
    with pytest.raises(ValueError):c.suggest_next_bias(protocol,[old],policy=c.POLICY_V2)


def test_distinct_initial_point_then_same_headroom_bisection(protocol):
    assert c.suggest_next_bias(protocol,[],policy=c.POLICY_V2)['next_base_supply_V']==.82
    history=[]
    for index,(voltage,current) in enumerate(((.82,.003),(.86,.009),(.84,.008))):
        assert c.suggest_next_bias(protocol,history,policy=c.POLICY_V2)['next_base_supply_V']==voltage
        history.append(row(protocol,index,voltage,current))
    assert c.suggest_next_bias(protocol,history,policy=c.POLICY_V2)['status']=='target_pending_current_replay'
    assert c.suggest_next_bias(protocol,[row(protocol,0,.82,.003,vbe=.945)],policy=c.POLICY_V2)['next_base_supply_V']==.825


def test_global_identity_and_local_eleven_budget(protocol):
    value=row(protocol,0,.82,.003);value['trial_id']='root_002_bias_01'
    with pytest.raises(ValueError,match='global trial'):c.suggest_next_bias(protocol,[value],policy=c.POLICY_V2)
    history=[]
    for index in range(11):
        decision=c.suggest_next_bias(protocol,history,policy=c.POLICY_V2)
        assert decision['status']=='probe'
        # Repeated bracket narrowing stays off target and exercises all eleven.
        history.append(row(protocol,index,decision['next_base_supply_V'],.003 if index==0 else .009))
    result=c.suggest_next_bias(protocol,history,policy=c.POLICY_V2)
    assert result['status']=='stop' and result['remaining_evaluations']==0
    with pytest.raises(ValueError,match='remaining aggregate'):c.suggest_next_bias(protocol,history+[history[-1]],policy=c.POLICY_V2)


def test_failed_new_point_still_stops_without_reinterpreting_prior(protocol):
    history=[row(protocol,0,.82,.003,numerical=False)]
    result=c.suggest_next_bias(protocol,history,policy=c.POLICY_V2)
    assert result['status']=='stop' and result['remaining_evaluations']==10 and not result['AC_admitted']


def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


@pytest.fixture
def prior(tmp_path,monkeypatch,protocol):
    root=tmp_path/'prior';basis=tmp_path/'basis';scene=dict(candidate_id='root_002',routing_protocol=protocol)
    packet=dict(candidate_id='root_002',scene=scene,protocol=protocol)
    policy=dict(schema='metahz.rfic60-routing-bias-prospective-packet/1',status='source_prepared_no_native_execution',
        maximum_coupled_DC_evaluations=12,native_calls=0,physical_qualification=False,created_at='2026-09-29T12:00:00.000+00:00',
        policy=c.search_policy(protocol,policy=c.POLICY_V2),prior_issued=dict(operation=str(root),issued_evaluations=1,trial_id='root_002_bias_01',base_supply_V=.70))
    old=observed(protocol,0,.70,.0000366,numerical=False);old['trial_id']='root_002_bias_01'
    decision=c.suggest_next_bias(protocol,[old])
    put(root/'completion.json',dict(schema=s.SCHEMA,mode='dc',status='dc_completed_clean',dispatched=True,returncode=0,
        failure=None,elapsed_seconds=552.047,completed_at='2026-09-29T11:58:26.598+00:00',cleanup=dict(reaped=True,remaining_owned_pids=[],cleanup_errors=[])))
    put(root/'stage-result.json',dict(status='dc_campaign_completed',candidate_id='root_002',issued_points=1,
        readable_points=1,accepted_bias=False,AC_runs=0,decision=decision))
    original=tmp_path/'bound-input.bin';original.write_bytes(b'exact prior bytes')
    staged=tmp_path/'staged-input.bin';staged.write_bytes(original.read_bytes())
    put(root/'allocation.json',dict(limits=s.DC_LIMITS,basis_operation=str(basis),
        input_binding=[dict(original=str(original),staged=str(staged),bytes=original.stat().st_size)]))
    put(root/'inputs/prepared-cad.json',packet)
    previous=dict(policy);previous.pop('prior_issued');previous['policy']=c.search_policy(protocol)
    put(root/'inputs/bias-policy.json',previous)
    put(root/'issued-001.json',dict(index=1,status='issued',trial_id='root_002_bias_01',base_supply_V=.70))
    put(root/'trial-records.json',[dict(trial=dict(candidate_id='root_002_bias_01'),run_directory=str(root/'point-001/native'),solver_receipt={})])
    put(root/'observation-001.json',dict(observation=old,point=dict(metrics=dict(numerical_gates_passed=False))))
    put(root/'native-ledger-final.json',dict(executions=[{}]));put(root/'final-decision.json',decision)
    put(root/'provenance-001.json',dict(original_proof=True))
    monkeypatch.setattr(s.process,'verify_native_provenance',lambda *a,**kw:dict(original_proof=True))
    return root,basis,packet,policy


def test_exact_spent_budget_and_native_provenance_replayed(prior,monkeypatch):
    root,basis,packet,policy=prior
    result=s._prior_budget(policy,packet,basis,lambda:None)
    assert result['remaining']==11 and result['prior_issued']==1 and result['aggregate_maximum']==12
    assert not result['prior_observation_used_for_search']
    monkeypatch.setattr(s.process,'verify_native_provenance',lambda *a,**kw:dict(original_proof=False))
    with pytest.raises(ValueError,match='provenance changed'):s._prior_budget(policy,packet,basis,lambda:None)


@pytest.mark.parametrize('mutation',['second_issued','accepted','unreadable','different_basis','different_packet','false_failure','old_timestamp','reset_budget','overspent_time'])
def test_spent_budget_cannot_be_reset_or_misbound(prior,mutation):
    root,basis,packet,policy=prior
    if mutation=='second_issued':put(root/'issued-002.json',dict(index=2,trial_id='unexpected',base_supply_V=.74))
    elif mutation=='old_timestamp':policy['created_at']='2026-09-29T11:00:00.000+00:00'
    elif mutation=='reset_budget':policy['prior_issued']['issued_evaluations']=0
    else:
        name={'accepted':'stage-result.json','unreadable':'stage-result.json','different_basis':'allocation.json','different_packet':'inputs/prepared-cad.json','false_failure':'observation-001.json','overspent_time':'completion.json'}[mutation]
        record=json.loads((root/name).read_text())
        if mutation=='accepted':record['accepted_bias']=True
        if mutation=='unreadable':record['readable_points']=0
        if mutation=='different_basis':record['basis_operation']=str(basis/'other')
        if mutation=='different_packet':record['candidate_id']='other'
        if mutation=='false_failure':record['point']['metrics']['numerical_gates_passed']=True
        if mutation=='overspent_time':record['elapsed_seconds']=553.0001
        put(root/name,record)
    with pytest.raises(ValueError):s._prior_budget(policy,packet,basis,lambda:None)


def test_remaining_limit_is_enforced_by_original_reservation_helper(tmp_path):
    for i in range(11):
        s.process.reserve_point(tmp_path,maximum=s.DC_V2_LIMITS['maximum_issued_points'],trial_id=f'root_bias_{i+2:02d}',
            base_supply_V=.82+i*.001,write=lambda n,v:put(tmp_path/n,v))
    with pytest.raises(ValueError):s.process.reserve_point(tmp_path,maximum=11,trial_id='thirteenth',base_supply_V=.9,write=lambda n,v:put(tmp_path/n,v))


def test_only_optional_empty_diagnostics_are_excluded_from_bound_snapshot(tmp_path):
    put(tmp_path/'issued-001.json',dict(index=1,status='issued',trial_id='root_bias_01',base_supply_V=.70))
    for name in ('worker.log','point-001/native/stderr.log','point-001/native/op.raw'):
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
    put(tmp_path/'completion.json',{'original':True})
    rows=s._spent_files(tmp_path,lambda:None);names={v for p,v in rows}
    assert names=={'spent-dc/completion.json','spent-dc/point-001/native/op.raw','spent-dc/issued-001.json'}
    # A required empty raw file stays in the roster and is rejected by capture.
    with pytest.raises(ValueError):s.basis_owner._regular(tmp_path/'point-001/native/op.raw',1024)
    (tmp_path/'worker.log').write_bytes(b'retained diagnostic')
    assert 'spent-dc/worker.log' in {v for p,v in s._spent_files(tmp_path,lambda:None)}
    assert 'prior-dc/worker.log' in {v for p,v in s._spent_files(tmp_path,lambda:None,prefix='prior-dc')}
    assert 'prior-dc/point-001/native/stderr.log' not in {v for p,v in s._spent_files(tmp_path,lambda:None,prefix='prior-dc')}
    unknown=tmp_path/'point-002/native/stderr.log';unknown.parent.mkdir(parents=True);unknown.write_bytes(b'')
    assert 'prior-dc/point-002/native/stderr.log' in {v for p,v in s._spent_files(tmp_path,lambda:None,prefix='prior-dc')}


@pytest.mark.parametrize('change',[None,'overspent','dispatched','missing_binding','prior_input_mutation'])
def test_failed_preparation_time_and_original_input_bytes_are_bound(prior,tmp_path,change):
    root,basis,packet,policy=prior;preparation=tmp_path/'preparation'
    put(basis/'completion.json',{'exact_basis':True})
    put(preparation/'inputs/basis/completion.json',{'exact_basis':True})
    put(preparation/'inputs/prepared-cad.json',packet);put(preparation/'inputs/bias-policy.json',policy)
    end=dict(schema=s.SCHEMA,mode='dc',status='native_stage_failed',dispatched=False,returncode=None,
        failure=dict(type='ValueError',message='Bounded regular original input required: worker.log'),elapsed_seconds=2.734,
        cleanup=dict(reaped=True,all_owned_processes_gone=True,remaining_owned_pids=[],cleanup_errors=[]))
    if change=='overspent':end['elapsed_seconds']=3.0001
    if change=='dispatched':end['dispatched']=True
    if change=='prior_input_mutation':(tmp_path/'bound-input.bin').write_bytes(b'changed prior bytes')
    put(preparation/'completion.json',end)
    if change:
        with pytest.raises(ValueError):s._aggregate_budget(policy,packet,basis,lambda:None,None if change=='missing_binding' else preparation)
    else:
        result=s._aggregate_budget(policy,packet,basis,lambda:None,preparation)
        assert result['remaining_total_seconds']==s.DC_V2_LIMITS['total_seconds']==6644
        assert result['remaining_total_seconds']+result['total_reserved_prior_seconds']==7200
        assert result['prior_issued']+result['remaining']==12
