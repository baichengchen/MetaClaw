"""SYNTHETIC_ADAPTER_TEST ledgers only; no real authority or native dispatch.

Temporary approvals exercise the existing controller boundary as data. They are
not retained user approval and cannot authorize any real fixture execution.
"""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import threading
import pytest
from metaclaw_core.ado.campaign import CampaignLedger,AllocationExceeded
from metaclaw_solvers.rfic_array import extraction_admission as admission,extraction_backend as backend


def plans():
    return [{'schema':'SYNTHETIC_ADAPTER_TEST','job_dir':'SYNTHETIC_NOT_RUN',
        'command':['SYNTHETIC_NEVER_EXECUTE'],'request':{'attempt_id':'synthetic_attempt_'+str(i),
        'context':{'mode':'process_fixture'},'nonce':'synthetic_nonce_'+str(i)}} for i in range(2)]


@pytest.fixture
def case(tmp_path,request):
    root=tmp_path/'SYNTHETIC_ADAPTER_TEST_LEDGER'
    allocation={'schema':'metahz.ado-campaign-allocation/1','campaign_id':'SYNTHETIC_ADAPTER_TEST',
        'created_at':'2026-10-03T00:00:00.000+00:00','total_seconds':240,'per_job_seconds':120,
        'ram_bytes':2*1024**3,'vram_bytes':1,'bank_storage_bytes':1024,'families':{admission.FAMILY:2}}
    allocation.update(getattr(request,'param',{}))
    ledger=CampaignLedger(root,allocation);frozen=plans()
    approval={'schema':admission.SCHEMA,'id':'synthetic_approval','status':'APPROVED',
        'campaign_id':allocation['campaign_id'],'family':admission.FAMILY,'scope':'frozen_native_fixtures_only',
        'concurrency':1,'plans':frozen,'max_attempts':2,'seconds_per_attempt':120,
        'memory_bytes_per_attempt':2*1024**3,
        'approval_evidence':{'actor':'user','event_ref':'SYNTHETIC_TEST_EVENT_NOT_ACTUAL_APPROVAL'}}
    authority={'ledger_root':str(root),'authority_ref':approval['id'],'family':admission.FAMILY,
        'timeout_seconds':120,'memory_bytes':2*1024**3}
    return ledger,approval,authority,frozen


def save(case,operation='user_approved_static_extraction'):
    return case[0].store.save('SYNTHETIC_ADAPTER_TEST',case[1],None,operation)


def validate(case,plan=None):
    return admission.validate_authority(case[0],case[2],case[3][0] if plan is None else plan)


def test_absent_and_pending_approval_do_not_admit(case):
    with pytest.raises(ValueError,match='absent'):validate(case)
    case[1]['status']='PENDING_USER_APPROVAL';save(case)
    with pytest.raises(ValueError,match='unrevised'):validate(case)


def test_engineering_authority_delegates_unchanged_plan_without_legacy_fixture_caps(case,monkeypatch):
    from metaclaw_solvers.rfic_array import engineering_campaign
    frozen=deepcopy(case[3][0]);frozen['request']['context']['mode']='component_local_with_parent_obligations'
    frozen['request']['component_id']='pc_ch_00'
    called=[]
    monkeypatch.setattr(engineering_campaign,'is_engineering_authority',lambda ledger,reference:True)
    def delegated(ledger,authority,plan):
        called.append((ledger,deepcopy(authority),deepcopy(plan)))
        return {'approval_id':'synthetic_persisted_successor','physical_qualified':False}
    monkeypatch.setattr(engineering_campaign,'validate_extraction',delegated)
    result=admission.validate_authority(case[0],case[2],frozen)
    assert result['approval_id']=='synthetic_persisted_successor'
    assert called==[(case[0],case[2],frozen)]
    assert case[0].snapshot()['executions']==[]


def test_engineering_scope_failure_is_not_retried_as_legacy_approval(case,monkeypatch):
    from metaclaw_solvers.rfic_array import engineering_campaign
    save(case)
    monkeypatch.setattr(engineering_campaign,'is_engineering_authority',lambda *args:True)
    def denied(*args):raise ValueError('Synthetic out-of-scope successor request')
    monkeypatch.setattr(engineering_campaign,'validate_extraction',denied)
    with pytest.raises(ValueError,match='out-of-scope'):validate(case)


def test_exact_synthetic_approval_can_be_checked_read_only(case):
    save(case);before=case[0].snapshot()
    result=validate(case)
    assert result['attempt_id']=='synthetic_attempt_0' and result['physical_qualified'] is False
    assert case[0].snapshot()==before and before['executions']==[]


def test_legacy_fixture_approval_cannot_use_absent_timeout(case):
    save(case);case[2]['timeout_seconds']=None
    with pytest.raises(ValueError,match='ceilings exceeded'):validate(case)


def test_revised_approval_is_rejected(case):
    previous=save(case)
    case[0].store.save('SYNTHETIC_ADAPTER_TEST',previous,1,'synthetic_revision')
    with pytest.raises(ValueError,match='unrevised'):validate(case)


@pytest.mark.parametrize('key,value',[
    ('family','array_amplifier'),('scope','channel_extraction'),('campaign_id','another_campaign'),
    ('concurrency',2),('concurrency',True),('max_attempts',3),('seconds_per_attempt',240),
    ('memory_bytes_per_attempt',2*1024**3+1),('approval_evidence',None),
    ('approval_evidence',{'actor':'model','event_ref':'synthetic'})])
def test_wrong_scope_limits_or_issuer_rejected(case,key,value):
    case[1][key]=value;save(case)
    with pytest.raises(ValueError):validate(case)


def test_wrong_event_and_journal_metadata_rejected(case):
    save(case,operation='prepared_by_model')
    with pytest.raises(ValueError):validate(case)


@pytest.mark.parametrize('column,value',[('revision',2),('at','wrong_time')])
def test_corrupt_event_metadata_does_not_pass_matching_document(case,column,value):
    save(case)
    with case[0].store.connection() as db:
        db.execute('UPDATE events SET '+column+'=? WHERE id=?',(value,'synthetic_approval'))
    with pytest.raises(ValueError):validate(case)


def test_changed_frozen_plan_and_channel_scope_reject(case):
    save(case);changed=deepcopy(case[3][0]);changed['request']['nonce']='changed'
    with pytest.raises(ValueError,match='frozen plans'):validate(case,changed)
    changed=deepcopy(case[3][0]);changed['command']=['changed']
    with pytest.raises(ValueError,match='frozen plans'):validate(case,changed)


def test_duplicate_attempts_and_channel_in_frozen_subset_reject(case):
    case[1]['plans'][1]=deepcopy(case[1]['plans'][0]);save(case)
    with pytest.raises(ValueError):validate(case)


def test_channel_scope_inside_approved_plan_is_not_fixture_authority(case):
    case[1]['plans'][1]['request']['context']['mode']='channel'
    save(case)
    with pytest.raises(ValueError,match='channel extraction'):validate(case)


@pytest.mark.parametrize('case',[{'per_job_seconds':240},{'total_seconds':241},
    {'ram_bytes':2*1024**3+1},{'families':{admission.FAMILY:3}},
    {'per_job_seconds':60},{'ram_bytes':1024**3}],indirect=True)
def test_actual_allocation_must_match_per_attempt_and_total_caps(case):
    save(case)
    with pytest.raises(ValueError):validate(case)


@pytest.mark.parametrize('timeout,memory',[(121,1024),(240,1024),(120,2*1024**3+1),(True,1024)])
def test_authorization_cannot_pool_two_attempts(case,timeout,memory):
    save(case);case[2].update(timeout_seconds=timeout,memory_bytes=memory)
    with pytest.raises(ValueError):validate(case)


@pytest.mark.parametrize('change',[None,[],{}, {'authority_ref':'synthetic_approval'}])
def test_malformed_authority_is_controlled_refusal(case,change):
    save(case)
    with pytest.raises(ValueError):admission.validate_authority(case[0],change,case[3][0])


def test_pending_proposal_is_inert_and_does_not_alias_plan():
    frozen=plans();proposal=admission.pending_manifest(frozen)
    assert proposal['dispatch_enabled'] is False and proposal['approval_evidence'] is None
    assert proposal['approved_attempts']==0 and proposal['seconds_per_attempt']==120
    frozen[0]['request']['nonce']='changed'
    assert proposal['plans'][0]['request']['nonce']=='synthetic_nonce_0'
    frozen[0]['request']['context']['mode']='channel'
    with pytest.raises(ValueError):admission.pending_manifest(frozen)


def test_actual_backend_refuses_pending_before_marker_or_reservation(case,tmp_path,monkeypatch):
    case[1]['status']='PENDING_USER_APPROVAL';save(case)
    stage=tmp_path/'synthetic_stage';stage.mkdir()
    monkeypatch.setattr(backend,'_validate_staging',lambda plan:stage)
    monkeypatch.setattr(backend.owned_process,'popen',lambda *args,**kwargs:pytest.fail('Native dispatch forbidden'))
    with pytest.raises(ValueError):backend.run_prepared(case[3][0],authorization=case[2])
    assert list(stage.iterdir())==[] and case[0].snapshot()['executions']==[]


def test_serialized_campaign_slot_is_atomic_across_connections_and_failures_charge(case):
    """In-memory test bodies inside real SQL reservations; no processes started."""
    ledger=case[0];other=CampaignLedger(case[2]['ledger_root'])
    held=threading.Event();release=threading.Event()
    def first():
        with ledger.run(family=admission.FAMILY,case='synthetic_attempt_0',engine='SYNTHETIC_ADAPTER_TEST',
                        timeout_seconds=120,serialize_family=True):
            held.set();assert release.wait(5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(first);assert held.wait(5)
        assert other.snapshot()['charged_seconds']==120
        try:
            with pytest.raises(AllocationExceeded,match='serialized family'):
                with other.run(family=admission.FAMILY,case='synthetic_attempt_1',engine='SYNTHETIC_ADAPTER_TEST',
                               timeout_seconds=120,serialize_family=True):pytest.fail('Concurrent admission')
        finally:release.set()
        future.result()
    with pytest.raises(RuntimeError,match='synthetic failure'):
        with other.run(family=admission.FAMILY,case='synthetic_attempt_1',engine='SYNTHETIC_ADAPTER_TEST',
                       timeout_seconds=120,serialize_family=True):raise RuntimeError('synthetic failure')
    assert len(ledger.snapshot()['executions'])==2
    with pytest.raises(AllocationExceeded,match='attempts exhausted'):
        with ledger.run(family=admission.FAMILY,case='synthetic_retry',engine='SYNTHETIC_ADAPTER_TEST',
                        timeout_seconds=120,serialize_family=True):pytest.fail('Failure refunded attempt')
