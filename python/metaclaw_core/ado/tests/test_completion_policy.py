"""Synthetic persisted-authority controls. No actual authority or worker launch."""
from copy import deepcopy
import json
import pytest

from metaclaw_core.ado import campaign
from metaclaw_core.ado.persistence import encode


def allocation():
    return dict(schema='metahz.ado-campaign-allocation/1',campaign_id='synthetic_campaign',
        created_at='2026-10-03T00:00:00.000+00:00',total_seconds=14400,per_job_seconds=900,
        ram_bytes=1024,vram_bytes=1,bank_storage_bytes=1,
        families={'static_device_extraction':24,'software':32,'channel_rf':8,'formal':12})


def record_authority(ledger,*,families=None,identity='completion_authority'):
    ledger.store.save('synthetic_original_authority',
        {'id':'base_authority','campaign_id':ledger.allocation['campaign_id']},None,'synthetic_user_event')
    doc={'schema':'metahz.ado-completion-authority/1','id':identity,
         'campaign_id':ledger.allocation['campaign_id'],'status':'APPROVED',
         'scope':{'families':families or list(ledger.allocation['families']),
                  'description':'SYNTHETIC fixtures and channel00'},
         'approval_evidence':{'actor':'user','event_ref':'synthetic_received_turn',
                              'received_instruction':'Synthetic test only; no operational authorization.'},
         'base_authority_ref':'base_authority','limits':deepcopy(campaign.COMPLETION_LIMITS)}
    return ledger.store.save('campaign_completion_authority',doc,None,'approve_completion_execution')


def enable(ledger,**kwargs):
    record_authority(ledger,**kwargs)
    return ledger.enable_completion_policy(policy_id='completion_policy',authority_ref='completion_authority')


def raw_history(ledger):
    with ledger.store.connection() as db:
        return (list(db.execute('SELECT rowid,* FROM campaign_executions ORDER BY rowid')),
                db.execute('SELECT document FROM campaign_allocation').fetchone()[0])


def test_beyond_native_24_and_all_old_times_preserves_original_rows(tmp_path,monkeypatch):
    ledger=campaign.CampaignLedger(tmp_path,allocation());clock=[0.]
    monkeypatch.setattr(campaign.time,'monotonic',lambda:clock[0])
    for i in range(24):
        with ledger.run(family='static_device_extraction',case=str(i),engine='synthetic',timeout_seconds=120):clock[0]+=1
    with pytest.raises(campaign.AllocationExceeded):
        with ledger.run(family='static_device_extraction',case='25',engine='synthetic',timeout_seconds=120):pass
    before=raw_history(ledger);policy=enable(ledger)
    assert raw_history(ledger)==before
    assert ledger.enable_completion_policy(policy_id='completion_policy',authority_ref='completion_authority')==policy
    with ledger.run(family='static_device_extraction',case='25',engine='synthetic',timeout_seconds=120) as receipt:
        assert receipt['timeout_seconds'] is None
        assert receipt['execution_policy']=={'policy_id':'completion_policy','authority_ref':'completion_authority',
            'deadline':{'mode':'unbounded'},'timeout_seconds':None,'requested_timeout_seconds':120}
        clock[0]+=20000
    restored=campaign.CampaignLedger(tmp_path)
    assert raw_history(restored)[0][:24]==before[0]
    assert raw_history(restored)[1]==before[1]
    snapshot=restored.snapshot()
    assert snapshot['charged_seconds']==20024 and snapshot['counts']['static_device_extraction']==25
    assert snapshot['remaining_seconds'] is None and snapshot['aggregate_limit']=={'mode':'unbounded'}
    assert restored.effective_execution_policy()==policy
    json.dumps(snapshot,allow_nan=False)


@pytest.mark.parametrize('family',['software','channel_rf','formal'])
def test_other_covered_lanes_exceed_attempts_without_reset(tmp_path,family):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    for index in range(allocation()['families'][family]+1):
        with ledger.run(family=family,case=str(index),engine='synthetic',timeout_seconds=None):pass
    assert ledger.snapshot()['counts'][family]==allocation()['families'][family]+1


def test_unrelated_bounded_campaign_and_uncovered_family_retain_limits(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path/'covered',allocation());enable(ledger,families=['software'])
    for target in (ledger,campaign.CampaignLedger(tmp_path/'unrelated',allocation())):
        with pytest.raises(ValueError):
            with target.run(family='channel_rf',case='bad',engine='synthetic',timeout_seconds=None):pass
        with pytest.raises(ValueError):
            with target.run(family='channel_rf',case='too_long',engine='synthetic',timeout_seconds=901):pass
    assert campaign.CampaignLedger(tmp_path/'unrelated').snapshot()['aggregate_limit']=={'mode':'finite','seconds':14400}


def test_missing_authority_and_untyped_null_do_not_disable_limits(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation())
    with pytest.raises(ValueError):ledger.enable_completion_policy(policy_id='p',authority_ref='absent')
    with pytest.raises(ValueError):
        with ledger.run(family='software',case='x',engine='synthetic',timeout_seconds=None):pass


def test_running_transition_and_duplicate_execution_remain_blocked(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());record_authority(ledger)
    with ledger.run(family='software',case='existing',engine='synthetic',timeout_seconds=10):
        with pytest.raises(campaign.AllocationExceeded):ledger.enable_completion_policy(policy_id='p',authority_ref='completion_authority')
    ledger.enable_completion_policy(policy_id='p',authority_ref='completion_authority')
    with pytest.raises(campaign.AllocationExceeded,match='Duplicate'):
        with ledger.run(family='software',case='existing',engine='synthetic',timeout_seconds=None):pass
    with ledger.run(family='software',case='active',engine='synthetic',timeout_seconds=None):
        with pytest.raises(campaign.AllocationExceeded,match='running'):
            with campaign.CampaignLedger(tmp_path).run(family='formal',case='concurrent',engine='synthetic',timeout_seconds=None):pass
        status=ledger.snapshot()
        assert status['charged_seconds'] is None and status['unknown_elapsed_count']==1


def test_failed_and_unknown_completion_are_retained_without_fake_elapsed(tmp_path,monkeypatch):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    with pytest.raises(RuntimeError):
        with ledger.run(family='software',case='failed',engine='synthetic',timeout_seconds=None):raise RuntimeError('diagnostic')
    assert ledger.snapshot()['executions'][0]['status']=='failed_or_interrupted'
    clock=iter([0.,float('nan')]);monkeypatch.setattr(campaign.time,'monotonic',lambda:next(clock))
    with ledger.run(family='software',case='unknown',engine='synthetic',timeout_seconds=None):pass
    status=ledger.snapshot();last=status['executions'][-1]
    assert last['elapsed_seconds'] is None and last['timeout_seconds'] is None
    assert last['status']=='completion_unknown' and status['charged_seconds'] is None
    with pytest.raises(campaign.AllocationExceeded,match='unknown'):
        with ledger.run(family='formal',case='after_unknown',engine='synthetic',timeout_seconds=None):pass
    json.dumps(status,allow_nan=False)


def test_unknown_descendant_marker_blocks_even_with_known_parent_elapsed(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    with ledger.run(family='software',case='parent',engine='synthetic',timeout_seconds=None) as receipt:
        receipt['worker_completion_status']='unknown'
    status=ledger.snapshot()['executions'][-1]
    assert status['elapsed_seconds']>=0 and status['status']=='completion_unknown'
    with pytest.raises(campaign.AllocationExceeded):
        with ledger.run(family='formal',case='new',engine='synthetic',timeout_seconds=None):pass


@pytest.mark.parametrize('table',['events','revisions','entities'])
def test_authority_journal_tampering_blocks_policy_and_dispatch(tmp_path,table):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    with ledger.store.connection() as db:
        db.execute(f"UPDATE {table} SET document=? WHERE id=?",(encode({'id':'completion_authority'}),'completion_authority'))
    with pytest.raises((ValueError,KeyError)):ledger.effective_execution_policy()
    with pytest.raises((ValueError,KeyError)):
        with ledger.run(family='software',case='bad',engine='synthetic',timeout_seconds=None):pass


def test_policy_cannot_be_replaced_or_weakened_by_receipt_mutation(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    with pytest.raises(ValueError):ledger.enable_completion_policy(policy_id='different',authority_ref='completion_authority')
    with ledger.run(family='software',case='x',engine='synthetic',timeout_seconds=600) as receipt:
        receipt['execution_policy']['authority_ref']='forged';receipt['timeout_seconds']=0
    saved=ledger.snapshot()['executions'][-1]
    assert saved['execution_policy']['authority_ref']=='completion_authority' and saved['timeout_seconds'] is None


def test_policy_edit_and_boolean_requested_deadline_rejected(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    with pytest.raises(ValueError):
        with ledger.run(family='software',case='bad',engine='synthetic',timeout_seconds=True):pass
    policy=ledger.effective_execution_policy();policy['limits']['aggregate_seconds']={'mode':'unbounded','seconds':0}
    with ledger.store.connection() as db:db.execute('UPDATE campaign_execution_policy SET document=?',(encode(policy),))
    with pytest.raises(ValueError):ledger.snapshot()


def unknown_execution(ledger):
    with ledger.run(family='software',case='interrupted',engine='synthetic',timeout_seconds=30,heavy=True) as receipt:
        receipt['worker_completion_status']='unknown'
    return ledger.snapshot()['executions'][-1]


def stop_evidence(ledger,original,*,change=None,identity='synthetic_stop'):
    doc={'schema':'metahz.ado-execution-stop-evidence/1','id':identity,
        'campaign_id':ledger.allocation['campaign_id'],'execution_id':original['id'],
        'original_receipt':deepcopy(original),'observation':{'method':'owned_process_tree',
            'ownership_ref':'synthetic_job_handle_receipt','root_exit_code':-1,'active_processes':0,
            'observed_at':'2099-01-01T00:00:00.000+00:00'},
        'evidence_refs':['synthetic_retained_stop_receipt']}
    if change:change(doc)
    return ledger.store.save('campaign_execution_stop_evidence',doc,None,'observe_owned_process_tree_stopped')


def synthetic_admission(evidence,original):
    # Deliberate synthetic adapter. No operating-system/native evidence claimed.
    assert evidence['original_receipt']==original
    return deepcopy(evidence['observation'])


def test_reconcile_keeps_all_original_rows_charge_and_append_only_history(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    original=unknown_execution(ledger);before=raw_history(ledger);spent=ledger.snapshot()['charged_seconds']
    stop_evidence(ledger,original)
    record=ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    assert raw_history(ledger)==before
    restored=campaign.CampaignLedger(tmp_path);status=restored.snapshot()
    assert status['charged_seconds']==spent and status['counts']['software']==1
    assert status['executions'][0]==original and status['unresolved_execution_ids']==[]
    assert status['effective_execution_status'][original['id']]=='stopped_after_interruption'
    assert status['execution_reconciliations']==[record] and record['physical_qualified'] is False
    assert restored.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)==record
    with restored.run(family='formal',case='fresh',engine='synthetic',timeout_seconds=None):pass
    with pytest.raises(campaign.AllocationExceeded,match='Duplicate'):
        with restored.run(family='software',case='interrupted',engine='synthetic',timeout_seconds=None):pass
    json.dumps(status,allow_nan=False)


def test_unknown_elapsed_is_not_forged_or_refunded_after_stop(tmp_path,monkeypatch):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger)
    with monkeypatch.context() as clock:
        ticks=iter([0.,float('nan')]);clock.setattr(campaign.time,'monotonic',lambda:next(ticks))
        original=unknown_execution(ledger)
    stop_evidence(ledger,original)
    ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    status=ledger.snapshot()
    assert status['charged_seconds'] is None and status['unknown_elapsed_count']==1
    assert status['unresolved_execution_ids']==[] and status['executions'][0]['elapsed_seconds'] is None
    with ledger.run(family='formal',case='new',engine='synthetic',timeout_seconds=None):pass


@pytest.mark.parametrize('mutation',[
    lambda d:d['observation'].update(method='pid_absent'),
    lambda d:d['observation'].update(root_exit_code=None),
    lambda d:d['observation'].update(root_exit_code=False),
    lambda d:d['observation'].update(active_processes=False),
    lambda d:d['observation'].update(active_processes=1),
    lambda d:d['observation'].update(observed_at='2000-01-01T00:00:00+00:00'),
    lambda d:d['observation'].update(observed_at='2099-01-01T00:00:00'),
    lambda d:d.update(evidence_refs=[]),
    lambda d:d['original_receipt'].update(case='foreign'),
    lambda d:d.update(campaign_id='foreign')])
def test_invalid_stop_evidence_cannot_release_unknown_worker(tmp_path,mutation):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger);original=unknown_execution(ledger)
    stop_evidence(ledger,original,change=mutation)
    with pytest.raises(ValueError):
        ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    assert ledger.snapshot()['unresolved_execution_ids']==[original['id']]


@pytest.mark.parametrize('admit',[None,lambda evidence,original:True,lambda evidence,original:{'active_processes':0}])
def test_no_callback_or_boolean_approval_cannot_admit_stop(tmp_path,admit):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger);original=unknown_execution(ledger)
    stop_evidence(ledger,original)
    with pytest.raises(ValueError):ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=admit)
    assert ledger.snapshot()['execution_reconciliations']==[]


@pytest.mark.parametrize('table',['entities','revisions','events'])
def test_reconciled_stop_journal_tamper_blocks_future_admission(tmp_path,table):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger);original=unknown_execution(ledger)
    stop_evidence(ledger,original)
    ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    with ledger.store.connection() as db:db.execute(f'DELETE FROM {table} WHERE id=?',('synthetic_stop',))
    with pytest.raises(ValueError):ledger.snapshot()
    with pytest.raises(ValueError):
        with ledger.run(family='formal',case='new',engine='synthetic',timeout_seconds=None):pass


def test_changed_original_or_reconciliation_invalidates_overlay(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger);original=unknown_execution(ledger)
    stop_evidence(ledger,original)
    ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    with ledger.store.connection() as db:db.execute('UPDATE campaign_executions SET elapsed=999 WHERE id=?',(original['id'],))
    with pytest.raises(ValueError):ledger.snapshot()


def test_bounded_running_reservation_remains_charged_after_recovery(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());original=unknown_execution(ledger)
    # Simulate controller death before finally: retained SQL reservation, no elapsed.
    original.update(status='running');original.pop('elapsed_seconds');original.pop('finished_at')
    with ledger.store.connection() as db:
        db.execute('UPDATE campaign_executions SET status=?,elapsed=NULL,document=? WHERE id=?',
                   ('running',encode(original),original['id']))
    before=raw_history(ledger);stop_evidence(ledger,original)
    ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    assert raw_history(ledger)==before and ledger.snapshot()['charged_seconds']==30
    with ledger.run(family='formal',case='new',engine='synthetic',timeout_seconds=30,heavy=True):pass


def test_successful_receipt_cannot_be_reconciled_as_interrupted(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation())
    with ledger.run(family='software',case='success',engine='synthetic',timeout_seconds=30):pass
    original=ledger.snapshot()['executions'][-1];stop_evidence(ledger,original)
    with pytest.raises(ValueError,match='Only interrupted'):
        ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)


def test_second_stop_record_cannot_replace_admitted_reconciliation(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger);original=unknown_execution(ledger)
    stop_evidence(ledger,original)
    ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    stop_evidence(ledger,original,identity='another_stop')
    with pytest.raises(ValueError,match='cannot be replaced'):
        ledger.reconcile_execution(original['id'],'another_stop',admit_evidence=synthetic_admission)


def test_unknown_unbounded_charge_still_refuses_uncovered_bounded_family(tmp_path,monkeypatch):
    ledger=campaign.CampaignLedger(tmp_path,allocation());enable(ledger,families=['software'])
    with monkeypatch.context() as clock:
        ticks=iter([0.,float('nan')]);clock.setattr(campaign.time,'monotonic',lambda:next(ticks))
        original=unknown_execution(ledger)
    stop_evidence(ledger,original)
    ledger.reconcile_execution(original['id'],'synthetic_stop',admit_evidence=synthetic_admission)
    with pytest.raises(campaign.AllocationExceeded,match='Unknown elapsed charge'):
        with ledger.run(family='formal',case='bounded',engine='synthetic',timeout_seconds=30):pass


def test_bounded_unknown_tree_owns_heavy_slot_until_admitted_stop(tmp_path):
    ledger=campaign.CampaignLedger(tmp_path,allocation());unknown_execution(ledger)
    with pytest.raises(campaign.AllocationExceeded,match='heavy slot'):
        with ledger.run(family='formal',case='bounded',engine='synthetic',timeout_seconds=30,heavy=True):pass
