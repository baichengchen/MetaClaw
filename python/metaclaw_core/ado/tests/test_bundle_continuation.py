"""Explicit failed-protocol continuation cannot add allocation or erase failures."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

import pytest

from metaclaw_core.ado.campaign import AllocationExceeded,CampaignLedger
from metaclaw_core.ado.persistence import encode


def failed_protocol(root,maximum=2):
    allocation=dict(schema='metahz.ado-campaign-allocation/1',campaign_id='continuation_test',
        created_at='2026-09-21T00:00:00.000+00:00',total_seconds=100,per_job_seconds=20,
        ram_bytes=1024,vram_bytes=1024,bank_storage_bytes=1024,families={'qualification':1,'model':1})
    ledger=CampaignLedger(root,allocation)
    ledger.enable_bundle_accounting(reason='Explicit protocol accounting',authority='test-only')
    with pytest.raises(RuntimeError,match='native failure'):
        with ledger.bundle(family='qualification',case='same-mode hardware admission',max_operations=maximum) as child:
            with child.run(family='qualification',case='first host',engine='test-only',timeout_seconds=10):
                raise RuntimeError('native failure')
    return ledger,ledger.snapshot()['bundles'][0]


def continuation(ledger,record,**overrides):
    options=dict(case='same mode on admitted host',reason='First host failed admission',
        authority='test-only',evidence='owned-process-cleanup.yaml',owned_processes_stopped=True)
    return ledger.continue_failed_bundle(record,**(options|overrides))


def test_continuation_preserves_failed_record_and_uses_only_original_remaining_operation(tmp_path):
    ledger,record=failed_protocol(tmp_path)
    before=ledger.snapshot()
    with continuation(ledger,record) as child:
        during=ledger.snapshot()
        assert during['counts']==before['counts']
        assert during['charged_family_counts']==before['charged_family_counts']
        assert during['charged_seconds']==before['charged_seconds']
        with child.run(family='qualification',case='second host',engine='test-only',timeout_seconds=10):pass
        with pytest.raises(AllocationExceeded,match='operation limit'):
            with child.run(family='qualification',case='third host',engine='test-only',timeout_seconds=10):pass
    after=ledger.snapshot()
    assert after['allocation']==before['allocation']
    assert after['executions'][0]==before['executions'][0]
    assert after['counts']['qualification']==2 and after['charged_family_counts']['qualification']==1
    assert after['bundle_continuations'][0]['prior_bundle']==record
    assert after['bundle_continuations'][0]['remaining_operations']==1
    assert after['bundles'][0]['max_operations']==2
    with pytest.raises(ValueError,match='record changed'):
        with continuation(ledger,record):pass
    with pytest.raises(ValueError,match='Only a failed'):
        with continuation(ledger,after['bundles'][0]):pass


def test_exhausted_protocol_cannot_be_reopened(tmp_path):
    ledger,record=failed_protocol(tmp_path,maximum=1)
    with pytest.raises(AllocationExceeded,match='operation limit'):
        with continuation(ledger,record):pass
    assert ledger.snapshot()['bundle_continuations']==[]


@pytest.mark.parametrize('change',[{'owned_processes_stopped':False},{'reason':''},{'authority':''},{'evidence':''}])
def test_concrete_ownership_and_reason_are_required(tmp_path,change):
    ledger,record=failed_protocol(tmp_path)
    with pytest.raises(ValueError):
        with continuation(ledger,record,**change):pass
    assert ledger.snapshot()['bundle_continuations']==[]


def test_uncertain_child_cannot_be_replayed(tmp_path):
    ledger,record=failed_protocol(tmp_path)
    child=deepcopy(ledger.snapshot()['executions'][0]);child['status']='running'
    with ledger.store.connection() as db:
        db.execute("UPDATE campaign_executions SET status='running',document=? WHERE id=?",(encode(child),child['id']))
    with pytest.raises(ValueError,match='unfinished operation'):
        with continuation(ledger,record):pass


def test_continuation_is_atomic_across_connections(tmp_path):
    ledger,record=failed_protocol(tmp_path)
    def attempt(_):
        try:
            with continuation(CampaignLedger(tmp_path),record):pass
            return True
        except ValueError:return False
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(attempt,range(3)))==1
    assert len(ledger.snapshot()['bundle_continuations'])==1


def test_nested_continuation_is_rejected(tmp_path):
    ledger,record=failed_protocol(tmp_path)
    with continuation(ledger,record) as child:
        with pytest.raises(ValueError,match='Nested'):
            with continuation(child,record):pass


def test_handle_from_failed_parent_does_not_revive_with_continuation(tmp_path):
    ledger,record=failed_protocol(tmp_path)
    stale=CampaignLedger(tmp_path);stale.bundle_id=record['id'];stale.bundle_record=deepcopy(record)
    with continuation(ledger,record):
        with pytest.raises(ValueError,match='Expired'):
            with stale.run(family='qualification',case='expired worker',engine='test-only',timeout_seconds=10):pass
