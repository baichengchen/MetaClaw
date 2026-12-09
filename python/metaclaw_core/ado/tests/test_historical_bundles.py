"""Historical protocol classification never resets native/model execution use."""
import pytest

from metaclaw_core.ado.campaign import CampaignLedger,AllocationExceeded


def history(root):
    allocation=dict(schema='metahz.ado-campaign-allocation/1',campaign_id='history_test',
        created_at='2026-09-21T00:00:00.000+00:00',total_seconds=100,per_job_seconds=10,
        ram_bytes=1024,vram_bytes=1024,bank_storage_bytes=1024,families=dict(qualification=2,model=3))
    ledger=CampaignLedger(root,allocation)
    for stage in ('native','comparison'):
        with ledger.run(family='qualification',case=stage,engine='test-only',timeout_seconds=10):pass
    with ledger.run(family='model',case='discovery',engine='test-only',timeout_seconds=10):pass
    snapshot=ledger.snapshot()
    ledger.enable_bundle_accounting(reason='Explicit test protocol',authority='test-only')
    groups=[dict(id='old_comparison',family='qualification',case='Same source-backed comparison',
        execution_ids=[e['id'] for e in snapshot['executions'] if e['family']=='qualification'])]
    return ledger,snapshot,groups


def test_classification_preserves_documents_model_count_time_and_allocation(tmp_path):
    ledger,before,groups=history(tmp_path)
    ledger.classify_historical_bundles(groups,source_snapshot=before,evidence='test-only immutable receipt',authority='test-only')
    after=ledger.snapshot()
    assert after['executions']==before['executions']
    assert after['charged_seconds']==before['charged_seconds']
    assert after['allocation']==before['allocation']
    assert after['counts']==before['counts']
    assert after['charged_family_counts']==dict(qualification=1,model=1)
    assert after['historical_bundle_groups'][0]['execution_ids']==groups[0]['execution_ids']
    with ledger.bundle(family='qualification',case='New protocol',max_operations=1) as child:
        with child.run(family='qualification',case='new',engine='test-only',timeout_seconds=10):pass
    assert ledger.snapshot()['counts']['qualification']==3
    assert ledger.snapshot()['charged_family_counts']['qualification']==2
    with pytest.raises(AllocationExceeded):
        with ledger.bundle(family='qualification',case='excess',max_operations=1):pass


def test_classification_cannot_reuse_a_child_or_group_model_requests(tmp_path):
    ledger,before,groups=history(tmp_path)
    ledger.classify_historical_bundles(groups,source_snapshot=before,evidence='receipt',authority='test-only')
    with pytest.raises(ValueError):
        ledger.classify_historical_bundles(groups,source_snapshot=before,evidence='again',authority='test-only')
    model=next(e for e in before['executions'] if e['family']=='model')
    with pytest.raises(ValueError,match='model'):
        ledger.classify_historical_bundles([dict(id='bad_model',family='model',case='not admitted',execution_ids=[model['id']])],
            source_snapshot=before,evidence='receipt',authority='test-only')


def test_changed_historical_snapshot_is_not_accepted(tmp_path):
    ledger,before,groups=history(tmp_path)
    before['executions'][0]['elapsed_seconds']+=1.
    with pytest.raises(ValueError,match='historical execution'):
        ledger.classify_historical_bundles(groups,source_snapshot=before,evidence='receipt',authority='test-only')
    assert ledger.snapshot()['charged_family_counts']['qualification']==2
