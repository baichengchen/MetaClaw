"""New method allocation retains the original shared campaign ceiling."""
import pytest
from metaclaw_core.ado.campaign import CampaignLedger, AllocationExceeded


def ledger_at(path):
    return CampaignLedger(path, dict(schema='metahz.ado-campaign-allocation/1',
        campaign_id='campaign', created_at='2026-09-22T00:00:00.000+00:00',
        total_seconds=100, per_job_seconds=20, ram_bytes=1024, vram_bytes=1024,
        bank_storage_bytes=1024, families={'qualification':1, 'model':2}))


def register(ledger, seconds=30):
    return ledger.register_work_item(identity='harp', seconds=seconds,
        reason='New independently authorized numerical method', authority='test user', evidence='fixture')


def test_new_method_preserves_history_and_has_no_old_attempt_gate(tmp_path):
    ledger=ledger_at(tmp_path)
    with ledger.run(family='qualification',case='old',engine='old',timeout_seconds=10):pass
    before=ledger.snapshot()
    register(ledger)
    for i in range(4):
        with ledger.run(family='harp',case=str(i),engine='harp_v1',timeout_seconds=10):pass
    after=ledger.snapshot()
    assert after['executions'][0]==before['executions'][0]
    assert after['allocation']==before['allocation']
    assert after['counts']['qualification']==1 and after['counts']['harp']==4
    assert after['charged_seconds']>=before['charged_seconds']
    with pytest.raises(AllocationExceeded):
        with ledger.run(family='qualification',case='old excess',engine='old',timeout_seconds=10):pass
    with pytest.raises(ValueError,match='cannot be replaced'):
        register(ledger,40)


def test_concurrent_reservations_share_new_method_and_global_caps(tmp_path):
    ledger=ledger_at(tmp_path);register(ledger,30)
    with ledger.run(family='harp',case='first',engine='harp',timeout_seconds=20,heavy=True):
        with pytest.raises(AllocationExceeded,match='work-item'):
            with CampaignLedger(tmp_path).run(family='harp',case='second',engine='harp',timeout_seconds=20):pass
        with pytest.raises(AllocationExceeded,match='heavy slot'):
            with ledger.run(family='model',case='busy',engine='model',timeout_seconds=10,heavy=True):pass


def test_registration_cannot_replace_family_or_exceed_remaining(tmp_path):
    ledger=ledger_at(tmp_path)
    with pytest.raises(ValueError):
        ledger.register_work_item(identity='qualification',seconds=30,reason='x',authority='x',evidence='x')
    with ledger.run(family='model',case='reserved',engine='model',timeout_seconds=20):
        with pytest.raises(AllocationExceeded):register(ledger,90)
    assert register(ledger)==register(ledger)


def test_verification_reserve_survives_other_family_reservations(tmp_path):
    ledger=ledger_at(tmp_path);register(ledger,30)
    with ledger.run(family='model',case='other model',engine='model',timeout_seconds=20):
        with ledger.run(family='qualification',case='other native',engine='native',timeout_seconds=20):
            with pytest.raises(AllocationExceeded,match='verification reserve'):
                with ledger.run(family='harp',case='would consume reserve',engine='harp',timeout_seconds=20,
                                minimum_remaining_seconds=50):pass
            with ledger.run(family='harp',case='retains reserve',engine='harp',timeout_seconds=20,
                            minimum_remaining_seconds=40) as receipt:
                assert receipt['minimum_remaining_seconds']==40
    assert ledger.snapshot()['allocation']['total_seconds']==100


def test_serialized_family_also_honors_prior_light_operation(tmp_path):
    ledger=ledger_at(tmp_path);register(ledger)
    with ledger.run(family='harp',case='old light',engine='harp',timeout_seconds=5,heavy=False):
        with pytest.raises(AllocationExceeded,match='serialized family slot'):
            with CampaignLedger(tmp_path).run(family='harp',case='new serialized',engine='harp',timeout_seconds=5,
                                              heavy=True,serialize_family=True):pass


@pytest.mark.parametrize('reserve',[-1,True,100,1.5])
def test_invalid_reserve_rejected_before_reservation(tmp_path,reserve):
    ledger=ledger_at(tmp_path);register(ledger)
    with pytest.raises(ValueError,match='remaining-time reserve'):
        with ledger.run(family='harp',case='invalid',engine='harp',timeout_seconds=5,
                        minimum_remaining_seconds=reserve):pass
    assert ledger.snapshot()['executions']==[]
