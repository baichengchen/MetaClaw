"""Synthetic scope amendments exercise real admission; no physical jobs execute."""
from copy import deepcopy
import json

import pytest

from metaclaw_core.ado.campaign import CampaignLedger, AllocationExceeded
from metaclaw_solvers.rfic_array import engineering_campaign as campaign
from metaclaw_solvers.rfic_array.tests.test_engineering_campaign import case, plan, validate, seed


def complete(case):
    campaign.bind_received_completion(case[0],authority_ref=case[1]['id'],
        event_ref='SYNTHETIC_COMPLETION',instruction='Synthetic policy test only')


def expand(case):
    return campaign.bind_received_codesign(case[0],authority_ref=case[1]['id'],
        event_ref='SYNTHETIC_CODESIGN',instruction='Synthetic full local RFIC test only')


def test_received_full_system_scope_reaches_native_consumer_without_reset(case):
    complete(case)
    request=plan(case,component='pa_ch_15',mode='component_local_with_parent_obligations')
    with pytest.raises(ValueError):validate(case,request)
    original=deepcopy(case[0].store._snapshot(case[1]['id']))
    history=deepcopy(case[0].snapshot()['executions']);allocation=deepcopy(case[0].allocation)
    amendment=expand(case)
    admitted=validate(case,request)
    assert admitted['physical_qualified'] is False
    assert admitted['scope_authority_ref']==amendment['id']
    assert admitted['execution_policy']['deadline']=={'mode':'unbounded'}
    assert case[0].store._snapshot(case[1]['id'])==original
    assert case[0].snapshot()['executions']==history and case[0].allocation==allocation


@pytest.mark.parametrize('component',['pa_ch_00','pc_ch_15','ch_11','array_4x4','learning_cmim','rf_distribution'])
def test_current_and_saved_repaired_components_reopen_in_same_scope(case,component):
    complete(case);expand(case)
    candidate=plan(case,component=component,mode='closed_parent_context')
    assert validate(case,candidate)['physical_qualified'] is False
    reopened=CampaignLedger(case[0].store.root)
    assert campaign.effective_authority(reopened,case[1]['id'])['scope']=='complete_local_rfic_codesign'


@pytest.mark.parametrize('index',[0,15])
def test_exact_control_driver_identity_binds_existing_canonical_channel_only_in_full_scope(case,index):
    complete(case)
    channel=f'ch_{index:02d}'
    candidate=plan(case,component='control_driver_'+channel,mode='component_local_with_parent_obligations')
    # Completion-only historical channel00 scope is not silently broadened.
    with pytest.raises(ValueError,match='outside channel00'):validate(case,candidate)
    before=deepcopy(case[0].snapshot()['executions'])
    expand(case)
    admitted=validate(case,candidate)
    assert admitted['subject']==channel and admitted['physical_qualified'] is False
    assert case[0].snapshot()['executions']==before


@pytest.mark.parametrize('component',['control_driver_ch_16','control_driver_ch_-1','control_driver_ch_0',
    'control_driver_ch_000','control_driver_ch_00_extra','control_driver_ch_15extra',
    'control_driver','control_anything','control_driver_channel00'])
def test_control_driver_scope_rejects_noncanonical_or_out_of_range_identity_before_dispatch(case,component):
    complete(case);expand(case)
    with pytest.raises(ValueError,match='Unknown RFIC component subject'):
        validate(case,plan(case,component=component,mode='component_local_with_parent_obligations'))
    assert not case[0].snapshot()['executions']


@pytest.mark.parametrize('family,operation,subject',[
    ('software','local_tool_setup','repository_software'),
    ('software','local_packaging','repository_software'),
    ('software','demo_capture','repository_software'),
    ('channel_rf','component_dc_ac','learning_component'),
    ('channel_rf','array_passive_em','array_4x4'),
    ('channel_rf','array_loaded_rf','array_4x4'),
    ('channel_rf','thermal_analysis','array_4x4'),
    ('channel_rf','channel_nonlinear','ch_15'),
    ('formal','formal_checker','control_mapping')])
def test_expanded_operations_keep_unbounded_time_and_real_memory_limit(case,family,operation,subject):
    seed(case,count=campaign.LIMITS[family]['launches'],family=family,elapsed=20000)
    complete(case);expand(case)
    with campaign.run(case[0],authority_ref=case[1]['id'],family=family,case='synthetic_scope',
            engine='SYNTHETIC_NO_PROCESS',timeout_seconds=120,memory_bytes=2*campaign.GIB,
            operation=operation,subject=subject) as receipt:
        assert receipt['timeout_seconds'] is None
        assert receipt['resources']['scope_authority_ref']=='received_codesign_authority'
        assert receipt['resources']['memory_bytes']==2*campaign.GIB


@pytest.mark.parametrize('operation',['public_deployment','external_upload','purchase','new_pdk_or_model',
    'privileged_installation','fabrication','license_change'])
def test_excluded_operations_still_rejected(case,operation):
    complete(case);expand(case)
    with pytest.raises(ValueError):
        with campaign.run(case[0],authority_ref=case[1]['id'],family='software',case='excluded',
                engine='SYNTHETIC_NO_PROCESS',timeout_seconds=None,memory_bytes=campaign.GIB,
                operation=operation,subject='repository_software'):pass
    assert not case[0].snapshot()['executions']


def test_scope_requires_received_instruction_and_preserved_completion_policy(case):
    with pytest.raises(ValueError,match='completion'):expand(case)
    complete(case)
    with pytest.raises(ValueError):
        campaign.bind_received_codesign(case[0],authority_ref=case[1]['id'],event_ref='',instruction='')
    first=expand(case);assert expand(case)==first
    with pytest.raises(ValueError,match='replaced'):
        campaign.bind_received_codesign(case[0],authority_ref=case[1]['id'],event_ref='changed',instruction='changed')
    view=campaign.status(case[0]);assert view['engineering_scope']['scope']=='complete_local_rfic_codesign'
    assert view['ceiling_label']=='no campaign limit'
    json.dumps(view,allow_nan=False)


def test_expansion_cannot_release_uncertain_worker_or_remove_memory_protection(case):
    complete(case);seed(case,count=1,status='running',elapsed=None)
    with pytest.raises(AllocationExceeded):expand(case)


def test_expanded_native_request_still_rejects_foreign_output_or_invalid_context(case,tmp_path):
    complete(case);expand(case)
    candidate=plan(case,component='array_4x4',mode='closed_parent_context')
    candidate['job_dir']=str(tmp_path/'outside_execution_root')
    with pytest.raises(ValueError):validate(case,candidate)
    with pytest.raises(ValueError):validate(case,plan(case,component='array_4x4',mode='invented'))
    with pytest.raises(ValueError,match='memory'):validate(case,memory_bytes=9*campaign.GIB)


def test_mutated_scope_journal_does_not_admit_array(case):
    complete(case);expand(case)
    with case[0].store.connection() as db:
        db.execute("UPDATE events SET operation='prepared_by_model' WHERE id='received_codesign_authority'")
    with pytest.raises(ValueError):validate(case,plan(case,component='array_4x4',mode='closed_parent_context'))
