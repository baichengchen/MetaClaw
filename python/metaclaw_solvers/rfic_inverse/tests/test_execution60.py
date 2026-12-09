"""Stage integration controls use a fake raw reader, never scientific proof."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import pytest

from metaclaw_solvers.rfic_inverse import execution60, replay60, study60
from metaclaw_solvers.rfic_inverse.contract60 import frozen_specification


@pytest.fixture
def study(tmp_path):
    with gzip.open(Path(__file__).parent/'fixtures/conditional_s1_source.json.gz','rt',encoding='utf-8') as stream:
        scene=json.load(stream)
    root=tmp_path/'study';root.mkdir()
    (root/'candidate.json').write_text(json.dumps(scene),encoding='utf-8')
    spec=frozen_specification(created_at='2026-09-27T02:00:00.000Z')
    (root/'specification.json').write_text(json.dumps(spec),encoding='utf-8')
    (root/'layout.gds').write_bytes(b'software-control-only')
    return root,scene


@pytest.fixture
def allocation():
    return dict(schema='metahz.ado-campaign-allocation/1',campaign_id='physical_stage_control',
        created_at='2026-09-27T02:00:00.000Z',total_seconds=120,per_job_seconds=30,
        ram_bytes=256*2**20,vram_bytes=1,bank_storage_bytes=32*2**20,families={'retained_native':2})


def proof(scene):
    return dict(schema='metahz.rfic60-portable-conditional-native-replay/1',
        candidate_id=scene['candidate_id'],independent_replay_passed=True,
        original_native_DC_replayed=True,all_six_devices_replayed=True,independent_native_columns=18,
        native_runs=0,factorization_runs=0,frequencies_hz=[58e9,59e9,60e9,61e9,62e9],
        total_supply_power_W=.012,DC_metrics={'fixture':'fake reader integration control'},
        physical_interface_qualified=False,full_layout_RF_verified=False,
        physical_amplifier_qualified=False,joint_stability_admitted=False)


def test_explicit_allocation_required_without_partial_ledger(study):
    root,_=study
    with pytest.raises(ValueError,match='explicit finite allocation'):
        execution60.PhysicalStudyExecution(root)
    assert not (root/'execution').exists()


def test_actual_reader_adapter_persists_partial_stage_and_never_unlocks_search(study,allocation,monkeypatch):
    root,scene=study;calls=[]
    def reader(packet,**kwargs):
        calls.append(packet)
        assert kwargs['expected_scene']==scene
        assert kwargs['output'].parent==root
        return {'verification':proof(scene),'supervision':{'passed':True,'software_control':True}}
    monkeypatch.setattr(replay60,'run_owned_reader',reader)
    run=execution60.PhysicalStudyExecution(root,allocation=allocation)
    result=run.replay_native(root/'packet',timeout_seconds=30,memory_budget_bytes=256*2**20)
    assert len(calls)==1 and result['status']=='blocked_EM'
    assert result['metrics'] is None and result['eligible'] is False
    assert not any(result['completion']['outcomes'].values())
    assert result['stage']['summary']['native_terminal_columns_replayed']==18
    assert run.ledger.snapshot()['counts']['retained_native']==1
    resumed=execution60.PhysicalStudyExecution(root)
    assert len(resumed.stage_history())==1
    assert resumed.stage_history()[0]['raw_evidence_revalidated_now'] is False
    state=resumed.record_search_readiness()
    assert state['state']['status']=='blocked' and state['state']['live_feedback_rounds']==0
    assert state['state']['proposal_attempt_limit']==2
    assert len(calls)==1 and not state['state']['evaluations'] and not state['state']['rounds']
    assert study60.doctor(root)['recorded_stages_are_reusable_proof'] is False


def test_failed_reader_is_charged_and_cannot_create_stage(study,allocation,monkeypatch):
    from metaclaw_core.ado.campaign import AllocationExceeded
    allocation['families']['retained_native']=1
    root,_=study;run=execution60.PhysicalStudyExecution(root,allocation=allocation)
    def fail(*args,**kwargs):raise ValueError('Original source evidence corrupted')
    monkeypatch.setattr(replay60,'run_owned_reader',fail)
    with pytest.raises(ValueError,match='corrupted'):
        run.replay_native(root/'packet',timeout_seconds=30,memory_budget_bytes=256*2**20)
    assert not run.stage_history()
    usage=run.ledger.snapshot()
    assert usage['counts']['retained_native']==1
    assert usage['executions'][0]['status']=='failed_or_interrupted'
    # A mocked immediate failure can be shorter than the platform clock tick;
    # the persisted failed attempt still consumes the immutable family limit.
    assert usage['charged_seconds']==usage['executions'][0]['elapsed_seconds']>=0
    with pytest.raises(AllocationExceeded,match='attempts exhausted'):
        run.replay_native(root/'packet',timeout_seconds=30,memory_budget_bytes=256*2**20)
    assert run.ledger.snapshot()['counts']['retained_native']==1


@pytest.mark.parametrize('mutation',['candidate','specification','allocation'])
def test_resume_refuses_changed_original_inputs(study,allocation,mutation):
    root,scene=study;execution60.PhysicalStudyExecution(root,allocation=allocation)
    next_allocation=None
    if mutation=='allocation':
        next_allocation=deepcopy(allocation);next_allocation['total_seconds']+=1
    else:
        path=root/('candidate.json' if mutation=='candidate' else 'specification.json')
        value=json.loads(path.read_text())
        value['candidate_id' if mutation=='candidate' else 'created_at']='other_candidate' if mutation=='candidate' else '2026-09-27T02:01:00.000Z'
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):execution60.PhysicalStudyExecution(root,allocation=next_allocation)


def test_incomplete_reader_and_oversized_budget_do_not_promote(study,allocation,monkeypatch):
    root,scene=study;run=execution60.PhysicalStudyExecution(root,allocation=allocation)
    value=proof(scene);value['independent_native_columns']=17
    monkeypatch.setattr(replay60,'run_owned_reader',lambda *a,**k:{'verification':value,'supervision':{'passed':True}})
    with pytest.raises(ValueError,match='memory allocation'):
        run.replay_native(root/'packet',timeout_seconds=30,memory_budget_bytes=512*2**20)
    assert run.ledger.snapshot()['counts']['retained_native']==0
    with pytest.raises(ValueError,match='operation count differs'):
        run.replay_native(root/'packet',timeout_seconds=30,memory_budget_bytes=256*2**20)
    assert not run.stage_history() and not run.completion()['complete']


def test_forged_complete_campaign_does_not_skip_physical_gates(study,allocation):
    root,_=study;run=execution60.PhysicalStudyExecution(root,allocation=allocation)
    state=run.record_search_readiness()['state']
    state['status']='completed';state['live_feedback_rounds']=3
    run.store.save('domain_campaign',state,state['revision'],'software_control_forgery')
    with pytest.raises(RuntimeError,match='stop before'):
        run.record_search_readiness()
    assert not run.readiness()['ready'] and not run.completion()['complete']
