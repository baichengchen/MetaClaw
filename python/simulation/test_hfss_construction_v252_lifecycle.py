"""Construction failure retention and owned timeout cleanup; no native launch."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import readiness_v252 as m, batch_worker, parallel
from metaclaw_hfss.preparation.native_context import NativeCampaign


@pytest.mark.parametrize('failure', ['timeout', 'dispatch_and_release', 'release_only'])
def test_lifecycle_failure_always_retains_original_and_release_observations(tmp_path, monkeypatch, failure):
    root=tmp_path/'run';(root/'runtime').mkdir(parents=True)
    config={'root':root,'runtime_version':'2025.2','native_validation_policy':{},
        'manifest_path':root/'manifest','entrypoint':root/'runtime/entry.py','entrypoint_sha256':'bound-runner'}
    monkeypatch.setattr(batch_worker,'validate_inputs',lambda p:config)
    monkeypatch.setattr(batch_worker,'sha',lambda p:'bound-manifest')
    monkeypatch.setattr(parallel,'validate_path_budgets',lambda c:None)
    clock=SimpleNamespace(value=0)
    monkeypatch.setattr(m.time,'monotonic',lambda:clock.value)
    campaign=NativeCampaign('inert-construction-lifecycle')
    terminated=[]
    job=SimpleNamespace(code=None)
    def wait(seconds):
        clock.value+=seconds
        return job.code
    job.wait=wait
    job.terminate_job=lambda **kwargs:pytest.fail('Controller bypassed exact owned-member termination')
    def terminate(key):
        terminated.append(key);job.code=1
        campaign.terminations[key]={'termination_requested':True,'all_members_signaled':True,
            'member_scope':'captured_private_job_snapshot'}
    campaign.terminate_task=terminate
    @contextmanager
    def launch(key,**kwargs):
        assert callable(kwargs['before_resume']) and callable(kwargs['ready_check'])
        if failure=='dispatch_and_release':
            raise ValueError('original construction dispatch failure')
        if failure=='release_only':job.code=0
        yield job
        campaign.closures[key]={'private_job_empty':True,'forced_child_cleanup':False,
            'root_termination_requested':bool(terminated),'global_process_action_used':False}
    campaign.launch=launch
    def released(key):
        if failure!='timeout':
            campaign.fault_observation={'offending_identity':{'pid':12345},'state':'synthetic unowned live process'}
            raise RuntimeError('retained release ownership failure')
        return True
    campaign.released=released
    package={'worker_root':str(root),'runtime_version':'2025.2','manifest_sha256':'bound-manifest'}
    with pytest.raises(RuntimeError,match='construction lifecycle failed'):
        m.execute(package,campaign=campaign,task_key='construction-test',timeout=1)
    record=batch_worker.read_data(root/'evidence/construction-v252-process.yaml')
    assert record['solve_called'] is False
    if failure=='timeout':
        assert terminated==['construction-test'] and record['timed_out'] is True
        assert record['termination_observation']['all_members_signaled'] is True
        assert record['closure']['root_termination_requested'] is True
        assert record['process_release_verified'] is True and record['error'] is None
    else:
        assert not terminated and record['process_release_verified'] is False
        assert record['release_check_error']['message']=='retained release ownership failure'
        assert record['ownership_observation']['offending_identity']['pid']==12345
        expected='original construction dispatch failure' if failure=='dispatch_and_release' else 'retained release ownership failure'
        assert record['error']['message']==expected
