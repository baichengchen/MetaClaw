"""Actual service lifecycle with fake OS boundaries; no workers are launched."""
from pathlib import Path
import pytest
from simulation.rfic_array_service import RficArrayService

OWNER='cleanup-test'
DESIGN='design_monolithic_on_die'


def request(key='cleanup-1'):
    return {'revision_id':'rev_0001','idempotency_key':key,
        'seed':{'schema':'metahz.learning-physical-seed/1','physical_qualified':False,'process_binding':None}}


class FakeProcess:
    def __init__(self, mode, cancel=None):
        self.mode=mode;self.cancel=cancel;self.closed=False;self.killed=False;self.queries=0
    def __enter__(self):
        if self.cancel:self.cancel()
        return self
    def __exit__(self,*args):self.closed=True
    def poll(self):return 0
    def wait(self,timeout=None):return 0
    def terminate(self):
        assert not self.closed
        self.killed=True
    def tree_status(self):
        assert not self.closed
        self.queries+=1
        if self.mode=='unknown' or self.mode=='retry_stopped' and not self.killed:
            raise OSError('Actual accounting unavailable')
        return {'scope':'windows_job_including_descendants','active_processes':0,
            'total_processes':2,'terminated_by_limit':1 if self.mode=='memory' else 0,'root_exit_code':0}
    def resource_usage(self):return {'scope':'windows_job_committed_memory_including_descendants','peak_bytes':123}


def prepared(tmp_path,monkeypatch):
    instance=RficArrayService(tmp_path)
    monkeypatch.setattr('simulation.rfic_array_service.threading.Thread.start',lambda self:None)
    monkeypatch.setattr(instance,'_learning_engine',lambda:{'node_executable':'node','canonical_cli':'cli',
        'geometry_engine':{'python_executable':'python','python_paths':[],'pdk_source':'pdk'}})
    monkeypatch.setattr(instance,'_worker_environment',lambda:{'PYTHONPATH':'source'})
    job=instance.submit_learning_filter(DESIGN,request(),OWNER)
    return instance,job


@pytest.mark.parametrize('cancel',[False,True])
@pytest.mark.parametrize('mode',['unknown','retry_stopped','memory'])
def test_unknown_cleanup_blocks_new_admission_across_restart_and_preserves_cancel(tmp_path,monkeypatch,mode,cancel):
    instance,job=prepared(tmp_path,monkeypatch)
    process=FakeProcess(mode,(lambda:instance.cancel(job['job_id'],OWNER)) if cancel else None)
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**k:process)
    monkeypatch.setattr(instance,'_read_result',lambda *a:pytest.fail('Failed lifecycle must not collect a result'))
    instance._run(job['job_id'],OWNER)
    status=instance.status(job['job_id'],OWNER)
    assert status['state']==('cancelled' if cancel else 'failed')
    expected='unknown' if mode=='unknown' else 'stopped'
    assert status['execution']['worker_completion_status']==expected
    assert status['execution']['cleanup_observation']['state']==expected
    assert process.closed and not instance.active
    if mode in ('unknown','retry_stopped'):assert process.killed and process.queries>=2
    # The terminal job remains visible. Its unknown cleanup cannot be erased by
    # base restart reconciliation or by requesting a different design job.
    reopened=RficArrayService(tmp_path)
    monkeypatch.setattr(reopened,'_learning_engine',instance._learning_engine)
    assert reopened.status(job['job_id'],OWNER)['execution']['worker_completion_status']==expected
    if mode=='unknown':
        with pytest.raises(RuntimeError,match='cleanup is unconfirmed'):
            reopened.submit_learning_filter(DESIGN,request('cleanup-next'),OWNER)
        assert len(reopened.list(OWNER)['jobs'])==1
    else:
        assert reopened.submit_learning_filter(DESIGN,request('cleanup-next'),OWNER)['state']=='queued'


def test_actual_owned_entry_persists_uncertainty_before_any_tree_query(tmp_path,monkeypatch):
    instance,job=prepared(tmp_path,monkeypatch)
    process=FakeProcess('retry_stopped')
    original=process.tree_status
    def query():
        assert instance.status(job['job_id'],OWNER)['execution']['worker_completion_status']=='unknown'
        return original()
    process.tree_status=query
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**k:process)
    instance._run(job['job_id'],OWNER)
    assert instance.status(job['job_id'],OWNER)['execution']['worker_completion_status']=='stopped'


def test_result_error_after_observed_empty_tree_retains_stopped(tmp_path,monkeypatch):
    instance,job=prepared(tmp_path,monkeypatch);process=FakeProcess('normal')
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**k:process)
    def invalid(*args):raise ValueError('Invalid retained result')
    monkeypatch.setattr(instance,'_read_result',invalid)
    instance._run(job['job_id'],OWNER)
    status=instance.status(job['job_id'],OWNER)
    assert status['state']=='failed' and status['execution']['worker_completion_status']=='stopped'
    assert status['execution']['process_tree']['active_processes']==0
    assert not process.killed
