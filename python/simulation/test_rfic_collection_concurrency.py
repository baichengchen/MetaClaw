"""Real service/thread synchronization with fake process and blocked readback.

No solver, subprocess, PDK or native evidence is exercised. Events expose the
production lock boundary rather than replacing the service lock or job store.
"""
import threading
from copy import deepcopy
import pytest
from simulation.test_rfic_worker_cleanup import prepared, request, FakeProcess, OWNER, DESIGN


@pytest.mark.parametrize('outcome',['success','cancel','invalid','lost_lease'])
def test_result_readback_does_not_lock_design_status_or_cancel(tmp_path,monkeypatch,outcome):
    real_start=threading.Thread.start
    service,job=prepared(tmp_path,monkeypatch)
    # Preparation suppresses the auto-dispatch. Start only our controlled test
    # thread and the service's lease-renewal thread; fake OS process never spawns.
    monkeypatch.setattr(threading.Thread,'start',real_start)
    process=FakeProcess('normal')
    monkeypatch.setattr('simulation.rfic_array_service.owned_process.popen',lambda *a,**kw:process)
    entered=threading.Event();release=threading.Event();read_done=threading.Event()
    failures=[];observed={};captured=[]
    heartbeat=service.store.heartbeat;beats=[];lose=threading.Event()
    def beat(run,owner):
        beats.append((run,owner))
        return False if lose.is_set() else heartbeat(run,owner)
    monkeypatch.setattr(service.store,'heartbeat',beat)
    def read_result(run,row):
        captured.append(deepcopy(row));entered.set()
        if not release.wait(10):raise RuntimeError('Synthetic test did not release validator')
        if outcome=='invalid':raise ValueError('SYNTHETIC invalid retained source bytes')
        return {}
    monkeypatch.setattr(service,'_read_result',read_result)
    worker=threading.Thread(target=service._run,args=(job['job_id'],OWNER),daemon=True)
    worker.start()
    assert entered.wait(5),'Service did not reach readback'
    def inspect_while_collecting():
        try:
            observed['project']=service.design(DESIGN,OWNER)['project']
            observed['status']=service.status(job['job_id'],OWNER)
            with pytest.raises(RuntimeError,match='already active|Owned worker cleanup is unconfirmed'):
                service.submit_learning_filter(DESIGN,request('must-not-dispatch'),OWNER)
            if outcome=='cancel':observed['cancel']=service.cancel(job['job_id'],OWNER)
            if outcome=='lost_lease':lose.set()
        except BaseException as exc:failures.append(exc)
        finally:read_done.set()
    reader=threading.Thread(target=inspect_while_collecting,daemon=True);reader.start()
    try:
        responsive=read_done.wait(5)
    finally:
        release.set();worker.join(10);reader.join(10)
    assert responsive,'Design/status/cancel waited for the blocked result validator'
    assert not worker.is_alive() and not reader.is_alive()
    assert not failures,failures
    assert observed['status']['state']=='running'
    assert observed['status']['execution']['result_admitted'] is False
    assert captured[0]['id']==job['job_id'] and captured[0]['design_revision_id']=='rev_0001'
    assert beats and all(run==job['job_id'] for run,_ in beats)
    assert len(service.store.recover())==1
    final=service.status(job['job_id'],OWNER)
    assert final['state']=={'success':'succeeded','cancel':'cancelled','invalid':'failed','lost_lease':'failed'}[outcome]
    assert final['execution']['result_admitted'] is (outcome=='success')
    assert final['execution']['worker_completion_status']=='stopped'
    assert process.closed and not service.active
