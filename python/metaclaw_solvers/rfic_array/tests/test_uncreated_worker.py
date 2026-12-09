"""Synthetic retained pre-creation failure; no OS worker is ever launched."""
from copy import deepcopy
from pathlib import Path
import time
import pytest
from metaclaw_core import owned_process,yaml_io
from metaclaw_core.ado.campaign import AllocationExceeded
from metaclaw_solvers.rfic_array import engineering_campaign as campaign
from metaclaw_solvers.rfic_array.tests.test_engineering_campaign import case
from metaclaw_solvers.rfic_array.tests.test_completion_execution import amend

ERROR='[WinError 2] The system cannot find the file specified'
TRACE=('SYNTHETIC TEST TRACE ONLY; no process or actual failure represented.\n'
    'Traceback (most recent call last):\n'
    '  File "SYNTHETIC/owned_process.py", line 1, in __init__\n'
    '    self._process, thread, self.pid, _ = _winapi.CreateProcess(\n'
    'FileNotFoundError: [WinError 2] The system cannot find the file specified\n')


def failed(case,monkeypatch):
    amend(case);bank,authority=case[:2];root=case[3]/'synthetic_not_created';root.mkdir(parents=True)
    command=['node','SYNTHETIC_NO_EXECUTION']
    with monkeypatch.context() as clock:
        clock.setattr(time,'monotonic',lambda:0.)
        with pytest.raises(FileNotFoundError):
            with campaign.run(bank,authority_ref=authority['id'],family='software',case='synthetic_not_created',
                engine='node',timeout_seconds=None,memory_bytes=2*campaign.GIB,
                operation='regression',subject='repository_software',
                resources={'worker_launches':1,'job_dir':str(root),'command':command}) as charge:
                charge['worker_completion_status']='unknown'
                raise FileNotFoundError(ERROR)
    record={'schema':'metahz.rfic-engineering-worker/1','command':command,'cwd':str(root),
        'family':'software','case':'synthetic_not_created','started_at':charge['started_at'],
        'status':'FAILED','physical_qualified':False,'authority_ref':authority['id'],
        'execution_policy':deepcopy(charge['execution_policy']),
        'error':{'type':'FileNotFoundError','message':ERROR},'finished_at':charge['finished_at'],
        'ledger_receipt':deepcopy(charge)}
    yaml_io.write_yaml(root/'execution.yaml',record)
    (root/'stdout.log').touch();(root/'stderr.log').touch()
    (root/'failure-traceback.txt').write_text(TRACE,encoding='utf-8')
    return root,record


def test_recovery_is_append_only_not_created_not_success_and_keeps_charge(case,monkeypatch):
    root,record=failed(case,monkeypatch);bank,authority=case[:2]
    before=deepcopy(bank.snapshot());original=deepcopy(before['executions'])
    with pytest.raises(AllocationExceeded):campaign._check_limits(bank,authority,'software',None,2*campaign.GIB)
    result=campaign.reconcile_uncreated_worker(bank,authority['id'],root)
    after=bank.snapshot()
    assert result['effective_status']=='process_not_created' and result['physical_qualified'] is False
    assert after['executions']==original and after['allocation']==before['allocation']
    assert after['charged_seconds']==before['charged_seconds'] and after['counts']==before['counts']
    assert after['effective_execution_status'][record['ledger_receipt']['id']]=='process_not_created'
    assert after['unresolved_execution_ids']==[]
    assert yaml_io.read_yaml(root/'execution.yaml')==record
    assert campaign.reconcile_uncreated_worker(bank,authority['id'],root)==result
    campaign._check_limits(bank,authority,'software',None,2*campaign.GIB)
    with pytest.raises(ValueError,match='memory'):
        campaign._check_limits(bank,authority,'software',None,9*campaign.GIB)
    # A subsequent distinct reservation is admitted, without discounting the
    # unsuccessful attempt or pretending it performed any software operation.
    with campaign.run(bank,authority_ref=authority['id'],family='software',case='synthetic_after_recovery',
        engine='SYNTHETIC',timeout_seconds=None,memory_bytes=2*campaign.GIB,
        operation='regression',subject='repository_software') as charge:
        charge['worker_completion_status']='stopped'
    assert bank.snapshot()['counts']['software']==2


@pytest.mark.parametrize('mutation',['pid','exit_code','process_tree','memory','stop_observation',
    'stdout','stderr','error_type','error_message','case','family','policy','command','charge','stop_file'])
def test_ambiguous_or_changed_failure_remains_blocked(case,monkeypatch,mutation):
    root,record=failed(case,monkeypatch);before=deepcopy(case[0].snapshot()['executions'])
    if mutation in ('pid','exit_code','process_tree','memory','stop_observation'):record[mutation]=0
    elif mutation in ('stdout','stderr'):(root/(mutation+'.log')).write_text('not empty',encoding='utf-8')
    elif mutation=='error_type':record['error']['type']='OSError'
    elif mutation=='error_message':record['error']['message']='[Errno 2] Owned worker suspended job assignment failed'
    elif mutation=='case':record['case']='different'
    elif mutation=='family':record['family']='channel_rf'
    elif mutation=='policy':record['execution_policy']['deadline']={'mode':'finite','seconds':1}
    elif mutation=='command':record['command']=['different']
    elif mutation=='charge':record['ledger_receipt']['elapsed_seconds']=1.
    elif mutation=='stop_file':(root/campaign.STOP_FILE).write_text('conflicting',encoding='utf-8')
    yaml_io.write_yaml(root/'execution.yaml',record,overwrite=True)
    with pytest.raises(ValueError):campaign.reconcile_uncreated_worker(case[0],case[1]['id'],root)
    assert case[0].snapshot()['executions']==before
    assert case[0].snapshot()['unresolved_execution_ids']==[before[0]['id']]


@pytest.mark.parametrize('command_kind',['bare','missing'])
def test_preflight_rejects_unresolved_executable_before_any_reservation(case,monkeypatch,command_kind):
    amend(case);before=deepcopy(case[0].snapshot())
    command=['node'] if command_kind=='bare' else [str(case[3]/'missing.exe')]
    monkeypatch.setattr(owned_process,'popen',lambda *a,**k:pytest.fail('No OS process allowed'))
    with pytest.raises(ValueError,match='absolute file'):
        campaign.run_command(case[0],authority_ref=case[1]['id'],family='software',case='synthetic_invalid',
            command=command,job_dir=case[3]/'invalid',timeout_seconds=None,memory_bytes=2*campaign.GIB,
            operation='regression',subject='repository_software')
    assert case[0].snapshot()==before
    assert not (case[3]/'invalid/execution-started.yaml').exists()


@pytest.mark.parametrize('mutation',['missing','wrong_last_frame','finally_close_handle','wrong_call'])
def test_constructor_stage_must_be_createprocess_not_cleanup(case,monkeypatch,mutation):
    root,_=failed(case,monkeypatch);trace=root/'failure-traceback.txt'
    if mutation=='missing':trace.unlink()
    elif mutation=='wrong_last_frame':trace.write_text(TRACE.replace('owned_process.py','other_module.py'),encoding='utf-8')
    elif mutation=='finally_close_handle':
        trace.write_text(TRACE.replace('self._process, thread, self.pid, _ = _winapi.CreateProcess(',
            '_winapi.CloseHandle(thread)'),encoding='utf-8')
    else:trace.write_text(TRACE.replace('_winapi.CreateProcess(','_winapi.WaitForSingleObject('),encoding='utf-8')
    before=deepcopy(case[0].snapshot()['executions'])
    with pytest.raises(ValueError,match='traceback'):
        campaign.reconcile_uncreated_worker(case[0],case[1]['id'],root)
    assert case[0].snapshot()['executions']==before
    assert case[0].snapshot()['unresolved_execution_ids']==[before[0]['id']]
