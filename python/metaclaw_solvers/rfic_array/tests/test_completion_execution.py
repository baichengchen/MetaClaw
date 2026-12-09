"""Synthetic production-policy tests; no native tool or actual user approval."""
from contextlib import contextmanager
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest

from metaclaw_core import owned_process, yaml_io
from metaclaw_core.ado.campaign import CampaignLedger, AllocationExceeded
from metaclaw_solvers.rfic_array import engineering_campaign as campaign
from metaclaw_solvers.rfic_array.tests.test_engineering_campaign import case, seed, plan, validate


def amend(case):
    return campaign.bind_received_completion(case[0], authority_ref=case[1]['id'],
        event_ref='SYNTHETIC_COMPLETION_TEST_ONLY',instruction='Synthetic policy test, no real authorization')


@pytest.mark.parametrize('family',list(campaign.LIMITS))
def test_all_old_counts_and_elapsed_ceilings_are_history(case,family):
    seed(case,count=campaign.LIMITS[family]['launches'],family=family,elapsed=20000)
    before=deepcopy(case[0].snapshot()['executions'])
    amend(case)
    reopened=CampaignLedger(case[0].store.root)
    operation=next(iter(campaign.OPERATIONS[family]))
    subject='ch_00' if family=='channel_rf' else 'repository_software' if family=='software' else 'control_mapping' if family=='formal' else 'process_fixture'
    with campaign.run(reopened,authority_ref=case[1]['id'],family=family,
            case='synthetic_after_exhaustion',engine='SYNTHETIC_NO_PROCESS',timeout_seconds=120,
            memory_bytes=2*campaign.GIB,operation=operation,subject=subject) as receipt:
        assert receipt['timeout_seconds'] is None
        assert receipt['execution_policy']['deadline']=={'mode':'unbounded'}
    after=reopened.snapshot()
    assert after['executions'][:-1]==before
    assert after['counts'][family]==len(before)+1
    assert after['remaining_seconds'] is None
    assert after['aggregate_limit']=={'mode':'unbounded'}
    json.dumps(after,allow_nan=False)


def test_same_received_amendment_is_idempotent_and_cannot_expand_scope(case):
    original=deepcopy(case[0].allocation)
    first=amend(case)
    assert amend(case)==first and case[0].allocation==original
    assert validate(case,plan(case))['execution_policy']['deadline']=={'mode':'unbounded'}
    with pytest.raises(ValueError,match='cannot be replaced'):
        campaign.bind_received_completion(case[0],authority_ref=case[1]['id'],
            event_ref='different',instruction='different')
    with pytest.raises(ValueError):validate(case,plan(case,component='ch_01',mode='closed_parent_context'))
    with pytest.raises(ValueError,match='memory'):validate(case,memory_bytes=9*campaign.GIB)


def test_software_worker_ignores_old_deadlines_but_waits_for_descendants(case,monkeypatch):
    amend(case);clock=SimpleNamespace(now=0.0)
    import time
    monkeypatch.setattr(time,'monotonic',lambda:clock.now)
    monkeypatch.setattr(time,'sleep',lambda delay:None)
    seen={};state=SimpleNamespace(polls=0)
    class Process:
        pid=909090;returncode=0
        def poll(self):state.polls+=1;clock.now=min(state.polls,3)*50000.;return 0
        def tree_status(self):return dict(scope='windows_job_including_descendants',root_exit_code=0,
            active_processes=1 if state.polls<3 else 0,terminated_by_limit=0)
        def resource_usage(self):return dict(peak_job_committed_bytes=1024)
    @contextmanager
    def popen(command,**kwargs):
        seen.update(kwargs);yield Process()
        assert (kwargs['cwd']/campaign.STOP_FILE).is_file()
    monkeypatch.setattr(owned_process,'popen',popen)
    job=case[3]/'actual_worker_boundary'
    receipt=campaign.run_command(case[0],authority_ref=case[1]['id'],family='software',
        case='synthetic_quiet_worker',command=[sys.executable],job_dir=job,
        timeout_seconds=120,memory_bytes=2*campaign.GIB,operation='regression',subject='repository_software')
    assert receipt['status']=='PROCESS_COMPLETED' and state.polls==4
    assert receipt['execution_policy']['timeout_seconds'] is None
    assert seen['max_memory_bytes']==2*campaign.GIB and 'timeout' not in seen
    assert receipt['ledger_receipt']['elapsed_seconds']==150000.
    assert receipt['ledger_receipt']['worker_completion_status']=='stopped'
    with pytest.raises(FileExistsError):
        campaign.run_command(case[0],authority_ref=case[1]['id'],family='software',
            case='synthetic_quiet_worker',command=[sys.executable],job_dir=job,
            timeout_seconds=120,memory_bytes=2*campaign.GIB,operation='regression',subject='repository_software')


def test_cancel_before_reservation_does_not_start_a_worker(case):
    amend(case)
    with pytest.raises(InterruptedError):
        campaign.run_command(case[0],authority_ref=case[1]['id'],family='software',
            case='synthetic_cancel',command=[sys.executable],job_dir=case[3]/'cancel',
            timeout_seconds=None,memory_bytes=2*campaign.GIB,operation='regression',subject='repository_software',cancelled=lambda:True)
    assert not case[0].snapshot()['executions']
    assert yaml_io.read_yaml(case[3]/'cancel/execution.yaml')['status']=='CANCELLED'


def test_worker_preserves_reviewed_windows_os_environment_without_ambient_secrets(case, monkeypatch):
    """Actual run_command boundary; synthetic owned process, no driver/tool launch."""
    import os
    amend(case)
    required = {'SYSTEMROOT','WINDIR','SYSTEMDRIVE','COMSPEC','PATH','PATHEXT',
        'PROGRAMFILES','PROGRAMFILES(X86)','PROGRAMW6432','PROGRAMDATA','ALLUSERSPROFILE',
        'PUBLIC','TEMP','TMP','USERNAME','USERDOMAIN','USERDOMAIN_ROAMINGPROFILE','OS',
        'PROCESSOR_ARCHITECTURE','PROCESSOR_IDENTIFIER','PROCESSOR_LEVEL','PROCESSOR_REVISION',
        'NUMBER_OF_PROCESSORS','USERPROFILE','LOCALAPPDATA','APPDATA'}
    assert campaign.SAFE_WINDOWS_OS_ENV_NAMES == required
    ambient = {key: 'SYNTHETIC_OS_'+key for key in required}
    ambient['SystemDrive'] = ambient.pop('SYSTEMDRIVE')
    excluded = {'OPENAI_API_KEY','ANTHROPIC_API_KEY','AWS_SECRET_ACCESS_KEY','CLOUDFLARE_API_TOKEN',
                'PYTHONPATH','PYTHONHOME','NODE_OPTIONS','UNREVIEWED_HOST_VARIABLE'}
    ambient.update({key:'SYNTHETIC_SECRET_NEVER_INHERIT' for key in excluded})
    monkeypatch.setattr(os, 'environ', ambient)
    seen = {}
    class Process:
        pid = 808080
        def poll(self): return 0
        def tree_status(self): return dict(scope='windows_job_including_descendants', root_exit_code=0,
            active_processes=0, terminated_by_limit=0)
        def resource_usage(self): return dict(peak_job_committed_bytes=1024)
    @contextmanager
    def popen(command, **kwargs):
        seen.update(kwargs)
        yield Process()
    monkeypatch.setattr(owned_process, 'popen', popen)
    explicit = {'PYTHONPATH':'SYNTHETIC_EXPLICIT_SOURCE', 'PROGRAMDATA':'SYNTHETIC_EXPLICIT_PROGRAMDATA'}
    result = campaign.run_command(case[0], authority_ref=case[1]['id'], family='software',
        case='synthetic_os_environment', command=[sys.executable], job_dir=case[3]/'os_environment',
        timeout_seconds=120, memory_bytes=2*campaign.GIB, operation='regression',
        subject='repository_software', env=explicit)
    actual = {key.upper():value for key,value in seen['env'].items()}
    for key in required:
        assert actual[key] == explicit.get(key, 'SYNTHETIC_OS_'+key)
    assert actual['PYTHONPATH'] == explicit['PYTHONPATH']
    assert not (excluded-{'PYTHONPATH'}) & set(actual)
    assert seen['max_memory_bytes'] == 2*campaign.GIB
    assert result['execution_policy']['deadline'] == {'mode':'unbounded'}
    assert result['ledger_receipt']['worker_completion_status'] == 'stopped'


class SyntheticStoppedOwner:
    pid=707070
    def poll(self):return -1
    def tree_status(self):return dict(scope='windows_job_including_descendants',root_exit_code=-1,
        active_processes=0,terminated_by_limit=0)


def interrupted_with_stop(case,*,persist=True):
    ledger,authority=case[:2];job=case[3]/'synthetic_interrupted';job.mkdir(parents=True)
    command=['SYNTHETIC_NO_PROCESS']
    with campaign.run(ledger,authority_ref=authority['id'],family='software',case='synthetic_interrupted',
            engine=command[0],timeout_seconds=30,memory_bytes=2*campaign.GIB,operation='regression',
            subject='repository_software',resources={'job_dir':str(job.resolve()),'command':command}) as charge:
        if persist:campaign.persist_owned_stop(SyntheticStoppedOwner(),charge,job_dir=job,command=command)
        charge['worker_completion_status']='unknown'
    return job,ledger.snapshot()['executions'][-1]


def test_restart_binder_releases_only_proven_stopped_owner_without_rewriting_usage(case):
    amend(case);job,original=interrupted_with_stop(case);before=case[0].snapshot()
    record=campaign.reconcile_stopped_worker(case[0],case[1]['id'],job)
    after=case[0].snapshot()
    assert after['executions']==before['executions'] and after['charged_seconds']==before['charged_seconds']
    assert after['unresolved_execution_ids']==[]
    assert after['effective_execution_status'][original['id']]=='stopped_after_interruption'
    assert campaign.reconcile_stopped_worker(case[0],case[1]['id'],job)==record
    campaign._check_limits(case[0],case[1],'formal',None,2*campaign.GIB)
    assert record['physical_qualified'] is False


def test_stopped_bounded_worker_can_then_receive_completion_amendment(case):
    job,original=interrupted_with_stop(case)
    with pytest.raises(AllocationExceeded):amend(case)
    campaign.reconcile_stopped_worker(case[0],case[1]['id'],job)
    assert amend(case)['policy_id']=='rfic_completion_execution_v1'
    assert case[0].snapshot()['executions']==[original]


def test_lost_unnamed_handle_without_stop_record_stays_blocked(case):
    amend(case);job,original=interrupted_with_stop(case,persist=False)
    with pytest.raises(ValueError,match='lost unnamed handle'):
        campaign.reconcile_stopped_worker(case[0],case[1]['id'],job)
    with pytest.raises(AllocationExceeded):campaign._check_limits(case[0],case[1],'formal',None,2*campaign.GIB)
    assert case[0].snapshot()['unresolved_execution_ids']==[original['id']]


@pytest.mark.parametrize('mutation',[
    lambda r:r.update(command=['OTHER_COMMAND']),lambda r:r.update(root_pid=False),
    lambda r:r.update(execution_id='other_execution'),lambda r:r.update(root_exit_code=None),
    lambda r:r['process_tree'].update(scope='pid_absent'),
    lambda r:r['process_tree'].update(active_processes=1),
    lambda r:r['process_tree'].update(active_processes=False),
    lambda r:r['process_tree'].update(root_exit_code=0),
    lambda r:r.update(observed_at='2000-01-01T00:00:00+00:00')])
def test_restart_binder_rejects_incomplete_or_foreign_stop_record(case,mutation):
    amend(case);job,original=interrupted_with_stop(case)
    record=yaml_io.read_yaml(job/campaign.STOP_FILE);mutation(record)
    yaml_io.write_yaml(job/campaign.STOP_FILE,record,overwrite=True)
    with pytest.raises(ValueError):campaign.reconcile_stopped_worker(case[0],case[1]['id'],job)
    assert case[0].snapshot()['unresolved_execution_ids']==[original['id']]


def test_live_stop_writer_is_idempotent_and_rejects_open_descendants(case):
    amend(case);job,original=interrupted_with_stop(case)
    previous=yaml_io.read_yaml(job/campaign.STOP_FILE)
    assert campaign.persist_owned_stop(SyntheticStoppedOwner(),original,job_dir=job,command=previous['command'])==previous
    class Active(SyntheticStoppedOwner):
        def tree_status(self):return dict(super().tree_status(),active_processes=1)
    with pytest.raises(ValueError,match='zero descendants'):
        campaign.persist_owned_stop(Active(),original,job_dir=job,command=previous['command'])


def test_recovery_cli_uses_existing_ledger_and_no_worker(case,capsys):
    amend(case);job,original=interrupted_with_stop(case)
    campaign.main(['--ledger',str(case[0].store.root),'--authority',case[1]['id'],'reconcile','--job',str(job)])
    output=json.loads(capsys.readouterr().out)
    assert output['execution_id']==original['id'] and output['effective_status']=='stopped_after_interruption'


def test_descriptive_native_engine_version_is_not_command_path(case):
    amend(case);job,original=interrupted_with_stop(case)
    record=yaml_io.read_yaml(job/campaign.STOP_FILE)
    original['engine']='0.30.5'
    assert campaign._validate_stop_record(record,original,job.resolve())['active_processes']==0


@pytest.mark.parametrize('stage',['constructor','context_entry'])
def test_process_creation_uncertainty_blocks_next_real_ledger_admission(case,monkeypatch,stage):
    amend(case)
    class EntryFailure:
        def __enter__(self):raise RuntimeError('synthetic potentially-created tree: entry failed')
        def __exit__(self,*args):pytest.fail('Failed entry has no observed owned cleanup')
    def popen(*args,**kwargs):
        if stage=='constructor':raise RuntimeError('synthetic potentially-created tree: constructor failed')
        return EntryFailure()
    monkeypatch.setattr(owned_process,'popen',popen)
    job=case[3]/('uncertain_'+stage)
    with pytest.raises(RuntimeError,match='potentially-created'):
        campaign.run_command(case[0],authority_ref=case[1]['id'],family='software',
            case=stage,command=[sys.executable],job_dir=job,timeout_seconds=None,
            memory_bytes=2*campaign.GIB,operation='regression',subject='repository_software')
    saved=case[0].snapshot()['executions'][-1]
    assert saved['status']=='completion_unknown' and saved['worker_completion_status']=='unknown'
    assert saved['elapsed_seconds']>=0 and not (job/campaign.STOP_FILE).exists()
    assert yaml_io.read_yaml(job/'execution.yaml')['ledger_receipt']['status']=='completion_unknown'
    with pytest.raises(AllocationExceeded):campaign._check_limits(case[0],case[1],'formal',None,2*campaign.GIB)


def test_prelaunch_command_validation_does_not_invent_process_uncertainty(case,monkeypatch):
    amend(case)
    monkeypatch.setattr(owned_process,'popen',lambda *a,**k:pytest.fail('No process creation allowed'))
    with pytest.raises(ValueError,match='argument vector'):
        campaign.run_command(case[0],authority_ref=case[1]['id'],family='software',case='invalid',
            command=[],job_dir=case[3]/'invalid',timeout_seconds=None,memory_bytes=2*campaign.GIB,
            operation='regression',subject='repository_software')
    assert case[0].snapshot()['unresolved_execution_ids']==[] and not case[0].snapshot()['executions']


def test_status_lane_unknown_elapsed_is_null_with_measured_subtotal(case,monkeypatch):
    import time
    amend(case)
    clock=iter([0.,7.,8.,float('nan')])
    monkeypatch.setattr(time,'monotonic',lambda:next(clock))
    with case[0].run(family='software',case='measured',engine='SYNTHETIC',timeout_seconds=None):pass
    with case[0].run(family='software',case='uncertain',engine='SYNTHETIC',timeout_seconds=None) as charge:
        charge['worker_completion_status']='unknown'
    before=deepcopy(case[0].snapshot())
    view=campaign.status(case[0],case[1]['id'])
    lane=view['lanes']['software']
    assert lane['elapsed_seconds'] is None and lane['known_elapsed_seconds']==7.
    assert lane['unknown_elapsed_count']==1 and lane['launches_used']==2
    assert lane['elapsed_limit']=={'mode':'unbounded'} and view['remaining_seconds'] is None
    assert view['lanes']['formal']['elapsed_seconds']==0
    assert view['lanes']['formal']['unknown_elapsed_count']==0
    assert view['unresolved_execution_ids']==[charge['id']]
    assert case[0].snapshot()==before
    json.dumps(view,allow_nan=False)


def test_status_known_elapsed_does_not_imply_unknown_worker_has_stopped(case):
    amend(case);job,original=interrupted_with_stop(case,persist=False)
    view=campaign.status(case[0],case[1]['id']);lane=view['lanes']['software']
    assert lane['elapsed_seconds']==original['elapsed_seconds']
    assert lane['known_elapsed_seconds']==original['elapsed_seconds'] and lane['unknown_elapsed_count']==0
    assert view['effective_execution_status'][original['id']]=='completion_unknown'
    assert view['unresolved_execution_ids']==[original['id']]
