"""Only stdlib fake workers; never vendors, physics solvers or GPU dispatch."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

import pytest

from metaclaw_core import owned_storage as storage


def binding():
    return {'run_id':'source-only-watchdog-test','source_request':{'geometry':'inert-fixture'},
            'policy':{'case_budget':'explicit-test-only'}}


def limits(**kwargs):
    return storage.StorageLimits(case_bytes=kwargs.get('case_bytes', 1<<20),
        case_files=kwargs.get('case_files', 100), export_bytes=kwargs.get('export_bytes', 1<<19),
        poll_seconds=.02)


def tree(tmp_path):
    root=tmp_path/'case';root.mkdir();return root,root/'exports'


def test_scan_counts_logical_bytes_and_exports_and_preserves_incomplete_violation(tmp_path):
    root,export=tree(tmp_path);export.mkdir();(root/'a').write_bytes(b'ab');(export/'b').write_bytes(b'xyz')
    row=storage.scan_owned_storage(root,export,limits());assert row['files']==2 and row['bytes']==5 and row['export_bytes']==3 and row['complete']
    with pytest.raises(storage.StorageViolation)as error:storage.scan_owned_storage(root,export,limits(export_bytes=2))
    assert not error.value.sample['complete']and error.value.sample['observed_excess']['export_bytes']==1
    with pytest.raises(ValueError):storage.scan_owned_storage(root,tmp_path/'foreign',limits())
    with pytest.raises(ValueError):storage.StorageLimits(case_files=True)


def test_scanner_refuses_hardlink_and_ancestor_alias(tmp_path):
    root,export=tree(tmp_path);source=tmp_path/'outside';source.write_text('not-owned');os.link(source,root/'linked')
    with pytest.raises(storage.StorageViolation,match='hardlink'):storage.scan_owned_storage(root,export,limits())
    (root/'linked').unlink()
    alias=tmp_path/'junction'
    if os.name=='nt':
        completed=subprocess.run(['cmd','/c','mklink','/J',str(alias),str(root)],capture_output=True,check=False)
        if completed.returncode:pytest.skip('local junction creation unavailable')
        try:
            with pytest.raises(ValueError):storage.scan_owned_storage(alias,alias/'exports',limits())
        finally:os.rmdir(alias)
    else:
        alias.symlink_to(root,target_is_directory=True)
        with pytest.raises(ValueError):storage.scan_owned_storage(alias,alias/'exports',limits())


def test_missing_client_proof_refuses_before_any_external_operation(tmp_path):
    root,export=tree(tmp_path)
    with pytest.raises((ValueError,FileNotFoundError)):
        storage.validate_storage_watchdog(root/'absent.json',case_root=root,export_root=export,
            binding=binding(),limits=limits(),timeout_seconds=.03,phase='before-license')


WINDOWS=pytest.mark.skipif(os.name!='nt',reason='original Windows Job ownership')


@WINDOWS
def test_v1_request_rename_waits_for_the_actual_scan(tmp_path, monkeypatch):
    root, export = tree(tmp_path)
    worker_ready, start_request, contended = (tmp_path/name for name in ('ready', 'start', 'contended'))
    # The worker tries a zero-time acquisition inside normal request publication.
    # The scanner waits until that independent process has actually hit the lock.
    worker = f'''
import os, time
from pathlib import Path
from contextlib import contextmanager
from metaclaw_core import owned_storage as storage
ready, start, contended = map(Path, {tuple(map(str,(worker_ready,start_request,contended)))!r})
original = storage._v1_name_lock
@contextmanager
def observed_lock(session, timeout):
    if not contended.exists():
        try:
            with original(session, 0):
                raise AssertionError("the active scanner did not hold the name lock")
        except ValueError as error:
            assert "lock timed out" in str(error)
        contended.touch()
    with original(session, timeout):
        yield
storage._v1_name_lock = observed_lock
ready.touch()
deadline = time.monotonic() + 7
while not start.exists() and time.monotonic() < deadline:
    time.sleep(.005)
assert start.is_file()
for phase in ("before-license", "before-analyze", "after-analyze"):
    storage.validate_storage_watchdog(os.environ[storage.ENVIRONMENT], case_root={str(root)!r},
        export_root={str(export)!r}, binding={binding()!r}, limits=storage.StorageLimits(**{storage.asdict(limits())!r}),
        phase=phase, timeout_seconds=7)
'''
    scan = storage.scan_owned_storage
    def observed_scan(case_root, export_root, policy):
        if worker_ready.is_file() and not start_request.exists():
            start_request.touch()
            deadline = time.monotonic() + 5
            while not contended.exists() and time.monotonic() < deadline:
                time.sleep(.005)
            assert contended.is_file()
            assert len(list(root.glob('*/request-*.json.preparing-*'))) == 1
            assert not list(root.glob('*/request-*.json'))
        return scan(case_root, export_root, policy)
    monkeypatch.setattr(storage, 'scan_owned_storage', observed_scan)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    result = storage.run_guarded([sys.executable, '-c', worker], case_root=root, export_root=export,
        binding=binding(), limits=limits(), receipt_path=tmp_path/'terminal.json', env=env, timeout_seconds=12)
    assert contended.is_file() and result['accepted'] and result['all_samples_complete']
    assert result['challenge_count'] == 3


def test_unrelated_vanishing_preparation_name_still_makes_sample_incomplete(tmp_path, monkeypatch):
    root, export = tree(tmp_path)
    transient = root/'request-abcdef.json.preparing-ordinary-writer'
    transient.touch()
    lstat = Path.lstat
    def remove_before_observation(path):
        if path == transient:
            transient.unlink()
        return lstat(path)
    monkeypatch.setattr(Path, 'lstat', remove_before_observation)
    sample = storage.scan_owned_storage(root, export, limits())
    assert not sample['complete'] and sample['vanished_entries'] == 1


def program(root,export,lim,action):
    # Fresh challenge must be made from an actual member of the retained Job,
    # not from the test/controller process.
    return ('import os,json,time;from pathlib import Path;'
        'from metaclaw_core.owned_storage import StorageLimits,validate_storage_watchdog,ENVIRONMENT;'
        f'root=Path({str(root)!r});export=Path({str(export)!r});'
        f'limits=StorageLimits(**{storage.asdict(lim)!r});binding={binding()!r};'
        'proof=validate_storage_watchdog(os.environ[ENVIRONMENT],case_root=root,export_root=export,binding=binding,limits=limits,phase="before-license");'
        'assert proof["accepted"];'
        'validate_storage_watchdog(os.environ[ENVIRONMENT],case_root=root,export_root=export,binding=binding,limits=limits,phase="before-analyze");'
        +action)


def run(tmp_path,action,lim=None):
    root,export=tree(tmp_path);lim=lim or limits();env=os.environ.copy();env.pop(storage.ENVIRONMENT,None)
    # The configured interpreter imports source through this bounded root only.
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[2]);code=program(root,export,lim,action)
    receipt=tmp_path/'terminal.json'
    value=storage.run_guarded([sys.executable,'-c',code],case_root=root,export_root=export,
        binding=binding(),limits=lim,receipt_path=receipt,timeout_seconds=8,env=env,max_memory_bytes=256<<20)
    return value,root,receipt


@WINDOWS
def test_busy_synchronous_child_is_monitored_normal_drain_and_fresh_after_return(tmp_path):
    action=('time.sleep(.25);'
        'proof2=validate_storage_watchdog(os.environ[ENVIRONMENT],case_root=root,export_root=export,binding=binding,limits=limits,phase="after-analyze");'
        'assert proof2["sample"]["sequence"]>proof["sample"]["sequence"];')
    value,root,path=run(tmp_path,action)
    assert value['accepted']and value['original_root_exit_code']==0 and not value['original_job_terminated']
    assert value['terminal_tree']['active_processes']==0 and value['samples']>=3 and value['challenge_count']==3
    assert value['filesystem_hard_quota']is False and value['overshoot_bound_bytes']is None
    journal=Path(value['sample_journal']);rows=[json.loads(v)for v in journal.read_text().splitlines()]
    assert sum(v['kind']=='sample'for v in rows)>=2
    assert value['final_sample']['bytes']==sum(f.stat().st_size for f in root.rglob('*')if f.is_file())
    assert path.is_file()and not path.is_relative_to(root)


@WINDOWS
@pytest.mark.parametrize('kind',['bytes','files','exports'])
def test_cap_during_blocking_child_stops_only_original_job(tmp_path,kind):
    lim=limits(case_bytes=65536,case_files=16,export_bytes=32768)
    action={'bytes':"(root/'burst').write_bytes(b'x'*70000);time.sleep(60)",
            'files':"[(root/('item'+str(i))).write_bytes(b'x')for i in range(30)];time.sleep(60)",
            'exports':"export.mkdir();(export/'burst').write_bytes(b'x'*40000);time.sleep(60)"}[kind]
    value,_,_=run(tmp_path,action,lim)
    assert not value['accepted']and value['original_job_terminated']
    assert value['terminal_tree']['active_processes']==0 and value['error']
    assert value['error']['violation_sample']['observed_excess'][{'bytes':'bytes','files':'files','exports':'export_bytes'}[kind]]>0


@WINDOWS
def test_reparse_created_while_child_busy_stops_original_job(tmp_path):
    outside=tmp_path/'outside';outside.mkdir();action=(f'import subprocess;subprocess.run(["cmd","/c","mklink","/J",str(root/"jump"),{str(outside)!r}],check=True,stdout=subprocess.DEVNULL);time.sleep(60)')
    value,root,_=run(tmp_path,action)
    try:assert not value['accepted']and value['original_job_terminated']and'reparse'in value['error']['message']
    finally:
        if (root/'jump').exists():os.rmdir(root/'jump')


@WINDOWS
def test_unbound_policy_refuses_child_before_work(tmp_path):
    root,export=tree(tmp_path);lim=limits();code=program(root,export,lim,"(root/'must-not-run').write_text('bad')")
    # Explicitly inject a mismatched source binding into the actual child.
    code=code.replace("binding={'run_id': 'source-only-watchdog-test'", "binding={'run_id': 'foreign'")
    env=os.environ.copy();env.pop(storage.ENVIRONMENT,None);env['PYTHONPATH']=str(Path(__file__).resolve().parents[2])
    value=storage.run_guarded([sys.executable,'-c',code],case_root=root,export_root=export,binding=binding(),limits=lim,receipt_path=tmp_path/'end.json',timeout_seconds=5,env=env)
    assert not value['accepted']and value['original_root_exit_code']!=0 and not(root/'must-not-run').exists()


@WINDOWS
def test_dead_watcher_and_stale_creation_or_nonce_never_authorize_work(tmp_path):
    root,export=tree(tmp_path);controller=storage.process_identity(os.getpid());base=dict(schema=storage.SCHEMA,session='a'*32,
        case_root=str(root),export_root=str(export),binding=binding(),limits=storage.asdict(limits()),
        controller=controller,original_job_root=controller)
    path=root/'descriptor.json';path.write_text(json.dumps(base))
    with pytest.raises(ValueError,match='dead/missing/unbound'):
            storage.validate_storage_watchdog(path,case_root=root,export_root=export,binding=binding(),limits=limits(),timeout_seconds=.05,phase='before-license')
    base['controller']['created_s']-=1;path.write_text(json.dumps(base))
    with pytest.raises(ValueError,match='creation'):
        storage.validate_storage_watchdog(path,case_root=root,export_root=export,binding=binding(),limits=limits(),timeout_seconds=.05,phase='before-license')


@WINDOWS
def test_live_controller_cannot_acknowledge_a_foreign_job_pid(tmp_path):
    root,export=tree(tmp_path);control=root/'control';control.mkdir();receipt=tmp_path/'end.json'
    owner=storage.WindowsOwnedProcess([sys.executable,'-c','import time;time.sleep(60)'])
    watcher=storage.OwnedStorageWatchdog(owner,case_root=root,export_root=export,binding=binding(),limits=limits(),control_root=control,receipt_path=receipt).start()
    try:
        with pytest.raises(ValueError,match='dead/missing/unbound'):
            storage.validate_storage_watchdog(watcher.descriptor,case_root=root,export_root=export,binding=binding(),limits=limits(),timeout_seconds=.1,phase='before-license')
        value=watcher.finish(5);assert not value['accepted']and value['original_job_terminated']and'foreign'in value['error']['message']
    finally:
        owner.terminate();owner.wait(timeout=5);owner.close()


@WINDOWS
def test_zero_or_incomplete_phase_proof_cannot_admit_a_normal_exit(tmp_path):
    root,export=tree(tmp_path);env=os.environ.copy();env.pop(storage.ENVIRONMENT,None)
    value=storage.run_guarded([sys.executable,'-c','import time;time.sleep(.15)'],
        case_root=root,export_root=export,binding=binding(),limits=limits(),
        receipt_path=tmp_path/'end.json',timeout_seconds=3,env=env)
    assert value['original_root_exit_code']==0 and value['terminal_tree']['active_processes']==0
    assert value['phases']==[]and not value['accepted']


@WINDOWS
def test_reordered_phase_and_wrong_session_refuse_before_following_work(tmp_path):
    root,export=tree(tmp_path);lim=limits();env=os.environ.copy();env.pop(storage.ENVIRONMENT,None);env['PYTHONPATH']=str(Path(__file__).resolve().parents[2])
    code=program(root,export,lim,"(root/'must-not-run').write_bytes(b'bad')")
    code=code.replace('phase="before-license"','phase="after-analyze"',1)
    value=storage.run_guarded([sys.executable,'-c',code],case_root=root,export_root=export,
        binding=binding(),limits=lim,receipt_path=tmp_path/'end.json',timeout_seconds=5,env=env)
    assert not value['accepted']and value['original_job_terminated']and not(root/'must-not-run').exists()
    assert 'phase'in value['error']['message']


@WINDOWS
def test_outer_timeout_has_terminal_proof_and_kills_only_retained_job(tmp_path):
    root,export=tree(tmp_path);env=os.environ.copy();env.pop(storage.ENVIRONMENT,None)
    value=storage.run_guarded([sys.executable,'-c','import time;time.sleep(60)'],
        case_root=root,export_root=export,binding=binding(),limits=limits(),
        receipt_path=tmp_path/'end.json',timeout_seconds=.2,env=env)
    assert not value['accepted']and value['terminal_tree']['active_processes']==0
    assert value['error']['type']=='TimeoutError'


@WINDOWS
def test_actual_isolated_staged_client_uses_only_four_bound_core_files(tmp_path,monkeypatch):
    stage=tmp_path/'stage';package=stage/'metaclaw_core';package.mkdir(parents=True)
    source=Path(storage.__file__).parent
    for name in ['__init__.py','owned_storage.py','owned_process.py','owned_scratch.py']:
        shutil.copy2(source/name,package/name)
    monkeypatch.chdir(stage);root,export=tree(tmp_path);lim=limits();env=os.environ.copy();env['PYTHONPATH']='';env['PYTHONNOUSERSITE']='1';env.pop(storage.ENVIRONMENT,None)
    code=program(root,export,lim,'validate_storage_watchdog(os.environ[ENVIRONMENT],case_root=root,export_root=export,binding=binding,limits=limits,phase="after-analyze");')
    code+='import metaclaw_core.owned_storage as m;assert Path(m.__file__).resolve().is_relative_to(Path.cwd());print(m.__file__)'
    value=storage.run_guarded([sys.executable,'-S','-c',code],case_root=root,export_root=export,
        binding=binding(),limits=lim,receipt_path=tmp_path/'terminal.json',timeout_seconds=5,env=env)
    assert value['accepted']and value['phases']==['before-license','before-analyze','after-analyze']
    assert value['terminal_tree']['active_processes']==0


@WINDOWS
def test_controller_process_death_closes_inner_original_job_before_outer_owner_cleanup(tmp_path):
    root,export=tree(tmp_path);marker=tmp_path/'worker-pid.txt';receipt=tmp_path/'never-terminal.json';env=os.environ.copy();env['PYTHONPATH']=str(Path(__file__).resolve().parents[2]);env.pop(storage.ENVIRONMENT,None)
    child=f'import os,time;from pathlib import Path;Path({str(marker)!r}).write_text(str(os.getpid()));time.sleep(60)'
    controller=f'''
import os, sys, threading, time
from pathlib import Path
from metaclaw_core.owned_storage import run_guarded, StorageLimits
def die_after_worker_starts():
    marker = Path({str(marker)!r})
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        if marker.is_file() and marker.stat().st_size:
            os._exit(0)
        time.sleep(.01)
    os._exit(3)
threading.Thread(target=die_after_worker_starts, daemon=True).start()
run_guarded([sys.executable, "-c", {child!r}], case_root={str(root)!r}, export_root={str(export)!r},
    binding={binding()!r}, limits=StorageLimits(**{storage.asdict(limits())!r}), receipt_path={str(receipt)!r}, timeout_seconds=8)
'''
    owner=storage.WindowsOwnedProcess([sys.executable,'-c',controller],env=env)
    try:
        assert owner.wait(timeout=10)==0
        deadline=time.monotonic()+3
        while owner.tree_status()['active_processes']and time.monotonic()<deadline:time.sleep(.02)
        # The outer Job remains OPEN here: its close/terminate cannot explain
        # this drain. Abrupt inner-controller death closes its own Job handle.
        assert marker.is_file()and owner.tree_status()['active_processes']==0
        assert not receipt.exists()
    finally:
        owner.terminate();owner.wait(timeout=5);owner.close()
