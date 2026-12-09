"""Closed native-I/O timing profile. No vendor, solver, or physical admission."""
from dataclasses import asdict
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from metaclaw_core import owned_storage as core


OLD=dict(schema='metaclaw.owned-storage-complete-scan/1',max_attempts=3,max_seconds=.5)
NATIVE=dict(schema='metaclaw.owned-storage-complete-scan/2',profile='native-io-v2',max_attempts=3,max_seconds=2.0)


def source_binding():
    return dict(run_id='native-io-fixed-profile-source-test',source_request={'fixture':'inert'},policy={'name':'source-test'})


def test_default_and_named_profiles_are_distinct_closed_records():
    assert asdict(core.CompleteScanPolicy())=={'max_attempts':3,'max_seconds':.5}
    assert core.complete_scan_policy_record(core.CompleteScanPolicy())==OLD
    policy=core.native_io_complete_scan_policy()
    assert type(policy)is core.NativeIOCompleteScanPolicy
    assert core.complete_scan_policy_record(policy)==NATIVE
    class Foreign(core.NativeIOCompleteScanPolicy):pass
    for wrong in [None,NATIVE,SimpleNamespace(max_attempts=3,max_seconds=2.),Foreign()]:
        with pytest.raises(ValueError,match='typed'):core.complete_scan_policy_record(wrong)


@pytest.mark.parametrize('kwargs',[
    {'max_attempts':True},{'max_attempts':3.0},{'max_attempts':2},{'max_attempts':4},
    {'max_seconds':True},{'max_seconds':.5},{'max_seconds':1.0},
    {'max_seconds':math.nextafter(2.,math.inf)},{'max_seconds':float('nan')},
    {'max_seconds':float('inf')},{'max_seconds':0.},{'max_seconds':'2.0'},
])
def test_named_profile_refuses_arbitrary_bounds(kwargs):
    with pytest.raises(ValueError):core.NativeIOCompleteScanPolicy(**kwargs)


@pytest.mark.parametrize('duration,old_accepts,new_accepts',[
    (.5,True,True),(.619950,False,True),(1.999,False,True),(2.0,False,True),(2.000001,False,False),
])
@pytest.mark.parametrize('where',['scan','recorder'])
def test_exact_acceptance_window_includes_scan_and_recording(monkeypatch,tmp_path,duration,old_accepts,new_accepts,where):
    root=tmp_path/'case';root.mkdir();(root/'payload').write_bytes(b'abc')
    real_scan=core._scan_owned_storage_attempt
    clock=[0.]
    monkeypatch.setattr(core,'time',SimpleNamespace(monotonic=lambda:clock[0],time_ns=time.time_ns))
    def scan(*args,**kwargs):
        value=real_scan(*args,**kwargs)
        if where=='scan':clock[0]+=duration
        return value
    monkeypatch.setattr(core,'_scan_owned_storage_attempt',scan)
    for policy,accepted in [(core.CompleteScanPolicy(),old_accepts),(core.native_io_complete_scan_policy(),new_accepts)]:
        clock[0]=0.;rows=[]
        def record(row):
            rows.append(row)
            if where=='recorder':clock[0]+=duration
        if accepted:
            value=core.scan_owned_storage_complete(root,root/'exports',core.StorageLimits(),policy=policy,record_attempt=record)
            assert value['complete']is True and value['sample']['bytes']==3 and value['elapsed_seconds']==duration
        else:
            with pytest.raises(core.StorageViolation,match='deadline')as error:
                core.scan_owned_storage_complete(root,root/'exports',core.StorageLimits(),policy=policy,record_attempt=record)
            assert error.value.sample['complete']is False and error.value.sample['attempts'][0]['sample']['complete']is True
            assert error.value.sample['diagnostic_counts_are_admission']is False
        assert len(rows)==1 and rows[0]['sample']['complete']is True


@pytest.mark.parametrize('fault',['stale_schema','wrong_profile','wrong_seconds','extra_field'])
def test_native_client_refuses_changed_descriptor_before_identity(monkeypatch,tmp_path,fault):
    root=tmp_path/'case';root.mkdir();policy=dict(NATIVE)
    if fault=='stale_schema':policy=OLD
    elif fault=='wrong_profile':policy['profile']='other'
    elif fault=='wrong_seconds':policy['max_seconds']=.5
    else:policy['arbitrary_timeout']=4.
    descriptor=root/'descriptor.json'
    core._write_committed(descriptor,dict(schema=core.SCHEMA_V2,publication_format=core.PUBLICATION_V2,complete_scan_policy=policy))
    monkeypatch.setattr(core,'process_identity',lambda *_:pytest.fail('changed policy reached process identity'))
    with pytest.raises(ValueError,match='descriptor policy'):
        core.validate_storage_watchdog(descriptor,case_root=root,export_root=root/'exports',binding=source_binding(),limits=core.StorageLimits(),
            phase='host-before-license',complete_scan_policy=core.native_io_complete_scan_policy())


@pytest.mark.parametrize('fault',[None,'old_challenge','wrong_challenge_profile','old_summary'])
def test_fresh_challenge_must_bind_same_named_policy(monkeypatch,tmp_path,fault):
    root=tmp_path/'case';root.mkdir();descriptor=root/'descriptor.json';identity=dict(pid=os.getpid(),created_s=123.)
    limits=core.StorageLimits();binding=source_binding();session='a'*32
    core._write_committed(descriptor,dict(schema=core.SCHEMA_V2,publication_format=core.PUBLICATION_V2,
        complete_scan_policy=NATIVE,case_root=str(root),export_root=str(root/'exports'),binding=binding,limits=asdict(limits),
        session=session,controller=identity,original_job_root=identity))
    monkeypatch.setattr(core,'process_identity',lambda pid:dict(identity,pid=pid))
    write=core._write_committed
    def serve(path,request,cap):
        write(path,request,cap)
        expected=copy.deepcopy(NATIVE)
        if fault=='old_challenge':expected=OLD
        elif fault=='wrong_challenge_profile':expected['profile']='other'
        proof=dict(schema=core.SCHEMA_V2,session=session,nonce=request['nonce'],worker=request['worker'],phase=request['phase'],
            controller=identity,original_job_root=identity,accepted=True,complete_scan_policy=expected,request_observed_ns=1,
            sample=dict(complete=True,started_ns=2,complete_scan=dict(policy=OLD if fault=='old_summary'else NATIVE,attempts=1)))
        write(path.parent/('response-'+request['nonce']+'.json'),proof,65536)
    monkeypatch.setattr(core,'_write_committed',serve)
    call=lambda:core.validate_storage_watchdog(descriptor,case_root=root,export_root=root/'exports',binding=binding,limits=limits,
        phase='host-before-license',complete_scan_policy=core.native_io_complete_scan_policy())
    if fault is None:assert call()['complete_scan_policy']==NATIVE
    else:
        with pytest.raises(ValueError,match='challenge'):call()


def test_real_named_policy_client_challenges_and_terminal_are_bound(tmp_path):
    root=tmp_path/'case';root.mkdir();export=root/'exports';export.mkdir()
    limits=core.StorageLimits(case_bytes=2<<20,case_files=200,export_bytes=1<<20,poll_seconds=.02)
    binding=source_binding()
    code='\n'.join([
        'import os,sys,json,time',f'sys.path.insert(0,{str(Path("python").resolve())!r})',
        'from pathlib import Path','from metaclaw_core import owned_storage as c',
        f'root=Path({str(root)!r});export=Path({str(export)!r});binding={binding!r}',
        f'limits=c.StorageLimits(**{asdict(limits)!r})',
        'for i,phase in enumerate(("before-license","before-analyze","after-analyze")):',
        ' proof=c.validate_storage_watchdog(os.environ[c.ENVIRONMENT],case_root=root,export_root=export,binding=binding,limits=limits,phase=phase,complete_scan_policy=c.native_io_complete_scan_policy())',
        ' (export/(str(i)+".json")).write_text(json.dumps(proof));time.sleep(.03)',
    ])
    value=core.run_guarded([sys.executable,'-I','-B','-S','-c',code],case_root=root,export_root=export,
        binding=binding,limits=limits,receipt_path=tmp_path/'terminal.json',timeout_seconds=10,max_memory_bytes=256<<20,
        complete_scan_policy=core.native_io_complete_scan_policy())
    assert value['accepted']is True and value['complete_scan_policy']==NATIVE
    assert value['final_sample']['complete']is True and 'complete_scan'not in value['final_sample']
    for index in range(3):
        proof=json.loads((export/(str(index)+'.json')).read_text())
        assert proof['complete_scan_policy']==NATIVE and proof['sample']['complete_scan']['policy']==NATIVE
