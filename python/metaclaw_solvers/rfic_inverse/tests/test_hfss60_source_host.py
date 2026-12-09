"""Synthetic source-host/lease tests: no installed profile or native process."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import request
from metaclaw_hfss.runtime import design_host as host, managed_runtime as mr


def test_source_host_captures_exact_rfic_closure_without_unrelated_solver_modules(tmp_path):
    source=tmp_path/"source"
    names=host._ASSETS+host._RFIC60_SOURCE_FILES
    for name in names:
        path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("# synthetic\n")
    extra=source/"python/metaclaw_solvers/rfic_inverse/injected.py";extra.write_text("raise RuntimeError('never copied')")
    files=host.snapshot_sources(tmp_path/"snapshot",source,family_kind="rfic60")
    assert set(host._RFIC60_SOURCE_FILES)<=set(files)
    assert extra.relative_to(source).as_posix() not in files
    host.verify_sources(tmp_path/"snapshot",files)
    ordinary=host.snapshot_sources(tmp_path/"ordinary",source)
    assert "python/metaclaw_solvers/sionna_ris/records.py" in ordinary
    assert not any(name.startswith("python/metaclaw_solvers/rfic_inverse/") for name in ordinary)
    with pytest.raises(ValueError,match="source family"):
        host.snapshot_sources(tmp_path/"bad",source,family_kind="os.system")


def test_managed_cli_dispatches_through_source_host_without_direct_stage(monkeypatch,tmp_path):
    value=request();calls=[]
    def launch(simir,root,**kwargs):
        calls.append(kwargs)
        assert simir is value and kwargs["descriptor"]=={"synthetic":True}
        assert kwargs["allow_launch"] is False
        assert kwargs["timeout_seconds"]==value["metadata"]["canonical_design"]["request"]["execution"]["budget"]["wall_seconds"]
        return {"success":False,"solver_execution_verified":False,"synthetic_only":True}
    monkeypatch.setattr(host,"launch",launch)
    monkeypatch.setattr(native,"stage",lambda *a,**k:pytest.fail("managed parent must not stage directly"))
    assert native.run(value,tmp_path/"case",runtime_descriptor={"synthetic":True})["synthetic_only"]
    assert len(calls)==1


@pytest.mark.parametrize("fail",[False,True])
def test_rfic_family_runs_inside_same_lease_and_always_releases(monkeypatch,tmp_path,fail):
    root=tmp_path/"case";stage=tmp_path/"case-host";src=stage/"source/control.py"
    src.parent.mkdir(parents=True);src.write_bytes(b"pass\n");(stage/"tmp").mkdir()
    descriptor={"synthetic":True};events=[]
    value={"simir":request(),"run_root":str(root),"allow_launch":False,"timeout_seconds":3600,
           "descriptor":descriptor,"source_files":{"control.py":{"sha256":hashlib.sha256(b"pass\n").hexdigest(),"byte_count":5}}}
    request_path=stage/'request.yaml'
    identity=host.write(request_path,value)['sha256']
    value=host.strict_json(host.safe_bytes(request_path))
    class Lease:
        run_id="host_"+identity
        def check(self,selected,*,run_id):
            assert selected==descriptor and run_id==self.run_id and mr._ACTIVE_PROFILE_LEASE.get() is self
            events.append("lease_reuse")
            return SimpleNamespace(to_mapping=lambda:descriptor),{}
    lease=Lease()
    @contextmanager
    def leased(selected,*,run_id,check_cancel):
        assert selected==descriptor and run_id==lease.run_id
        check_cancel();events.append("lease_acquired")
        token=mr._ACTIVE_PROFILE_LEASE.set(lease)
        try:yield lease
        finally:mr._ACTIVE_PROFILE_LEASE.reset(token);events.append("lease_released")
    def campaign(*a,**kw):
        assert mr._ACTIVE_PROFILE_LEASE.get() is lease
        assert kw["runtime_descriptor"]==descriptor and kw["allow_launch"] is False
        events.append("campaign")
        if fail:raise RuntimeError("synthetic campaign failure")
        return {"success":False,"synthetic_only":True}
    monkeypatch.setattr(mr,"profile_lease",leased)
    monkeypatch.setattr(mr,"environment",lambda *a,**k:dict(os.environ))
    monkeypatch.setattr(native,"_run_source",campaign)
    if fail:
        with pytest.raises(RuntimeError,match="synthetic campaign failure"):host._run_single_campaign(value,identity,{})
    else:
        assert host._run_single_campaign(value,identity,{})["synthetic_only"]
    assert events==["lease_acquired","lease_reuse","lease_reuse","campaign","lease_released"]
    assert mr._ACTIVE_PROFILE_LEASE.get() is None
    with pytest.raises(ValueError,match="profile lease"):
        native.run_in_managed_host(value["simir"],root,allow_launch=False,runtime_descriptor=descriptor,profile_lease=lease)


def _controlled_clock(monkeypatch):
    state=[datetime.now(timezone.utc)]
    class Clock:
        fromisoformat=staticmethod(datetime.fromisoformat)
        @staticmethod
        def now(tz):return state[0]
    monkeypatch.setattr(host,"datetime",Clock)
    return state


def test_initial_profile_deadline_reports_before_admission_and_retains_failure(monkeypatch,tmp_path):
    value=request();clock=_controlled_clock(monkeypatch);events=[]
    def verify(*a,**kw):
        assert events and "before source staging" in events[0]
        assert kw["require_current"] is False
        clock[0]+=timedelta(hours=2)
        kw["check_cancel"]()
        pytest.fail("expired profile admission must stop")
    monkeypatch.setattr(mr,"verify_profile",verify)
    monkeypatch.setattr(host,"snapshot_sources",lambda *a,**k:pytest.fail("expired request must not capture sources"))
    with pytest.raises(TimeoutError,match="wall deadline"):
        host.launch(value,tmp_path/"case",descriptor={},allow_launch=False,log=events.append)
    failed=yaml_io.read_yaml(tmp_path/"case-host/host-preparation-failure.yaml")
    assert failed["host_process_started"] is False and failed["solver_execution_verified"] is False


def test_owned_host_uses_request_deadline_and_terminates_only_its_job(monkeypatch,tmp_path):
    from metaclaw_hfss.filter_pair import job as jobs
    value=request();clock=_controlled_clock(monkeypatch);events=[];progress=[]
    selected=SimpleNamespace(profile_root=tmp_path/"python",host_roots={"windows_root":"C:/Windows","user_root":"C:/User"},to_mapping=lambda:{"synthetic":True})
    monkeypatch.setattr(mr,"verify_profile",lambda *a,**kw:(selected,{}))
    def snapshot(destination,**kwargs):
        assert kwargs["family_kind"]=="rfic60";kwargs["check_cancel"]()
        name="python/metaclaw_hfss/runtime/design_host.py"
        return {name:host.write(destination/name,b"# synthetic never executed\n")}
    monkeypatch.setattr(host,"snapshot_sources",snapshot)
    class Job:
        alive=False
        def __init__(self,*a,**k):events.append("job_created")
        def __enter__(self):return self
        def __exit__(self,*a):events.append("job_closed")
        def assign_suspended(self,p):self.alive=True;events.append("assigned")
        def containment_policy(self):return {"kill_on_close":True}
        def active_pids(self):return [123] if self.alive else []
        def terminate(self):self.alive=False;events.append("owned_job_terminated")
    class Process:
        pid=123
        def __init__(self,**kw):self.kw=kw;self.emitted=False;events.append("suspended")
        def resume(self):events.append("resumed")
        def close_stdin(self):pass
        def wait(self,seconds):
            if not self.emitted:
                for sequence,phase in enumerate(("host_profile","host_lease","case_prepare"),1):
                    self.kw["stdout_stream"].write(host.native_data.progress_line({"schema":host.SCHEMA_PROGRESS,
                        "runKey":host.run_key(tmp_path/"case"),"source":"host","sequence":sequence,
                        "phase":phase,"elapsedNs":sequence}))
                self.kw["stdout_stream"].flush();self.emitted=True
            clock[0]+=timedelta(hours=2)
            return None
        def poll(self):return None
        def close(self):events.append("process_closed")
    # Advance monotonic along with synthetic UTC so the loop cannot sleep.
    epoch=clock[0]
    monkeypatch.setattr(host.time,"monotonic",lambda:(clock[0]-epoch).total_seconds())
    monkeypatch.setattr(jobs,"OwnedWindowsJob",Job);monkeypatch.setattr(jobs,"SuspendedWindowsProcess",Process)
    with pytest.raises(ValueError,match="host failed"):
        host.launch(value,tmp_path/"case",descriptor={},allow_launch=False,timeout_seconds=3600,progress=progress.append)
    release=yaml_io.read_yaml(tmp_path/"case-host/host-release.yaml")
    assert release["timedOut"] and release["jobTerminationPerformed"] and release["processReleaseVerified"]
    assert release["frozenRequestDeadlineUtc"]==value["metadata"]["canonical_design"]["request"]["execution"]["budget"]["deadline_utc"]
    assert events.index("assigned")<events.index("resumed")<events.index("owned_job_terminated")<events.index("process_closed")
    assert [event["sequence"] for event in progress]==[1,2,3]
    assert [event["phase"] for event in progress]==["host_profile","host_lease","case_prepare"]


def test_deadline_failure_during_lease_acquisition_releases_partial_handles(monkeypatch,tmp_path):
    selected=mr.ManagedRuntimeDescriptor(tmp_path,"a"*64,1,{key:str(tmp_path) for key in mr._HOST_KEYS})
    events=[]
    def acquire(self,*,check_cancel):
        self.handles.append(SimpleNamespace(close=lambda:events.append("partial_handle_closed")))
        check_cancel()
    def expired():raise TimeoutError("synthetic deadline")
    monkeypatch.setattr(mr._ProfileLease,"acquire",acquire)
    with pytest.raises(TimeoutError,match="synthetic deadline"):
        with mr.profile_lease(selected,run_id="fixture",check_cancel=expired):pytest.fail("must not enter")
    assert events==["partial_handle_closed"] and mr._ACTIVE_PROFILE_LEASE.get() is None
