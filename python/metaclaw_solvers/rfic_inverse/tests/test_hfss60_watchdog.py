"""Synthetic owned-memory/cancellation tests. No profile, license or native job."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from metaclaw_solvers.rfic_inverse import hfss60_watchdog as w
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import request
from metaclaw_hfss.runtime import design_host as host


@pytest.mark.parametrize('key,value',[
    ('maximum_owned_rss_bytes',201*w.GIB),('sample_interval_seconds',2.),
    ('minimum_available_memory_bytes',200*w.GIB),('minimum_free_disk_bytes',1),('sample_interval_seconds',True),
])
def test_closed_policy_cannot_relax_or_coerce_limits(key,value):
    policy=w.default_policy();policy[key]=value
    with pytest.raises(ValueError):w.validate_policy(policy)


def test_owned_tree_uses_pid_and_birth_identity_and_accounts_all_descendants():
    child=SimpleNamespace(pid=2,create_time=lambda:2.,memory_info=lambda:SimpleNamespace(rss=20))
    root=SimpleNamespace(pid=1,create_time=lambda:1.,memory_info=lambda:SimpleNamespace(rss=10),children=lambda recursive:[child])
    assert w.sample_tree(1,1.,process_factory=lambda pid:root)['aggregate_rss_bytes']==30
    with pytest.raises(RuntimeError,match='identity'):w.sample_tree(1,9.,process_factory=lambda pid:root)


@pytest.mark.parametrize('rss,offset,estimate,error',[
    (200*w.GIB+1,1,None,MemoryError),(0,0,None,TimeoutError),
    (0,1,200*w.GIB+1,MemoryError),(0,1,float('nan'),ValueError),
])
def test_memory_deadline_and_available_native_estimate_fail_closed(rss,offset,estimate,error):
    now=datetime.now(timezone.utc)
    with pytest.raises(error):w.check_sample({'aggregate_rss_bytes':rss},w.default_policy(),now=now,deadline=now+timedelta(seconds=offset),native_estimate_bytes=estimate)


def test_memory_ceiling_is_inclusive_and_missing_native_estimate_is_not_invented():
    now=datetime.now(timezone.utc)
    w.check_sample({'aggregate_rss_bytes':200*w.GIB},w.default_policy(),now=now,deadline=now+timedelta(seconds=1))


def _preflight(monkeypatch):
    import psutil
    monkeypatch.setattr(psutil,'virtual_memory',lambda:SimpleNamespace(available=300*w.GIB))
    monkeypatch.setattr(w.shutil,'disk_usage',lambda path:SimpleNamespace(free=20*w.GIB))


def test_external_sampler_requests_owned_cancellation_and_retains_interval_peak(monkeypatch,tmp_path):
    _preflight(monkeypatch)
    monkeypatch.setattr(w,'sample_tree',lambda *a:{'owned_processes':[{'pid':1,'created_at_unix':1.,'rss_bytes':201*w.GIB}], 'aggregate_rss_bytes':201*w.GIB})
    watchdog=w.OwnedWatchdog(tmp_path/'new-run',w.default_policy(),datetime.now(timezone.utc)+timedelta(seconds=30))
    with pytest.raises(RuntimeError,match='200 GiB'):
        with watchdog:
            assert watchdog.cancel.wait(2) and watchdog.is_set()
    receipt=json.loads((tmp_path/'new-run-watchdog/receipt.json').read_text())
    assert receipt['peak_sampled_owned_rss_bytes']==201*w.GIB and receipt['sampler_stopped']
    assert receipt['cancellation_requested'] and not receipt['os_hard_memory_limit_enforced']


def test_sampler_failure_is_cancellation_not_silent_missing_samples(monkeypatch,tmp_path):
    _preflight(monkeypatch)
    def fail(*args):raise PermissionError('synthetic denied owned read')
    monkeypatch.setattr(w,'sample_tree',fail)
    watchdog=w.OwnedWatchdog(tmp_path/'new-run',w.default_policy(),datetime.now(timezone.utc)+timedelta(seconds=30))
    with pytest.raises(RuntimeError,match='denied'):
        with watchdog:assert watchdog.cancel.wait(2)


def test_pre_analyze_refuses_over_envelope_before_solver_call(monkeypatch):
    monkeypatch.setattr(w,'sample_tree',lambda *a:{'owned_processes':[],'aggregate_rss_bytes':201*w.GIB})
    with pytest.raises(MemoryError):w.pre_analyze(w.default_policy(),deadline=datetime.now(timezone.utc)+timedelta(seconds=30))


def test_longer_wall_requires_explicit_watchdog_and_never_changes_generic_cap():
    value=request();controls=value['metadata']['canonical_design']['request']['execution']
    controls['budget'].update(wall_seconds=14400,deadline_utc=(datetime.now(timezone.utc)+timedelta(hours=4)).isoformat())
    with pytest.raises(ValueError,match='watchdog'):host._rfic60_deadline(value)
    controls['resource_watchdog']=w.default_policy()
    assert host._rfic60_deadline(value).tzinfo is not None
    assert host._phase_budget(14400,allow_launch=False,runtime_descriptor={},family_kind='rfic60')['seconds']['nativeExecution']==0
    with pytest.raises(ValueError):host._phase_budget(7201,allow_launch=False,runtime_descriptor={})
    controls['budget']['wall_seconds']=14401
    with pytest.raises(ValueError):host._rfic60_deadline(value)


def test_managed_dispatch_connects_external_watchdog_to_existing_cancellation(monkeypatch,tmp_path):
    value=request();value['metadata']['canonical_design']['request']['execution']['resource_watchdog']=w.default_policy()
    source=value['metadata']['canonical_design']['request']
    lowered=native.build_hfss_request(source['scene'],**source['lowering_options'])
    value=native.build_native_request(lowered,controls=source['execution'],resource_policy=source['resource_policy'])
    events=[]
    class Watch:
        def __init__(self,*args):events.append('bound')
        def __enter__(self):events.append('start');return self
        def __exit__(self,*args):events.append('cleanup')
        def is_set(self):return False
    monkeypatch.setattr(w,'OwnedWatchdog',Watch)
    def launch(*args,**kwargs):
        assert isinstance(kwargs['cancellation'],Watch);events.append('owned_host');return {'success':False,'synthetic':True}
    monkeypatch.setattr(host,'launch',launch)
    assert native.run(value,tmp_path/'new',runtime_descriptor={})['synthetic']
    assert events==['bound','start','owned_host','cleanup']
