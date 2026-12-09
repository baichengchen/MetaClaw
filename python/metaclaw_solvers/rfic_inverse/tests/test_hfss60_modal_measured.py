"""Measured allocation changes clocks only; these controls never launch HFSS."""
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as modal

START=datetime(2026,9,26,tzinfo=timezone.utc)


def request(start=START,measured=True):
    return modal.build_request('A',created_at=start.isoformat(),controls=modal.minimal_controls(start,measured=measured),resource_policy=modal.resource_binding())


def test_only_explicit_versioned_operational_allocation_changes():
    old=request(measured=False);new=request()
    modal.validate_input(new,require_native=True)
    assert yaml_io.loads(yaml_io.dumps(new))==new
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    assert HfssPyaedtAdapter().assess(new).compatible
    for doc in (old,new):doc['metadata'].pop('canonical_design')
    assert old==new
    assert modal.minimal_controls(START)['budget']['wall_seconds']==3000
    assert modal.controls_for_slot('B',START)['aggregate_operation']['wall_seconds']==6000
    assert modal.measured_proposal()['native_authorized'] is False


@pytest.mark.parametrize('change',[
    lambda c:c.pop('phase_schedule'),
    lambda c:c.update(phase_schedule='external_callback'),
    lambda c:c.update(schema='metaclaw.hfss-modal-calibration-execution/1'),
    lambda c:c['budget'].update(wall_seconds=4201),
    lambda c:c['budget'].update(deadline_utc=(START+timedelta(seconds=4201)).isoformat()),
    lambda c:c['aggregate_operation'].update(case='B',case_slot_index=1),
    lambda c:c['aggregate_operation'].update(issued_at_utc=(START-timedelta(seconds=1)).isoformat()),
])
def test_undeclared_schedule_and_transferred_seconds_refused(change):
    c=modal.minimal_controls(START,measured=True);change(c)
    with pytest.raises(ValueError):modal.validate_controls(c)


def guard(tmp_path):
    clock=[START,0.];root=tmp_path/'run';root.with_name('run-watchdog').mkdir()
    g=modal.PhaseCancellation(SimpleNamespace(is_set=lambda:False),START+timedelta(seconds=4200),root,
        controls=modal.minimal_controls(START,measured=True),utcnow=lambda:clock[0],monotonic=lambda:clock[1])
    def advance(t):clock[:]=[START+timedelta(seconds=t),float(t)]
    return g,advance


@pytest.mark.parametrize('phase,start,duration',[
    ('admission',0,1800),('startup',1200,300),('analysis',1300,1200),('export',2200,600),('cleanup',2300,300)])
def test_absolute_and_relative_phase_limits_and_repeated_events(tmp_path,phase,start,duration):
    g,advance=guard(tmp_path)
    events={'startup':'native_start','analysis':'native_solve','export':'native_exports','cleanup':'native_cleanup'}
    for p in ('startup','analysis','export','cleanup'):
        if phase=='admission':break
        advance({'startup':1200,'analysis':1300,'export':2200,'cleanup':2300}[p])
        g.observe_phase({'source':'native','phase':events[p]})
        if p==phase:break
    advance(start+duration-1);assert not g.is_set()
    if phase in events:g.observe_phase({'source':'native','phase':events[phase]})
    advance(start+duration);assert g.is_set() and g.failure['phase']==phase
    g.finish()


@pytest.mark.parametrize('phase,cutoff',[('startup',2100),('analysis',3300),('export',3900),('cleanup',4200)])
def test_absolute_reserves_survive_late_prior_phases(tmp_path,phase,cutoff):
    g,advance=guard(tmp_path)
    for p,t in [('native_start',1799),('native_solve',2098),('native_exports',3297),('native_cleanup',3896)]:
        advance(t);g.observe_phase({'source':'native','phase':p})
        if g.phase==phase:break
    advance(cutoff);assert g.is_set()
    # No later cleanup/progress message clears a reached cutoff.
    g.observe_phase({'source':'native','phase':'native_cleanup'});assert g.is_set()


def test_missing_solve_event_cannot_relabel_startup_as_export(tmp_path):
    g,_=guard(tmp_path);g.observe_phase({'source':'native','phase':'native_start'})
    with pytest.raises(ValueError,match='skipped'):g.observe_phase({'source':'native','phase':'native_exports'})


def test_actual_owned_dispatch_consumes_exact_schedule_and_native_events(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_native as native,hfss60_watchdog
    from metaclaw_hfss.runtime import design_host
    value=request(datetime.now(timezone.utc));seen=[]
    class Watchdog:
        def __init__(self,root,*args):self.directory=Path(str(root)+'-watchdog')
        def __enter__(self):self.directory.mkdir();return self
        def __exit__(self,*args):pass
        def is_set(self):return False
    def launch(simir,root,**kwargs):
        assert simir==value and kwargs['timeout_seconds']==4200
        g=kwargs['cancellation'];assert g.measured and g.durations['analysis']==1200
        for event,phase in [('native_start','startup'),('native_solve','analysis'),('native_exports','export'),('native_cleanup','cleanup')]:
            kwargs['progress']({'source':'native','phase':event,'detail':'synthetic no native'})
            assert g.phase==phase;seen.append(phase)
        return {'success':True,'synthetic_no_native':True,'solver_execution_verified':False}
    monkeypatch.setattr(hfss60_watchdog,'OwnedWatchdog',Watchdog);monkeypatch.setattr(design_host,'launch',launch)
    result=native.run(value,tmp_path/'managed',allow_launch=True,runtime_descriptor={'test_only':True})
    assert result['synthetic_no_native'] and len(seen)==4
    assert (tmp_path/'managed-watchdog/modal-phase-receipt.json').is_file()


def test_new_wrapper_issues_once_and_never_dispatches_B(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_native as native
    seen=[]
    def run(value,root,**kwargs):
        c=value['metadata']['canonical_design']['request']['execution']
        assert c['phase_schedule']=='measured_a4200_v1' and c['aggregate_operation']['case']=='A'
        seen.append(root);return {'success':False,'synthetic_no_native':True}
    monkeypatch.setattr(native,'run',run)
    root=tmp_path/'issued'
    result=modal.run_minimal(root,runtime_descriptor={},authorized=True,measured=True)
    intent=yaml_io.read_yaml(root/'issued-intent.yaml');receipt=yaml_io.read_yaml(root/'operation-receipt.yaml')
    assert len(seen)==1 and not result['success'] and receipt['case_B_launched'] is False
    assert intent['aggregate_seconds']==4200 and intent['cutoffs_seconds']==[1800,2100,3300,3900,4200]
    with pytest.raises(ValueError):modal.run_minimal(root,runtime_descriptor={},authorized=True,measured=True)
