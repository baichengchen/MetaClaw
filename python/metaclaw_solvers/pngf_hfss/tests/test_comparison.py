"""Numerical contract tests; analytic arrays here are not antenna RF evidence."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import os
import threading

import pytest

from metaclaw_solvers.pngf_hfss.compare import compare
from metaclaw_solvers.pngf_hfss.contract import POLICY, validate_input
from metaclaw_solvers.pngf_hfss.native import convergence, expression_data, message_delta, verify_manual_profile, verify_manual_acf
from metaclaw_solvers.pngf_hfss.runner import project_path_gate, run
from metaclaw_solvers.pngf_hfss.readback import verify
from metaclaw_solvers.pngf_hfss.finalize import validate_fresh_trace
from metaclaw_solvers.pngf_hfss.supervisor import identity_matches, requested_port_matches, run_supervised
from metaclaw_solvers.pngf_hfss import supervisor, records


def trace(samples):
    return {"frequencyHz":[2.4e9,2.5e9],"referenceOhm":50,"referencePlane":"feed",
            "s11Complex":[[s.real,s.imag] for s in samples],
            "impedanceOhm":[[z.real,z.imag] for z in [50*(1+s)/(1-s) for s in samples]],
            "convergenceAccepted":True}


def test_policy_fixed_before_native_results():
    assert POLICY["adaptive"]["MaxDeltaS"] == .01
    assert POLICY["adaptive"]["MinimumConvergedPasses"] == 2
    assert POLICY["agreement"] == {"maximumComplexError":.05,"rmsComplexError":.03}
    assert POLICY["resources"] == {"cores":4,"tasks":1,"gpus":0,"use_auto_settings":False}


def test_complex_comparison_keeps_phase_without_fitting():
    a=trace([.3+.4j,.2-.1j]); b=trace([.3-.4j,.2+.1j])
    result=compare(a,b)
    assert result["maximumComplexError"] == .8
    assert not result["engineeringAgreementAccepted"]
    assert result["rows"][0]["dbDifference"] == 0
    assert result["scientificValidation"] is False


def test_identical_analytic_samples_pass_screen_but_not_scientific_validation():
    result=compare(trace([.1+.2j,0j]),trace([.1+.2j,0j]))
    assert result["engineeringAgreementAccepted"]
    assert result["rows"][1]["pngfDb"] is None
    assert result["rows"][1]["wrappedPhaseDifferenceDegrees"] is None
    assert not result["scientificValidation"]


def test_unconverged_hfss_cannot_pass_engineering_agreement():
    a=trace([.1+.2j,.2j]); b=deepcopy(a); b["convergenceAccepted"]=False
    result=compare(a,b)
    assert result["numericalScreenAccepted"]
    assert not result["engineeringAgreementAccepted"]


@pytest.mark.parametrize("change",["frequency","impedance","reference","passivity"])
def test_bad_comparison_context_or_evidence_rejected(change):
    a=trace([.1j,.2j]); b=deepcopy(a)
    if change=="frequency":
        b["frequencyHz"][0]+=2
        with pytest.raises(ValueError,match="interpolation"): compare(a,b)
    elif change=="reference":
        b["referenceOhm"]=75
        with pytest.raises(ValueError,match="50 ohms"): compare(a,b)
    elif change=="impedance":
        b["impedanceOhm"][0]=[50,0]
        assert not compare(a,b)["engineeringAgreementAccepted"]
    else:
        assert not compare(trace([1.1j,1.2j]),trace([1.1j,1.2j]))["engineeringAgreementAccepted"]


def test_dimensionless_s_frequency_scaling_is_explicit():
    class Data:
        units_sweeps={"Freq":"GHz"}
        def get_expression_data(self,expression,**kwargs):
            assert kwargs["convert_to_SI"] is False
            return [2.4,2.5],[.1,.2] if kwargs["formula"]=="real" else [.3,.4]
    assert expression_data(Data(),"S(Feed,Feed)") == ([2.4e9,2.5e9],[[.1,.3],[.2,.4]])


@pytest.mark.parametrize("values,status,accepted",[([.03,.009,.008],"Normal Completion",True),([.03,.011,.009],"Normal Completion",False),([.009,.008],"Not Converged",False),([.009,.008],"Converged",False)])
def test_convergence_requires_exact_status_and_consecutive_passes(values,status,accepted):
    profile=SimpleNamespace(status=status,num_adaptive_passes=len(values)+1,
            adaptive_pass=SimpleNamespace(steps={str(i):SimpleNamespace(delta_s_max=value) for i,value in enumerate(values)}))
    setup=SimpleNamespace(get_profile=lambda:{"HFSS_Verification":profile})
    assert convergence(setup,[])["accepted"] is accepted
    assert not convergence(setup,["native error"])["accepted"]


def test_native_errors_preserve_duplicate_delta():
    assert message_delta(["old","same"],["old","same","same","new"]) == ["same","new"]


def test_manual_core_evidence_does_not_accept_request_only():
    with pytest.raises(ValueError): verify_manual_profile("Requested cores=4")
    actual="Design: PNGF_Candidate\nSolution setup: HFSS_Verification\nHPC  Type: Manual, MPI\nMatrix Solve  elapsed Cores: 4, done\nMax number of processes/frequency: 1, Total number of cores: 4"
    assert verify_manual_profile(actual)["accepted"]
    with pytest.raises(ValueError): verify_manual_profile(actual.replace("Cores: 4","Cores: 8"))
    with pytest.raises(ValueError): verify_manual_profile(actual.replace("Type: Manual","Type: Auto"))


def test_actual_pyaedt_acf_boolean_spelling_preserves_strict_manual_policy():
    root=Path(__file__).resolve().parents[4]
    path=root/"tmp/hc32a/native-saved.pyaedt/PNGF_Candidate/pyaedt_config.acf"
    actual=path.read_text(encoding="utf-8-sig") if path.is_file() else "NumCores=4\nNumEngines=1\nNumGPUs=0\nUseAutoSettings=False\n"
    assert verify_manual_acf(actual)["automatic"] is False
    assert verify_manual_acf(actual.replace("UseAutoSettings=False","UseAutoSettings=false"))["accepted"]
    with pytest.raises(ValueError): verify_manual_acf(actual.replace("UseAutoSettings=False","UseAutoSettings=True"))
    with pytest.raises(ValueError): verify_manual_acf(actual+"\nUseAutoSettings=false\n")
    with pytest.raises(ValueError): verify_manual_acf(actual.replace("NumCores=4","NumCores=8"))


def test_execution_requires_explicit_flag_before_reading_input(tmp_path):
    with pytest.raises(ValueError,match="execute authorization"):
        run(*(tmp_path/str(i) for i in range(5)))


def test_deep_windows_results_path_rejected(tmp_path):
    with pytest.raises(ValueError,match="240"):
        project_path_gate((tmp_path/("a"*190)/"model.aedt").resolve())


def test_final_comparison_requires_fresh_native_receipt_and_same_candidate():
    source={"jobId":"unit-source","candidateId":"unit-candidate","revision":2}
    trace={"source":source,"execution":{"fresh":True,"native":True,"cpuParityPassed":True}}
    verification={"sourceJobId":"unit-source","candidateId":"unit-candidate","sourceRevision":2,"passed":True}
    validate_fresh_trace(trace,verification,source)
    trace["execution"]["fresh"]=False
    with pytest.raises(ValueError,match="Fresh native"): validate_fresh_trace(trace,verification,source)
    trace["execution"]["fresh"]=True; verification["candidateId"]="other"
    with pytest.raises(ValueError,match="source differs"): validate_fresh_trace(trace,verification,source)


def test_supervisor_identity_and_exact_requested_port(tmp_path):
    executable=str(tmp_path/"owned.exe")
    process=SimpleNamespace(pid=3,create_time=lambda:1.25,exe=lambda:executable)
    identity={"pid":3,"creationTime":1.25,"executable":executable}
    assert identity_matches(process,identity)
    assert not identity_matches(process,{**identity,"creationTime":1.26})
    assert requested_port_matches(["ansysedt.exe","-grpcsrv","54321"],54321)
    assert requested_port_matches(["ansysedt.exe","-grpcsrv=54321"],54321)
    assert not requested_port_matches(["ansysedt.exe","-grpcsrv","543210"],54321)
    assert not requested_port_matches(["ansysedt.exe","project54321.aedt"],54321)


def test_recovery_inventory_filters_before_expensive_process_reads(monkeypatch):
    import psutil
    worker=SimpleNamespace(pid=1,create_time=lambda:1,exe=lambda:sys.executable,children=lambda **_:[],
                           cpu_times=lambda:SimpleNamespace(user=0,system=0),memory_info=lambda:SimpleNamespace(rss=1),status=lambda:"running")
    known={1:{"pid":1,"creationTime":1,"executable":sys.executable}}
    class Excluded:
        def __init__(self,pid,name): self.info={"pid":pid,"name":name}
        def create_time(self): raise AssertionError("Excluded process should not be queried")
        def exe(self): raise AssertionError("Excluded executable should not be queried")
        def cmdline(self): raise AssertionError("Excluded command line should not be queried")
    def inventory(attrs):
        assert attrs==["pid","name"]
        return [Excluded(2,"chrome.exe"),Excluded(3,"ansysedt.exe")]
    monkeypatch.setattr(psutil,"process_iter",inventory)
    monkeypatch.setattr(psutil,"Process",lambda _pid:worker)
    run={"desktopLaunchStartedAtEpochSeconds":5,"requestedGrpcPort":54321,"preExistingDesktopIdentities":[{"pid":3,"creationTime":2}]}
    assert supervisor._owned_snapshot(worker,known,run)[0]["pid"]==1


def test_verified_desktop_skips_global_recovery_inventory(monkeypatch):
    import psutil
    from metaclaw_solvers.pngf_hfss.native import AEDT
    def process(pid,executable):
        return SimpleNamespace(pid=pid,create_time=lambda:1,exe=lambda:str(executable),children=lambda **_:[],
                               cpu_times=lambda:SimpleNamespace(user=0,system=0),memory_info=lambda:SimpleNamespace(rss=1),status=lambda:"running")
    worker=process(1,sys.executable); desktop=process(2,AEDT)
    known={1:{"pid":1,"creationTime":1,"executable":sys.executable}}
    monkeypatch.setattr(psutil,"Process",lambda pid:{1:worker,2:desktop}[pid])
    def forbidden(*_args): raise AssertionError("Known owned Desktop must skip global recovery enumeration")
    monkeypatch.setattr(psutil,"process_iter",forbidden)
    run={"ownedDesktop":{"verified":True,"pid":2,"creationTime":1,"executable":str(AEDT)},"desktopLaunchStartedAtEpochSeconds":1,"requestedGrpcPort":54321}
    assert {row["pid"] for row in supervisor._owned_snapshot(worker,known,run)}=={1,2}


def test_supervisor_does_not_launch_without_authorization(tmp_path):
    with pytest.raises(ValueError,match="execution authorization"):
        run_supervised(*(tmp_path/str(index) for index in range(5)))


def test_pending_watchdog_snapshot_cannot_hide_a_newer_failure(tmp_path):
    committed=tmp_path/"run.yaml"; pending=tmp_path/"run.pending.yaml"
    records.write(committed,{"passed":True},"run")
    records.write(pending,{"passed":False,"stage":"supervisor_timeout"},"run")
    os.utime(committed,ns=(1_000_000_000,1_000_000_000))
    os.utime(pending,ns=(2_000_000_000,2_000_000_000))
    assert supervisor.read_latest_snapshot(committed)["passed"] is False
    pending.write_text('{"partial":')
    with pytest.raises(ValueError): supervisor.read_latest_snapshot(committed)


def test_benign_console_cleanup_is_separate_from_native_failure():
    known={1:{"executable":"C:/Windows/System32/conhost.exe"},2:{"executable":"C:/Ansys/ansysedt.exe"}}
    assert not supervisor.forced_native_cleanup(known,[{"pid":1,"action":"terminate_owned"}])
    assert supervisor.forced_native_cleanup(known,[{"pid":2,"action":"terminate_owned"}])
    assert not supervisor.forced_native_cleanup(known,[{"pid":2,"action":"exit_observation","exited":True}])


def test_external_timeout_terminates_only_its_harmless_child(tmp_path,monkeypatch):
    # Replace only the worker launch with a harmless local Python sleep. No
    # PyAEDT import, licensing checkout or native executable is involved.
    monkeypatch.setattr(supervisor.records,"read_input",lambda *args:{})
    monkeypatch.setattr(supervisor,"validate_input",lambda *args:{})
    actual_popen=subprocess.Popen
    flags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0
    sibling=actual_popen([sys.executable,"-c","import time; time.sleep(60)"],creationflags=flags)
    launched=[]
    release_inventory=threading.Event()
    inventory_returned=threading.Event()
    def launch(_command,**kwargs):
        child=actual_popen([sys.executable,"-c","import time; time.sleep(60)"],**kwargs)
        launched.append(child); return child
    clock=iter([0.,61.])
    monkeypatch.setattr(supervisor.subprocess,"Popen",launch)
    monkeypatch.setattr(supervisor,"time",SimpleNamespace(monotonic=lambda:next(clock,61.),sleep=supervisor.time.sleep))
    def stalled_inventory(*_args):
        release_inventory.wait(timeout=30)
        inventory_returned.set()
        return []
    monkeypatch.setattr(supervisor,"_owned_snapshot",stalled_inventory)
    try:
        result=run_supervised(*(tmp_path/str(index) for index in range(4)),tmp_path/"run",execute=True,wall_seconds=60)
        assert result["timedOut"] and not result["passed"]
        assert not inventory_returned.is_set(), "Deadline must finish before blocked telemetry returns"
        assert launched[0].poll() is not None
        assert sibling.poll() is None
        native=records.read(tmp_path/"run/run.yaml","run")
        assert native["stage"]=="supervisor_timeout"
        # Windows can create an owned conhost child even with no visible window.
        observed={result["worker"]["pid"],*(row["pid"] for row in result["latest"]["processes"])}
        acted={row["pid"] for row in result["cleanup"]}
        assert launched[0].pid in acted and acted<=observed
        assert sibling.pid not in acted
    finally:
        release_inventory.set()
        for child in [*launched,sibling]:
            if child.poll() is None: child.terminate()
            child.wait(timeout=10)


def test_retained_actual_c32_contract_and_changed_copper_rejection():
    # Optional immutable native receipt, never regenerated by this unit test.
    root=Path(__file__).resolve().parents[4]/"tmp/pngf-dual-gpu-20260911/same-design-source"
    if not (root/"export-model.json").is_file(): pytest.skip("Optional retained c32 native package absent")
    read=lambda name:json.loads((root/name).read_text(encoding="utf-8-sig"))
    model,candidate,job=read("export-model.json"),read("c000032.result.json"),read("job.json")
    assert len(validate_input(model,candidate,job)["frequenciesHz"]) == 27
    model["copper"]["rectangles"].pop()
    with pytest.raises(ValueError,match="copper differs"): validate_input(model,candidate,job)


def test_retained_native_export_readback_and_changed_feed_rejection():
    repository=Path(__file__).resolve().parents[4]
    path=repository/"tmp/ha04/readback.json"
    model_path=repository/"tmp/pngf-aedt-export-20260911/actual-completed/export-model.json"
    if not path.is_file() or not model_path.is_file(): pytest.skip("Optional retained ANT-021 native readback absent")
    report=json.loads(path.read_text(encoding="utf-8-sig")); model=json.loads(model_path.read_text(encoding="utf-8-sig"))
    # Translate retained ownership evidence into the new capture envelope; no RF
    # or geometry is generated and this does not constitute a new native run.
    report["sourceBytesUnchanged"]=report["projectBytesUnchanged"]
    report["ownedDesktop"]["verified"]=report["ownedDesktopExited"] and report["releaseReturned"]
    old_policy={**POLICY["adaptive"],"MaxDeltaS":.02}
    assert verify(report,model,old_policy)["passed"]
    feed=next(row for row in report["boundaries"] if row["name"]=="Feed")
    feed["props"]["DoDeembed"]=True
    assert not verify(report,model,old_policy)["passed"]
