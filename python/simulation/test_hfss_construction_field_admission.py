"""OS lock exclusion and negative drain/closure checks; no Desktop or license."""
from copy import deepcopy
from metaclaw_hfss.runtime import native_protocol as protocol
from pathlib import Path
import sys

import pytest

from simulation.adapters.hfss_construction import field_admission as f
from simulation.adapters.hfss_construction.parallel import FileLock, LockContendedError


def write(path, value):
    path.write_text(protocol.dumps(value), encoding="utf-8")


@pytest.fixture
def case(tmp_path):
    root = tmp_path / "coordinator"
    root.mkdir()
    worker = tmp_path / "worker"
    worker.mkdir()
    row = {"run_root": str(worker), "manifest_sha256": "a" * 64, "entrypoint_sha256": "b" * 64,
           "jobs": [{"source_identity": "c" * 64, "input_sha256": "d" * 64}]}
    plan = {"schema": f.PLAN_SCHEMA, "workers": [row]}
    state = {"schema": f.STATE_SCHEMA, "status": "paused", "finished_utc": "2026-09-06T00:00:00Z",
             "plan_sha256": f.canonical_hash(plan), "workers": [{**row, "status": "pending"}]}
    write(root / "parallel-plan.yaml", plan)
    write(root / "parallel-state.yaml", state)
    write(root / "launch-config.yaml", {"state_root": str(root), "prepared_plan": plan, "launch_lock_path": str(tmp_path / "launch.lock")})
    identity = {"pid": 121, "created": 1000.25, "exe": sys.executable}
    descriptor = {"state_path": str(root / "parallel-state.yaml"), "state_sha256": f.sha(root / "parallel-state.yaml"),
                  "plan_path": str(root / "parallel-plan.yaml"), "plan_sha256": f.sha(root / "parallel-plan.yaml"),
                  "config_path": str(root / "launch-config.yaml"), "config_sha256": f.sha(root / "launch-config.yaml"),
                  "coordinator_process": identity}
    binding = {"run_id": "field-pilot", "runtime_manifest_sha256": "e" * 64, "runner_sha256": "f" * 64}
    return {"root": root, "worker": worker, "state": state, "descriptor": descriptor, "binding": binding,
            "lock": tmp_path / "launch.lock", "identity": identity}


def reseal(case):
    write(case["root"] / "parallel-state.yaml", case["state"])
    case["descriptor"]["state_sha256"] = f.sha(case["root"] / "parallel-state.yaml")


def hold(case, *, alive=lambda _: False):
    return f.ConstructionAdmissionHold(run_binding=case["binding"], controllers=[case["descriptor"]],
                                       lock_path=case["lock"], process_alive=alive)


def test_lock_excludes_future_admissions_until_verified_closure(case):
    guard = hold(case)
    receipt = guard.acquire()
    assert receipt["construction_admission_held"] is True
    assert receipt["license_authorized"] is receipt["p0_authorized"] is False
    with pytest.raises(LockContendedError):
        FileLock(case["lock"]).acquire()
    result = guard.clear_after_closure(owned_processes=[case["identity"]], p0_closure={
        "run_binding": case["binding"], "owned_family_closed": True, "configuration_restored": True})
    assert result["p0_closure_authenticated_here"] is False
    contender = FileLock(case["lock"]).acquire()
    try:
        assert contender.read() == {}
    finally:
        contender.release()


def test_abandonment_preserves_durable_barrier(case):
    guard = hold(case)
    guard.acquire()
    guard.close()
    with pytest.raises(RuntimeError, match="Unresolved durable"):
        hold(case).acquire()


def test_different_lock_does_not_exclude_controller_and_is_rejected(case):
    case["lock"] = case["lock"].with_name("wrong-launch.lock")
    with pytest.raises(ValueError, match="exact admission lock"):
        hold(case).acquire()


def test_controller_config_change_is_not_an_implicit_lock_rebind(case):
    write(case["root"] / "launch-config.yaml", {"launch_lock_path": str(case["lock"])})
    with pytest.raises(ValueError, match="evidence changed"):
        hold(case).acquire()


@pytest.mark.parametrize("status", ["running", "coordinator_interrupted", "blocked_admission", "completed_fake"])
def test_active_or_ambiguous_controller_refused(case, status):
    case["state"]["status"] = status
    reseal(case)
    with pytest.raises(ValueError, match="safely drained"):
        hold(case).acquire()


@pytest.mark.parametrize("status", ["licensing", "starting", "running", "dispatch_intent", "dispatch_uncertain", "admission_failed"])
def test_no_inflight_admission_or_worker(case, status):
    case["state"]["workers"][0]["status"] = status
    reseal(case)
    with pytest.raises(ValueError, match="active or its admission"):
        hold(case).acquire()


def test_queued_work_requires_paused_or_stopped_controller(case):
    case["state"]["status"] = "completed"
    reseal(case)
    with pytest.raises(ValueError):
        hold(case).acquire()


def test_live_coordinator_refused(case):
    with pytest.raises(RuntimeError, match="coordinator is still alive"):
        hold(case, alive=lambda _: True).acquire()


def test_native_client_after_supervisor_exit_refused(case):
    row = case["state"]["workers"][0]
    row.update(status="batch_failed", process=case["identity"])
    sup = {"status": "finished", "native_identities": [], "cleanup": [], "client_pid": 222, "client_creation_time": 1000.5}
    row["supervisor_result"] = sup
    write(case["worker"] / "supervisor-report.yaml", sup)
    lease = {"pid": 223, "creation_time": 1000.6, "executable": sys.executable,
             "runner_pid": 222, "runner_creation_time": 1000.5}
    write(case["worker"] / "native-report.yaml", {"input_sha256": "a" * 64, "lease": lease})
    row["native_report_sha256"] = f.sha(case["worker"] / "native-report.yaml")
    reseal(case)
    with pytest.raises(RuntimeError, match="remains alive"):
        hold(case, alive=lambda identity: identity["pid"] == 222).acquire()


@pytest.mark.parametrize("role", ["native_identities", "cleanup", "client"])
def test_supervisor_reported_process_without_native_lease_blocks(case, role):
    row = case["state"]["workers"][0]
    sup = {"status": "finished", "native_identities": [], "cleanup": [], "client_pid": 222, "client_creation_time": 1000.5}
    alive_pid = 222 if role == "client" else 223
    if role != "client":
        sup[role] = [{"pid": alive_pid, "created": 1000.6, "exe": sys.executable}]
    row.update(status="batch_failed", process=case["identity"], supervisor_result=sup)
    write(case["worker"] / "supervisor-report.yaml", sup)
    reseal(case)
    with pytest.raises(RuntimeError, match="remains alive"):
        hold(case, alive=lambda identity: identity["pid"] == alive_pid).acquire()


def test_missing_final_supervision_blocks(case):
    case["state"]["workers"][0].update(status="batch_failed", process=case["identity"])
    reseal(case)
    with pytest.raises(ValueError, match="final supervisor"):
        hold(case).acquire()


def test_changed_controller_snapshot_refused_before_lock_ownership(case):
    write(case["root"] / "parallel-state.yaml", {"tampered": True})
    with pytest.raises(ValueError, match="evidence changed"):
        hold(case).acquire()
    contender = FileLock(case["lock"]).acquire()
    try:
        assert contender.read() == {}
    finally:
        contender.release()


def test_changed_plan_roster_refused(case):
    case["state"]["workers"][0]["jobs"] = []
    reseal(case)
    with pytest.raises(ValueError, match="source binding changed"):
        hold(case).acquire()


@pytest.mark.parametrize("field,value", [("configuration_restored", False), ("owned_family_closed", False), ("run_binding", {})])
def test_failed_closure_never_clears_barrier(case, field, value):
    guard = hold(case)
    guard.acquire()
    closure = {"run_binding": case["binding"], "owned_family_closed": True, "configuration_restored": True}
    closure[field] = value
    try:
        with pytest.raises(RuntimeError):
            guard.clear_after_closure(owned_processes=[case["identity"]], p0_closure=closure)
        assert guard.verify_held()["construction_admission_held"] is True
    finally:
        guard.close()


def test_live_owned_field_process_cannot_release(case):
    guard = hold(case)
    guard.acquire()
    guard.process_alive = lambda _: True
    try:
        with pytest.raises(RuntimeError, match="field processes remain alive"):
            guard.clear_after_closure(owned_processes=[case["identity"]], p0_closure={
                "run_binding": case["binding"], "owned_family_closed": True, "configuration_restored": True})
    finally:
        guard.close()


def test_returned_receipt_cannot_mutate_ownership(case):
    guard = hold(case)
    receipt = guard.acquire()
    receipt["run_binding"]["run_id"] = "wrong"
    try:
        assert guard.verify_held()["run_binding"] == case["binding"]
    finally:
        guard.close()
