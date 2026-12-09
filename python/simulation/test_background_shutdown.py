"""Idle-only runtime shutdown for independently owned Lens and RFIC workers."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import pytest
from metaclaw_core import yaml_io

import app
from simulation.lens_service import LensService
from simulation.rfic_service import RficService, RficAmplifierService
from simulation.rfic_inverse_service import RficInverseService
from simulation.rfic_circuit_t1_service import RficCircuitT1Service


SERVICES = (
    ("metaclaw_lens_service", LensService, "lens"),
    ("metaclaw_rfic_service", RficService, "rfic"),
    ("metaclaw_rfic_amplifier_service", RficAmplifierService, "rfic_amplifier"),
    ("metaclaw_rfic_inverse_service", RficInverseService, "rfic_inverse"),
    ("metaclaw_rfic_circuit_t1_service", RficCircuitT1Service, "rfic_circuit_t1"),
)
T1_IDENTITY = {"input_id": "aabbccddeeff", "pair_id": "t1pair_20260930t000000000_abcdef", "operation": "run",
               "arm": "control", "campaign_id": "t1ctl_20260930t000000000_abcdef"}


@pytest.fixture
def isolated_shutdown(monkeypatch):
    monkeypatch.setattr(app, "SHUTDOWN_REQUESTED", False)
    monkeypatch.setattr(app, "_blocking_shutdown_jobs_locked", lambda: [])
    monkeypatch.setattr(app, "active_timed_out_hfss_call_count", lambda: 0)
    monkeypatch.setitem(app.app.extensions, "metaclaw_antenna_workspace", None)
    for key, _, _ in SERVICES:
        monkeypatch.setitem(app.app.extensions, key, None)
    yield


@pytest.mark.parametrize("key,service_type,label", SERVICES)
def test_live_background_owner_blocks_shutdown_even_after_terminal_receipt(
    tmp_path: Path, isolated_shutdown, monkeypatch, key, service_type, label,
):
    owner = service_type(tmp_path / label)
    monkeypatch.setitem(app.app.extensions, key, owner)
    assert owner.shutdown_activity() is False
    owner.active.add("001122334455")
    assert owner.shutdown_activity() is True
    allowed, state = app._begin_shutdown_if_idle()
    assert not allowed
    assert not state["shutdown_requested"]
    assert state["background_services"] == [label]
    assert state["background_service_count"] == 1
    response = app.app.test_client().post("/api/shutdown")
    assert response.status_code == 409
    public = yaml_io.loads(response.data)
    assert public["code"] == "shutdown_busy"
    assert public["shutdown_state"]["background_services"] == [label]
    assert public["shutdown_state"]["background_service_count"] == 1
    owner.active.clear()
    assert owner.shutdown_activity() is False
    allowed, state = app._begin_shutdown_if_idle()
    assert allowed
    assert state["shutdown_requested"]
    assert state["background_service_count"] == 0


def test_queued_durable_lens_job_blocks_shutdown_without_active_thread(tmp_path: Path, isolated_shutdown, monkeypatch):
    owner = LensService(tmp_path / "lens")
    job = {"id": "001122334455", "status": "queued", "action": "evaluate", "solver": "analytical"}
    owner.store.create(job, "owner-a")
    owner.store.allocate_queue_sequence(job["id"], "owner-a", max_pending=1)
    monkeypatch.setitem(app.app.extensions, "metaclaw_lens_service", owner)
    assert not owner.active
    assert owner.shutdown_activity() is True
    allowed, state = app._begin_shutdown_if_idle()
    assert not allowed
    assert state["background_services"] == ["lens"]


@pytest.mark.parametrize("key,service_type,label,identity", (
    ("metaclaw_rfic_amplifier_service", RficAmplifierService, "rfic_amplifier", {"input_id": "aabbccddeeff", "project_revision": 1}),
    ("metaclaw_rfic_inverse_service", RficInverseService, "rfic_inverse", {"campaign_id": "unit_campaign", "phase": "queued"}),
    ("metaclaw_rfic_circuit_t1_service", RficCircuitT1Service, "rfic_circuit_t1", {**T1_IDENTITY, "phase": "queued"}),
))
def test_queued_durable_rfic_job_blocks_shutdown_without_active_thread(
    tmp_path: Path, isolated_shutdown, monkeypatch, key, service_type, label, identity,
):
    owner = service_type(tmp_path / label)
    job = {"id": "001122334455", "status": "queued", **identity}
    owner.store.create(job, "owner-a")
    owner.store.allocate_queue_sequence(job["id"], "owner-a", max_pending=1)
    monkeypatch.setitem(app.app.extensions, key, owner)
    assert not owner.active
    assert owner.shutdown_activity() is True
    allowed, state = app._begin_shutdown_if_idle()
    assert not allowed
    assert state["background_services"] == [label]


def test_claimed_circuit_t1_job_blocks_shutdown_until_terminal(tmp_path: Path, isolated_shutdown, monkeypatch):
    """A worker-owned T1 job (native/model work in flight) must hold shutdown even without a thread."""
    owner = RficCircuitT1Service(tmp_path / "rfic_circuit_t1")
    job = {"id": "001122334455", "status": "queued", "phase": "queued", **T1_IDENTITY}
    owner.store.create(job, "owner-a")
    owner.store.allocate_queue_sequence(job["id"], "owner-a", max_pending=1)
    claimed = owner.store.claim(job["id"], owner.worker_id, 1)
    assert claimed is not None and claimed.job["status"] == "running"
    monkeypatch.setitem(app.app.extensions, "metaclaw_rfic_circuit_t1_service", owner)
    assert not owner.active
    allowed, state = app._begin_shutdown_if_idle()
    assert not allowed and not state["shutdown_requested"]
    assert state["background_services"] == ["rfic_circuit_t1"]
    terminal = {**claimed.job, "status": "success", "outcome": "paused", "phase": "recorded"}
    owner.store.save(terminal, "owner-a", lease_owner=owner.worker_id)
    assert owner.shutdown_activity() is False
    allowed, state = app._begin_shutdown_if_idle()
    assert allowed and state["shutdown_requested"]
    assert state["background_service_count"] == 0


def test_background_admission_guard_refuses_new_jobs_after_idle_shutdown_commit(isolated_shutdown):
    allowed, state = app._begin_shutdown_if_idle()
    assert allowed and state["shutdown_requested"]
    with pytest.raises(app.ControlPlaneShuttingDownError):
        with app._admit_background_job():
            pytest.fail("A new background job entered the committed shutdown gate")


def test_slow_amplifier_description_does_not_hold_shutdown_gate(tmp_path: Path, isolated_shutdown, monkeypatch):
    from metaclaw_core import rfic_amplifier_contract

    owner = RficAmplifierService(tmp_path / "rfic-amplifier", admission_guard=app._admit_background_job)
    monkeypatch.setitem(app.app.extensions, "metaclaw_rfic_amplifier_service", owner)
    entered, release = threading.Event(), threading.Event()
    project = {"analysis": {"kind": "dc_ac"}, "revision": 1}
    monkeypatch.setattr(rfic_amplifier_contract, "validate_project", lambda value, reference: value)

    def slow_description():
        with owner.lock:
            entered.set()
            assert release.wait(timeout=5)
            return {"capabilities": {"dc_ac": {"ready": True}}}

    monkeypatch.setattr(owner, "model", slow_description)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(owner.submit, project, "owner-a")
        try:
            assert entered.wait(timeout=5)
            started = time.perf_counter()
            allowed, state = app._begin_shutdown_if_idle()
            assert time.perf_counter() - started < 1.0
            assert allowed and state["shutdown_requested"]
        finally:
            release.set()
        with pytest.raises(app.ControlPlaneShuttingDownError):
            pending.result(timeout=5)
    assert not owner.active
    assert not owner.store.recover()


def test_slow_lens_model_selection_does_not_hold_shutdown_gate(tmp_path: Path, isolated_shutdown, monkeypatch):
    from simulation import lens_service

    owner = LensService(tmp_path / "lens", admission_guard=app._admit_background_job)
    monkeypatch.setitem(app.app.extensions, "metaclaw_lens_service", owner)
    entered, release = threading.Event(), threading.Event()
    request = {"scene": {"schema": lens_service.SCENE_SCHEMA}, "action": "optimize",
               "search_mode": "ado", "solver": "analytical"}
    monkeypatch.setattr(lens_service, "validate_request", lambda value: dict(request))
    monkeypatch.setattr(lens_service, "solver_dependencies", lambda: {"analytical": []})

    def slow_model_selection():
        entered.set()
        assert release.wait(timeout=5)
        return {"provider": "ollama", "model": "unit-model"}

    monkeypatch.setattr(owner, "model_selection", slow_model_selection)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(owner.submit, request, "owner-a")
        try:
            assert entered.wait(timeout=5)
            started = time.perf_counter()
            allowed, state = app._begin_shutdown_if_idle()
            assert time.perf_counter() - started < 1.0
            assert allowed and state["shutdown_requested"]
        finally:
            release.set()
        with pytest.raises(app.ControlPlaneShuttingDownError):
            pending.result(timeout=5)
    assert not owner.active
    assert not owner.store.recover()


def test_unreadable_background_state_fails_closed(isolated_shutdown, monkeypatch):
    class Unreadable:
        def shutdown_activity(self):
            raise RuntimeError("unavailable")

    monkeypatch.setitem(app.app.extensions, "metaclaw_rfic_inverse_service", Unreadable())
    allowed, state = app._begin_shutdown_if_idle()
    assert not allowed
    assert state["background_services"] == ["rfic_inverse"]


def test_submission_and_idle_check_have_one_atomic_order(tmp_path: Path, isolated_shutdown, monkeypatch):
    owner = LensService(tmp_path / "lens")
    monkeypatch.setitem(app.app.extensions, "metaclaw_lens_service", owner)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with app._admit_background_job():
            pending = pool.submit(app._begin_shutdown_if_idle)
            time.sleep(0.05)
            assert not pending.done()
            owner.active.add("001122334455")
        allowed, state = pending.result(timeout=5)
    assert not allowed
    assert state["background_services"] == ["lens"]
