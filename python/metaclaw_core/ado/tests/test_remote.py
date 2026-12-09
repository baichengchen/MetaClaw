"""Protocol/lifecycle tests use a synthetic executor, never electromagnetic data."""
import copy
from pathlib import Path
from metaclaw_core.yaml_io import loads, dumps
from types import SimpleNamespace
import subprocess
import sys

import pytest

from metaclaw_core.ado.remote import ControlledWorker, SSHConfig, SSHWorkerClient, WorkerRequest


def request(operation="capabilities", *, request_id="r1", **parameters):
    return {"schema_version": "ado.worker-request.v2", "request_id": request_id,
            "job_id": "job1", "config_revision": "config1", "operation": operation,
            "parameters": parameters, "authorization": {"execution_seconds": 600,
                "memory_bytes": 1024, "storage_bytes": 4096, "gpu_ids": [0], "allow_preparation": False},
            "lease_seconds": 60}


def compute(request_id="r1"):
    return request("evaluate_batch", request_id=request_id, bank_id="bank1", protocol_id="full1",
                   candidates=[{"candidate_id": "c1", "physical_revision": "p1",
                                "mask_revision": "m1", "mask": [True, False]}], microbatch_size=1)


class SyntheticExecutor:
    evidence_kind = "SYNTHETIC_TEST_ONLY"
    def __init__(self):
        self.submissions = []; self.cancelled = []; self.pauses = []; self.renewals = []
        self.state = "RUNNING"
    def capabilities(self):
        return {"durable_leases": True, "evidence_kind": self.evidence_kind}
    def submit(self, payload):
        self.submissions.append(payload)
        return {"job_id": payload["job_id"]}
    def status(self, job_id):
        return {"job_id": job_id, "state": self.state}
    def cancel_job(self, job_id):
        self.cancelled.append(job_id)
    def request_pause(self, job_id):
        self.pauses.append(job_id)
    def resume_job(self, job_id, deadline):
        self.state = "RUNNING"; self.renewals.append((job_id, deadline))
    def renew_lease(self, job_id, deadline):
        self.renewals.append((job_id, deadline))
    def fetch_artifacts(self, job_id, ids):
        return {key: {"evidence_kind": self.evidence_kind, "content": "test"} for key in ids}


@pytest.mark.parametrize("mutation", [
    lambda x: x.update(shell="rm -rf /"),
    lambda x: x.update(operation="execute_code"),
    lambda x: x.update(job_id="../outside"),
    lambda x: x.update(request_id="-oProxyCommand=bad"),
    lambda x: x["parameters"].update(command="hello"),
    lambda x: x["authorization"].update(memory_bytes=True),
    lambda x: x["authorization"].update(gpu_ids=[0, 0]),
    lambda x: x["authorization"].update(execution_seconds=float("nan")),
    lambda x: x.update(lease_seconds=0),
])
def test_unknown_or_injectable_request_fails(mutation):
    value = request(); mutation(value)
    with pytest.raises(ValueError):
        WorkerRequest.parse(value)


def test_duplicate_yaml_keys_and_nonfinite_values_rejected():
    raw = dumps(request())
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        WorkerRequest.parse(raw + 'job_id: other\n')
    value = compute(); value["parameters"]["candidates"][0]["mask"] = [float("nan")]
    with pytest.raises(ValueError):
        WorkerRequest.parse(value)


@pytest.mark.parametrize("mask", [[0, 1], [], [True] * 3001])
def test_worker_rejects_ambiguous_masks(mask):
    value = compute(); value["parameters"]["candidates"][0]["mask"] = mask
    with pytest.raises(ValueError):
        WorkerRequest.parse(value)


def test_worker_preserves_canonical_order_and_preparation_permissions():
    value = compute(); value["parameters"]["candidates"] *= 2
    with pytest.raises(ValueError, match="ascending"):
        WorkerRequest.parse(value)
    value = request("prepare_bank", requirement_id="requirement1")
    with pytest.raises(ValueError, match="APPROVAL"):
        WorkerRequest.parse(value)


@pytest.mark.parametrize("config", [
    ("-oProxyCommand=evil", "/opt/worker", "/jobs"),
    ("host;evil", "/opt/worker", "/jobs"),
    ("host", "/opt/worker;evil", "/jobs"),
    ("host", "/opt/worker", "/jobs/../other"),
    ("host", "/opt/worker", "/"),
])
def test_fixed_ssh_configuration_rejects_injection(config):
    with pytest.raises(ValueError):
        SSHConfig(*config)


def test_ssh_uses_host_key_check_and_only_stdin_carries_request():
    invocations = []
    def run(argv, **kwargs):
        invocations.append((argv, kwargs))
        original = loads(kwargs["input"])
        return SimpleNamespace(returncode=0, stdout=dumps({
            "schema_version": "ado.worker-response.v2", "request_id": original["request_id"],
            "job_id": original["job_id"], "config_revision": original["config_revision"], "status": "OK"}))
    client = SSHWorkerClient(SSHConfig("pngf-host", "/opt/metaclaw/ado-worker", "/srv/ado"), run=run)
    client.request(request())
    argv, kwargs = invocations[0]
    assert "StrictHostKeyChecking=yes" in argv and kwargs["shell"] is False
    assert "job1" not in " ".join(argv)
    assert argv[-1] == "/opt/metaclaw/ado-worker --root /srv/ado --stdio"


def test_ssh_timeout_does_not_resubmit_compute():
    calls = []
    def run(*args, **kwargs):
        calls.append(1); raise subprocess.TimeoutExpired("ssh", 1)
    client = SSHWorkerClient(SSHConfig("h", "/worker", "/jobs"), run=run)
    with pytest.raises(ConnectionError, match="reconcile"):
        client.request(compute())
    assert len(calls) == 1


def test_unconfigured_worker_has_no_fake_compute(tmp_path):
    worker = ControlledWorker(tmp_path)
    assert worker.handle(request())["compute_available"] is False
    assert worker.handle(compute("r2"))["status"] == "BLOCKED_CAPABILITY"
    assert not (tmp_path / "job1" / "job.yaml").exists()


def test_durable_idempotency_survives_transport_recreation(tmp_path):
    executor = SyntheticExecutor()
    worker = ControlledWorker(tmp_path, backend=executor, clock=lambda: 100.)
    first = worker.handle(compute())
    recreated = ControlledWorker(tmp_path, backend=executor, clock=lambda: 101.)
    assert recreated.handle(compute()) == first
    assert len(executor.submissions) == 1
    changed = compute(); changed["parameters"]["candidates"][0]["mask"][0] = False
    with pytest.raises(ValueError, match="IDEMPOTENCY"):
        recreated.handle(changed)


def test_legacy_receipt_is_preserved_and_cannot_resubmit(tmp_path):
    folder = tmp_path / 'job1' / 'requests'
    folder.mkdir(parents=True)
    # Deliberately retain historical flow syntax and the old protocol revision.
    original = b'{"request":{"schema_version":"ado.worker-request.v1"},"response":{}}'
    legacy = folder / 'r1.json'
    legacy.write_bytes(original)
    executor = SyntheticExecutor()
    with pytest.raises(ValueError, match='IDEMPOTENCY'):
        ControlledWorker(tmp_path, backend=executor).handle(compute())
    assert not executor.submissions and legacy.read_bytes() == original
    assert not (folder / 'r1.yaml').exists()


def test_old_wire_version_is_rejected_before_dispatch(tmp_path):
    old = compute()
    old['schema_version'] = 'ado.worker-request.v1'
    executor = SyntheticExecutor()
    with pytest.raises(ValueError):
        ControlledWorker(tmp_path, backend=executor).handle(old)
    assert not executor.submissions


def test_yaml_stdio_reads_a_complete_multiline_message(tmp_path):
    completed = subprocess.run([sys.executable, '-m', 'metaclaw_core.ado.remote',
        '--root', str(tmp_path), '--stdio'], input=dumps(request()),
        text=True, capture_output=True, timeout=10, check=True,
        cwd=Path(__file__).resolve().parents[3])
    response = loads(completed.stdout)
    assert response['schema_version'] == 'ado.worker-response.v2'
    assert response['compute_available'] is False
    assert completed.stdout.startswith('backend:')
    assert (tmp_path / 'job1/requests/r1.yaml').is_file()


def test_failed_acceptance_is_reconciled_not_resubmitted(tmp_path):
    executor = SyntheticExecutor()
    def uncertain(payload):
        executor.submissions.append(payload); raise ConnectionError("lost acknowledgement")
    executor.submit = uncertain
    worker = ControlledWorker(tmp_path, backend=executor)
    with pytest.raises(ConnectionError):
        worker.handle(compute())
    with pytest.raises(ValueError, match="RECONCILE"):
        worker.handle(compute())
    assert len(executor.submissions) == 1
    status = worker.handle(request("job_status", request_id="status1", renew_lease=False))
    assert status["job"]["state"] == "RUNNING"


def test_pause_only_freezes_after_backend_quiescence(tmp_path):
    executor = SyntheticExecutor(); now = [100.]
    worker = ControlledWorker(tmp_path, backend=executor, clock=lambda: now[0])
    worker.handle(compute())
    paused = worker.handle(request("request_pause", request_id="pause1"))
    assert paused["job"]["state"] == "QUIESCING" and paused["quiesced"] is False
    executor.state = "PAUSED"; now[0] += 4
    paused = worker.handle(request("job_status", request_id="status1", renew_lease=False))
    assert paused["quiesced"] is True
    resumed = worker.handle(request("resume_job", request_id="resume1"))
    assert resumed["job"]["state"] == "RUNNING"


def test_expired_lease_cancels_only_owned_job_and_cannot_renew(tmp_path):
    executor = SyntheticExecutor(); now = [100.]
    worker = ControlledWorker(tmp_path, backend=executor, clock=lambda: now[0])
    worker.handle(compute()); now[0] = 161.
    expired = worker.handle(request("job_status", request_id="status1", renew_lease=True))
    assert expired["job"]["state"] == "CANCELLING" and expired["quiesced"] is False
    assert executor.cancelled == ["job1"] and not executor.renewals


def test_new_request_cannot_overwrite_running_job_or_revision(tmp_path):
    executor = SyntheticExecutor()
    worker = ControlledWorker(tmp_path, backend=executor)
    worker.handle(compute())
    with pytest.raises(ValueError, match="ALREADY_ACTIVE"):
        worker.handle(compute("r2"))
    value = request("job_status", request_id="r3", renew_lease=False); value["config_revision"] = "new"
    with pytest.raises(ValueError, match="REVISION"):
        worker.handle(value)


def test_backend_without_self_enforced_lease_cannot_dispatch(tmp_path):
    executor = SyntheticExecutor(); executor.capabilities = lambda: {"durable_leases": False}
    result = ControlledWorker(tmp_path, backend=executor).handle(compute())
    assert result["status"] == "BLOCKED_CAPABILITY" and not executor.submissions


def test_artifacts_exact_ids_and_no_traversal(tmp_path):
    worker = ControlledWorker(tmp_path, backend=SyntheticExecutor())
    worker.handle(compute())
    result = worker.handle(request("fetch_manifest_and_artifacts", request_id="r2", artifact_ids=["a1"]))
    assert result["artifacts"]["a1"]["evidence_kind"] == "SYNTHETIC_TEST_ONLY"
    with pytest.raises(ValueError):
        worker.handle(request("fetch_manifest_and_artifacts", request_id="r3", artifact_ids=["../secret"]))


def test_crashed_writer_lock_requires_reconciliation(tmp_path):
    worker = ControlledWorker(tmp_path)
    (tmp_path / "worker.lock").write_text("retained owner")
    with pytest.raises(RuntimeError, match="RECOVERY"):
        worker.handle(request())


def test_oom_preserves_failure_and_never_resubmits_weakened_numerics(tmp_path):
    executor = SyntheticExecutor()
    worker = ControlledWorker(tmp_path, backend=executor)
    original = compute()
    worker.handle(original)
    executor.status = lambda job_id: {"job_id": job_id, "state": "FAILED",
        "failure": {"code": "OUT_OF_MEMORY", "detail": "One candidate exceeds authorized device memory."}}
    result = worker.handle(request("job_status", request_id="status1", renew_lease=False))
    assert result["job"]["failure"]["code"] == "OUT_OF_MEMORY"
    assert result["quiesced"] is True and len(executor.submissions) == 1
    assert executor.submissions[0]["parameters"] == original["parameters"]
    assert executor.submissions[0]["authorization"] == original["authorization"]
