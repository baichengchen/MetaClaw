"""Portable no-launch tests for the managed worker's retained preflight proof.

These fixtures bind ordinary scratch bytes, including explicitly synthetic
license receipts for continuation checks. They never query a license, arm a
host transaction, import PyAEDT or launch a process.
"""
from __future__ import annotations

from copy import deepcopy
import ast
import hashlib
from metaclaw_hfss.runtime import native_protocol as data_protocol
import os
import stat
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script


def digest(value):
    return data_protocol.canonical_sha256(value)


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = data_protocol.document_bytes(value)
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "byte_count": len(raw)}


@pytest.fixture(scope="module")
def worker():
    source = render_hfss_pyaedt_script()
    namespace = {"__name__": "managed_p0_contract_test", "__file__": "test_generated_runner.py"}
    exec(compile(source, namespace["__file__"], "exec"), namespace)
    namespace["_test_source"] = source
    return namespace


class ManagedProof:
    def __init__(self, root):
        self.root = root.resolve()
        self.runtime = self.root / "bound-runtime"
        self.evidence = self.root / "evidence"
        self.run_id, self.manifest_sha, self.runner_sha = "managed-proof-test", "a" * 64, "b" * 64
        self.context = {"license_branch": "canonical_design_solve_grpc",
                        "purpose": "canonical-filter-or-unit-cell-solve"}
        profile = self.root / "profile"
        windows = self.root / "Windows"
        self.python_path = profile / "python.exe"
        self.console_path = windows / "System32/conhost.exe"
        for path in (self.python_path, self.console_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture bytes; never executable")
        self.descriptor = {
            "schema": "metaclaw.hfss-managed-runtime-descriptor/1", "profile_root": str(profile),
            "profile_manifest_sha256": "c" * 64, "profile_manifest_byte_count": 123,
            "license_branch": "canonical_design_solve_grpc",
            "host_roots": {"windows_root": str(windows), "aedt_root": str(root / "aedt"),
                "ansys_root": str(root / "ansys"), "user_root": str(root / "user"),
                "program_data_root": str(root / "data"), "program_files_root": str(root / "programs"),
                "program_files_x86_root": str(root / "programs-x86")},
        }
        self.config_path = self.evidence / "managed-child-preflight.yaml"
        self.ready_path = self.evidence / "managed-child-ready.yaml"
        self.final_path = self.evidence / "materialized-contained-runner-request.yaml"
        self.lock_path = self.evidence / "contained-runtime-dependency-lock.yaml"
        transaction = root / "journal/transactions" / self.run_id
        intended = {"journal_module_snapshot_path": str(root / "control/p0_snapshot.py"),
            "journal_module_snapshot_sha256": "d" * 64, "journal_module_snapshot_byte_count": 12,
            "journal_root": str(root / "journal"), "transaction_id": self.run_id,
            "user_config_path": str(root / "user.config")}
        self.plan = {**intended, "schema": "metaclaw.hfss_p0_hpc_arm_plan/1.0",
                     "intent_path": str(transaction / "intent.yaml"), "intent_sha256": "e" * 64,
                     "armed_path": str(transaction / "armed.yaml")}
        self.initial = {
            "run_id": self.run_id, "run_root": str(self.root), "input_manifest_sha256": self.manifest_sha,
            "runner_sha256": self.runner_sha, "runtime_descriptor": self.descriptor,
            "license_branch": "canonical_design_solve_grpc",
            "transport_policy_id": "hfss-v242-canonical-design-solve-legacy-grpc-v1",
            "transport_exception_authority_sha256": "1" * 64,
            "license_policy_sha256": "2" * 64, "standard_production_compliant": False,
            "license_report_path": str(self.evidence / "license-initial.yaml"),
            "license_report_sha256": "3" * 64, "license_report_expires_at_utc": "2000-01-01T00:00:00Z",
            "admission_path": str(self.evidence / "launch-admission-initial.yaml"),
            "admission_sha256": "4" * 64, "timeout_seconds": 900.0, "cleanup_grace_seconds": 20.0,
            "com_import_probe_binding": None, "p0_hpc_arm_plan": None,
            "supervisor_manifest_path": str(self.evidence / "contained-supervisor-manifest.yaml"),
            "supervisor_manifest_sha256": "5" * 64, "supervisor_manifest_byte_count": 123,
            "supervisor_manifest_canonical_sha256": "6" * 64,
            "terminal_artifact_seal_plan": {"schema": "metaclaw.hfss_terminal_artifact_seal_plan/1.0",
                "run_report_relative_path": "evidence/hfss-run-report.yaml",
                "output_manifest_relative_path": "evidence/hfss-output-manifest.yaml"},
            "late_launch_refresh_plan": {"schema": "metaclaw.hfss_late_launch_refresh_plan/1.0",
                "p0_intent_plan": intended, "materialized_request_path": str(self.final_path),
                "final_admission_path": str(self.evidence / "launch-admission-final.yaml")},
        }
        self.initial["runner_arguments"] = ["--run-id", self.run_id, "--solve", "--license-gate-report",
            self.initial["license_report_path"], "--license-gate-report-sha256", self.initial["license_report_sha256"]]
        self.lock = {"schema": "metaclaw.hfss_contained_runtime_lock/2.0",
            "managed_runtime_descriptor": self.descriptor,
            "python": {"canonical_executable": str(self.python_path),
                "sha256": hashlib.sha256(self.python_path.read_bytes()).hexdigest()},
            "containment_sources": {"bootstrap": {"sha256": "7" * 64}}}
        self.config = {"schema": "metaclaw.hfss-managed-child-preflight/2", "nonce": "8" * 64,
            "initialRequest": self.initial, "readyPath": str(self.ready_path), "finalRequestPath": str(self.final_path)}
        self.ready = {"schema": "metaclaw.hfss-managed-child-ready/2", "nonce": self.config["nonce"],
            "pid": os.getpid(), "runId": self.run_id, "inputManifestSha256": self.manifest_sha,
            "profileManifestSha256": self.descriptor["profile_manifest_sha256"],
            "loadedOriginsSha256": "9" * 64, "loadedOriginCount": 517, "nativeEntryPerformed": False}
        self.final = deepcopy(self.initial)
        self.final.update(license_report_path=str(self.evidence / "license-late.yaml"),
            license_report_sha256="f" * 64, license_report_expires_at_utc="2000-01-01T00:02:00Z",
            admission_path=str(self.evidence / "launch-admission-final.yaml"), admission_sha256="0" * 64,
            p0_hpc_arm_plan=self.plan, late_launch_refresh_plan=None)
        self.final["runner_arguments"] = list(self.initial["runner_arguments"])
        for flag, key in (("--license-gate-report", "license_report_path"),
                          ("--license-gate-report-sha256", "license_report_sha256")):
            self.final["runner_arguments"][self.final["runner_arguments"].index(flag) + 1] = self.final[key]
        for flag, key in (("--hpc-host-intent", "intent_path"), ("--hpc-host-intent-sha256", "intent_sha256"),
                          ("--hpc-host-armed", "armed_path")):
            self.final["runner_arguments"].extend((flag, self.plan[key]))
        self.root_identity = {"pid": os.getpid(), "parent_pid": 1, "creation_time_ns": 1000,
            "canonical_executable": str(self.python_path),
            "executable_sha256": hashlib.sha256(self.python_path.read_bytes()).hexdigest()}
        self.console = {"pid": os.getpid() + 100, "parent_pid": os.getpid(), "creation_time_ns": 1100,
            "canonical_executable": str(self.console_path),
            "executable_sha256": hashlib.sha256(self.console_path.read_bytes()).hexdigest(),
            "argv": [str(self.console_path), "0x4"]}
        self.console["argv_sha256"] = digest(self.console["argv"])
        self.receipt = {"document": self.ready, "job_members": [],
            "console_host_pin": {"canonical_path": str(self.console_path),
                "sha256": self.console["executable_sha256"], "byte_count": self.console_path.stat().st_size}}
        self.lease = {"run_id": self.run_id, "input_manifest_sha256": self.manifest_sha,
            "pinned_python": self.lock["python"],
            "runner_sha256": self.runner_sha, "active_pids_before_resume": [os.getpid(), self.console["pid"]],
            "job_binding": {"canonical_run_root": str(self.root), "canonical_runtime_root": str(self.runtime),
                "python_sha256": self.root_identity["executable_sha256"], "managed_child_preflight": self.receipt}}
        self.lease["job_binding"]["containment_sources"] = {"live": self.lock["containment_sources"]}
        self.seal()

    def seal(self):
        self.lock.pop("lock_sha256", None)
        self.lock["lock_sha256"] = digest(self.lock)
        lock_record = store(self.lock_path, self.lock)
        self.initial["dependency_lock_sha256"] = self.final["dependency_lock_sha256"] = self.lock["lock_sha256"]
        config_record = store(self.config_path, self.config)
        self.ready.update(dependencyLockSha256=self.lock["lock_sha256"],
            containmentSourcesSha256=digest(self.lock["containment_sources"]), preflightConfigSha256=config_record["sha256"])
        self.receipt.update(store(self.ready_path, self.ready))
        self.argv = [str(self.python_path), "-I", "-B", "-S", "-X",
            "pycache_prefix=" + str(self.root / "scratch/contained-temp"),
            str(self.runtime / "bootstrap/bound_runtime_bootstrap.py"), "--runtime-root", str(self.runtime),
            "--expected-manifest-sha256", self.manifest_sha, "--dependency-lock", str(self.lock_path),
            "--expected-dependency-lock-sha256", self.lock["lock_sha256"],
            "--managed-preflight", str(self.config_path), "--managed-preflight-sha256", config_record["sha256"],
            "--execute-entrypoint", "--"]
        self.execution_argv = [str(self.runtime / "hfss/runner.py"), *self.final["runner_arguments"]]
        self.root_identity["argv_sha256"] = digest(self.argv)
        root_public = {**self.root_identity, "argv_redacted": True, "argv_count": len(self.argv)}
        self.lease.update(root_process_identity=root_public, argv=self.argv, argv_sha256=digest(self.argv))
        self.receipt["job_members"] = [{**self.root_identity, "argv": self.argv}, self.console]
        final_record = store(self.final_path, self.final)
        late = {"schema": "metaclaw.hfss_late_launch_refresh_result/1.0",
            "materialized_request": {"path": str(self.final_path), "sha256": final_record["sha256"],
                                     "canonical_sha256": digest(self.final)}}
        late_record = store(self.evidence / "late-launch-refresh.yaml", late)
        self.lease["job_binding"].update(argv_sha256=digest(self.argv),
            dependency_lock={"path": str(self.lock_path), "lock_sha256": self.lock["lock_sha256"],
                             "file_sha256": lock_record["sha256"]},
            late_launch_refresh={"path": late_record["path"], "sha256": late_record["sha256"], "document": late})

    def validate(self, worker):
        return worker["validate_managed_p0_preflight"](
            lease=self.lease, current_argv=self.argv, execution_argv=self.execution_argv,
            run_id=self.run_id, bound_input_manifest_sha256=self.manifest_sha,
            runner_sha256=self.runner_sha, attempt_root=self.root, retained_context=self.context)


@pytest.fixture
def proof(tmp_path):
    return ManagedProof(tmp_path)


def test_managed_final_arguments_are_separate_from_original_process_command(worker, proof):
    accepted = proof.validate(worker)
    assert accepted == {"active_pids": proof.lease["active_pids_before_resume"],
                        "execution_arguments": proof.final["runner_arguments"]}
    assert "--hpc-host-intent" not in proof.argv
    assert "--hpc-host-intent" in accepted["execution_arguments"]


@pytest.mark.parametrize("form", ["json/1", "yaml/2"])
def test_current_descriptor_producer_roundtrips_into_generated_worker(worker, proof, form):
    from metaclaw_hfss.runtime.managed_runtime import ManagedRuntimeDescriptor
    current = ManagedRuntimeDescriptor.from_mapping({**proof.descriptor,
        "schema": "metaclaw.hfss-managed-runtime-descriptor/2",
        "profile_manifest_format": form}).to_mapping()
    proof.initial["runtime_descriptor"] = deepcopy(current)
    proof.final["runtime_descriptor"] = deepcopy(current)
    proof.lock["managed_runtime_descriptor"] = deepcopy(current)
    proof.seal()
    assert proof.validate(worker)["execution_arguments"] == proof.final["runner_arguments"]


@pytest.mark.parametrize("form", [None, "", "json/2", "yaml/1", True])
def test_current_descriptor_unknown_manifest_format_is_rejected(worker, proof, form):
    current = {**proof.descriptor, "schema": "metaclaw.hfss-managed-runtime-descriptor/2",
               "profile_manifest_format": form}
    proof.initial["runtime_descriptor"] = deepcopy(current)
    proof.final["runtime_descriptor"] = deepcopy(current)
    proof.lock["managed_runtime_descriptor"] = deepcopy(current)
    proof.seal()
    with pytest.raises(RuntimeError, match="descriptor shape differs"):
        proof.validate(worker)


@pytest.fixture
def continued_proof(proof, monkeypatch):
    """Replay the real bound bootstrap helper through the generated worker."""
    from metaclaw_hfss.runtime import bootstrap
    now = datetime.now(timezone.utc)
    utc = lambda value: value.isoformat().replace("+00:00", "Z")
    bootstrap_path = proof.runtime / "bootstrap/bound_runtime_bootstrap.py"
    bootstrap_path.parent.mkdir(parents=True)
    source = Path(bootstrap.__file__).read_bytes()
    bootstrap_path.write_bytes(source)
    proof.lock["containment_sources"]["bootstrap"]["sha256"] = hashlib.sha256(source).hexdigest()
    bound_module = types.ModuleType("managed_fixture_bootstrap")
    bound_module.__file__ = str(bootstrap_path)
    exec(compile(source, str(bootstrap_path), "exec"), bound_module.__dict__)
    monkeypatch.setitem(sys.modules, "__main__", bound_module)
    proof.bound_module = bound_module
    original_path = proof.evidence / "canonical-design-authority.yaml"
    final_path = proof.evidence / "canonical-design-authority-final.yaml"
    authority = dict(authority_id="synthetic-no-launch", authorized=True,
        policy_id=proof.initial["transport_policy_id"], license_branch=proof.initial["license_branch"],
        run_binding=dict(run_id=proof.run_id, bound_input_manifest_sha256=proof.manifest_sha,
                         runner_sha256=proof.runner_sha),
        scope=dict(case_count=1, reusable=False, standard_production_compliant=False),
        binary_identity={"fixture": "never executable"}, operation_scope={"solve": True},
        issued_at_utc=utc(now-timedelta(seconds=900)), expires_at_utc=utc(now-timedelta(seconds=300)))
    original = store(original_path, authority)
    fresh_authority = dict(authority, authority_id=authority["authority_id"]+"-late",
        issued_at_utc=utc(now), expires_at_utc=utc(now+timedelta(seconds=600)))
    fresh = store(final_path, fresh_authority)
    report = dict(schema="metaclaw.hfss_v242_positive_license_gate/3.0", success=True, status="passed",
        client_release_verified=True, transport_exception_authority_sha256=original["sha256"],
        license_policy_sha256=proof.initial["license_policy_sha256"],
        license_branch=proof.initial["license_branch"], transport_policy_id=proof.initial["transport_policy_id"],
        run_binding=dict(run_id=proof.run_id, input_sha256=proof.manifest_sha, runner_sha256=proof.runner_sha),
        started_at_utc=utc(now-timedelta(seconds=890)), completed_at_utc=utc(now-timedelta(seconds=880)),
        launch_before_utc=utc(now-timedelta(seconds=760)))
    report_record = store(Path(proof.initial["license_report_path"]), report)
    proof.initial.update(transport_exception_authority_sha256=original["sha256"],
        license_report_sha256=report_record["sha256"], license_report_expires_at_utc=report["launch_before_utc"])
    proof.initial["runner_arguments"][proof.initial["runner_arguments"].index("--license-gate-report-sha256")+1] = report_record["sha256"]
    proof.initial["runner_arguments"].extend(("--transport-exception-authority", str(original_path)))
    proof.final["transport_exception_authority_sha256"] = fresh["sha256"]
    p0_index = proof.final["runner_arguments"].index("--hpc-host-intent")
    proof.final["runner_arguments"][p0_index:p0_index] = ["--transport-exception-authority", str(final_path)]
    late_initial = dict(transport_exception_authority_path=str(original_path),
        transport_exception_authority_sha256=original["sha256"], run_id=proof.run_id)
    original_request = store(proof.evidence / "license-request-late.yaml", late_initial)
    proof.initial["late_launch_refresh_plan"].update(license_request_path=original_request["path"],
        license_request_sha256=original_request["sha256"])
    late_final = store(proof.evidence / "license-request-late-final.yaml", dict(late_initial,
        transport_exception_authority_path=str(final_path), transport_exception_authority_sha256=fresh["sha256"]))
    proof.seal()
    ready_ns = int((now-timedelta(seconds=1)).timestamp()*1e9)
    os.utime(proof.ready_path, ns=(ready_ns, ready_ns))
    lineage = dict(schema="metaclaw.managed-canonical-authority-continuation/1",
        basis="continuation_of_same_authorized_case_after_authenticated_ready",
        initial_request_sha256=digest(proof.initial), initial_authority_sha256=original["sha256"],
        initial_report_sha256=report_record["sha256"], ready_sha256=proof.receipt["sha256"],
        ready_mtime_ns=proof.ready_path.stat().st_mtime_ns, final_authority_sha256=fresh["sha256"],
        final_license_request_sha256=late_final["sha256"], issued_at_utc=fresh_authority["issued_at_utc"])
    continuation = store(proof.evidence / "canonical-authority-derivation.yaml", lineage)
    late = proof.lease["job_binding"]["late_launch_refresh"]
    late["document"].update(schema="metaclaw.hfss-managed-authority-late-refresh-result/1",
                            authority_continuation=continuation)
    late["sha256"] = store(Path(late["path"]), late["document"])["sha256"]
    for path in proof.evidence.iterdir():
        os.chmod(path, stat.S_IREAD)
    proof.continuation = continuation
    return proof


def test_generated_worker_accepts_exact_continued_authority(continued_proof, worker):
    proof = continued_proof
    result = proof.validate(worker)
    assert result["authority_continuation"] == proof.continuation
    assert result["execution_arguments"] == proof.final["runner_arguments"]
    assert str(proof.evidence / "canonical-design-authority-final.yaml") in result["execution_arguments"]


@pytest.mark.parametrize("change", ["module-origin", "helper-origin", "bootstrap-bytes", "continuation-pin",
    "wrong-schema", "final-scope", "expired-at-p0"])
def test_generated_worker_rejects_unproven_authority_transition(continued_proof, worker, monkeypatch, change):
    proof = continued_proof
    if change == "module-origin":
        proof.bound_module.__file__ = "other.py"
    elif change == "helper-origin":
        proof.bound_module._managed_authority_transition = lambda *a, **k: "bypass"
    elif change == "bootstrap-bytes":
        Path(proof.bound_module.__file__).write_bytes(b"# changed")
    elif change in ("continuation-pin", "wrong-schema"):
        late = proof.lease["job_binding"]["late_launch_refresh"]
        if change == "continuation-pin": late["document"]["authority_continuation"]["sha256"] = "0"*64
        else: late["document"]["schema"] = "metaclaw.hfss_late_launch_refresh_result/1.0"
        os.chmod(late["path"], stat.S_IREAD | stat.S_IWRITE)
        late["sha256"] = store(Path(late["path"]), late["document"])["sha256"]
    elif change == "final-scope":
        path = proof.evidence / "canonical-design-authority-final.yaml"
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        value = data_protocol.loads(path.read_bytes()); value["operation_scope"]["solve"] = False
        store(path, value); os.chmod(path, stat.S_IREAD)
    else:
        class ExpiredClock(datetime):
            @classmethod
            def now(cls, tz=None): return datetime.now(timezone.utc)+timedelta(seconds=601)
        monkeypatch.setattr(proof.bound_module, "datetime", ExpiredClock)
    with pytest.raises(RuntimeError): proof.validate(worker)


@pytest.mark.parametrize("change", [None, "unproven-schema", "changed-lineage-pin"])
def test_generated_outer_p0_gate_requires_verified_continuation(continued_proof, worker, change):
    proof = continued_proof
    managed = proof.validate(worker)
    tree = ast.parse(worker["_test_source"])
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "validate_p0_host_dso_transaction")
    predicate = next(node for node in ast.walk(helper) if isinstance(node, ast.If)
        and any(isinstance(child, ast.Raise) and
                "late license/COM-probe/P0 materialization evidence drifted" in ast.unparse(child)
                for child in node.body))
    code = compile(ast.Module(body=[predicate], type_ignores=[]), "exact_late_materialization_gate.py", "exec")
    late = deepcopy(proof.lease["job_binding"]["late_launch_refresh"])
    late["document"].update(expensive_supervisor_verification_completed_before_refresh=True,
        post_refresh_resume_epoch_started=True, p0_hpc_arm_plan=proof.plan)
    if change == "unproven-schema": managed.pop("authority_continuation")
    if change == "changed-lineage-pin": late["document"]["authority_continuation"]["sha256"] = "0"*64
    values = dict(late_refresh=late, late_document=late["document"], managed_preflight=managed,
        retained_context=proof.context, expected_license_hash="a"*64, late_license={"sha256": "a"*64},
        p0_plan=proof.plan, late_probe=None, late_probe_execution=None, lease_probe=None,
        current_argv=proof.argv, materialized=late["document"]["materialized_request"], re=worker["re"])
    if change:
        with pytest.raises(RuntimeError, match="materialization evidence drifted"): exec(code, values)
    else:
        exec(code, values)


@pytest.mark.parametrize("field,value", [("nonce", "0" * 64), ("runId", "other-run"),
    ("pid", -1), ("inputManifestSha256", "0" * 64), ("profileManifestSha256", "0" * 64),
    ("nativeEntryPerformed", True), ("loadedOriginCount", 0), ("loadedOriginCount", True),
    ("loadedOriginsSha256", "bad")])
def test_managed_ready_semantic_tampering_is_rejected_after_rehash(worker, proof, field, value):
    proof.ready[field] = value
    proof.seal()
    with pytest.raises(RuntimeError):
        proof.validate(worker)


@pytest.mark.parametrize("target", ["ready", "config", "final", "lock"])
def test_managed_document_byte_drift_is_rejected(worker, proof, target):
    path = getattr(proof, target + "_path")
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RuntimeError):
        proof.validate(worker)


@pytest.mark.parametrize("field,value", [("parent_pid", -1), ("creation_time_ns", 1),
    ("canonical_executable", "C:/unowned.exe"), ("executable_sha256", "0" * 64),
    ("argv", ["C:/Windows/System32/conhost.exe", "injected"]), ("argv_sha256", "0" * 64)])
def test_managed_console_host_must_keep_exact_owned_identity(worker, proof, field, value):
    proof.console[field] = value
    proof.seal()
    with pytest.raises(RuntimeError):
        proof.validate(worker)


@pytest.mark.parametrize("change", ["extra-pid", "missing-pid", "extra-member", "duplicate-member",
    "wrong-root", "extra-ready-field", "extra-receipt-field", "missing-receipt", "wrong-context",
    "changed-operation", "changed-final-p0", "changed-execution-argv", "original-argv-injection", "com-introduction"])
def test_managed_ownership_and_final_scope_fail_closed(worker, proof, change):
    if change == "changed-operation":
        proof.final["timeout_seconds"] += 1
    elif change == "changed-final-p0":
        proof.plan["transaction_id"] = "other-transaction"
    elif change == "com-introduction":
        proof.final["runner_arguments"].extend(("--com-import-probe", "unexpected.yaml"))
    elif change == "extra-ready-field":
        proof.ready["extra"] = True
    proof.seal()
    if change == "extra-pid":
        proof.lease["active_pids_before_resume"].append(999999)
    elif change == "missing-pid":
        proof.lease["active_pids_before_resume"].pop()
    elif change == "extra-member":
        proof.receipt["job_members"].append({**proof.console, "pid": 999999})
    elif change == "duplicate-member":
        proof.receipt["job_members"].append(deepcopy(proof.console))
    elif change == "wrong-root":
        proof.receipt["job_members"][0]["parent_pid"] = 999999
    elif change == "extra-receipt-field":
        proof.receipt["extra"] = True
    elif change == "missing-receipt":
        proof.lease["job_binding"].pop("managed_child_preflight")
    elif change == "wrong-context":
        proof.context["license_branch"] = "exact_base_com_exception"
    elif change == "changed-execution-argv":
        proof.execution_argv.append("--extra")
    elif change == "original-argv-injection":
        proof.argv.append("--extra")
    with pytest.raises(RuntimeError):
        proof.validate(worker)


def test_legacy_absence_preserves_original_contract(worker, proof):
    proof.lease["job_binding"].pop("managed_child_preflight")
    proof.argv = [str(proof.python_path), "-I", "legacy.py", "--hpc-host-intent", "intent.yaml"]
    proof.context = None
    assert proof.validate(worker) is None


def test_managed_root_only_job_is_still_valid(worker, proof):
    proof.receipt["job_members"].pop()
    proof.lease["active_pids_before_resume"].pop()
    assert proof.validate(worker)["active_pids"] == [os.getpid()]


@pytest.mark.parametrize("forbidden", [("--com-import-probe", "unexpected.yaml"),
    ("--com-import-probe=unexpected.yaml",), ("--hpc-host-armed-sha256", "0" * 64),
    ("--hpc-host-armed-sha256=" + "0" * 64,), ("--com-import-pro", "unexpected.yaml"),
    ("--com-import-pro=unexpected.yaml",), ("--hpc-host-armed-sha", "0" * 64),
    ("--hpc-host-armed-sha=" + "0" * 64,)])
def test_forbidden_flag_rejected_even_with_matching_initial_and_final_scope(worker, proof, forbidden):
    proof.initial["runner_arguments"].extend(forbidden)
    final_arguments = proof.final["runner_arguments"]
    index = final_arguments.index("--hpc-host-intent")
    final_arguments[index:index] = forbidden
    proof.seal()
    with pytest.raises(RuntimeError):
        proof.validate(worker)


def test_final_license_substitution_rejects_nul(worker, proof):
    proof.final["license_report_path"] += "\x00"
    arguments = proof.final["runner_arguments"]
    arguments[arguments.index("--license-gate-report") + 1] = proof.final["license_report_path"]
    proof.seal()
    with pytest.raises(RuntimeError):
        proof.validate(worker)


@pytest.mark.parametrize("field", ["dependencyLockSha256", "containmentSourcesSha256", "preflightConfigSha256"])
def test_ready_cross_document_binding_is_checked_after_exact_byte_rehash(worker, proof, field):
    proof.ready[field] = "0" * 64
    proof.receipt.update(store(proof.ready_path, proof.ready))
    with pytest.raises(RuntimeError):
        proof.validate(worker)


@pytest.mark.parametrize("target", ["ready", "config", "final", "lock"])
def test_fixed_evidence_path_cannot_be_redirected_to_identical_bytes(worker, proof, target):
    path = getattr(proof, target + "_path")
    alternate = path.with_name("other-" + path.name)
    alternate.write_bytes(path.read_bytes())
    if target == "ready":
        proof.receipt["path"] = str(alternate)
    elif target == "config":
        proof.argv[proof.argv.index("--managed-preflight") + 1] = str(alternate)
    elif target == "lock":
        proof.lease["job_binding"]["dependency_lock"]["path"] = str(alternate)
    else:
        late = proof.lease["job_binding"]["late_launch_refresh"]
        late["document"]["materialized_request"]["path"] = str(alternate)
        updated = store(Path(late["path"]), late["document"])
        late["sha256"] = updated["sha256"]
    with pytest.raises(RuntimeError):
        proof.validate(worker)


@pytest.mark.parametrize("change", ["descriptor-extra", "descriptor-branch", "descriptor-host-relative",
    "config-extra", "initial-run", "initial-runner", "initial-branch", "final-com-binding",
    "final-extra", "final-p0-intent-path", "null-managed-proof"])
def test_managed_closed_shape_and_run_bindings(worker, proof, change):
    if change == "descriptor-extra":
        proof.descriptor["extra"] = True
    elif change == "descriptor-branch":
        proof.descriptor["license_branch"] = "exact_base_com_exception"
    elif change == "descriptor-host-relative":
        proof.descriptor["host_roots"]["windows_root"] = "relative"
    elif change == "config-extra":
        proof.config["extra"] = True
    elif change == "initial-run":
        proof.initial["run_id"] = "other-run"
    elif change == "initial-runner":
        proof.initial["runner_sha256"] = "0" * 64
    elif change == "initial-branch":
        proof.initial["license_branch"] = "exact_base_com_exception"
    elif change == "final-com-binding":
        proof.final["com_import_probe_binding"] = {"unapproved": True}
    elif change == "final-extra":
        proof.final["extra"] = True
    elif change == "final-p0-intent-path":
        proof.plan["intent_path"] = str(proof.root / "different-intent.yaml")
    proof.seal()
    if change == "null-managed-proof":
        proof.lease["job_binding"]["managed_child_preflight"] = None
    with pytest.raises(RuntimeError):
        proof.validate(worker)


@pytest.fixture(scope="module")
def phase_gate(worker):
    """Compile the unchanged outer predicate; full-helper replay covers its call site."""
    tree = ast.parse(worker["_test_source"])
    full_helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name == "validate_p0_host_dso_transaction")
    gate = next(node for node in full_helper.body if isinstance(node, ast.If)
                and "phase observation shape/order drifted" in ast.unparse(node))
    code = compile(ast.Module(body=[gate], type_ignores=[]), "exact_outer_phase_gate.py", "exec")

    def validate(phases, managed):
        values = {"lease": {"phase_observations": phases, "job_binding": {"late_launch_refresh": {}}},
                  "lease_keys": set(), "managed_preflight": managed,
                  "retained_context": None, "re": worker["re"]}
        exec(code, values)

    return validate


def phase_rows(managed):
    names = ["supervisor_dependency_rebuild_started", "supervisor_dependency_rebuild_verified",
             "supervisor_request_verified"]
    if managed:
        names += ["suspended_child_identity_verified", "managed_child_preflight_resuming",
                  "managed_child_preflight_verified", "managed_child_waiting_suspended",
                  "late_license_refresh_started", "late_license_refresh_materialized"]
    else:
        names += ["late_license_refresh_started", "late_license_refresh_materialized",
                  "suspended_child_identity_verified"]
    return [{"phase": name, "at_utc": "2000-01-01T00:00:00Z", "monotonic_ns": index}
            for index, name in enumerate(names)]


def test_actual_managed_proof_admits_exact_nine_phases(worker, proof, phase_gate):
    managed = proof.validate(worker)
    phases = phase_rows(True)
    phases[7]["monotonic_ns"] = phases[6]["monotonic_ns"]
    phase_gate(phases, managed)


@pytest.mark.parametrize("change", ["reordered", "missing", "extra", "nonmonotone", "extra-field",
                                   "boolean-clock", "negative-clock", "malformed-time"])
def test_managed_phase_gate_rejects_drift(worker, proof, phase_gate, change):
    phases = phase_rows(True)
    if change == "reordered":
        phases[3], phases[4] = phases[4], phases[3]
    elif change == "missing":
        phases.pop()
    elif change == "extra":
        phases.append(deepcopy(phases[-1]))
    elif change == "nonmonotone":
        phases[5]["monotonic_ns"] = 0
    elif change == "extra-field":
        phases[0]["extra"] = True
    elif change == "boolean-clock":
        phases[0]["monotonic_ns"] = True
    elif change == "negative-clock":
        phases[0]["monotonic_ns"] = -1
    elif change == "malformed-time":
        phases[0]["at_utc"] = "now"
    with pytest.raises(RuntimeError, match="phase observation shape/order"):
        phase_gate(phases, proof.validate(worker))


def test_legacy_six_phases_remain_exact_and_managed_requires_validated_proof(phase_gate):
    phase_gate(phase_rows(False), None)
    with pytest.raises(RuntimeError, match="phase observation shape/order"):
        phase_gate(phase_rows(True), None)
