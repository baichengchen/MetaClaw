from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from metaclaw_core import yaml_io
from pathlib import Path
import stat
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hfss_license_gate as gate_module
from hfss_license_gate import (
    AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID,
    EXACT_BASE_COM_LICENSE_BRANCH,
    EXACT_BASE_GRPC_LICENSE_BRANCH,
    EXACT_LOCAL_BASE_COM_EXCEPTION_POLICY_ID,
    EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
    HFSS_LICENSE_GATE_SCHEMA,
    HfssV242LicenseGate,
    LicenseGateError,
    ProcessExecution,
    REQUIRED_FEATURES,
    STANDARD_V242_GRPC_LICENSE_BRANCH,
    TRANSPORT_EXCEPTION_AUTHORITY_SCHEMA,
    build_transport_exception_authority,
    license_report_runner_arguments,
    load_and_validate_transport_exception_authority,
    load_strict_json,
    validate_fresh_license_gate_report,
    write_license_gate_report,
    write_license_policy,
    write_transport_exception_authority,
)


MANIFEST_SHA = "1" * 64
RUNNER_SHA = "2" * 64
RUN_ID = "hfss-gate-test"
NOW = datetime(2026, 8, 20, 18, 0, tzinfo=timezone.utc)
LICENSE_SPEC = "1055@192.0.2.10"


def grpc_operation_scope(
    target_project_path: Path, *, operation_mode: str = "construction"
) -> dict[str, Any]:
    return {
        "operation_mode": operation_mode,
        "solve": False,
        "target_project_path": str(target_project_path.resolve(strict=False)),
        "requested_host": "127.0.0.1",
        "launch_argument_form": "host:port",
        "insecure_mode_forbidden": True,
        "all_owned_listeners_loopback_required": True,
    }


def com_construction_operation_scope(target_project_path: Path) -> dict[str, Any]:
    return {
        "operation_mode": "construction",
        "solve": False,
        "target_project_path": str(target_project_path.resolve(strict=False)),
        "requested_host": "",
        "launch_argument_form": "none",
        "insecure_mode_forbidden": True,
        "all_owned_listeners_loopback_required": True,
    }


def _job_policy() -> dict[str, Any]:
    return {
        "limit_flags": 8192,
        "kill_on_job_close": True,
        "breakaway_allowed": False,
        "silent_breakaway_allowed": False,
        "query_confirmed": True,
    }


def _job_evidence(**overrides: Any) -> dict[str, Any]:
    value = {
        "private_job_unnamed": True,
        "job_name_absent": True,
        "created_suspended": True,
        "inherited_handle_count": 3,
        "handle_list_applied": True,
        "extra_inheritable_handles_possible": False,
        "assigned_before_resume": True,
        "assignment_token_matches": True,
        "resumed_after_query": True,
        "pre_resume_active_pid_count": 1,
        "post_exit_active_pids": [],
        "policy_before_resume": _job_policy(),
        "policy_after_exit": _job_policy(),
        "process_close_verified": True,
        "job_close_verified": True,
        "job_termination_performed": False,
        "timed_out": False,
        "output_cap_exceeded": False,
        "shell_used": False,
        "global_process_action_used": False,
    }
    value.update(overrides)
    return value


def execution(
    stdout: str,
    *,
    returncode: int = 0,
    stderr: str = "",
    containment: dict[str, Any] | None = None,
    stdout_total_bytes: int | None = None,
    timed_out: bool = False,
) -> ProcessExecution:
    stdout_bytes = stdout.encode("utf-8")
    stderr_bytes = stderr.encode("utf-8")
    return ProcessExecution(
        returncode=returncode,
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        duration_seconds=0.25,
        timed_out=timed_out,
        stdout_total_bytes=(
            len(stdout_bytes)
            if stdout_total_bytes is None
            else stdout_total_bytes
        ),
        stderr_total_bytes=len(stderr_bytes),
        containment_evidence=(
            _job_evidence() if containment is None else containment
        ),
    )


def positive_executions() -> list[ProcessExecution]:
    return [
        execution("2024.2.0\nAnsys Release 2024 R2\n"),
        execution("electronics_desktop OUT\nfeature=electronics_desktop\n"),
        execution("elec_solve_hfss OUT\nfeature=elec_solve_hfss\n"),
    ]


class QueueRunner:
    def __init__(self, executions: list[ProcessExecution]) -> None:
        self.executions = list(executions)
        self.calls: list[tuple[str, ...]] = []

    def run(
        self,
        argv: tuple[str, ...],
        *,
        cwd: Path,
        timeout_seconds: float,
        environment: dict[str, str],
        max_log_bytes_per_stream: int,
        expected_executable_sha256: str,
    ) -> ProcessExecution:
        assert cwd.is_dir()
        assert timeout_seconds == 45.0
        assert max_log_bytes_per_stream == 1024 * 1024
        assert hashlib.sha256(Path(argv[0]).read_bytes()).hexdigest() == (
            expected_executable_sha256
        )
        assert isinstance(argv, tuple)
        assert environment["ANSYSLMD_LICENSE_FILE"] == LICENSE_SPEC
        self.calls.append(argv)
        return self.executions.pop(0)


@dataclass
class Fixture:
    gate: HfssV242LicenseGate
    runner: QueueRunner
    client: Path
    aedt: Path
    policy_path: Path
    policy_sha256: str
    inventories: list[list[dict[str, object]]]


def make_fixture(
    tmp_path: Path,
    *,
    executions: list[ProcessExecution] | None = None,
    inventories: list[list[dict[str, object]]] | None = None,
    license_spec: str = LICENSE_SPEC,
    aedt_version: str = "2024.2.5.0",
    approve_aedt_build: bool = True,
    require_private_job_evidence: bool = True,
    runner: QueueRunner | None = None,
    policy_id: str = AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID,
    com_capability_accepted: bool = False,
) -> Fixture:
    source = tmp_path / "source"
    client = (
        source
        / "ANSYS Inc"
        / "v242"
        / "licensingclient"
        / "winx64"
        / "ansysli_util.exe"
    )
    aedt = source / "AnsysEM" / "v242" / "Win64" / "ansysedt.exe"
    client.parent.mkdir(parents=True)
    aedt.parent.mkdir(parents=True)
    client.write_bytes(b"client")
    aedt.write_bytes(b"aedt")
    client_sha = hashlib.sha256(client.read_bytes()).hexdigest()
    aedt_sha = hashlib.sha256(aedt.read_bytes()).hexdigest()
    inventory_queue = inventories if inventories is not None else [[], []]

    def inventory(_: Path) -> list[dict[str, object]]:
        return inventory_queue.pop(0)

    selected_runner = runner or QueueRunner(
        positive_executions() if executions is None else executions
    )
    policy_path = source / "hfss-license-policy.yaml"
    policy = write_license_policy(
        policy_path,
        policy_id=policy_id,
        client_path=str(client.resolve()),
        client_file_version="2024.2.0.0",
        client_sha256=client_sha,
        aedt_path=str(aedt.resolve()),
        aedt_file_version=aedt_version,
        aedt_sha256=aedt_sha,
    )
    gate = HfssV242LicenseGate(
        process_runner=selected_runner,
        environment={
            "ANSYSLMD_LICENSE_FILE": license_spec,
            "SYSTEMROOT": r"C:\Windows",
        },
        client_path=client,
        aedt_path=aedt,
        process_inventory=inventory,
        file_version_reader=lambda path: (
            "2024.2.0.0" if path.name == "ansysli_util.exe" else aedt_version
        ),
        verified_aedt_builds=(
            {aedt_sha: {"file_version": aedt_version}}
            if approve_aedt_build
            else {}
        ),
        clock=lambda: NOW,
        enforce_canonical_paths=False,
        require_private_job_evidence=require_private_job_evidence,
        com_capability_accepted=com_capability_accepted,
    )
    return Fixture(
        gate=gate,
        runner=selected_runner,
        client=client,
        aedt=aedt,
        policy_path=policy_path,
        policy_sha256=policy["sha256"],
        inventories=inventory_queue,
    )


def run_standard(fixture: Fixture) -> dict[str, Any]:
    return fixture.gate.check(
        run_id=RUN_ID,
        input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        work_dir=fixture.policy_path.parent,
        license_policy_path=fixture.policy_path,
        expected_license_policy_sha256=fixture.policy_sha256,
    )


def validate_standard(report: dict[str, Any], policy_sha: str, *, now=NOW) -> None:
    validate_fresh_license_gate_report(
        report,
        run_id=RUN_ID,
        input_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        transport_policy_id=AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID,
        license_policy_sha256=policy_sha,
        transport_exception_authority_sha256="",
        now=now,
    )


def test_injected_standard_positive_report_is_exact_bound_fresh_and_redacted(
    tmp_path: Path,
) -> None:
    fixture = make_fixture(tmp_path)
    report = run_standard(fixture)

    assert report["schema"] == HFSS_LICENSE_GATE_SCHEMA
    assert report["success"] is True
    assert report["license_branch"] == STANDARD_V242_GRPC_LICENSE_BRANCH
    assert report["transport_exception_authority_sha256"] == ""
    assert report["license_policy_sha256"] == fixture.policy_sha256
    assert report["baseline_client_processes"] == []
    assert report["post_probe_client_processes"] == []
    assert report["client_release_verified"] is True
    assert [item["feature"] for item in report["checkouts"]] == list(
        REQUIRED_FEATURES
    )
    assert len(fixture.runner.calls) == 3
    assert fixture.runner.calls[0][-2:] == ("-version", "short")
    assert LICENSE_SPEC not in json.dumps(report)
    assert all(
        item["private_job_verified"] is True
        for item in fixture.gate.native_execution_evidence
    )
    validate_standard(report, fixture.policy_sha256)


def test_external_standard_allowlist_is_empty_by_default() -> None:
    assert gate_module.LOOPBACK_VERIFIED_AEDT_EXECUTABLES == {}


def test_license_client_inventory_uses_toolhelp_then_enriches_only_name_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psutil

    canonical = tmp_path / "ansysli_util.exe"
    canonical.write_bytes(b"canonical-client")
    foreign = tmp_path / "foreign" / "ansysli_util.exe"
    foreign.parent.mkdir()
    foreign.write_bytes(b"foreign-client")
    rows = (
        {"process_id": 11, "parent_process_id": 1, "name": "System"},
        {
            "process_id": 22,
            "parent_process_id": 7,
            "name": "ANSYSLI_UTIL.EXE",
        },
        {"process_id": 33, "parent_process_id": 8, "name": "other.exe"},
        {
            "process_id": 44,
            "parent_process_id": 9,
            "name": "ansysli_util.exe",
        },
    )
    monkeypatch.setattr(gate_module, "_toolhelp_process_name_rows", lambda: rows)
    process_calls: list[int] = []

    class FakeProcess:
        def __init__(self, process_id: int) -> None:
            process_calls.append(process_id)
            self.pid = process_id

        def name(self) -> str:
            return "ansysli_util.exe"

        def ppid(self) -> int:
            return {22: 7, 44: 9}[self.pid]

        def exe(self) -> str:
            return str({22: canonical, 44: foreign}[self.pid])

        def cmdline(self) -> list[str]:
            return [self.exe(), "-version", "short"]

        def create_time(self) -> float:
            return {22: 123.5, 44: 124.5}[self.pid]

    monkeypatch.setattr(psutil, "Process", FakeProcess)
    inventory = gate_module.canonical_license_client_processes(canonical)

    assert process_calls == [22, 44]
    assert inventory == (
        {
            "process_id": 22,
            "parent_process_id": 7,
            "creation_time": 123.5,
            "executable_sha256": hashlib.sha256(
                canonical.read_bytes()
            ).hexdigest(),
            "command_line_sha256": hashlib.sha256(
                "\0".join(
                    [str(canonical.resolve()), "-version", "short"]
                ).encode("utf-8")
            ).hexdigest(),
            "identity_readable": True,
        },
    )


def test_license_client_inventory_fails_closed_on_matching_pid_identity_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psutil

    canonical = tmp_path / "ansysli_util.exe"
    canonical.write_bytes(b"canonical-client")
    monkeypatch.setattr(
        gate_module,
        "_toolhelp_process_name_rows",
        lambda: (
            {
                "process_id": 22,
                "parent_process_id": 7,
                "name": "ansysli_util.exe",
            },
        ),
    )

    def missing_process(process_id: int) -> Any:
        raise psutil.NoSuchProcess(process_id)

    monkeypatch.setattr(psutil, "Process", missing_process)
    with pytest.raises(
        LicenseGateError,
        match="complete identity for matching ansysli_util.exe PID 22",
    ):
        gate_module.canonical_license_client_processes(canonical)


@pytest.mark.parametrize(
    ("version", "allowlisted", "expected_success"),
    [("2024.2.0.1", True, True), ("2024.2.5.0", False, False)],
)
def test_standard_branch_requires_explicit_test_allowlist_and_rejects_unknown_hashes(
    tmp_path: Path, version: str, allowlisted: bool, expected_success: bool
) -> None:
    fixture = make_fixture(
        tmp_path, aedt_version=version, approve_aedt_build=allowlisted
    )
    report = run_standard(fixture)
    assert report["success"] is expected_success
    if expected_success:
        assert report["license_checkout_performed"] is True
        assert len(fixture.runner.calls) == 3
    else:
        assert report["reason"] == "aedt_transport_build_not_approved"
        assert report["license_checkout_performed"] is False
        assert fixture.runner.calls == []


def test_checkout_failure_text_overrides_positive_tokens(tmp_path: Path) -> None:
    fixture = make_fixture(
        tmp_path,
        executions=[
            positive_executions()[0],
            execution(
                "electronics_desktop OUT\nfeature=electronics_desktop\n"
                "checkout failed: feature not available\n"
            ),
        ],
    )
    report = run_standard(fixture)
    assert report["success"] is False
    assert report["checkouts"][0]["reason"] == "ansysli_checkout_error_output"
    assert report["checkouts"][0]["ready"] is False
    assert len(fixture.runner.calls) == 2


def test_existing_and_lingering_clients_fail_closed(tmp_path: Path) -> None:
    existing = [{"process_id": 101, "identity_readable": True}]
    fixture = make_fixture(tmp_path / "pre", inventories=[existing])
    pre = run_standard(fixture)
    assert pre["success"] is False
    assert pre["reason"] == "preexisting_license_client_process"
    assert fixture.runner.calls == []

    lingering = [{"process_id": 202, "identity_readable": True}]
    fixture = make_fixture(tmp_path / "post", inventories=[[], lingering])
    post = run_standard(fixture)
    assert post["success"] is False
    assert post["reason"] == "license_client_release_unverified"
    assert post["client_release_verified"] is False


@pytest.mark.parametrize(
    "bad_evidence",
    [
        {},
        _job_evidence(private_job_unnamed=False),
        _job_evidence(job_name_absent=False),
        _job_evidence(inherited_handle_count=4),
        _job_evidence(inherited_handle_count=3.0),
        _job_evidence(handle_list_applied=False),
        _job_evidence(extra_inheritable_handles_possible=True),
        _job_evidence(assignment_token_matches=False),
        _job_evidence(pre_resume_active_pid_count=1.0),
        _job_evidence(assigned_before_resume=False),
        _job_evidence(post_exit_active_pids=[123]),
        _job_evidence(
            policy_after_exit={**_job_policy(), "breakaway_allowed": True}
        ),
        _job_evidence(job_close_verified=False),
    ],
)
def test_private_job_evidence_is_mandatory(
    tmp_path: Path, bad_evidence: dict[str, Any]
) -> None:
    executions = positive_executions()
    executions[0] = execution(
        "2024.2.0\nAnsys Release 2024 R2\n", containment=bad_evidence
    )
    fixture = make_fixture(tmp_path, executions=executions)
    report = run_standard(fixture)
    assert report["success"] is False
    assert report["reason"] == "invalid_gate_configuration"
    assert report["license_checkout_performed"] is False


def test_output_cap_timeout_and_mutated_binary_fail_closed(tmp_path: Path) -> None:
    oversized = execution(
        "2024.2.0\nAnsys Release 2024 R2\n", stdout_total_bytes=2_000_000
    )
    report = run_standard(make_fixture(tmp_path / "cap", executions=[oversized]))
    assert report["success"] is False

    timed = execution("", timed_out=True)
    report = run_standard(make_fixture(tmp_path / "timeout", executions=[timed]))
    assert report["success"] is False

    class MutatingRunner(QueueRunner):
        def run(self, argv: tuple[str, ...], **kwargs: Any) -> ProcessExecution:
            result = super().run(argv, **kwargs)
            if len(self.calls) == 1:
                Path(argv[0]).write_bytes(b"mutated")
            return result

    runner = MutatingRunner(positive_executions())
    fixture = make_fixture(tmp_path / "mutation", runner=runner)
    report = run_standard(fixture)
    assert report["success"] is False
    assert len(runner.calls) == 1


def test_unsafe_or_exception_leaked_license_spec_is_never_retained(
    tmp_path: Path,
) -> None:
    unsafe = "1055@192.0.2.10 & whoami"
    fixture = make_fixture(tmp_path / "unsafe", license_spec=unsafe)
    report = run_standard(fixture)
    assert report["success"] is False
    assert unsafe not in json.dumps(report)
    assert fixture.runner.calls == []

    secret = LICENSE_SPEC

    class FailingRunner(QueueRunner):
        def run(self, *args: Any, **kwargs: Any) -> ProcessExecution:
            raise RuntimeError(f"native failure echoed {secret}")

    fixture = make_fixture(
        tmp_path / "exception", runner=FailingRunner([])
    )
    report = run_standard(fixture)
    assert report["success"] is False
    assert secret not in json.dumps(report)


def _patch_exact_base(monkeypatch: pytest.MonkeyPatch, fixture: Fixture) -> str:
    aedt_sha = hashlib.sha256(fixture.aedt.read_bytes()).hexdigest()
    monkeypatch.setattr(gate_module, "EXACT_BASE_AEDT_SHA256", aedt_sha)
    monkeypatch.setattr(
        gate_module, "CANONICAL_AEDT_EXECUTABLE", fixture.aedt.resolve()
    )
    return aedt_sha


def _base_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    policy_id: str,
    com_capability_accepted: bool = False,
) -> tuple[Fixture, Path, str]:
    fixture = make_fixture(
        tmp_path,
        aedt_version="2024.2.0.1",
        approve_aedt_build=False,
        policy_id=policy_id,
        com_capability_accepted=com_capability_accepted,
    )
    aedt_sha = _patch_exact_base(monkeypatch, fixture)
    authority_path = fixture.policy_path.parent / "exception-authority.yaml"
    authority = write_transport_exception_authority(
        authority_path,
        authority_id="owner-explicit-canary",
        policy_id=policy_id,
        run_id=RUN_ID,
        bound_input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        aedt_path=str(fixture.aedt.resolve()),
        aedt_file_version="2024.2.0.1",
        aedt_sha256=aedt_sha,
        operation_scope=(
            grpc_operation_scope(
                fixture.policy_path.parent / "PolarSRRFlowForm.aedt"
            )
            if policy_id == EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID
            else com_construction_operation_scope(
                fixture.policy_path.parent / "PolarSRRFlowForm.aedt"
            )
        ),
        issued_at_utc=NOW,
        ttl_seconds=600,
    )
    return fixture, authority_path, authority["sha256"]


@pytest.mark.parametrize(
    ("policy_id", "expected_branch", "com_capability"),
    [
        (
            EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
            EXACT_BASE_GRPC_LICENSE_BRANCH,
            False,
        ),
        (
            EXACT_LOCAL_BASE_COM_EXCEPTION_POLICY_ID,
            EXACT_BASE_COM_LICENSE_BRANCH,
            True,
        ),
    ],
)
def test_exact_base_exception_branches_are_explicit_and_cross_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy_id: str,
    expected_branch: str,
    com_capability: bool,
) -> None:
    fixture, authority_path, authority_sha = _base_fixture(
        tmp_path,
        monkeypatch,
        policy_id=policy_id,
        com_capability_accepted=com_capability,
    )
    report = fixture.gate.check(
        run_id=RUN_ID,
        input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        work_dir=fixture.policy_path.parent,
        transport_policy_id=policy_id,
        transport_exception_authority_path=authority_path,
        license_policy_path=fixture.policy_path,
        expected_license_policy_sha256=fixture.policy_sha256,
    )
    assert report["success"] is True
    assert report["license_branch"] == expected_branch
    assert report["standard_production_compliant"] is False
    assert report["transport_exception_authority_sha256"] == authority_sha
    validate_fresh_license_gate_report(
        report,
        run_id=RUN_ID,
        input_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        transport_policy_id=policy_id,
        license_policy_sha256=fixture.policy_sha256,
        transport_exception_authority_sha256=authority_sha,
        now=NOW,
    )


def test_standard_forbids_authority_and_exception_requires_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    standard = make_fixture(tmp_path / "standard")
    dummy = standard.policy_path.parent / "dummy.json"
    dummy.write_text("{}", encoding="utf-8")
    report = standard.gate.check(
        run_id=RUN_ID,
        input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        work_dir=standard.policy_path.parent,
        transport_exception_authority_path=dummy,
        license_policy_path=standard.policy_path,
        expected_license_policy_sha256=standard.policy_sha256,
    )
    assert report["success"] is False
    assert standard.runner.calls == []

    fixture = make_fixture(
        tmp_path / "exception",
        aedt_version="2024.2.0.1",
        policy_id=EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
    )
    _patch_exact_base(monkeypatch, fixture)
    report = fixture.gate.check(
        run_id=RUN_ID,
        input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        work_dir=fixture.policy_path.parent,
        transport_policy_id=EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
        license_policy_path=fixture.policy_path,
        expected_license_policy_sha256=fixture.policy_sha256,
    )
    assert report["success"] is False
    assert fixture.runner.calls == []


def test_authority_create_once_scope_ttl_future_stale_and_binding_negatives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = make_fixture(
        tmp_path,
        aedt_version="2024.2.0.1",
        policy_id=EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
    )
    aedt_sha = _patch_exact_base(monkeypatch, fixture)
    kwargs = {
        "authority_id": "one-case",
        "policy_id": EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
        "run_id": RUN_ID,
        "bound_input_manifest_sha256": MANIFEST_SHA,
        "runner_sha256": RUNNER_SHA,
        "aedt_path": str(fixture.aedt.resolve()),
        "aedt_file_version": "2024.2.0.1",
        "aedt_sha256": aedt_sha,
        "operation_scope": grpc_operation_scope(
            fixture.policy_path.parent / "PolarSRRFlowForm.aedt"
        ),
        "issued_at_utc": NOW,
        "ttl_seconds": 600,
    }
    path = fixture.policy_path.parent / "authority.yaml"
    written = write_transport_exception_authority(path, **kwargs)
    assert path.exists()
    assert not bool(path.stat().st_mode & stat.S_IWUSR)
    with pytest.raises(LicenseGateError, match="already exists"):
        write_transport_exception_authority(path, **kwargs)

    accepted = load_and_validate_transport_exception_authority(
        path,
        policy_id=kwargs["policy_id"],
        run_id=RUN_ID,
        bound_input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        aedt_path=kwargs["aedt_path"],
        aedt_file_version=kwargs["aedt_file_version"],
        aedt_sha256=aedt_sha,
        expected_operation_scope=kwargs["operation_scope"],
        now=NOW,
    )
    assert accepted["sha256"] == written["sha256"]
    with pytest.raises(LicenseGateError, match="run binding"):
        load_and_validate_transport_exception_authority(
            path,
            policy_id=kwargs["policy_id"],
            run_id="different",
            bound_input_manifest_sha256=MANIFEST_SHA,
            runner_sha256=RUNNER_SHA,
            aedt_path=kwargs["aedt_path"],
            aedt_file_version=kwargs["aedt_file_version"],
            aedt_sha256=aedt_sha,
            now=NOW,
        )
    with pytest.raises(LicenseGateError, match="expired"):
        load_and_validate_transport_exception_authority(
            path,
            policy_id=kwargs["policy_id"],
            run_id=RUN_ID,
            bound_input_manifest_sha256=MANIFEST_SHA,
            runner_sha256=RUNNER_SHA,
            aedt_path=kwargs["aedt_path"],
            aedt_file_version=kwargs["aedt_file_version"],
            aedt_sha256=aedt_sha,
            now=NOW + timedelta(seconds=600),
        )
    with pytest.raises(LicenseGateError, match="between 1 and 600"):
        build_transport_exception_authority(**{**kwargs, "ttl_seconds": 601})
    future = build_transport_exception_authority(
        **{**kwargs, "issued_at_utc": NOW + timedelta(seconds=6)}
    )
    future_path = fixture.policy_path.parent / "future.yaml"
    future_path.write_text(yaml_io.dumps(future), encoding="utf-8")
    with pytest.raises(LicenseGateError, match="future-dated"):
        load_and_validate_transport_exception_authority(
            future_path,
            policy_id=kwargs["policy_id"],
            run_id=RUN_ID,
            bound_input_manifest_sha256=MANIFEST_SHA,
            runner_sha256=RUNNER_SHA,
            aedt_path=kwargs["aedt_path"],
            aedt_file_version=kwargs["aedt_file_version"],
            aedt_sha256=aedt_sha,
            now=NOW,
        )


@pytest.mark.parametrize(
    "payload",
    [
        b'{"schema":"x","schema":"y"}',
        b'{"value":NaN}',
        b'{"value":Infinity}',
        b'[]',
        b'\xff',
    ],
)
def test_strict_json_rejects_duplicates_nonfinite_and_nonobjects(
    tmp_path: Path, payload: bytes
) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(payload)
    with pytest.raises(LicenseGateError):
        load_strict_json(path, "fixture")


def test_policy_exact_hash_identity_and_mutation_negatives(tmp_path: Path) -> None:
    fixture = make_fixture(tmp_path / "hash")
    report = fixture.gate.check(
        run_id=RUN_ID,
        input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        work_dir=fixture.policy_path.parent,
        license_policy_path=fixture.policy_path,
        expected_license_policy_sha256="f" * 64,
    )
    assert report["success"] is False
    assert fixture.runner.calls == []

    fixture = make_fixture(tmp_path / "content")
    fixture.policy_path.chmod(fixture.policy_path.stat().st_mode | stat.S_IWUSR)
    policy = yaml_io.loads(fixture.policy_path.read_text(encoding="utf-8"))
    policy["transport"] = "dotnet_com_local_process"
    fixture.policy_path.write_text(yaml_io.dumps(policy), encoding="utf-8")
    report = run_standard(fixture)
    assert report["success"] is False
    assert fixture.runner.calls == []


def test_validator_rejects_all_material_cross_branch_and_freshness_drift(
    tmp_path: Path,
) -> None:
    fixture = make_fixture(tmp_path)
    report = run_standard(fixture)
    validate_standard(report, fixture.policy_sha256)

    mutations = []
    extra = deepcopy(report)
    extra["raw_report_sha256"] = "f" * 64
    mutations.append(extra)
    branch = deepcopy(report)
    branch["license_branch"] = EXACT_BASE_GRPC_LICENSE_BRANCH
    mutations.append(branch)
    policy = deepcopy(report)
    policy["license_policy_sha256"] = "f" * 64
    mutations.append(policy)
    binary = deepcopy(report)
    binary["binary_identity"]["aedt_sha256"] = "f" * 64
    mutations.append(binary)
    feature = deepcopy(report)
    feature["checkouts"][0]["ready"] = False
    mutations.append(feature)
    process = deepcopy(report)
    process["post_probe_client_processes"] = [{"process_id": 1}]
    mutations.append(process)
    for mutated in mutations:
        with pytest.raises((ValueError, LicenseGateError)):
            validate_standard(mutated, fixture.policy_sha256)

    with pytest.raises(ValueError, match="expired"):
        validate_standard(
            report,
            fixture.policy_sha256,
            now=NOW + timedelta(seconds=120),
        )
    future = deepcopy(report)
    future["completed_at_utc"] = (NOW + timedelta(seconds=6)).isoformat()
    future["launch_before_utc"] = (NOW + timedelta(seconds=126)).isoformat()
    with pytest.raises(ValueError, match="future"):
        validate_standard(future, fixture.policy_sha256)


def test_positive_report_is_create_once_raw_hashed_and_cli_bound(
    tmp_path: Path,
) -> None:
    fixture = make_fixture(tmp_path)
    report = run_standard(fixture)
    path = tmp_path / "evidence" / "license-report.yaml"
    path.parent.mkdir()
    retained = write_license_gate_report(
        path,
        report,
        run_id=RUN_ID,
        input_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        transport_policy_id=AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID,
        license_policy_sha256=fixture.policy_sha256,
        transport_exception_authority_sha256="",
        now=NOW,
    )
    assert retained["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "raw_report_sha256" not in yaml_io.loads(path.read_text(encoding="utf-8"))
    assert retained["runner_arguments"] == license_report_runner_arguments(
        path, expected_sha256=retained["sha256"]
    )
    with pytest.raises(LicenseGateError, match="already exists"):
        write_license_gate_report(
            path,
            report,
            run_id=RUN_ID,
            input_sha256=MANIFEST_SHA,
            runner_sha256=RUNNER_SHA,
            transport_policy_id=AEDT_TRANSPORT_COMPATIBILITY_POLICY_ID,
            license_policy_sha256=fixture.policy_sha256,
            transport_exception_authority_sha256="",
            now=NOW,
        )
    with pytest.raises(LicenseGateError, match="SHA-256 mismatch"):
        license_report_runner_arguments(path, expected_sha256="f" * 64)


def test_authority_schema_has_exact_one_case_nonreusable_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = make_fixture(
        tmp_path,
        aedt_version="2024.2.0.1",
        policy_id=EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
    )
    aedt_sha = _patch_exact_base(monkeypatch, fixture)
    document = build_transport_exception_authority(
        authority_id="schema-contract",
        policy_id=EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
        run_id=RUN_ID,
        bound_input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        aedt_path=str(fixture.aedt.resolve()),
        aedt_file_version="2024.2.0.1",
        aedt_sha256=aedt_sha,
        operation_scope=grpc_operation_scope(
            fixture.policy_path.parent / "PolarSRRFlowForm.aedt"
        ),
        issued_at_utc=NOW,
    )
    assert document["schema"] == TRANSPORT_EXCEPTION_AUTHORITY_SCHEMA
    assert document["scope"] == {
        "case_count": 1,
        "reusable": False,
        "standard_production_compliant": False,
    }
    assert set(document["run_binding"]) == {
        "run_id",
        "bound_input_manifest_sha256",
        "runner_sha256",
    }
    assert document["operation_scope"] == grpc_operation_scope(
        fixture.policy_path.parent / "PolarSRRFlowForm.aedt"
    )


def test_authority_operation_scope_rejects_cross_mode_path_and_transport_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = make_fixture(
        tmp_path,
        aedt_version="2024.2.0.1",
        policy_id=EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
    )
    aedt_sha = _patch_exact_base(monkeypatch, fixture)
    project = fixture.policy_path.parent / "PolarSRRFlowForm.aedt"
    authority = build_transport_exception_authority(
        authority_id="operation-scope-contract",
        policy_id=EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
        run_id=RUN_ID,
        bound_input_manifest_sha256=MANIFEST_SHA,
        runner_sha256=RUNNER_SHA,
        aedt_path=str(fixture.aedt.resolve()),
        aedt_file_version="2024.2.0.1",
        aedt_sha256=aedt_sha,
        operation_scope=grpc_operation_scope(project, operation_mode="grpc_canary"),
        issued_at_utc=NOW,
    )
    validation_kwargs = {
        "expected_sha256": hashlib.sha256(
            gate_module._canonical_json_bytes(authority)
        ).hexdigest(),
        "policy_id": EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,
        "run_id": RUN_ID,
        "bound_input_manifest_sha256": MANIFEST_SHA,
        "runner_sha256": RUNNER_SHA,
        "aedt_path": str(fixture.aedt.resolve()),
        "aedt_file_version": "2024.2.0.1",
        "aedt_sha256": aedt_sha,
        "now": NOW,
    }
    accepted = gate_module.validate_transport_exception_authority(
        authority,
        expected_operation_scope=grpc_operation_scope(
            project, operation_mode="grpc_canary"
        ),
        **validation_kwargs,
    )
    assert accepted["operation_scope"]["operation_mode"] == "grpc_canary"

    with pytest.raises(LicenseGateError, match="operation scope mismatch"):
        gate_module.validate_transport_exception_authority(
            authority,
            expected_operation_scope=grpc_operation_scope(
                project, operation_mode="construction"
            ),
            **validation_kwargs,
        )
    with pytest.raises(LicenseGateError, match="operation scope mismatch"):
        gate_module.validate_transport_exception_authority(
            authority,
            expected_operation_scope=grpc_operation_scope(
                fixture.policy_path.parent / "Different.aedt",
                operation_mode="grpc_canary",
            ),
            **validation_kwargs,
        )
    for key, bad_value in (
        ("solve", True),
        ("requested_host", "0.0.0.0"),
        ("launch_argument_form", "host:port:InsecureMode"),
        ("insecure_mode_forbidden", False),
        ("all_owned_listeners_loopback_required", False),
    ):
        mutated = deepcopy(authority)
        mutated["operation_scope"][key] = bad_value
        with pytest.raises(LicenseGateError):
            gate_module.validate_transport_exception_authority(
                mutated,
                expected_operation_scope=grpc_operation_scope(
                    project, operation_mode="grpc_canary"
                ),
                **validation_kwargs,
            )
