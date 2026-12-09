"""No-launch evidence-only preservation of explicitly declared owned peers."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import data_protocol
from simulation.test_hfss_model_preparation_import_diagnostic import support, staging_fixture


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data_protocol.dumps(value), encoding="utf-8")


class FakeProcesses:
    class NoSuchProcess(Exception):pass
    def __init__(self, identities): self.identities, self.calls = dict(identities), []
    def pid_exists(self, pid):
        self.calls.append(("pid_exists", pid))
        return pid in self.identities
    def Process(self, pid):
        self.calls.append(("Process", pid))
        if pid not in self.identities: raise self.NoSuchProcess("fake process disappeared")
        created, executable = self.identities[pid]
        def forbidden(*args, **kwargs): raise AssertionError("Peer validation must never control a process")
        return SimpleNamespace(create_time=lambda: created, exe=lambda: executable,
                               terminate=forbidden, kill=forbidden, send_signal=forbidden)


@pytest.fixture
def peer():
    scratch = Path(__file__).parents[2] / "tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-coordinated-peer-", dir=scratch) as folder:
        root = Path(folder)
        session = {"pid": 321, "runner_pid": 654, "port": 50052, "creation_time": 12.5,
                   "executable": str(worker.AEDT_EXE), "version": "2024.2"}
        record = {"run_root": str(root), "session": deepcopy(session)}
        report = {"schema": "metaclaw.hfss_model_preparation_run/1", "session": deepcopy(session),
                  "status": "partial_failed", "accepted": False, "finished_at": "2026-11-01T12:34:56.789+00:00",
                  "cleanup": {"accepted": True, "api_returned_true": True, "owned_process_exited": True,
                              "baseline_untouched": True, "forced_termination": False},
                  "analyze_calls": 0, "native_call_trace": {"boundary": "PyAEDT1.0.1.AedtObjWrapper.__Invoke__",
                      "analyze_calls": 0, "blocked_analysis_attempts": [], "native_method_counts": {"GetName": 4, "QuitApplication": 1}}}
        write(root / "lease.yaml", session)
        write(root / "prep-report.yaml", report)
        baseline = {session["pid"]: {"creation_time": session["creation_time"], "executable": session["executable"]}}
        yield SimpleNamespace(root=root, session=session, record=record, report=report, baseline=baseline)


def test_alive_baseline_stays_intact_without_terminal_or_peer_permissions(peer):
    processes = FakeProcesses({321: (12.5, str(worker.AEDT_EXE))})
    before = deepcopy(peer.baseline)
    result = worker.check_baseline_preservation(processes, peer.baseline)
    assert result == {"baseline_untouched": True, "baseline_preservation_failures": [], "coordinated_peer_releases": []}
    assert peer.baseline == before


def test_declared_normally_released_peer_is_distinct_from_external_interference(peer):
    before = deepcopy(peer.record)
    result = worker.check_baseline_preservation(FakeProcesses({}), peer.baseline, [peer.record])
    assert result["baseline_untouched"] is True and result["baseline_preservation_failures"] == []
    assert result["coordinated_peer_releases"][0]["pid"] == 321
    assert result["coordinated_peer_releases"][0]["release_verified"] is True
    assert peer.record == before
    # A failed model preparation can still release its owned Desktop normally;
    # this does not upgrade the failed native or scientific result.
    assert peer.report["accepted"] is False and peer.report["status"] == "partial_failed"


def test_exited_undeclared_baseline_never_borrows_a_nearby_peer_report(peer):
    result = worker.check_baseline_preservation(FakeProcesses({}), peer.baseline)
    assert result["baseline_untouched"] is False
    assert "without_declared_peer" in result["baseline_preservation_failures"][0]["reason"]


@pytest.mark.parametrize("mismatch", ["pid_reuse", "executable_changed"])
def test_reused_pid_can_preserve_original_declared_peer_with_exact_terminal_normal_release(peer, mismatch):
    identity = (13.5, str(worker.AEDT_EXE)) if mismatch == "pid_reuse" else (12.5, "C:/Program Files/AnsysEM/v252/Win64/ansysedt.exe")
    result = worker.check_baseline_preservation(FakeProcesses({321: identity}), peer.baseline, [peer.record])
    assert result["baseline_untouched"] is True and result["baseline_preservation_failures"]==[]
    release=result["coordinated_peer_releases"][0]
    assert release["pid_reuse_observed"] and release["original_identity_absent"]
    assert release["current_pid_identity"]=={"pid":321,"creation_time":identity[0],"executable":identity[1]}
    assert release["session"]==peer.session and release["process_control_authority_granted"] is False


@pytest.mark.parametrize("identity",[(13.5,str(worker.AEDT_EXE)),(12.5,"C:/other/python.exe")])
def test_foreign_reused_baseline_pid_still_fails_without_declared_matching_peer(peer,identity):
    result=worker.check_baseline_preservation(FakeProcesses({321:identity}),peer.baseline)
    assert not result["baseline_untouched"] and result["coordinated_peer_releases"]==[]
    assert "identity_changed_without_declared_peer" in result["baseline_preservation_failures"][0]["reason"]


def test_declared_peer_release_handles_exit_between_presence_and_identity_query(peer):
    processes=FakeProcesses({})
    processes.pid_exists=lambda pid:True
    result=worker.check_baseline_preservation(processes,peer.baseline,[peer.record])
    assert result["baseline_untouched"]
    assert result["coordinated_peer_releases"][0]["current_pid_identity"] is None
    assert result["coordinated_peer_releases"][0]["pid_reuse_observed"] is False


def test_identity_access_failure_cannot_be_reinterpreted_as_a_released_peer(peer):
    processes=FakeProcesses({321:(12.5,str(worker.AEDT_EXE))})
    def denied(pid):raise PermissionError("identity unavailable")
    processes.Process=denied
    result=worker.check_baseline_preservation(processes,peer.baseline,[peer.record])
    assert not result["baseline_untouched"] and result["coordinated_peer_releases"]==[]


@pytest.mark.parametrize("reused",[False,True])
@pytest.mark.parametrize("failure", ["wrong_schema", "no_terminal", "wrong_session_pid", "wrong_session_port", "wrong_session_creation",
    "wrong_session_executable", "api_not_true", "not_exited", "baseline_not_preserved", "cleanup_not_accepted",
    "forced", "missing_force_flag", "no_trace", "wrong_trace_boundary", "analyze", "solve", "mesh", "blocked_attempt",
    "negative_count", "boolean_count", "boolean_analyze_count"])
def test_missing_or_changed_peer_release_proof_remains_a_preservation_failure(peer, failure,reused):
    report = deepcopy(peer.report)
    if failure == "wrong_schema": report["schema"] = "foreign-run/1"
    elif failure == "no_terminal": report.pop("finished_at")
    elif failure == "wrong_session_pid": report["session"]["pid"] = 322
    elif failure == "wrong_session_port": report["session"]["port"] = 50053
    elif failure == "wrong_session_creation": report["session"]["creation_time"] = 13.5
    elif failure == "wrong_session_executable": report["session"]["executable"] = "C:/wrong/ansysedt.exe"
    elif failure == "api_not_true": report["cleanup"]["api_returned_true"] = False
    elif failure == "not_exited": report["cleanup"]["owned_process_exited"] = False
    elif failure == "baseline_not_preserved": report["cleanup"]["baseline_untouched"] = False
    elif failure == "cleanup_not_accepted": report["cleanup"]["accepted"] = False
    elif failure == "forced": report["cleanup"]["forced_termination"] = True
    elif failure == "missing_force_flag": report["cleanup"].pop("forced_termination")
    elif failure == "no_trace": report.pop("native_call_trace")
    elif failure == "wrong_trace_boundary": report["native_call_trace"]["boundary"] = "unknown"
    elif failure in {"analyze", "solve", "mesh"}:
        report["native_call_trace"]["native_method_counts"][{"analyze": "AnalyzeAll", "solve": "SolveSetup", "mesh": "GenerateMesh"}[failure]] = 1
    elif failure == "blocked_attempt": report["native_call_trace"]["blocked_analysis_attempts"] = [{"method": "AnalyzeAll"}]
    elif failure == "negative_count": report["native_call_trace"]["native_method_counts"]["GetName"] = -1
    elif failure == "boolean_count": report["native_call_trace"]["native_method_counts"]["GetName"] = True
    elif failure == "boolean_analyze_count": report["analyze_calls"] = False
    write(peer.root / "prep-report.yaml", report)
    processes=FakeProcesses({321:(13.5,"C:/other/python.exe")} if reused else {})
    result = worker.check_baseline_preservation(processes, peer.baseline, [peer.record])
    assert result["baseline_untouched"] is False and result["coordinated_peer_releases"] == []


def test_missing_peer_terminal_report_does_not_imply_normal_exit(peer):
    peer.record["run_root"] = str(peer.root / "empty")
    Path(peer.record["run_root"]).mkdir()
    result = worker.check_baseline_preservation(FakeProcesses({}), peer.baseline, [peer.record])
    assert result["baseline_untouched"] is False and result["coordinated_peer_releases"] == []


def test_frozen_peer_identity_must_match_the_captured_baseline(peer):
    peer.record["session"]["creation_time"] = 13.5
    result = worker.check_baseline_preservation(FakeProcesses({}), peer.baseline, [peer.record])
    assert result["baseline_untouched"] is False
    assert "differs_from_baseline" in result["baseline_preservation_failures"][0]["reason"]


@pytest.mark.parametrize("invalid", ["extra_control_field", "relative_root", "missing_root", "zero_pid", "bool_pid",
                                    "zero_runner", "zero_port", "nan_creation", "infinite_creation", "bool_creation",
                                    "wrong_version", "wrong_executable"])
def test_invalid_declared_peer_identity_is_rejected_before_process_access(peer, invalid):
    record = deepcopy(peer.record)
    if invalid == "extra_control_field": record["may_kill"] = True
    elif invalid == "relative_root": record["run_root"] = "relative-peer"
    elif invalid == "missing_root": record["run_root"] = str(peer.root / "missing")
    elif invalid == "zero_pid": record["session"]["pid"] = 0
    elif invalid == "bool_pid": record["session"]["pid"] = True
    elif invalid == "zero_runner": record["session"]["runner_pid"] = 0
    elif invalid == "zero_port": record["session"]["port"] = 0
    elif invalid == "nan_creation": record["session"]["creation_time"] = float("nan")
    elif invalid == "infinite_creation": record["session"]["creation_time"] = float("inf")
    elif invalid == "bool_creation": record["session"]["creation_time"] = True
    elif invalid == "wrong_version": record["session"]["version"] = "2025.2"
    elif invalid == "wrong_executable": record["session"]["executable"] = "C:/Program Files/AnsysEM/v252/Win64/ansysedt.exe"
    with pytest.raises(Exception): worker.validate_coordinated_peer(record)


def test_duplicate_declared_peer_pid_is_rejected(peer):
    with pytest.raises(RuntimeError, match="Duplicate"):
        worker.check_baseline_preservation(FakeProcesses({}), peer.baseline, [peer.record, deepcopy(peer.record)])


def test_cli_staging_freezes_only_explicit_peer_lease_without_mutating_it(support):
    state = support
    compilation, modules, _, _ = staging_fixture(state)
    peer_root = state.root / "owned-peer"
    lease = {"pid": 321, "runner_pid": 654, "port": 50052, "creation_time": 12.5,
             "executable": str(worker.AEDT_EXE), "version": "2024.2"}
    write(peer_root / "lease.yaml", lease)
    before = (peer_root / "lease.yaml").read_bytes()
    run = state.root / "peer-aware-stage"
    result = cli.stage_snapshot(compilation, run, module_directory=modules,
                                helper_source='"""Inert no-native fixture."""\n', coordinated_peer_roots=[peer_root])
    config = data_protocol.loads((run / "runtime" / "prep-config.yaml").read_bytes())
    assert config["coordinated_peer_sessions"] == [{"run_root": str(peer_root.resolve()), "session": lease}]
    assert (peer_root / "lease.yaml").read_bytes() == before
    changed = {**lease, "pid": 322}
    write(peer_root / "lease.yaml", changed)
    frozen = data_protocol.loads((run / "runtime" / "prep-config.yaml").read_bytes())
    assert frozen["coordinated_peer_sessions"][0]["session"]["pid"] == 321
    assert result["native_launched"] is False and not list(run.rglob("*.aedt"))


def test_cli_staging_rejects_duplicate_peer_identity(support):
    state = support
    compilation, modules, _, _ = staging_fixture(state)
    peer_root = state.root / "owned-peer"
    write(peer_root / "lease.yaml", {"pid": 321, "runner_pid": 654, "port": 50052, "creation_time": 12.5,
                                     "executable": str(worker.AEDT_EXE), "version": "2024.2"})
    with pytest.raises(ValueError, match="Duplicate"):
        cli.stage_snapshot(compilation, state.root / "duplicate-stage", module_directory=modules,
            helper_source='"""Inert no-native fixture."""\n', coordinated_peer_roots=[peer_root, peer_root])
