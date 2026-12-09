"""Registered generic SimIR compatibility commands with a fake private executor.

Software contracts only: no AEDT, license, process or native evidence. The
legacy result shapes below mirror the ``hfss_simir`` facade's documented
outcomes; they are fixtures, not native receipts.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
import threading

import pytest
from metaclaw_core import yaml_io

from metaclaw_solvers.hfss import client, protocol
from metaclaw_solvers.hfss.client import GenericSimirRequest
from metaclaw_solvers.hfss.errors import ErrorCode, HfssApiError
from metaclaw_solvers.hfss.protocol import Command, NativeStatus, Operation
from simulation.simir.design_builders import build_hollow_cube_unit_cell

SIMIR = {"metadata": {"id": "generic-fixture"}, "units": {"length": "mm"}, "nodes": [{"id": "patch"}],
         "studies": [{"id": "s", "frequency": {"value": 10.0, "unit": "GHz"}, "outputs": ["S11"]}]}
EXECUTION = "0123456789abcdef0123456789abcdef"
SHA = hashlib.sha256(b"generic").hexdigest()
UNIT = dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25, pitch_lambda=.6, material_name="PLA",
            eps_r=2.55, loss_tangent=.01)


def options(**changes):
    value = {"allow_launch": True, "allow_mesh_policy_warnings": False, "graphical": False,
             "mesh_policy_review_note_sha256": None, "preflight_timeout_seconds": 120.0,
             "solve_timeout_seconds": 3600.0, "max_log_bytes_per_stream": 1024 * 1024}
    value.update(changes)
    return value


def request(root, *, simir=None, source=None, execution_id=EXECUTION, skill_key="hfss_fixture", **changes):
    return GenericSimirRequest(
        skill_key=skill_key, execution_id=execution_id, run_root=str(Path(root).resolve()),
        simir=deepcopy(SIMIR if simir is None else simir),
        source=source or {"kind": "nested_simir", "canonical_sha256": SHA,
                          "canonical_encoding": "metaclaw.hfss-native-yaml/3", "canonical_size_bytes": 128},
        options=options(**changes))


def common(req, **changes):
    value = {"schema_version": "metaclaw.hfss_simir_engine_result/3.0", "execution_id": req.execution_id,
             "run_id": "run-fixture", "run_dir": req.run_root, "allow_launch": req.allow_launch,
             "launch_attempted": False, "preflight_verified": False, "solver_api_completion_observed": False,
             "operational_completion_observed": False, "solver_execution_verified": False,
             "artifacts_verified": False, "artifact_integrity_observed": False, "convergence_verified": False,
             "license_checkout_verified": False, "result_semantics_verified": False, "hashes": {},
             "process": {"preflight": None, "solve": None}, "runner_report": {"preflight": None, "solve": None}}
    value.update(changes)
    return value


def prepared(req):
    return common(req, success=True, stage="preflight_verified", preflight_verified=True)


def process(returncode=0, timed_out=False):
    return {"returncode": returncode, "timed_out": timed_out, "argv_mode": True, "shell": False}


def live_report(run_id="run-fixture", **changes):
    owned = {"process_id": 4242, "creation_time": 1.5, "windows_session_id": 1}
    report = {"run_id": run_id, "baseline_aedt_processes": [],
              "process_ownership": {"run_id": run_id, "owned_processes": [owned], "baseline_aedt_processes": []},
              "release_desktop": {"run_id": run_id, "attempted": True, "api_release_returned_true": True,
                                  "success": True, "owned_process_exit_verified": True,
                                  "owned_processes_exit_verified": True, "ownership_refresh_verified": True,
                                  "grpc_listener_closed_verified": True, "baseline_processes_untouched": True,
                                  "unexpected_new_processes": [],
                                  "owned_process_states": [{"process_id": 4242, "creation_time": 1.5,
                                                            "state": "exited"}],
                                  "pre_release_owned_processes": [owned], "post_aedt_processes": []}}
    report.update(changes)
    return report


def accepted(req, **changes):
    """The facade's deliberately unqualified accepted live outcome (evidence only)."""
    value = common(req, success=False, stage="solve_completed_unverified", launch_attempted=True,
                   preflight_verified=True, operational_completion_observed=True,
                   solver_api_completion_observed=True, artifact_integrity_observed=True,
                   license_checkout_verified=True, hashes={"solve_run_report": {"sha256": SHA, "size_bytes": 10}},
                   process={"preflight": process(), "solve": process()},
                   runner_report={"preflight": {}, "solve": live_report()},
                   artifact_evidence={"hfss_results/sparams.s2p": {"sha256": SHA, "size_bytes": 3}},
                   failure={"category": "convergence_unverified", "message": "operational evidence only",
                            "retryable": False, "evidence": []})
    value.update(changes)
    return value


def failed(req, category, *, launch_attempted, solve_process=None, report_retained=False, runner_solve=None):
    hashes = {"solve_run_report": {"sha256": SHA, "size_bytes": 10}} if report_retained else {}
    return common(req, success=False, stage=category, launch_attempted=launch_attempted, preflight_verified=True,
                  hashes=hashes, process={"preflight": process(), "solve": solve_process},
                  runner_report={"preflight": {}, "solve": runner_solve},
                  failure={"category": category, "message": "fixture", "retryable": False, "evidence": []})


class GenericExecutor:
    """Fake private generic executor: records calls, returns scripted legacy results."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, request, *, stage, run_root, allow_launch, timeout_seconds, log, progress):
        self.calls.append({"stage": stage, "run_root": Path(run_root), "allow_launch": allow_launch,
                           "timeout_seconds": timeout_seconds, "execution_id": request.execution_id})
        outcome = self.outcomes.pop(0)
        return outcome(request) if callable(outcome) else outcome


def session(*outcomes, **kwargs):
    executor = GenericExecutor(*outcomes)
    return client.HfssSession(generic_executor=executor, **kwargs), executor


def test_generic_request_is_closed_and_distinct_from_canonical_kind(tmp_path):
    req = request(tmp_path / "run")
    assert req.kind == client.GENERIC_KIND and req.allow_launch is True
    assert req.timeout_seconds("prepare") == 120.0 and req.timeout_seconds("solve") == 3600.0
    record = req.record()
    assert "simir" not in record and record["simir_sha256"] == client._digest(req.simir)
    assert GenericSimirRequest.from_mapping(req.to_mapping()) == req
    # The identity binds skill, SimIR, source and options; the ledger scope binds the root.
    assert request(tmp_path / "other").identity() == req.identity()
    assert request(tmp_path / "run", skill_key="other").identity() != req.identity()
    changed = deepcopy(SIMIR)
    changed["nodes"][0]["id"] = "moved"
    assert request(tmp_path / "run", simir=changed).identity() != req.identity()
    assert request(tmp_path / "run", graphical=True).identity() != req.identity()
    path_source = {"kind": "simir_path", "path": str(tmp_path / "scene.yaml"), "source_file_sha256": "c" * 64,
                   "source_file_size_bytes": 9, "canonical_sha256": SHA,
                   "canonical_encoding": "metaclaw.hfss-native-yaml/3", "canonical_size_bytes": 128}
    assert request(tmp_path / "run", source=path_source).identity() != req.identity()
    canonical = build_hollow_cube_unit_cell(UNIT, created_at="2026-09-08T00:00:00Z")["simir"]
    with pytest.raises(HfssApiError, match="canonical family request") as caught:
        request(tmp_path / "run", simir=canonical)
    assert caught.value.code is ErrorCode.UNSUPPORTED
    for bad in ({"allow_launch": "true"}, {"graphical": 1}, {"unknown": 1}, {"solve_timeout_seconds": 8 * 24 * 3600},
                {"preflight_timeout_seconds": float("nan")}, {"max_log_bytes_per_stream": 17 * 1024 * 1024},
                {"allow_mesh_policy_warnings": True}, {"mesh_policy_review_note_sha256": "a" * 64}):
        with pytest.raises(HfssApiError) as caught:
            request(tmp_path / "run", **bad)
        assert caught.value.code is ErrorCode.INVALID_INPUT, bad
    with pytest.raises(HfssApiError, match="fields differ") as caught:
        GenericSimirRequest.from_mapping(dict(req.to_mapping(), executor="os.system"))
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    with pytest.raises(HfssApiError, match="source identity"):
        request(tmp_path / "run", source={"kind": "simir_path", "canonical_sha256": SHA,
                                          "canonical_encoding": "e", "canonical_size_bytes": 1})
    with pytest.raises(HfssApiError, match="absolute"):
        GenericSimirRequest(skill_key="k", execution_id=EXECUTION, run_root="relative/run", simir=deepcopy(SIMIR),
                            source=req.source, options=options())
    with pytest.raises(HfssApiError, match="schema or kind"):
        GenericSimirRequest(skill_key="k", execution_id=EXECUTION, run_root=str(tmp_path), simir=deepcopy(SIMIR),
                            source=req.source, options=options(), kind="canonical")


@pytest.mark.parametrize("marker", [None, {}, "", 0, False, [], "rfic60", {"kind": None}], ids=repr)
def test_generic_request_refuses_a_present_canonical_marker_regardless_of_value(tmp_path, marker):
    """Routing is by key presence, as in the facade's generic binding: a null or malformed
    ``metadata.canonical_design`` is a canonical family request, never a generic fallback."""
    marked = {**deepcopy(SIMIR), "metadata": {"id": "generic-fixture", "canonical_design": marker}}
    with pytest.raises(HfssApiError, match="canonical family request") as caught:
        request(tmp_path / "run", simir=marked)
    assert caught.value.code is ErrorCode.UNSUPPORTED
    # Ordinary metadata stays generic: the default, another null-valued key, or a differently named key.
    for metadata in ({"id": "generic-fixture"}, {"id": "generic-fixture", "note": None},
                     {"id": "generic-fixture", "canonical_design_note": marker}):
        req = request(tmp_path / "run", simir={**deepcopy(SIMIR), "metadata": metadata})
        assert req.kind == client.GENERIC_KIND and req.simir["metadata"] == metadata


def test_run_generic_requires_the_bound_executor_and_the_request_root(tmp_path):
    req = request(tmp_path / "run")
    plain = client.HfssSession(executor=lambda *args, **kwargs: pytest.fail("managed host reached"))
    with pytest.raises(HfssApiError, match="private generic executor") as caught:
        plain.run_generic(req, stage="prepare", run_root=tmp_path / "run")
    assert caught.value.code is ErrorCode.UNSUPPORTED
    bound, executor = session()
    with pytest.raises(HfssApiError, match="GenericSimirRequest") as caught:
        bound.run_generic(req.to_mapping(), stage="prepare", run_root=tmp_path / "run")
    assert caught.value.code is ErrorCode.INVALID_INPUT
    with pytest.raises(HfssApiError, match="owned run root") as caught:
        bound.run_generic(req, stage="prepare", run_root=tmp_path / "elsewhere")
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH
    with pytest.raises(HfssApiError, match="prepare or solve"):
        bound.run_generic(req, stage="extract", run_root=tmp_path / "run")
    assert executor.calls == [] and bound._ledger.records() == []


def test_prepare_is_dispatched_once_as_plan_only_not_run(tmp_path):
    req = request(tmp_path / "run")
    api, executor = session(prepared)
    outcome = api.run_generic(req, stage="prepare", run_root=tmp_path / "run", operation_key="prep-1")
    reply = outcome.reply
    assert reply.operation is Operation.PREPARE and reply.execution_kind.value == "plan_only"
    assert reply.native_status is NativeStatus.NOT_RUN and reply.succeeded and outcome.receipt is None
    assert reply.payload["stage"] == "preflight_verified"
    assert protocol.same_root(reply.payload["run_dir"], tmp_path / "run")
    generic = reply.payload[client.GENERIC_PAYLOAD_KEY]
    assert generic["schema"] == client.GENERIC_PROVENANCE_SCHEMA and generic["stage"] == "prepare"
    assert generic["observed"]["launch_attempted"] is False and generic["qualification"]["fresh_solve_receipt"] is False
    assert generic["request_sha256"] == req.identity() and generic["execution_id"] == EXECUTION
    assert reply.payload["cleanup"] == protocol.cleanup_record()
    assert executor.calls == [{"stage": "prepare", "run_root": Path(tmp_path / "run"), "allow_launch": False,
                               "timeout_seconds": 120.0, "execution_id": EXECUTION}]
    assert outcome.result["stage"] == "preflight_verified" and outcome.replayed is False
    assert api._ledger.reserved_scope("prep-1")["kind"] == client.GENERIC_KIND
    # A prepare failure is a refusal without native work; the facade category travels in the payload.
    refused_api, _ = session(lambda r: failed(r, "translation_rejected", launch_attempted=False))
    refused = refused_api.run_generic(req, stage="prepare", run_root=tmp_path / "run").reply
    assert refused.native_status is NativeStatus.NOT_RUN and refused.error["code"] == "invalid_input"
    assert refused.payload[client.GENERIC_PAYLOAD_KEY]["observed"]["failure_category"] == "translation_rejected"
    assert protocol.cleanup_assessment(refused)["basis"] == "no_native_work"
    # A legacy success of another shape is not accepted as preparation.
    odd_api, _ = session(lambda r: dict(prepared(r), stage="solve_completed_unverified"))
    odd = odd_api.run_generic(req, stage="prepare", run_root=tmp_path / "run").reply
    assert odd.native_status is NativeStatus.NOT_RUN and odd.error["code"] == "protocol_mismatch"
    closing = api.close()
    assert closing.succeeded and closing.payload["native_runs"][0]["basis"] == "no_native_work"


def test_accepted_generic_live_report_stays_failed_and_unqualified_with_invocation_observed(tmp_path):
    req = request(tmp_path / "run")
    api, executor = session(accepted)
    outcome = api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    reply = outcome.reply
    assert reply.operation is Operation.SOLVE_FRESH and reply.execution_kind.value == "fresh_solve"
    assert reply.native_status is NativeStatus.FAILED and reply.error["code"] == "native_failure"
    assert "unverified" in reply.error["message"] and reply.run_id == EXECUTION
    assert reply.solve_id is None and reply.artifacts == () and reply.production_export_role is None
    assert outcome.receipt is None and api._receipts == {} and api._solve_counter == 0
    generic = reply.payload[client.GENERIC_PAYLOAD_KEY]
    observed = generic["observed"]
    assert observed["launch_attempted"] is True and observed["process_returned"] is True
    assert observed["returncode"] == 0 and observed["run_report_evidence_retained"] is True
    assert observed["operational_completion_observed"] is True and observed["solver_api_completion_observed"] is True
    assert observed["artifact_integrity_observed"] is True and observed["solver_execution_verified"] is False
    assert observed["convergence_verified"] is False and observed["result_semantics_verified"] is False
    assert observed["failure_category"] == "convergence_unverified"
    assert generic["qualification"] == {"evidence_only": True, "fresh_solve_receipt": False,
                                        "production_artifacts": 0, "scientific_success": False,
                                        "convergence_verified": False}
    assert generic["cleanup_observation"] == {"native_release": "native_release_contract_verified",
                                              "owned_process_tree": "unobserved_no_private_job"}
    assert "cooperative_in_flight_cancellation" in generic["unsupported"]
    # The release contract was re-read from the generic report; no Job fact is invented.
    assert reply.payload["cleanup"] == protocol.cleanup_record(native_session_release=True)
    assert executor.calls[0]["allow_launch"] is True and executor.calls[0]["timeout_seconds"] == 3600.0
    # The canonical host reader finds no canonical evidence here; the generic classifier never calls this not_run.
    assert client._native_ran(tmp_path / "run", outcome.result) is False
    verdict = protocol.cleanup_assessment(reply)
    assert verdict["cleanup_verified"] is False and verdict["missing"] == ["owned_process_tree_release"]
    closing = api.close()
    assert closing.error["code"] == "cleanup_failed" and closing.payload["completion_resolved"] is True
    row = closing.payload["native_runs"][0]
    assert row["native_session_release"] is True and row["supervisor_job_release"] is None
    assert row["host_job_release"] is None and row["basis"] == "owned_process_tree_release"


@pytest.mark.parametrize("name,build,status,code", [
    ("license_refused", lambda r: failed(r, "license_gate_rejected", launch_attempted=False),
     NativeStatus.NOT_RUN, "native_failure"),
    ("translation_changed", lambda r: failed(r, "translation_changed", launch_attempted=False),
     NativeStatus.NOT_RUN, "invalid_input"),
    ("returned_nonzero", lambda r: failed(r, "solve_process_failed", launch_attempted=True,
                                          solve_process=process(1), report_retained=True,
                                          runner_solve={"constructor_cleanup": {"success": True}}),
     NativeStatus.FAILED, "native_failure"),
    ("returned_rejected_evidence", lambda r: failed(r, "live_evidence_rejected", launch_attempted=True,
                                                    solve_process=process(0), report_retained=True),
     NativeStatus.FAILED, "invalid_input"),
    ("timed_out", lambda r: failed(r, "solve_timeout", launch_attempted=True, solve_process=process(None, True),
                                   report_retained=True), NativeStatus.UNKNOWN, "unknown_completion"),
    ("boundary_exception", lambda r: failed(r, "solve_process_failed", launch_attempted=True, solve_process=None),
     NativeStatus.UNKNOWN, "unknown_completion"),
    ("lost_terminal_evidence", lambda r: failed(r, "live_evidence_rejected", launch_attempted=True,
                                                solve_process=process(0), report_retained=False),
     NativeStatus.UNKNOWN, "unknown_completion"),
    ("internal_error_after_launch", lambda r: failed(r, "internal_error", launch_attempted=True,
                                                     solve_process=None), NativeStatus.UNKNOWN, "unknown_completion"),
    ("legacy_success_not_promoted", lambda r: accepted(r, success=True), NativeStatus.FAILED, "protocol_mismatch"),
    ("unqualified_flags_not_accepted", lambda r: accepted(r, solver_execution_verified=True),
     NativeStatus.FAILED, "native_failure"),
])
def test_generic_solve_failures_are_classified_distinctly(tmp_path, name, build, status, code):
    req = request(tmp_path / "run")
    api, executor = session(build)
    outcome = api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    reply = outcome.reply
    assert (reply.native_status, reply.error["code"]) == (status, code), name
    assert reply.solve_id is None and not reply.artifacts and outcome.receipt is None
    observed = reply.payload[client.GENERIC_PAYLOAD_KEY]["observed"]
    assert observed["launch_attempted"] is (status is not NativeStatus.NOT_RUN)
    assert reply.payload[client.GENERIC_PAYLOAD_KEY]["qualification"]["evidence_only"] is False
    if name == "returned_nonzero":
        # constructor_cleanup alone never proves the release contract: retained, fail closed.
        assert reply.payload["cleanup"] == protocol.cleanup_record()
        assert reply.payload[client.GENERIC_PAYLOAD_KEY]["cleanup_observation"]["native_release"] == (
            "constructor_cleanup_retained_unverified")
    if status is NativeStatus.UNKNOWN:
        # The key stays blocked: no retry, no fresh solve, no canonical recovery heuristics.
        with pytest.raises(HfssApiError) as caught:
            api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
        assert caught.value.code is ErrorCode.UNKNOWN_COMPLETION
        with pytest.raises(HfssApiError, match="no reviewed recovery reader") as caught:
            api.reconcile("solve-1", tmp_path / "run")
        assert caught.value.code is ErrorCode.UNSUPPORTED
        closing = api.close()
        assert closing.payload["unresolved_operations"] == ["solve-1"] and closing.payload["cleanup_verified"] is False
    assert len(executor.calls) == 1


def test_completed_key_replays_without_executor_and_refuses_rebinding(tmp_path):
    ledger = tmp_path / "ledger"
    req = request(tmp_path / "run")
    api, executor = session(accepted, session_id="session-generic", ledger_root=ledger)
    first = api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    again = api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    assert len(executor.calls) == 1 and again.replayed is True and again.result is None and again.receipt is None
    assert again.reply.request_id != first.reply.request_id and again.reply.run_id == first.reply.run_id
    assert again.reply.payload["idempotent_replay"] == {"original_request_id": first.reply.request_id,
                                                        "native_work_performed": False}
    assert again.reply.payload["cleanup"] == first.reply.payload["cleanup"]
    assert again.reply.native_status is NativeStatus.FAILED and again.reply.solve_id is None
    for changed, root in ((request(tmp_path / "other"), tmp_path / "other"),
                          (request(tmp_path / "run", graphical=True), tmp_path / "run"),
                          (request(tmp_path / "run", simir={**deepcopy(SIMIR), "nodes": []}), tmp_path / "run"),
                          (request(tmp_path / "run", skill_key="other"), tmp_path / "run")):
        with pytest.raises(HfssApiError, match="different command, run root or request") as caught:
            api.run_generic(changed, stage="solve", run_root=root, operation_key="solve-1")
        assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    with pytest.raises(HfssApiError, match="different command"):
        api.run_generic(req, stage="prepare", run_root=tmp_path / "run", operation_key="solve-1")
    assert len(executor.calls) == 1
    restarted = client.HfssSession(session_id="session-generic", ledger_root=ledger,
                                   generic_executor=GenericExecutor())
    replay = restarted.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    assert replay.replayed is True and replay.result is None
    assert replay.reply.payload["idempotent_replay"]["original_request_id"] == first.reply.request_id
    assert replay.reply.payload["cleanup"] == first.reply.payload["cleanup"]
    assert restarted.close().payload["completion_resolved"] is True


@pytest.mark.parametrize("restart", [False, True])
def test_failed_durable_record_blocks_the_generic_key_without_relaunch(tmp_path, restart):
    ledger = tmp_path / "ledger"
    req = request(tmp_path / "run")
    api, executor = session(accepted, session_id="session-generic", ledger_root=ledger)
    written = api._ledger._write

    def fail_terminal(key, suffix, value):
        if suffix == "reply":
            raise OSError("disk full")
        return written(key, suffix, value)

    api._ledger._write = fail_terminal
    with pytest.raises(HfssApiError, match="not persisted") as caught:
        api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    assert caught.value.code is ErrorCode.IO and caught.value.reply.native_status is NativeStatus.FAILED
    assert caught.value.result["stage"] == "solve_completed_unverified" and len(executor.calls) == 1
    owner = (client.HfssSession(session_id="session-generic", ledger_root=ledger, generic_executor=executor)
             if restart else api)
    assert owner._ledger.state("solve-1") == "unknown"
    with pytest.raises(HfssApiError) as retry:
        owner.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    assert retry.value.code is ErrorCode.UNKNOWN_COMPLETION and len(executor.calls) == 1
    closing = owner.close()
    assert closing.payload["unresolved_operations"] == ["solve-1"] and closing.payload["cleanup_verified"] is False
    assert closing.payload["native_runs"][0]["missing"] == ["terminal_record"]


def test_generic_cleanup_facts_come_only_from_the_generic_report(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    # Canonical-host-looking siblings beside the generic root are never generic cleanup facts.
    stage = tmp_path / "run-host"
    stage.mkdir()
    (stage / "host-release.yaml").write_text(yaml_io.dumps({"exitCode": 0, "timedOut": False,
        "processReleaseVerified": True, "jobTerminationPerformed": False}), encoding="utf-8")
    (root / "evidence").mkdir()
    (root / "evidence" / "canonical-host-outcome.yaml").write_text("accepted: true\n", encoding="utf-8")
    assert client.cancellation_observation(root)["cleaned"] is True
    req = request(root)

    def constructor_only(r):
        return failed(r, "solve_process_failed", launch_attempted=True, solve_process=process(1),
                      report_retained=True, runner_solve={"run_id": "run-fixture",
                                                          "constructor_cleanup": {"success": True,
                                                                                  "owned_processes_exit_verified": True}})

    def alive(r):
        release = dict(live_report()["release_desktop"],
                       owned_process_states=[{"process_id": 4242, "creation_time": 1.5, "state": "alive"}])
        return accepted(r, runner_report={"preflight": {}, "solve": live_report(release_desktop=release)})

    def foreign_owner(r):
        return accepted(r, runner_report={"preflight": {}, "solve": live_report(
            process_ownership={"run_id": "other-run", "owned_processes": [], "baseline_aedt_processes": []})})

    api, _ = session(constructor_only, alive, foreign_owner, accepted)
    # One root has one owner: each scripted solve runs on its own request root (the first keeps the host sibling).
    roots = [root] + [tmp_path / f"run-{index}" for index in (2, 3, 4)]
    replies = [api.run_generic(request(item), stage="solve", run_root=item).reply for item in roots]
    assert replies[0].payload["cleanup"] == protocol.cleanup_record()
    assert replies[0].payload[client.GENERIC_PAYLOAD_KEY]["cleanup_observation"]["native_release"] == (
        "constructor_cleanup_retained_unverified")
    # Cleanup is observed independently of the (faked) accepted outcome flags.
    assert replies[1].native_status is NativeStatus.FAILED
    assert replies[1].payload["cleanup"] == protocol.cleanup_record(native_session_release=False)
    assert replies[2].payload["cleanup"] == protocol.cleanup_record(native_session_release=False)
    assert replies[3].payload["cleanup"] == protocol.cleanup_record(native_session_release=True)
    assert all(reply.payload["cleanup"]["host_job_release"] is None
               and reply.payload["cleanup"]["supervisor_job_release"] is None for reply in replies)
    # The canonical reader would have imported the sibling host release; the generic route never does.
    assert client.cleanup_evidence(accepted(req), root)["host_job_release"] is True
    assert client.generic_cleanup_evidence(accepted(req), root)["host_job_release"] is None
    assert client.generic_native_release_verified({"release_desktop": {"attempted": False}}) is None
    assert client.generic_native_release_verified({}) is None
    assert client.generic_native_release_verified(live_report(release_desktop=None)) is None
    assert client.generic_native_release_verified(live_report()) is True
    assert client.generic_native_release_verified(live_report(baseline_aedt_processes=[{"process_id": 1}])) is False
    assert client.generic_cleanup_observation(None)["native_release"] == "unobserved"
    closing = api.close()
    assert closing.payload["cleanup_verified"] is False
    assert all(row["missing"] == ["owned_process_tree_release"] for row in closing.payload["native_runs"])


def test_cancellation_is_honoured_only_before_dispatch_and_in_flight_is_unsupported(tmp_path):
    req = request(tmp_path / "run")
    requested = threading.Event()
    requested.set()
    api, executor = session(accepted)
    reply = api.run_generic(req, stage="solve", run_root=tmp_path / "run", cancellation=requested).reply
    assert reply.native_status is NativeStatus.NOT_RUN and reply.error["code"] == "cancelled"
    assert executor.calls == [] and reply.payload["cleanup"] == protocol.cleanup_record()
    started, release = threading.Event(), threading.Event()

    def blocking(request):
        started.set()
        assert release.wait(10)
        return accepted(request)

    api, executor = session(blocking)
    outcome = {}
    thread = threading.Thread(target=lambda: outcome.update(
        value=api.run_generic(req, stage="solve", run_root=tmp_path / "run")))
    thread.start()
    assert started.wait(10)
    cancel = api.cancel()
    assert cancel.error["code"] == "unsupported" and cancel.payload["requested"] is False
    assert cancel.payload["target_request_id"] is not None and cancel.payload["stopped"] is None
    assert "nothing was signalled or stopped" in cancel.error["message"]
    release.set()
    thread.join(10)
    assert outcome["value"].reply.native_status is NativeStatus.FAILED
    assert outcome["value"].reply.error["code"] == "native_failure"
    assert api.cancel().error["code"] == "invalid_input"


def test_wire_commands_cannot_carry_generic_requests_and_capabilities_declare_the_route(tmp_path):
    req = request(tmp_path / "run")
    api, executor = session(accepted, session_id="session-wire")
    command = Command(request_id="request-wire", operation_key="operation-wire", operation="solve_fresh",
                      session_id="session-wire", payload_ref="payload.json",
                      **client.command_bindings("solve_fresh", req.simir, strict=False))
    reply = api.handle(command, {"simir": req.simir, "run_root": str(tmp_path / "run"), "allow_launch": True,
                                 "generic": req.to_mapping()})
    assert reply.native_status is NativeStatus.NOT_RUN and reply.error["code"] == "invalid_input"
    assert "canonical design binding" in reply.error["message"] and executor.calls == []
    declared = client.capabilities()["generic_simir_compatibility"]
    assert declared["schema"] == client.GENERIC_REQUEST_SCHEMA and "in-process" in declared["entry"]
    assert declared["stages"] == ["prepare", "solve"]
    assert "cooperative_in_flight_cancellation" in declared["unsupported"]
    assert "durable_recovery_reconciliation" in declared["unsupported"]


def test_results_naming_another_execution_or_root_are_not_bound(tmp_path):
    req = request(tmp_path / "run")
    api, _ = session(lambda r: dict(prepared(r), execution_id="f" * 32),
                     lambda r: dict(accepted(r), run_dir=str(tmp_path / "elsewhere")),
                     lambda r: dict(failed(r, "not_prepared", launch_attempted=False), execution_id="e" * 32))
    first = api.run_generic(req, stage="prepare", run_root=tmp_path / "run").reply
    assert first.native_status is NativeStatus.NOT_RUN and first.error["code"] == "ownership_mismatch"
    second = api.run_generic(req, stage="solve", run_root=tmp_path / "run").reply
    assert second.native_status is NativeStatus.UNKNOWN and second.error["code"] == "unknown_completion"
    assert "not bound to this command" in second.error["message"]
    # The prepared root now has its one solve owner; the third scripted result runs on its own root.
    third = api.run_generic(request(tmp_path / "run-3"), stage="solve", run_root=tmp_path / "run-3").reply
    assert third.native_status is NativeStatus.NOT_RUN and third.error["code"] == "ownership_mismatch"


def test_one_prepared_root_admits_exactly_its_solve_stage_and_no_other_owner(tmp_path):
    ledger = tmp_path / "ledger"
    req = request(tmp_path / "run")
    api, executor = session(prepared, accepted, session_id="session-generic", ledger_root=ledger)
    assert api.run_generic(req, stage="prepare", run_root=tmp_path / "run", operation_key="prep-1").reply.succeeded
    # A changed request identity or a repeated prepare stage under a new key never inherits the prepared root.
    for changed, stage, key in ((request(tmp_path / "run", graphical=True), "solve", "solve-x"),
                                (req, "prepare", "prep-2")):
        with pytest.raises(HfssApiError, match="already reserved by operation key prep-1") as caught:
            api.run_generic(changed, stage=stage, run_root=tmp_path / "run", operation_key=key)
        assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    # Another session sharing the durable ledger cannot adopt the prepared root for its own solve.
    other = client.HfssSession(session_id="session-other", ledger_root=ledger,
                               generic_executor=GenericExecutor(accepted))
    with pytest.raises(HfssApiError, match="already reserved by operation key prep-1"):
        other.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-other")
    # The exact same-request solve stage of the preparing session is the one admitted pair.
    solved = api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1")
    assert solved.reply.native_status is NativeStatus.FAILED
    assert [call["stage"] for call in executor.calls] == ["prepare", "solve"]
    # The pair is complete: a second solve under a new key is refused before dispatch; the same key replays.
    with pytest.raises(HfssApiError, match="already reserved by operation key solve-1") as caught:
        api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-2")
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH and len(executor.calls) == 2
    assert api.run_generic(req, stage="solve", run_root=tmp_path / "run", operation_key="solve-1").replayed is True
    assert [row["operation_key"] for row in api._ledger.records()] == ["prep-1", "solve-1"]


def test_a_canonical_command_never_adopts_a_generic_root_in_one_session(tmp_path):
    api = client.HfssSession(executor=lambda *args, **kwargs: pytest.fail("managed host reached"),
                             generic_executor=GenericExecutor(prepared))
    req = request(tmp_path / "run")
    api.run_generic(req, stage="prepare", run_root=tmp_path / "run", operation_key="prep-1")
    canonical = build_hollow_cube_unit_cell(UNIT, created_at="2026-09-08T00:00:00Z")["simir"]
    _, planned = api.prepare(canonical)
    with pytest.raises(HfssApiError, match="already reserved by operation key prep-1") as caught:
        api.solve_fresh(planned, run_root=tmp_path / "run", operation_key="solve-1")
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    assert [row["operation_key"] for row in api._ledger.records()] == ["prep-1"]
