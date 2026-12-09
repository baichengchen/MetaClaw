"""Client contracts with fake managed-host executors; no AEDT, license or process."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading

import pytest
from metaclaw_core import yaml_io

from metaclaw_solvers.hfss import client, protocol, result_transport, worker
from metaclaw_solvers.hfss.errors import ErrorCode, HfssApiError
from metaclaw_solvers.hfss.protocol import Command, ExtractionReceipt, FreshSolveReceipt, NativeStatus, Operation
from simulation.simir.design_builders import build_hollow_cube_unit_cell

UNIT = dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25, pitch_lambda=.6, material_name="PLA",
            eps_r=2.55, loss_tangent=.01)
FRESH_ID, EXTRACT_ID = "design-" + "1" * 32, "design-" + "2" * 32


def unit_cell():
    return build_hollow_cube_unit_cell(UNIT, created_at="2026-09-08T00:00:00Z")["simir"]


def rfic_extraction(original_root):
    """A retained-solution export request bound to ``original_root`` (planning only)."""
    doc = unit_cell()
    doc["metadata"]["canonical_design"] = {"kind": "rfic60", "request_sha256": "0" * 64, "request": {
        "execution": {"retained_export": {"source_run_root": str(Path(original_root).resolve())}}}}
    return doc


def result_for(run_root, run_id, *, kind="fresh_solve", original=None, success=True):
    Path(run_root).mkdir(parents=True, exist_ok=True)
    final = {"path": str(Path(run_root).resolve() / "exports/antenna-complex-rf.yaml"), "sha256": "d" * 64, "size": 3}
    release = {"success": True, "attempted": True, "api_release_returned_true": True,
               "owned_processes_exit_verified": True, "transport_listener_close_verified": True,
               "baseline_processes_untouched": True, "unexpected_new_processes": []}
    return {"schema": "metaclaw.hfss-simir-result/1", "success": success, "execution_id": run_id,
            "execution_kind": kind, "solver_execution_verified": success and kind == "fresh_solve",
            "retained_solution_export_verified": success and kind == "extraction_only",
            "execution_classification": {"original_solve_id": original},
            "production_exports": {"selected": {"production_complex_rf": final}},
            "native_report": {"native_reopen": {"saved_project_sha256": "e" * 64}, "release_desktop": release},
            "host_execution": {"accepted": success, "process_release_verified": True}}


class Executor:
    """Fake managed host: records calls and returns or raises scripted outcomes."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, simir, run_root, *, allow_launch, timeout_seconds, log, progress, cancellation,
                 api_command_identity=None):
        self.calls.append({"run_root": run_root, "allow_launch": allow_launch, "timeout_seconds": timeout_seconds,
                           "cancellation": cancellation, "identity": api_command_identity})
        return self.outcomes.pop(0)(run_root)


def prepared_session(*outcomes):
    executor = Executor(*outcomes)
    session = client.HfssSession(executor=executor)
    reply, prepared = session.prepare(unit_cell())
    assert reply.succeeded and reply.execution_kind.value == "plan_only" and not executor.calls
    return session, prepared, executor


def identity_of(session, operation_key, reply):
    """The exact original command identity of the dispatch that ``reply`` answered."""
    return {"session_id": session.session_id, "operation_key": operation_key, "request_id": reply.request_id}


def test_capabilities_are_a_static_declaration_with_explicit_unavailability():
    value = client.capabilities()
    assert value["probe_origin"] == "static_source_declaration" and value["native_availability"] == "not_probed"
    assert value["operations"] == [operation.value for operation in Operation]
    assert value["production_roles"]["production_complex_rf"]["families"] == ["antenna_scene"]
    assert {"remote_hosts", "answer_cache", "persistent_native_model"} <= set(value["unavailable"])
    reply = client.HfssSession(executor=Executor()).capabilities()
    assert reply.succeeded and reply.native_status is NativeStatus.NOT_RUN and reply.payload == value


def test_plan_is_pure_and_validates_physical_inputs():
    doc = unit_cell()
    planned = client.plan(doc)
    assert planned["family"] == "hollow_cube_unit_cell" and planned["operation"] == "solve_fresh"
    assert planned["parameterized_rebuild"] == "verified" and planned["native_launch_performed"] is False
    assert planned["required_production_roles"] == [] and set(planned["identity"]) == set(client.IDENTITY_SECTIONS)
    assert min(planned["declared_frequency_points_hz"]) > 0
    # The advisory source-selected contract travels beside the legacy family roles (antenna only) and the
    # roles admission will require; protocol clients tolerate the additive keys.
    assert planned["output_contract_status"] == "declared" and planned["output_contract_detail"] is None
    assert planned["output_contract"]["role"] == "production_full_network"
    assert planned["expected_production_roles"] == ["production_full_network"]
    assert client.classify_reuse(planned, planned)["reuse_class"] == "identical_request_new_run"
    for timeout in (59, 7201, float("nan"), True):
        with pytest.raises(HfssApiError, match="timeout"):
            client.plan(doc, timeout_seconds=timeout)
    cases = []
    bad = deepcopy(doc); bad["studies"][0]["sweeps"][0]["start"]["value"] = float("inf"); cases.append((bad, "finite"))
    bad = deepcopy(doc); bad["studies"][0]["frequency"]["unit"] = "furlongs"; cases.append((bad, "frequency unit"))
    bad = deepcopy(doc)
    for study in bad["studies"]:
        study["outputs"] = []
    cases.append((bad, "output roster"))
    bad = deepcopy(doc); bad["metadata"].pop("canonical_design"); cases.append((bad, "canonical design binding"))
    bad = deepcopy(doc); bad["nodes"][0]["geometry"]["parameters"]["size"][0] *= 2
    cases.append((bad, "Canonical rebuild failed"))
    for value, message in cases:
        with pytest.raises(HfssApiError, match=message) as caught:
            client.plan(value)
        assert caught.value.code is ErrorCode.INVALID_INPUT


def test_classify_reuse_never_inherits_compatibility_by_name():
    base = client.plan(unit_cell())
    same = client.classify_reuse(base, client.plan(unit_cell()))
    assert same["reuse_class"] == "identical_request_new_run"
    assert same["fresh_solve_required"] is True and same["answer_cache_permitted"] is False
    moved = dict(base, identity=dict(base["identity"], physical="0" * 64))
    assert client.classify_reuse(base, moved)["reuse_class"] == "none"
    assert client.classify_reuse(base, moved)["invalidations"] == ["physical"]
    antenna_old = dict(base, family="antenna_scene")
    antenna_new = dict(antenna_old, identity=dict(base["identity"], output_scope="1" * 64))
    reuse = client.classify_reuse(antenna_old, antenna_new)
    assert reuse["reuse_class"] == "extraction_only_from_retained_solution"
    assert reuse["invalidations"] == ["output_scope"] and reuse["fresh_solve_required"] is False
    assert client.classify_reuse(base, dict(base, identity=antenna_new["identity"]))["reuse_class"] == "none"
    changed_source = dict(antenna_new, identity=dict(antenna_new["identity"], source="2" * 64))
    assert client.classify_reuse(antenna_old, changed_source)["reuse_class"] == "none"
    with pytest.raises(HfssApiError, match="plans produced by plan"):
        client.classify_reuse(base, {"schema": "other"})


def test_fresh_solves_create_new_run_identities_and_distinct_receipts(tmp_path):
    session, prepared, executor = prepared_session(lambda root: result_for(root, FRESH_ID),
                                                   lambda root: result_for(root, "design-" + "3" * 32))
    first = session.solve_fresh(prepared, run_root=tmp_path / "one")
    second = session.solve_fresh(prepared, run_root=tmp_path / "two")
    assert isinstance(first.receipt, FreshSolveReceipt) and first.receipt.solve_counter == 1
    assert second.receipt.solve_counter == 2 and second.reply.solve_id != first.reply.solve_id
    assert first.reply.artifacts[0].role == "production_complex_rf" and first.reply.design_readback_sha256 == "e" * 64
    assert all(call["allow_launch"] is True and call["cancellation"] is not None for call in executor.calls)
    # Each dispatch carries its own exact original command identity as data; the reply answers that request id.
    assert executor.calls[0]["identity"] == identity_of(session, first.receipt.operation_key, first.reply)
    assert executor.calls[1]["identity"] == identity_of(session, second.receipt.operation_key, second.reply)


def assert_retry_reply(retry, original):
    """Protocol-valid for the retry's own command, with the original ownership intact."""
    assert retry.request_id != original.request_id and retry.operation is original.operation
    assert (retry.run_id, retry.solve_id, retry.original_solve_id, retry.artifacts) == (
        original.run_id, original.solve_id, original.original_solve_id, original.artifacts)
    assert retry.payload["idempotent_replay"] == {"original_request_id": original.request_id,
                                                  "native_work_performed": False}


def test_retry_of_one_operation_key_replays_without_new_native_work(tmp_path):
    session, prepared, executor = prepared_session(lambda root: result_for(root, FRESH_ID))
    first = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    again = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    assert len(executor.calls) == 1 and again.receipt is first.receipt and first.receipt.solve_counter == 1
    assert_retry_reply(again.reply, first.reply)
    assert session._solve_counter == 1
    # The host saw the original request id only; the retry's own id never reaches any host request.
    assert executor.calls[0]["identity"]["request_id"] == first.reply.request_id != again.reply.request_id


def test_retry_cannot_rebind_an_answer_to_another_output_directory(tmp_path):
    session, prepared, executor = prepared_session(lambda root: result_for(root, FRESH_ID))
    first = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    with pytest.raises(HfssApiError, match="different command, run root or request") as caught:
        session.solve_fresh(prepared, run_root=tmp_path / "uncreated", operation_key="campaign-step-1")
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    assert len(executor.calls) == 1 and session._solve_counter == 1 and not (tmp_path / "uncreated").exists()
    assert first.receipt.run_root == str((tmp_path / "one").resolve())


def test_restarted_session_answers_a_retry_without_a_new_solve_or_receipt(tmp_path):
    ledger = tmp_path / "ledger"
    executor = Executor(lambda root: result_for(root, FRESH_ID))
    first_session = client.HfssSession(session_id="session-durable", ledger_root=ledger, executor=executor)
    _, prepared = first_session.prepare(unit_cell())
    first = first_session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    restarted = client.HfssSession(session_id="session-durable", ledger_root=ledger,
                                   executor=Executor(lambda root: pytest.fail("restarted retry relaunched")))
    _, again_prepared = restarted.prepare(unit_cell())
    again = restarted.solve_fresh(again_prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    assert_retry_reply(again.reply, first.reply)
    assert again.receipt is None and restarted._solve_counter == 0 and len(executor.calls) == 1
    with pytest.raises(HfssApiError, match="different command, run root or request"):
        restarted.solve_fresh(again_prepared, run_root=tmp_path / "two", operation_key="campaign-step-1")
    # The retry carries the original release facts and adds no ledger operation of its own.
    assert again.reply.payload["cleanup"] == first.reply.payload["cleanup"]
    closing = restarted.close()
    assert closing.payload["cleanup_verified"] is True and len(closing.payload["native_runs"]) == 1


@pytest.mark.parametrize("restart", [False, True])
def test_unpersisted_terminal_record_blocks_the_key_as_unknown(tmp_path, restart):
    ledger = tmp_path / "ledger"
    executor = Executor(lambda root: result_for(root, FRESH_ID))
    session = client.HfssSession(session_id="session-durable", ledger_root=ledger, executor=executor)
    _, prepared = session.prepare(unit_cell())
    written = session._ledger._write
    def fail_terminal(key, suffix, value):
        if suffix == "reply":
            raise OSError("disk full")
        return written(key, suffix, value)
    session._ledger._write = fail_terminal
    with pytest.raises(HfssApiError, match="not persisted") as caught:
        session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    # The observed reply travels with the failure; nothing became completed.
    assert caught.value.code is ErrorCode.IO and caught.value.reply.native_status is NativeStatus.COMPLETED
    assert session._receipts == {} and session._solve_counter == 0
    owner = client.HfssSession(session_id="session-durable", ledger_root=ledger, executor=executor) if restart else session
    if restart:
        _, prepared = owner.prepare(unit_cell())
    assert owner._ledger.state("campaign-step-1") == "unknown"
    with pytest.raises(HfssApiError) as retry:
        owner.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    assert retry.value.code is ErrorCode.UNKNOWN_COMPLETION and len(executor.calls) == 1
    closing = owner.close()
    assert closing.payload["cleanup_verified"] is False and closing.payload["unresolved_operations"] == ["campaign-step-1"]
    assert closing.error["code"] == "cleanup_failed"
    # The completed observation was never persisted, so its cleanup stays unobserved.
    assert closing.payload["native_runs"][0]["missing"] == ["terminal_record"]


def test_unknown_completion_is_neither_failure_nor_resubmitted(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    session, prepared, executor = prepared_session(lost)
    outcome = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1")
    assert outcome.reply.native_status is NativeStatus.UNKNOWN and outcome.receipt is None
    assert outcome.reply.error["code"] == "unknown_completion"
    with pytest.raises(HfssApiError) as caught:
        session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1")
    assert caught.value.code is ErrorCode.UNKNOWN_COMPLETION and len(executor.calls) == 1
    with pytest.raises(HfssApiError) as caught:
        session.solve_fresh(prepared, run_root=tmp_path / "two", operation_key="step-1")
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH and len(executor.calls) == 1


def test_a_second_key_never_adopts_a_root_another_key_reserved(tmp_path):
    session, prepared, executor = prepared_session(lambda root: result_for(root, FRESH_ID))
    first = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-0")
    assert first.reply.native_status is NativeStatus.COMPLETED and first.receipt.solve_counter == 1
    with pytest.raises(HfssApiError, match="already reserved by operation key campaign-step-0") as caught:
        session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-1")
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    # Refused before any record: no executor call, counter, receipt or ledger row for the new key.
    assert len(executor.calls) == 1 and session._solve_counter == 1 and set(session._receipts) == {"campaign-step-0"}
    assert [row["operation_key"] for row in session._ledger.records()] == ["campaign-step-0"]
    # The owning key still replays its own answer; a different root is free.
    again = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="campaign-step-0")
    assert_retry_reply(again.reply, first.reply)
    executor.outcomes.append(lambda root: result_for(root, "design-" + "3" * 32))
    second = session.solve_fresh(prepared, run_root=tmp_path / "two", operation_key="campaign-step-1")
    assert second.reply.native_status is NativeStatus.COMPLETED and second.receipt.solve_counter == 2
    # Read-only inspection of the owned root is not an ownership claim (the fake run has no evidence to read).
    inspected = session.inspect(tmp_path / "one")
    assert inspected.error["code"] == "invalid_input" and "Not an owned HFSS run root" in inspected.error["message"]


def test_an_interrupted_key_keeps_its_root_and_a_new_key_cannot_recover_its_run(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    session, prepared, executor = prepared_session(lost)
    unknown = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-0").reply
    assert unknown.native_status is NativeStatus.UNKNOWN
    released_host_stage(tmp_path / "one", result_for(tmp_path / "one", FRESH_ID),
                        identity=identity_of(session, "step-0", unknown))
    # Before this guard a second key at the root was recorded under its own key (not_run) and, left unknown,
    # could reconcile step-0's admitted run as its own. Now it is refused before any record exists.
    with pytest.raises(HfssApiError, match="already reserved by operation key step-0") as caught:
        session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1")
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH and len(executor.calls) == 1
    assert session._ledger.state("step-1") is None
    with pytest.raises(HfssApiError, match="original native command"):
        session.reconcile("step-1", tmp_path / "one")
    # Recovery stays with the key that owns the root, and the root stays owned afterwards.
    reconciled = session.reconcile("step-0", tmp_path / "one")
    assert reconciled.native_status is NativeStatus.COMPLETED and reconciled.solve_id == FRESH_ID
    assert session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-0").reply.solve_id == FRESH_ID
    with pytest.raises(HfssApiError, match="already reserved by operation key step-0"):
        session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1")
    closing = session.close()
    assert [row["operation_key"] for row in closing.payload["native_runs"]] == ["step-0"]
    assert closing.payload["completion_resolved"] is True


def test_a_restarted_session_refuses_a_new_key_for_a_root_reserved_before_the_restart(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    ledger = tmp_path / "ledger"
    first = client.HfssSession(session_id="session-restart", ledger_root=ledger, executor=Executor(lost))
    _, prepared = first.prepare(unit_cell())
    first.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-0")
    executor = Executor(lambda root: result_for(root, FRESH_ID))
    restarted = client.HfssSession(session_id="session-restart", ledger_root=ledger, executor=executor)
    _, again = restarted.prepare(unit_cell())
    # The restarted owner never touched step-0 in memory; its durable reservation still owns the root.
    with pytest.raises(HfssApiError, match="already reserved by operation key step-0") as caught:
        restarted.solve_fresh(again, run_root=tmp_path / "one", operation_key="step-1")
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH and executor.calls == []
    assert restarted._ledger.state("step-1") is None and restarted._ledger.unresolved() == ["step-0"]
    # A different root is still free for the new key.
    assert restarted.solve_fresh(again, run_root=tmp_path / "two", operation_key="step-1").reply.solve_id == FRESH_ID
    closing = restarted.close()
    assert closing.payload["unresolved_operations"] == ["step-0"]
    assert [row["operation_key"] for row in closing.payload["native_runs"]] == ["step-0", "step-1"]


def released_host_stage(run_root, result, simir=None, identity=None):
    """A stage sealed as design_host.launch seals one: the request (carrying the
    exact original command identity when given; a legacy or compatible-route
    shape otherwise), the published and admitted result, then the release
    recording that admitted identity."""
    stage = Path(str(run_root) + "-host")
    stage.mkdir()
    request = {"schema": result_transport.REQUEST_SCHEMA, "simir": unit_cell() if simir is None else simir,
               "run_root": str(run_root)}
    if identity is not None:
        request[client.HOST_IDENTITY_KEY] = identity
    raw = yaml_io.dumps(request, sort_keys=True).encode("utf-8")
    (stage / "request.yaml").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    pin = result_transport.publish(stage, {"schema": result_transport.RESULT_SCHEMA, "requestSha256": digest,
                                           "result": result}, request_sha256=digest)
    _, identity = result_transport.admit(stage, terminal_sha256=pin["sha256"], request_sha256=digest,
                                         run_root=run_root)
    (stage / "host-release.yaml").write_bytes(yaml_io.dumps({"requestSha256": digest,
        **result_transport.HOST_COMPLETION, "resultIdentity": identity}).encode("utf-8"))
    return stage


def test_unknown_operation_is_reconciled_only_from_released_evidence(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    session, prepared, _ = prepared_session(lost)
    unknown = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1").reply
    with pytest.raises(HfssApiError):
        session.reconcile("step-1", tmp_path / "one")
    released_host_stage(tmp_path / "one", result_for(tmp_path / "one", FRESH_ID),
                        identity=identity_of(session, "step-1", unknown))
    reconciled = session.reconcile("step-1", tmp_path / "one")
    assert reconciled.native_status is NativeStatus.COMPLETED and reconciled.solve_id == FRESH_ID
    replay = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1")
    assert_retry_reply(replay.reply, reconciled)
    assert replay.receipt is None


def test_reconciliation_refuses_unrelated_roots_and_foreign_host_requests(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    session, prepared, _ = prepared_session(lost, lost)
    unknown = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1").reply
    identity = identity_of(session, "step-1", unknown)
    other = tmp_path / "unrelated"
    other.mkdir()
    released_host_stage(other, result_for(other, "software-unrelated"), identity=identity)
    with pytest.raises(HfssApiError, match="reserved for this operation") as caught:
        session.reconcile("step-1", other)
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH
    assert session._ledger.state("step-1") == "unknown"
    # Evidence at the reserved root must also be this command's own host request by content.
    stage = released_host_stage(tmp_path / "one", result_for(tmp_path / "one", FRESH_ID), identity=identity)
    sealed = (stage / "request.yaml").read_bytes()
    foreign = deepcopy(unit_cell())
    foreign["nodes"][0]["geometry"]["parameters"]["size"][0] *= 2
    (stage / "request.yaml").write_text(yaml_io.dumps({"schema": "metaclaw.hfss-design-host-request/2",
        "simir": foreign, "run_root": str(tmp_path / "one"), "api_command_identity": identity}), encoding="utf-8")
    with pytest.raises(HfssApiError, match="belongs to another command") as caught:
        session.reconcile("step-1", tmp_path / "one")
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH and session._ledger.state("step-1") == "unknown"
    # Restoring the sealed request bytes restores the release's exact request binding.
    (stage / "request.yaml").write_bytes(sealed)
    assert session.reconcile("step-1", tmp_path / "one").solve_id == FRESH_ID


@pytest.mark.parametrize("release", [
    {"exitCode": 0, "timedOut": False, "processReleaseVerified": True, "jobTerminationPerformed": False},
    {"exitCode": 1, "timedOut": False, "processReleaseVerified": True, "jobTerminationPerformed": False,
     "resultIdentity": None, "failure": {"type": "ValueError", "message": "Qualified HFSS host failed"}}])
def test_reconcile_never_promotes_a_host_result_the_host_did_not_admit(tmp_path, release):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    session, prepared, _ = prepared_session(lost)
    unknown = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1").reply
    stage = tmp_path / "one-host"
    stage.mkdir()
    raw = yaml_io.dumps({"schema": result_transport.REQUEST_SCHEMA, "simir": unit_cell(),
                         "run_root": str(tmp_path / "one"),
                         "api_command_identity": identity_of(session, "step-1", unknown)},
                        sort_keys=True).encode("utf-8")
    (stage / "request.yaml").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (stage / "host-release.yaml").write_bytes(yaml_io.dumps(dict(release, requestSha256=digest)).encode("utf-8"))
    # A complete-looking result in the stage that the host never admitted.
    (stage / "result.yaml").write_bytes(yaml_io.dumps({"schema": result_transport.RESULT_SCHEMA,
        "requestSha256": digest, "result": result_for(tmp_path / "one", FRESH_ID)}).encode("utf-8"))
    if "failure" in release:  # h60f01 shape: exit 1, no terminal digest, verified release.
        reply = session.reconcile("step-1", tmp_path / "one")
        assert reply.native_status is NativeStatus.FAILED and reply.solve_id is None
        assert "without an admitted host result" in reply.error["message"]
    else:  # The earlier unsealed fixture shape: no request or identity binding.
        with pytest.raises(HfssApiError, match="completion fields") as caught:
            session.reconcile("step-1", tmp_path / "one")
        assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH and session._ledger.state("step-1") == "unknown"


def test_reference_backed_host_result_is_inspected_and_reconciled(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    session, prepared, _ = prepared_session(lost)
    unknown = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1").reply
    # Above the 16 MiB inline bound the host publishes one owned payload behind a reference.
    large = dict(result_for(tmp_path / "one", FRESH_ID), bulk="0" + "f" * (17 * 1024 * 1024))
    stage = released_host_stage(tmp_path / "one", large, identity=identity_of(session, "step-1", unknown))
    assert (stage / "result-payload.yaml").is_file()
    assert client.inspect_run(tmp_path / "one")["host_result"]["execution_kind"] == "fresh_solve"
    reconciled = session.reconcile("step-1", tmp_path / "one")
    assert reconciled.native_status is NativeStatus.COMPLETED and reconciled.solve_id == FRESH_ID


def test_recovery_binds_the_exact_original_command_identity(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    session, prepared, executor = prepared_session(lost)
    unknown = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-0").reply
    identity = identity_of(session, "step-0", unknown)
    assert executor.calls[0]["identity"] == identity
    # A same-key retry carries a new request id and dispatches nothing; recovery binds the original id only.
    with pytest.raises(HfssApiError) as caught:
        session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-0")
    assert caught.value.code is ErrorCode.UNKNOWN_COMPLETION and len(executor.calls) == 1
    stage = released_host_stage(tmp_path / "one", result_for(tmp_path / "one", FRESH_ID), identity=identity)
    sealed = (stage / "request.yaml").read_bytes()
    request = yaml_io.loads(sealed)
    cases = [("other_session", dict(identity, session_id="another-session")),
             ("other_key", dict(identity, operation_key="step-9")),
             ("retry_request", dict(identity, request_id="hfss-request-retry")),
             ("partial", {"session_id": identity["session_id"]}),
             ("extra_key", dict(identity, module="os")),
             ("empty", {}), ("text", "step-0"), ("null", None)]
    for name, recorded in cases:
        (stage / "request.yaml").write_text(yaml_io.dumps(dict(request, api_command_identity=recorded)),
                                            encoding="utf-8")
        with pytest.raises(HfssApiError, match="API command identity") as caught:
            session.reconcile("step-0", tmp_path / "one")
        assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH, name
        assert session._ledger.state("step-0") == "unknown", name
    # Evidence without any identity (legacy or compatible-route shape) stays inspectable, never recoverable.
    legacy = {key: value for key, value in request.items() if key != "api_command_identity"}
    (stage / "request.yaml").write_text(yaml_io.dumps(legacy), encoding="utf-8")
    with pytest.raises(HfssApiError, match="carries no API command identity") as caught:
        session.reconcile("step-0", tmp_path / "one")
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH and session._ledger.state("step-0") == "unknown"
    assert client.inspect_run(tmp_path / "one")["host_result"]["execution_id"] == FRESH_ID
    # The exact original identity recovers, preserving the original request, run and solve identities.
    (stage / "request.yaml").write_bytes(sealed)
    reconciled = session.reconcile("step-0", tmp_path / "one")
    assert reconciled.request_id == unknown.request_id and reconciled.solve_id == reconciled.run_id == FRESH_ID
    replay = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-0")
    assert_retry_reply(replay.reply, reconciled)
    assert replay.receipt is None and len(executor.calls) == 1


def test_another_sessions_identical_run_at_the_same_root_is_never_adopted(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    later, prepared, _ = prepared_session(lost)
    later.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="kB")
    # An earlier session's completed run at this root: identical SimIR, its own exact command identity.
    earlier = {"session_id": "earlier-session", "operation_key": "kA", "request_id": "earlier-session-request-1"}
    released_host_stage(tmp_path / "one", result_for(tmp_path / "one", FRESH_ID), identity=earlier)
    with pytest.raises(HfssApiError, match="identity differs") as caught:
        later.reconcile("kB", tmp_path / "one")
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH and later._ledger.state("kB") == "unknown"
    # The Rust recovery path refuses the same evidence for a new owner: the identity is taken from the
    # original command the client restored, never from the binding payload.
    original = rust_native(Operation.SOLVE_FRESH, unit_cell(), session="new-unrelated-session")
    _, path = rust_recovery(tmp_path / "recovery", original, tmp_path / "one", unit_cell())
    reply = worker.answer(path, executor=forbidden)
    assert reply.error["code"] == "ownership_mismatch" and reply.payload is None
    assert "identity differs" in reply.error["message"]
    # Read-only inspection still sees the retained evidence.
    assert client.inspect_run(tmp_path / "one")["host_result"]["execution_id"] == FRESH_ID
    closing = later.close()
    assert closing.payload["unresolved_operations"] == ["kB"]


def test_reconcile_after_restart_requires_the_persisted_original_command(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    ledger = tmp_path / "ledger"
    first = client.HfssSession(session_id="session-restart", ledger_root=ledger, executor=Executor(lost, lost))
    _, prepared = first.prepare(unit_cell())
    unknown = first.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-0").reply
    original = first._history[-1]["command"]
    assert original.request_id == unknown.request_id
    released_host_stage(tmp_path / "one", result_for(tmp_path / "one", FRESH_ID),
                        identity=identity_of(first, "step-0", unknown))
    # A reservation written before original request ids were recorded cannot gain a new ownership claim.
    first.solve_fresh(prepared, run_root=tmp_path / "two", operation_key="step-legacy")
    legacy_command = first._history[-1]["command"]
    reserved = first._ledger._path("step-legacy", "reserved")
    record = json.loads(reserved.read_bytes())
    record.pop("request_id")
    reserved.write_bytes(json.dumps(record).encode("utf-8"))
    restarted = client.HfssSession(session_id="session-restart", ledger_root=ledger, executor=Executor())
    assert restarted._ledger.reservation("step-0")["request_id"] == original.request_id
    with pytest.raises(HfssApiError, match="original native command"):
        restarted.reconcile("step-0", tmp_path / "one")
    retry = Command.from_mapping(dict(original.to_mapping(), request_id="session-restart-retry"))
    with pytest.raises(HfssApiError, match="differs from the reservation") as caught:
        restarted.reconcile("step-0", tmp_path / "one", command=retry)
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH and restarted._ledger.state("step-0") == "unknown"
    with pytest.raises(HfssApiError, match="no complete original command identity") as caught:
        restarted.reconcile("step-legacy", tmp_path / "two", command=legacy_command)
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH and restarted._ledger.state("step-legacy") == "unknown"
    reconciled = restarted.reconcile("step-0", tmp_path / "one", command=original)
    assert reconciled.solve_id == FRESH_ID and reconciled.request_id == original.request_id
    assert restarted.close().payload["unresolved_operations"] == ["step-legacy"]


def forbidden(*args, **kwargs):
    pytest.fail("managed host reached")


def rust_native(operation, simir, *, session="rust-session"):
    """An original native command as metaclaw-hfss reserves it (software fixture)."""
    return Command(request_id=session + "-request-1", operation_key=session + "-operation-1", operation=operation,
                   session_id=session, payload_ref="payload.json", **client.command_bindings(operation, simir))


def rust_recovery(directory, original, run_root, simir, *, original_run_root=None, binding_root=None,
                  session=None):
    """The typed recovery inspection laid out exactly as metaclaw-hfss writes it."""
    directory.mkdir(parents=True)
    binding = {"run_root": str(binding_root or run_root), "original_run_root": original_run_root,
               "plan_identity": client.plan_identity(simir)}
    payload = {"run_root": str(run_root), "recover": {"schema": client.RECOVERY_REQUEST_SCHEMA,
                                                      "command": original.to_mapping(), "binding": binding}}
    (directory / "payload.json").write_text(json.dumps(payload), encoding="utf-8")
    session = session or original.session_id
    command = Command(request_id=session + "-request-2", operation_key=session + "-operation-2",
                      operation="inspect", session_id=session, payload_ref="payload.json")
    (directory / "command.json").write_bytes(protocol.encode_command(command))
    return command, directory / "command.json"


def recovered(reply, command, original):
    """The original command's reply carried by one read-only recovery inspection."""
    assert reply.request_id == command.request_id and reply.operation is Operation.INSPECT and reply.succeeded
    assert reply.native_status is NativeStatus.NOT_RUN and not reply.artifacts and reply.solve_id is None
    assert len(protocol.encode_reply(reply)) <= protocol.MAX_MESSAGE_BYTES
    assert reply.payload["schema"] == client.RECOVERY_SCHEMA
    assert reply.payload["operation_key"] == original.operation_key
    answer = protocol.Reply.from_mapping(reply.payload["reply"])
    # The recovered reply answers the original request, never the inspection.
    assert answer.request_id == original.request_id and answer.operation is original.operation
    return answer


def test_rust_recovery_inspection_recovers_the_admitted_result_without_native_work(tmp_path):
    simir, root = unit_cell(), tmp_path / "one"
    original = rust_native(Operation.SOLVE_FRESH, simir)
    released_host_stage(root, result_for(root, FRESH_ID), identity=client.command_identity(original))
    command, path = rust_recovery(tmp_path / "recovery", original, root, simir)
    reply = worker.answer(path, executor=forbidden)
    answer = recovered(reply, command, original)
    assert answer.native_status is NativeStatus.COMPLETED and answer.solve_id == answer.run_id == FRESH_ID
    assert answer.original_solve_id is None and answer.artifacts[0].role == "production_complex_rf"
    # Release facts observed at the root; completion and cleanup stay separate records.
    assert answer.payload["cleanup"] == protocol.cleanup_record(
        native_session_release=True, supervisor_job_release=True, host_job_release=True)
    evidence = reply.payload["evidence"]
    assert protocol.same_root(evidence["run_root"], root) and evidence["host_recovery"]["result_admitted"] is True
    assert evidence["host_recovery"]["transport"] == "inline"


def test_rust_recovery_inspection_keeps_the_original_owner_of_a_referenced_extraction(tmp_path):
    original_root, root = tmp_path / "original", tmp_path / "extract"
    simir = rfic_extraction(original_root)
    original = rust_native(Operation.EXTRACT, simir)
    # Above the 16 MiB inline bound the host publishes one owned payload behind a reference.
    large = dict(result_for(root, EXTRACT_ID, kind="extraction_only", original=FRESH_ID),
                 bulk="0" + "f" * (17 * 1024 * 1024))
    stage = released_host_stage(root, large, simir=simir, identity=client.command_identity(original))
    assert (stage / "result-payload.yaml").is_file()
    command, path = rust_recovery(tmp_path / "recovery", original, root, simir,
                                  original_run_root=str(original_root))
    reply = worker.answer(path, executor=forbidden)
    answer = recovered(reply, command, original)
    assert answer.native_status is NativeStatus.COMPLETED and answer.execution_kind.value == "extraction_only"
    assert answer.solve_id is None and answer.original_solve_id == FRESH_ID and answer.run_id == EXTRACT_ID
    ownership = answer.payload["execution_ownership"]
    assert ownership["primary"]["original_solve_id"] == FRESH_ID and ownership["fresh_auxiliary_analyze_calls"] == 0
    assert reply.payload["evidence"]["host_recovery"]["transport"] == "reference"
    # The reserved original run root is part of the binding.
    _, path = rust_recovery(tmp_path / "elsewhere", original, root, simir,
                            original_run_root=str(tmp_path / "another-original"))
    assert worker.answer(path, executor=forbidden).error["code"] == "ownership_mismatch"


def test_rust_recovery_inspection_refuses_unreleased_foreign_or_unbound_evidence(tmp_path):
    simir = unit_cell()
    original = rust_native(Operation.SOLVE_FRESH, simir)
    unreleased = tmp_path / "unreleased"
    unreleased.mkdir()
    (tmp_path / "unreleased-host").mkdir()
    (tmp_path / "unreleased-host" / "host-release.yaml").write_text(yaml_io.dumps({
        "exitCode": None, "timedOut": True, "processReleaseVerified": False, "jobTerminationPerformed": True}),
        encoding="utf-8")
    foreign_root = tmp_path / "foreign"
    foreign = deepcopy(simir)
    foreign["nodes"][0]["geometry"]["parameters"]["size"][0] *= 2
    identity = client.command_identity(original)
    released_host_stage(foreign_root, result_for(foreign_root, FRESH_ID), simir=foreign, identity=identity)
    released = tmp_path / "released"
    released_host_stage(released, result_for(released, FRESH_ID), identity=identity)
    legacy = tmp_path / "legacy"
    released_host_stage(legacy, result_for(legacy, FRESH_ID))
    plan_command = Command(request_id="rust-session-request-9", operation_key="rust-session-operation-9",
                           operation="plan", session_id="rust-session", payload_ref="payload.json")
    other_request = Command.from_mapping(dict(original.to_mapping(), request_id="rust-session-request-retry"))
    other_key = Command.from_mapping(dict(original.to_mapping(), operation_key="rust-session-operation-9"))
    cases = [
        # No sealed report and no verified managed release: completion stays unknown.
        (dict(original=original, run_root=unreleased), "unknown_completion"),
        # The host request at the reserved root carries another physical request.
        (dict(original=original, run_root=foreign_root), "ownership_mismatch"),
        # The evidence root is not the root the reservation bound.
        (dict(original=original, run_root=released, binding_root=tmp_path / "other"), "ownership_mismatch"),
        (dict(original=original, run_root=released, session="rust-other-session"), "ownership_mismatch"),
        (dict(original=plan_command, run_root=released), "invalid_input"),
        # The host request names the original command exactly: a retry's request id or another key differs.
        (dict(original=other_request, run_root=released), "ownership_mismatch"),
        (dict(original=other_key, run_root=released), "ownership_mismatch"),
        # Evidence without an API command identity stays inspectable but satisfies no recovery claim.
        (dict(original=original, run_root=legacy), "ownership_mismatch"),
    ]
    for index, (case, code) in enumerate(cases):
        command, path = rust_recovery(tmp_path / f"recovery-{index}", simir=simir, **case)
        reply = worker.answer(path, executor=forbidden)
        assert reply.request_id == command.request_id and reply.error["code"] == code, (index, reply.error)
        assert reply.payload is None and reply.native_status is NativeStatus.NOT_RUN
    assert client.inspect_run(legacy)["host_result"]["execution_id"] == FRESH_ID


def test_rust_recovery_inspection_reports_an_unadmitted_host_result_precisely_as_failed(tmp_path):
    simir, root = unit_cell(), tmp_path / "one"
    original = rust_native(Operation.SOLVE_FRESH, simir)
    root.mkdir()
    stage = tmp_path / "one-host"
    stage.mkdir()
    raw = yaml_io.dumps({"schema": result_transport.REQUEST_SCHEMA, "simir": simir, "run_root": str(root),
                         "api_command_identity": client.command_identity(original)},
                        sort_keys=True).encode("utf-8")
    (stage / "request.yaml").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (stage / "host-release.yaml").write_bytes(yaml_io.dumps({
        "requestSha256": digest, "exitCode": 1, "timedOut": False, "processReleaseVerified": True,
        "jobTerminationPerformed": False, "resultIdentity": None,
        "failure": {"type": "ValueError", "message": "Qualified HFSS host failed"}}).encode("utf-8"))
    # A complete-looking result in the stage that the host never admitted.
    (stage / "result.yaml").write_bytes(yaml_io.dumps({"schema": result_transport.RESULT_SCHEMA,
        "requestSha256": digest, "result": result_for(root, FRESH_ID)}).encode("utf-8"))
    command, path = rust_recovery(tmp_path / "recovery", original, root, simir)
    answer = recovered(worker.answer(path, executor=forbidden), command, original)
    assert answer.native_status is NativeStatus.FAILED and answer.solve_id is None and not answer.artifacts
    assert answer.error["code"] == "native_failure" and "without an admitted host result" in answer.error["message"]
    # Only the managed host's owned-process release was observed.
    assert answer.payload["cleanup"] == protocol.cleanup_record(host_job_release=True)


def test_failure_before_and_after_native_launch_is_distinguished(tmp_path):
    def refused(root):
        return {"success": False, "stage": "canonical_launch_failed", "message": "license refused"}
    def failed(root):
        (Path(root) / "evidence").mkdir(parents=True)
        (Path(root) / "evidence/canonical-host-outcome.yaml").write_text("accepted: false\n")
        return {"success": False, "stage": "native_worker_failed", "execution_id": FRESH_ID, "message": "solve failed"}
    session, prepared, _ = prepared_session(refused, failed)
    before = session.solve_fresh(prepared, run_root=tmp_path / "one").reply
    after = session.solve_fresh(prepared, run_root=tmp_path / "two").reply
    assert before.native_status is NativeStatus.NOT_RUN and before.error["message"] == "license refused"
    assert after.native_status is NativeStatus.FAILED and after.run_id == FRESH_ID and not after.artifacts


def test_solve_fresh_never_accepts_a_replay_result(tmp_path):
    session, prepared, _ = prepared_session(
        lambda root: result_for(root, EXTRACT_ID, kind="extraction_only", original=FRESH_ID))
    outcome = session.solve_fresh(prepared, run_root=tmp_path / "one")
    assert outcome.reply.native_status is NativeStatus.FAILED and outcome.receipt is None
    assert outcome.reply.error["code"] == "protocol_mismatch" and "not promoted" in outcome.reply.error["message"]


def test_extraction_is_linked_to_its_identified_original_solve(tmp_path):
    session, prepared, _ = prepared_session(
        lambda root: result_for(root, FRESH_ID),
        lambda root: result_for(root, EXTRACT_ID, kind="extraction_only", original=FRESH_ID),
        lambda root: result_for(root, "design-" + "4" * 32, kind="extraction_only", original="design-" + "9" * 32))
    solved = session.solve_fresh(prepared, run_root=tmp_path / "original").receipt
    extracted = session.extract(solved, rfic_extraction(tmp_path / "original"), run_root=tmp_path / "extract")
    assert isinstance(extracted.receipt, ExtractionReceipt) and extracted.receipt.original_solve_id == solved.solve_id
    assert extracted.reply.solve_id is None and extracted.receipt.fresh_solve_performed is False
    with pytest.raises(HfssApiError, match="not bound"):
        session.extract(solved, rfic_extraction(tmp_path / "elsewhere"), run_root=tmp_path / "x")
    with pytest.raises(HfssApiError, match="extraction chains"):
        session.extract(extracted.receipt, rfic_extraction(tmp_path / "extract"), run_root=tmp_path / "y")
    with pytest.raises(HfssApiError, match="another original solve"):
        session.extract(solved, rfic_extraction(tmp_path / "original"), run_root=tmp_path / "extract-2")
    with pytest.raises(HfssApiError, match="never solve_fresh"):
        _, retained = session.prepare(rfic_extraction(tmp_path / "original"))
        session.solve_fresh(retained, run_root=tmp_path / "z")


def test_session_is_a_serialized_actor_and_cancel_targets_its_own_command(tmp_path):
    started, release = threading.Event(), threading.Event()
    def blocking(root):
        started.set()
        assert release.wait(10)
        return result_for(root, FRESH_ID)
    session, prepared, executor = prepared_session(blocking)
    outcome = {}
    worker = threading.Thread(target=lambda: outcome.update(value=session.solve_fresh(prepared, run_root=tmp_path / "a")))
    worker.start()
    assert started.wait(10)
    with pytest.raises(HfssApiError) as caught:
        session.capabilities()
    assert caught.value.code is ErrorCode.RESOURCE_UNAVAILABLE
    with pytest.raises(HfssApiError, match="in flight"):
        session.close()
    cancel = session.cancel()
    assert cancel.succeeded and cancel.payload["requested"] is True and executor.calls[0]["cancellation"].is_set()
    release.set()
    worker.join(10)
    # A host that finished anyway reports its observed completion; nothing is rewritten.
    assert outcome["value"].reply.native_status is NativeStatus.COMPLETED
    assert session.cancel().error["code"] == "invalid_input"
    closing = session.close()
    assert closing.succeeded and closing.payload["cleanup_verified"] is True
    assert closing.payload["client_process_terminations"] == 0
    with pytest.raises(HfssApiError, match="closed"):
        session.capabilities()


def test_cancelled_host_reports_observed_transitions(tmp_path):
    def interrupted(root):
        stage = Path(str(root) + "-host")
        stage.mkdir(parents=True)
        (stage / "host-release.yaml").write_text(yaml_io.dumps({"exitCode": None, "timedOut": False,
            "processReleaseVerified": True, "jobTerminationPerformed": True,
            "failure": {"type": "InterruptedError", "message": "cancelled"}}), encoding="utf-8")
        raise InterruptedError("Managed HFSS host cancelled; only its owned process tree may be terminated")
    session, prepared, _ = prepared_session(interrupted)
    reply = session.solve_fresh(prepared, run_root=tmp_path / "one").reply
    assert reply.native_status is NativeStatus.CANCELLED and reply.error["code"] == "cancelled"
    observed = {key: reply.payload[key] for key in ("schema", "acknowledged", "stopped", "cleaned")}
    assert observed == {"schema": client.CANCELLATION_SCHEMA, "acknowledged": True, "stopped": True,
                        "cleaned": True}
    # Only the managed host's Job release was observed; no native acknowledgement is invented.
    assert reply.payload["cleanup"] == protocol.cleanup_record(host_job_release=True)
    closing = session.close()
    assert closing.payload["cleanup_verified"] is True
    assert closing.payload["native_runs"][0]["basis"] == "owned_process_tree_release"


def test_compatibility_entry_preserves_results_and_exceptions(tmp_path):
    original = {"success": False, "stage": "test_only"}
    value = client.run_compat({"design": 1}, tmp_path / "native", allow_launch=True, timeout_seconds=60,
                              log=lambda _: None, progress=None, cancellation=None,
                              executor=lambda *args, **kwargs: dict(original))
    assert {key: item for key, item in value.items() if key != client.COMPAT_REPLY_KEY} == original
    reply = value[client.COMPAT_REPLY_KEY]
    assert reply["operation"] == "solve_fresh" and reply["native_status"] == "not_run"
    assert reply["error"]["code"] == "native_failure"
    def unregistered(*args, **kwargs):
        raise ValueError("Python support for HFSS is not registered")
    with pytest.raises(ValueError, match="not registered") as caught:
        client.run_compat({}, tmp_path / "native2", allow_launch=True, timeout_seconds=60, log=lambda _: None,
                          progress=None, cancellation=None, executor=unregistered)
    assert caught.value.hfss_api_reply["error"]["code"] == "invalid_input"
    seen = {}
    def preflight(simir, run_root, **kwargs):
        seen.update(kwargs)
        return {"success": True, "stage": "bound_preflight_verified", "run_dir": str(run_root)}
    value = client.run_compat({}, tmp_path / "native3", allow_launch=False, timeout_seconds=60, log=lambda _: None,
                              progress=None, cancellation=None, executor=preflight)
    assert seen["cancellation"] is None and value[client.COMPAT_REPLY_KEY]["operation"] == "prepare"
    assert value[client.COMPAT_REPLY_KEY]["error"] is None


@pytest.mark.parametrize("missing", ["native_cleanup", "host_release", "failed_release"])
def test_close_never_verifies_cleanup_from_missing_evidence(tmp_path, missing):
    def completed(root):
        value = result_for(root, FRESH_ID)
        if missing == "native_cleanup":
            value["native_report"].pop("release_desktop")
        elif missing == "host_release":
            value.pop("host_execution")
        else:
            value["native_report"]["release_desktop"]["success"] = False
        return value
    session, prepared, _ = prepared_session(completed)
    assert session.solve_fresh(prepared, run_root=tmp_path / "one").reply.native_status is NativeStatus.COMPLETED
    closing = session.close()
    assert closing.payload["cleanup_verified"] is False and closing.error["code"] == "cleanup_failed"
    assert closing.payload["native_runs"][0]["cleanup_verified"] is False
    assert closing.payload["client_process_terminations"] == 0


def test_restarted_close_reports_inherited_unknown_operations(tmp_path):
    def lost(root):
        Path(root).mkdir()
        raise RuntimeError("transport lost after launch")
    ledger = tmp_path / "ledger"
    first = client.HfssSession(session_id="session-restart", ledger_root=ledger, executor=Executor(lost))
    _, prepared = first.prepare(unit_cell())
    first.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1")
    restarted = client.HfssSession(session_id="session-restart", ledger_root=ledger, executor=Executor())
    closing = restarted.close()
    assert closing.payload["commands"] == 0 and closing.payload["completion_resolved"] is False
    assert closing.payload["unresolved_operations"] == ["step-1"] and closing.payload["cleanup_verified"] is False
    # The durable unknown reply keeps its (empty) release facts across the restart.
    row = closing.payload["native_runs"][0]
    assert row["completion"] == "unknown" and row["missing"] == ["owned_process_tree_release"]


def fake_completed(root, *, native=True, supervisor=True):
    """A completed fake managed result with chosen release facts (software fixture)."""
    value = result_for(root, FRESH_ID)
    if native is None:
        value["native_report"].pop("release_desktop")
    else:
        value["native_report"]["release_desktop"]["success"] = native
    if supervisor is None:
        value.pop("host_execution")
    return value


@pytest.mark.parametrize("native", [None, False])
def test_restarted_close_keeps_completed_runs_without_native_release_unverified(tmp_path, native):
    ledger = tmp_path / "ledger"
    executor = Executor(lambda root: fake_completed(root, native=native))
    session = client.HfssSession(session_id="session-durable", ledger_root=ledger, executor=executor)
    _, prepared = session.prepare(unit_cell())
    reply = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1").reply
    assert reply.native_status is NativeStatus.COMPLETED
    assert reply.payload["cleanup"]["native_session_release"] is native
    closings = [session.close()]
    restarted = client.HfssSession(session_id="session-durable", ledger_root=ledger, executor=Executor())
    closings.append(restarted.close())
    for closing in closings:
        row = closing.payload["native_runs"][0]
        assert closing.payload["cleanup_verified"] is False and closing.error["code"] == "cleanup_failed"
        assert row["completion"] == "completed" and row["native_session_release"] is native
        assert row["missing"] == ["native_session_release"]
        assert row["failed"] == ([] if native is None else ["native_session_release"])
        assert "native_session_release" in closing.error["message"]


def test_released_run_closes_verified_in_the_same_and_a_restarted_session(tmp_path):
    def released(root):
        value = result_for(root, FRESH_ID)
        stage = Path(str(root) + "-host")
        stage.mkdir()
        (stage / "host-release.yaml").write_text(yaml_io.dumps({"exitCode": 0, "timedOut": False,
            "processReleaseVerified": True, "jobTerminationPerformed": False}), encoding="utf-8")
        return value
    ledger = tmp_path / "ledger"
    session = client.HfssSession(session_id="session-real", ledger_root=ledger, executor=Executor(released))
    _, prepared = session.prepare(unit_cell())
    reply = session.solve_fresh(prepared, run_root=tmp_path / "one", operation_key="step-1").reply
    assert reply.payload["cleanup"] == protocol.cleanup_record(
        native_session_release=True, supervisor_job_release=True, host_job_release=True)
    first = session.close()
    restarted = client.HfssSession(session_id="session-real", ledger_root=ledger, executor=Executor())
    for closing in (first, restarted.close()):
        assert closing.succeeded and closing.payload["cleanup_verified"] is True
        assert closing.payload["completion_resolved"] is True
        row = closing.payload["native_runs"][0]
        assert row["basis"] == "native_session_and_owned_process_tree_release" and row["run_id"] == FRESH_ID


def test_failed_execution_closes_on_job_release_without_claiming_native_release(tmp_path):
    def failed(root):
        (Path(root) / "evidence").mkdir(parents=True)
        (Path(root) / "evidence/canonical-host-outcome.yaml").write_text("accepted: false\n")
        return {"success": False, "stage": "native_worker_failed", "execution_id": FRESH_ID,
                "message": "solve failed", "native_report": {"release_desktop": {"success": False}},
                "host_execution": {"accepted": False, "process_release_verified": True}}
    session, prepared, _ = prepared_session(failed)
    reply = session.solve_fresh(prepared, run_root=tmp_path / "one").reply
    assert reply.native_status is NativeStatus.FAILED
    assert reply.payload["cleanup"] == protocol.cleanup_record(native_session_release=False,
                                                               supervisor_job_release=True)
    closing = session.close()
    row = closing.payload["native_runs"][0]
    assert closing.payload["cleanup_verified"] is True and row["basis"] == "owned_process_tree_release"
    assert row["native_session_release"] is False and row["failed"] == ["native_session_release"]


def test_pre_dispatch_refusal_owns_no_native_resources(tmp_path):
    (tmp_path / "existing").mkdir()
    session, prepared, executor = prepared_session()
    reply = session.solve_fresh(prepared, run_root=tmp_path / "existing").reply
    assert reply.native_status is NativeStatus.NOT_RUN and executor.calls == []
    assert reply.payload["cleanup"] == protocol.cleanup_record()
    closing = session.close()
    assert closing.succeeded and closing.payload["native_runs"][0]["basis"] == "no_native_work"


def test_pre_dispatch_cancellation_never_enters_the_managed_host(tmp_path):
    executor = Executor()
    session = client.HfssSession(session_id="session-cancel", executor=executor)
    simir = unit_cell()
    identity = client.plan(simir)["identity"]
    command = Command(request_id="request-cancelled", operation_key="operation-cancelled", operation="solve_fresh",
                      session_id="session-cancel", payload_ref="request.yaml",
                      expected_model_sha256=identity["physical"], expected_source_sha256=identity["source"],
                      output_scope_sha256=identity["output_scope"])
    requested = threading.Event()
    requested.set()
    reply = session.handle(command, {"simir": simir, "run_root": str(tmp_path / "run"), "allow_launch": True},
                           cancellation=requested)
    assert reply.native_status is NativeStatus.NOT_RUN and reply.error["code"] == "cancelled"
    assert executor.calls == [] and not (tmp_path / "run").exists()


def antenna_retained(**diagnostics):
    """Minimal retained-export antenna request (classification only; never planned or launched)."""
    numerics = {"execution_policy": "isolated_readonly_dso_v1",
                "retained_export": {"action": "reopen_existing_solution_only", "source_run_root": "C:/original"},
                **diagnostics}
    return {"metadata": {"canonical_design": {"kind": "antenna_scene", "request_sha256": "0" * 64,
                                              "request": {"hfss_numerics": numerics}}}}


def retained_result(root, *, records=None, primary_analyze=False):
    value = result_for(root, EXTRACT_ID, kind="extraction_only", original=FRESH_ID)
    value["native_report"]["setups"] = [{"analyze_setup_returned_true": primary_analyze,
                                         "resource_solve": {"native_analyze_completed": primary_analyze}}]
    value["native_report"].update(records or {})
    return value


def compat_reply(tmp_path, simir, result):
    value = client.run_compat(simir, tmp_path / "native", allow_launch=True, timeout_seconds=60, log=lambda _: None,
                              progress=None, cancellation=None, executor=lambda doc, root, **kwargs: result(root))
    return value, value[client.COMPAT_REPLY_KEY]


@pytest.mark.parametrize("diagnostic,records,calls", [
    (None, None, 0),
    ("algebraic_diagnostic", {"algebraic_diagnostic": {"status": "completed", "auxiliary_analyze_calls": 1}}, 1),
    ("trace_rank_diagnostic", {"auxiliary_trace_rank": {"status": "completed", "auxiliary_analyze_calls": 1}}, 1),
    ("mesh_only_diagnostic", {"mesh_only_diagnostic": {"status": "completed", "analyze_calls": 0,
                                                       "cases": [{"id": "original", "generate_mesh": {}}]}}, 0),
])
def test_retained_export_keeps_auxiliary_native_work_explicitly_separate(tmp_path, diagnostic, records, calls):
    simir = antenna_retained(**({diagnostic: {"software_fixture": True}} if diagnostic else {}))
    planned = client._declared_auxiliary(simir)
    assert [row["diagnostic"] for row in planned] == ([diagnostic] if diagnostic else [])
    _, raw = compat_reply(tmp_path, simir, lambda root: retained_result(root, records=records))
    reply = protocol.Reply.from_mapping(raw)
    assert reply.operation is Operation.EXTRACT and reply.native_status is NativeStatus.COMPLETED
    assert reply.solve_id is None and reply.original_solve_id == FRESH_ID and reply.run_id == EXTRACT_ID
    ownership = reply.payload["execution_ownership"]
    assert ownership["primary"] == {"execution_kind": "extraction_only", "original_solve_id": FRESH_ID,
                                    "production_export_role": "production_complex_rf", "analyze_calls": 0}
    assert ownership["fresh_auxiliary_analyze_calls"] == calls
    assert ownership["classification"] == ("extraction_with_auxiliary_fresh_solve" if calls else "extraction_only")
    for row in ownership["auxiliary"]:
        assert row["production_output"] is False and row["timing_eligible"] is False
        assert (row["execution_kind"], row["solve_owner_run_id"]) == (("fresh_solve", EXTRACT_ID) if calls else (None, None))
    if diagnostic == "mesh_only_diagnostic":
        assert ownership["auxiliary"][0]["native_mesh_generations"] == 1


@pytest.mark.parametrize("case", ["declared_not_observed", "observed_not_declared", "primary_analyze", "missing_count"])
def test_unclassifiable_retained_export_is_never_reported_as_extraction(tmp_path, case):
    declared = {"algebraic_diagnostic": {"software_fixture": True}} if case in ("declared_not_observed", "missing_count") else {}
    records = {"observed_not_declared": {"auxiliary_trace_rank": {"status": "completed", "auxiliary_analyze_calls": 1}},
               "missing_count": {"algebraic_diagnostic": {"status": "completed"}}}.get(case)
    value, reply = compat_reply(tmp_path, antenna_retained(**declared), lambda root: retained_result(
        root, records=records, primary_analyze=case == "primary_analyze"))
    assert reply["native_status"] == "failed" and reply["error"]["code"] == "protocol_mismatch"
    assert reply["artifacts"] == [] and reply["original_solve_id"] is None
    assert value["success"] is True  # the managed host's own result is returned unchanged


def write_sealed(root, report, manifest, *, seal=True):
    evidence = root / "evidence"
    evidence.mkdir(parents=True)
    raws = {}
    for name, value in (("hfss-run-report.yaml", report), ("hfss-output-manifest.yaml", manifest)):
        raws[name] = yaml_io.dumps(value).encode()
        (evidence / name).write_bytes(raws[name])
    pins = {"verified": True}
    for key, name in (("run_report", "hfss-run-report.yaml"), ("output_manifest", "hfss-output-manifest.yaml")):
        pins[key] = {"relative_path": "evidence/" + name, "sha256": hashlib.sha256(raws[name]).hexdigest(),
                     "byte_count": len(raws[name])}
    outcome = {"run_id": report["run_id"], "accepted": True}
    if seal:
        outcome["terminal_artifacts"] = pins
    (evidence / "canonical-host-outcome.yaml").write_text(yaml_io.dumps(outcome), encoding="utf-8")


def test_inspect_keeps_owner_extraction_and_failed_lifecycle_distinct(tmp_path):
    root = tmp_path / "run"
    final = {"path": str(root / "exports/antenna-complex-rf.yaml"), "sha256": "d" * 64, "size": 3}
    report = {"run_id": "design-test", "success": True, "status": "completed", "stage": "native_sweep_complete",
              "exported_files": [final], "antenna_complex_rf": final, "retained_solution_export_only": True,
              "antenna_retained_solution_export_only": True, "retained_solution_export_verified": True,
              "solver_execution_verified": False, "construction": {"original_native_run_id": "design-original"},
              "process_ownership": {"run_id": "design-test", "transport": "grpc_wnua",
                                    "process": {"process_id": 7, "creation_time": 1.0},
                                    "grpc_listener_endpoint": {"kind": "wnua_tcp_process_owned", "bind_scope": "wildcard"}},
              "release_desktop": {"run_id": "design-test", "success": True, "attempted": True}}
    write_sealed(root, report, {"run_id": "design-test", "exports": [final]})
    stage = tmp_path / "run-host"
    stage.mkdir()
    (stage / "result.yaml").write_text(yaml_io.dumps({"schema": "metaclaw.hfss-design-host-result/2",
        "requestSha256": "0" * 64, "result": {"success": False, "stage": "canonical_launch_failed",
                                              "message": "Antenna RF terminal binding differs"}}), encoding="utf-8")
    summary = client.inspect_run(root)
    assert summary["terminal_sealed"] is True and summary["run_id"] == "design-test"
    assert summary["execution"]["execution_kind"] == "extraction_only"
    assert summary["execution"]["original_solve_id"] == "design-original"
    assert summary["ownership"]["bind_scope"] == "wildcard"
    assert summary["production"]["status"] == {"production_complex_rf": "designated"}
    assert summary["host_result"]["success"] is False
    assert summary["host_result"]["message"] == "Antenna RF terminal binding differs"
    path = root / "evidence/hfss-run-report.yaml"
    path.write_bytes(path.read_bytes() + b"# drift\n")
    with pytest.raises(HfssApiError, match="sealed terminal identity") as caught:
        client.inspect_run(root)
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH


def test_inspect_refuses_conflicting_or_missing_owners(tmp_path):
    root = tmp_path / "run"
    write_sealed(root, {"run_id": "design-test", "success": False}, {"run_id": "design-other", "exports": []},
                 seal=False)
    with pytest.raises(HfssApiError, match="conflicting native owners") as caught:
        client.inspect_run(root)
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH
    with pytest.raises(HfssApiError, match="Not an owned HFSS run root"):
        client.inspect_run(tmp_path / "empty")
    with pytest.raises(HfssApiError, match="absolute"):
        client.inspect_run("relative/run")
