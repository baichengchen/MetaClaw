"""Protocol contracts: closed roster, typed errors, reply invariants and ledger."""
import json
import os

import pytest

from metaclaw_solvers.hfss.errors import ErrorCode, HfssApiError
from metaclaw_solvers.hfss.protocol import (
    ArtifactRecord, Command, ExecutionKind, ExtractionReceipt, FreshSolveReceipt, NativeStatus, Operation,
    OperationLedger, Reply, cleanup_assessment, cleanup_record, decode_command, decode_json, decode_reply,
    encode_command, encode_reply, error_reply, with_cleanup)

SHA = "a" * 64


def solve_command(**changes):
    value = dict(request_id="request-1", operation_key="operation-1", operation="solve_fresh",
                 session_id="session-1", expected_model_sha256=SHA, expected_source_sha256="b" * 64,
                 output_scope_sha256="c" * 64, payload_ref="request.yaml")
    value.update(changes)
    return Command(**value)


def fresh_reply(command, **changes):
    value = dict(request_id=command.request_id, operation=command.operation, execution_kind="fresh_solve",
                 native_status="completed", run_id="design-new", solve_id="design-new",
                 artifacts=(ArtifactRecord("production_complex_rf",
                                           os.path.abspath("run/exports/antenna-complex-rf.yaml"), "d" * 64, 10),),
                 production_export_role="production_complex_rf")
    value.update(changes)
    return Reply(**value)


def test_roster_is_closed_and_matches_the_contract():
    assert [operation.value for operation in Operation] == [
        "capabilities", "plan", "prepare", "solve_fresh", "extract", "inspect", "classify_reuse", "cancel", "close"]
    for unknown in ("eval", "import", "shell", "callback", "solve", "cached_solve", 7, None):
        with pytest.raises(HfssApiError) as caught:
            solve_command(operation=unknown)
        assert caught.value.code is ErrorCode.UNSUPPORTED


def test_command_round_trip_is_exact_and_rejects_extra_fields():
    command = solve_command()
    assert decode_command(encode_command(command)) == command
    raw = json.loads(encode_command(command))
    raw["module"] = "os"
    with pytest.raises(HfssApiError, match="fields differ") as caught:
        decode_command(json.dumps(raw).encode())
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH


@pytest.mark.parametrize("field", ["expected_model_sha256", "expected_source_sha256", "output_scope_sha256",
                                   "payload_ref"])
def test_native_commands_bind_actual_digests_and_payload(field):
    with pytest.raises(HfssApiError, match="requires") as caught:
        solve_command(**{field: None})
    assert caught.value.code is ErrorCode.INVALID_INPUT


@pytest.mark.parametrize("reference", ["../escape.json", "/absolute.json", "C:/drive.json", "a\\b.json",
                                       "a/./b.json", ".hidden", ""])
def test_payload_reference_stays_inside_the_owned_command_directory(reference):
    with pytest.raises(HfssApiError, match="payload_ref"):
        solve_command(payload_ref=reference)


@pytest.mark.parametrize("raw", [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":1e999}',
                                 b"\xff", b"[1,"])
def test_decoder_rejects_duplicates_nonfinite_and_malformed_bytes(raw):
    with pytest.raises(HfssApiError) as caught:
        decode_json(raw)
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH


def test_oversized_messages_point_to_artifact_files():
    with pytest.raises(HfssApiError, match="artifact files"):
        Reply(request_id="request-1", operation="capabilities", execution_kind="software_diagnostic",
              native_status="not_run", payload={"samples": "x" * (1024 * 1024)})


def test_errors_are_both_runtime_and_value_errors_for_compatibility_handlers():
    error = HfssApiError(ErrorCode.OWNERSHIP_MISMATCH, "foreign owner")
    assert isinstance(error, RuntimeError) and isinstance(error, ValueError)
    assert error.to_mapping() == {"code": "ownership_mismatch", "message": "foreign owner"}


def test_fresh_and_extraction_replies_cannot_be_promoted_into_each_other():
    command = solve_command()
    reply = fresh_reply(command)
    assert decode_reply(encode_reply(reply), command=command) == reply
    with pytest.raises(HfssApiError, match="solve_id"):
        fresh_reply(command, solve_id="design-other")
    with pytest.raises(HfssApiError, match="cannot report execution kind"):
        fresh_reply(command, execution_kind="extraction_only", solve_id=None, original_solve_id="design-old")
    extract = Command(request_id="request-2", operation_key="operation-2", operation="extract", session_id="session-1",
                      expected_source_sha256=SHA, output_scope_sha256=SHA, payload_ref="request.yaml")
    linked = Reply(request_id="request-2", operation="extract", execution_kind="extraction_only",
                   native_status="completed", run_id="design-new", original_solve_id="design-old")
    assert linked.solve_id is None
    with pytest.raises(HfssApiError, match="never carries a solve_id"):
        Reply(request_id="request-2", operation="extract", execution_kind="extraction_only",
              native_status="completed", run_id="design-new", solve_id="design-new", original_solve_id="design-old")
    with pytest.raises(HfssApiError, match="never carries a solve_id"):
        Reply(request_id="request-2", operation="extract", execution_kind="extraction_only",
              native_status="completed", run_id="design-new")
    assert extract.operation is Operation.EXTRACT


@pytest.mark.parametrize("status,code", [("unknown", "unknown_completion"), ("cancelled", "cancelled"),
                                         ("failed", "native_failure")])
def test_unfinished_native_replies_carry_errors_and_no_admitted_outputs(status, code):
    command = solve_command()
    reply = error_reply(command, HfssApiError(code, "not admitted"), native_status=NativeStatus(status),
                        run_id="design-new")
    assert reply.error["code"] == code and not reply.artifacts and reply.solve_id is None
    with pytest.raises(HfssApiError):
        fresh_reply(command, native_status=status, error={"code": code, "message": "x"})
    if status != "failed":
        with pytest.raises(HfssApiError, match="carries its error"):
            Reply(request_id=command.request_id, operation=command.operation, execution_kind="fresh_solve",
                  native_status=status, error={"code": "native_failure", "message": "wrong category"})


def test_unknown_completion_is_never_success():
    with pytest.raises(HfssApiError):
        Reply(request_id="request-1", operation="solve_fresh", execution_kind="fresh_solve", native_status="unknown")


def test_non_native_operations_cannot_report_native_work():
    with pytest.raises(HfssApiError, match="Non-native"):
        Reply(request_id="request-1", operation="plan", execution_kind="plan_only", native_status="completed")
    with pytest.raises(HfssApiError, match="cannot report execution kind"):
        Reply(request_id="request-1", operation="plan", execution_kind="fresh_solve", native_status="not_run")


def test_reply_must_answer_its_command():
    command = solve_command()
    with pytest.raises(HfssApiError, match="does not answer"):
        decode_reply(encode_reply(fresh_reply(command)), command=solve_command(request_id="request-other"))


def test_receipts_are_distinct_types_without_conversion():
    fresh = FreshSolveReceipt("session-1", "request-1", "operation-1", "design-new", "C:/run", 1)
    extraction = ExtractionReceipt("session-1", "request-2", "operation-2", "design-extract", "C:/run2", "design-new")
    assert fresh.fresh_solve_performed is True and fresh.solve_id == "design-new"
    assert extraction.fresh_solve_performed is False and not hasattr(extraction, "solve_id")
    assert extraction.subtype == "production_export" and extraction.auxiliary_fresh_solve_performed is False
    mixed = ExtractionReceipt("session-1", "request-3", "operation-3", "design-mixed", "C:/run3", "design-new",
                              auxiliary_fresh_analyze_calls=1)
    # Auxiliary Analyze calls stay separate; the extraction is still not a fresh solve.
    assert mixed.auxiliary_fresh_solve_performed is True and mixed.fresh_solve_performed is False
    with pytest.raises(HfssApiError):
        ExtractionReceipt("session-1", "request-3", "operation-3", "design-mixed", "C:/run3", "design-new",
                          auxiliary_fresh_analyze_calls=-1)
    assert not isinstance(extraction, FreshSolveReceipt) and not isinstance(fresh, ExtractionReceipt)
    with pytest.raises(HfssApiError):
        ExtractionReceipt("session-1", "request-2", "operation-2", "design-x", "C:/run2", "design-x")
    with pytest.raises(HfssApiError):
        FreshSolveReceipt("session-1", "request-1", "operation-1", "design-new", "C:/run", 0)


ROOT = {"run_root": os.path.normcase(os.path.abspath("run-one")), "request": "f" * 64, "diagnostic": None}


def assert_answers_retry(answered, original, retry):
    """A retry reply is protocol-valid for the retry and keeps the original ownership."""
    assert decode_reply(encode_reply(answered), command=retry) == answered
    assert (answered.run_id, answered.solve_id, answered.original_solve_id, answered.artifacts) == (
        original.run_id, original.solve_id, original.original_solve_id, original.artifacts)
    assert answered.payload["idempotent_replay"] == {"original_request_id": original.request_id,
                                                     "native_work_performed": False}


def test_ledger_answers_retries_under_their_own_request_and_refuses_key_reuse():
    ledger = OperationLedger()
    command = solve_command()
    assert ledger.begin(command, scope=ROOT) is None
    retry = solve_command(request_id="request-retry")
    with pytest.raises(HfssApiError) as caught:
        ledger.begin(retry, scope=ROOT)
    assert caught.value.code is ErrorCode.RESOURCE_UNAVAILABLE
    reply = ledger.finish(command, fresh_reply(command))
    assert_answers_retry(ledger.begin(retry, scope=ROOT), reply, retry)
    assert ledger.begin(command, scope=ROOT) is reply
    for changed, scope in ((solve_command(request_id="request-3", output_scope_sha256="e" * 64), ROOT),
                           (retry, dict(ROOT, run_root=os.path.abspath("run-two"))),
                           (retry, dict(ROOT, request="0" * 64)), (retry, None)):
        with pytest.raises(HfssApiError, match="different command, run root or request") as caught:
            ledger.begin(changed, scope=scope)
        assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH


def test_unknown_completion_blocks_resubmission_until_reconciled_from_its_own_root():
    ledger = OperationLedger()
    command = solve_command()
    ledger.begin(command, scope=ROOT)
    unknown = error_reply(command, HfssApiError("unknown_completion", "transport lost"),
                          native_status=NativeStatus.UNKNOWN)
    ledger.finish(command, unknown)
    assert ledger.state(command.operation_key) == "unknown" and ledger.unresolved() == ["operation-1"]
    retry = solve_command(request_id="request-retry")
    with pytest.raises(HfssApiError) as caught:
        ledger.begin(retry, scope=ROOT)
    assert caught.value.code is ErrorCode.UNKNOWN_COMPLETION
    with pytest.raises(HfssApiError, match="evidence"):
        ledger.reconcile(command, fresh_reply(command), evidence={})
    with pytest.raises(HfssApiError, match="reserved run root") as caught:
        ledger.reconcile(command, fresh_reply(command), evidence={"run_root": os.path.abspath("unrelated")})
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH
    with pytest.raises(HfssApiError, match="reserved command"):
        ledger.reconcile(command, fresh_reply(retry), evidence={"run_root": "run-one"})
    reconciled = ledger.reconcile(command, fresh_reply(command), evidence={"run_root": "run-one"})
    assert_answers_retry(ledger.begin(retry, scope=ROOT), reconciled, retry)
    assert ledger.unresolved() == []


def scoped(name):
    """A reservation scope owning its own run root (one root has one owner)."""
    return dict(ROOT, run_root=os.path.normcase(os.path.abspath(name)))


def test_durable_ledger_reads_a_lost_reply_as_unknown_in_the_next_process(tmp_path):
    command = solve_command()
    OperationLedger(tmp_path).begin(command, scope=ROOT)
    # A new process sees a reservation with no terminal reply: never failed, never safe to relaunch.
    with pytest.raises(HfssApiError) as caught:
        OperationLedger(tmp_path).begin(solve_command(request_id="request-retry"), scope=ROOT)
    assert caught.value.code is ErrorCode.UNKNOWN_COMPLETION
    assert OperationLedger(tmp_path).unresolved() == ["operation-1"]
    assert OperationLedger(tmp_path).reserved_scope("operation-1") == ROOT
    other = solve_command(operation_key="operation-2", request_id="request-4")
    first = OperationLedger(tmp_path)
    first.begin(other, scope=scoped("run-two"))
    reply = first.finish(other, fresh_reply(other))
    retry = solve_command(operation_key="operation-2", request_id="request-5")
    assert_answers_retry(OperationLedger(tmp_path).begin(retry, scope=scoped("run-two")), reply, retry)
    assert OperationLedger(tmp_path).unresolved() == ["operation-1"]
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("restart", [False, True])
def test_failed_terminal_write_leaves_the_key_unknown_never_completed(tmp_path, restart):
    ledger = OperationLedger(tmp_path)
    command = solve_command()
    ledger.begin(command, scope=ROOT)
    written = ledger._write
    def fail_terminal(key, suffix, value):
        if suffix == "reply":
            raise OSError("disk full")
        return written(key, suffix, value)
    ledger._write = fail_terminal
    with pytest.raises(HfssApiError, match="not persisted") as caught:
        ledger.finish(command, fresh_reply(command))
    assert caught.value.code is ErrorCode.IO
    reader = OperationLedger(tmp_path) if restart else ledger
    assert reader.state(command.operation_key) == "unknown"
    with pytest.raises(HfssApiError) as caught:
        reader.begin(solve_command(request_id="request-retry"), scope=ROOT)
    assert caught.value.code is ErrorCode.UNKNOWN_COMPLETION
    assert reader.unresolved() == ["operation-1"]
    assert not (tmp_path / (ledger._path("operation-1", "reply").name)).exists()


def with_facts(reply, **facts):
    """Software-fixture release facts; they describe no actual native run."""
    return with_cleanup(reply, cleanup_record(**facts))


def test_completion_is_never_cleanup_evidence():
    command = solve_command()
    completed = fresh_reply(command)
    verdict = cleanup_assessment(completed)
    assert verdict["cleanup_verified"] is False and verdict["missing"] == ["cleanup_evidence"]
    released = with_facts(completed, native_session_release=True, supervisor_job_release=True)
    verdict = cleanup_assessment(released)
    assert verdict["cleanup_verified"] is True
    assert verdict["basis"] == "native_session_and_owned_process_tree_release"
    unacknowledged = with_facts(completed, supervisor_job_release=True, host_job_release=True)
    assert cleanup_assessment(unacknowledged)["missing"] == ["native_session_release"]
    leaked = cleanup_assessment(with_facts(completed, native_session_release=True, supervisor_job_release=False,
                                           host_job_release=True))
    assert leaked["cleanup_verified"] is False and leaked["failed"] == ["supervisor_job_release"]
    # A retry reply carries the original facts unchanged; it observes nothing new.
    retry = solve_command(request_id="request-retry")
    assert released.answering(retry).payload["cleanup"] == released.payload["cleanup"]


def test_failed_execution_may_rely_on_job_release_without_native_acknowledgement():
    failed = error_reply(solve_command(), HfssApiError("native_failure", "solve failed"),
                         native_status=NativeStatus.FAILED)
    verdict = cleanup_assessment(with_facts(failed, native_session_release=False, host_job_release=True))
    assert verdict["cleanup_verified"] is True and verdict["basis"] == "owned_process_tree_release"
    assert verdict["native_session_release"] is False and verdict["failed"] == ["native_session_release"]
    assert cleanup_assessment(with_facts(failed, native_session_release=True))["cleanup_verified"] is False


def test_work_free_replies_own_no_native_resources():
    plan = Reply(request_id="request-1", operation="plan", execution_kind="plan_only", native_status="not_run",
                 payload={})
    assert cleanup_assessment(plan)["cleanup_verified"] is True
    refused = error_reply(solve_command(), HfssApiError("invalid_input", "refused"))
    verdict = cleanup_assessment(refused)
    assert verdict["cleanup_verified"] is True and verdict["basis"] == "no_native_work"
    assert cleanup_assessment(with_facts(refused, host_job_release=False))["cleanup_verified"] is False


@pytest.mark.parametrize("change", [{"schema": "other"}, {"native_session_release": "yes"}, {"module": "os"},
                                    {"host_job_release": 1}])
def test_malformed_cleanup_facts_are_refused(change):
    with pytest.raises(HfssApiError, match="cleanup facts") as caught:
        fresh_reply(solve_command(), payload={"cleanup": dict(cleanup_record(), **change)})
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH


def test_ledger_records_keep_terminal_replies_and_release_facts_across_restarts(tmp_path):
    ledger = OperationLedger(tmp_path)
    done = solve_command()
    ledger.begin(done, scope=ROOT)
    ledger.finish(done, with_facts(fresh_reply(done), native_session_release=False, supervisor_job_release=True))
    lost = solve_command(operation_key="operation-2", request_id="request-2")
    ledger.begin(lost, scope=scoped("run-two"))
    unknown = error_reply(lost, HfssApiError("unknown_completion", "lost"), native_status=NativeStatus.UNKNOWN)
    ledger.finish(lost, with_facts(unknown, host_job_release=True))
    pending = solve_command(operation_key="operation-3", request_id="request-3")
    ledger.begin(pending, scope=scoped("run-three"))
    assert [row["state"] for row in ledger.records()] == ["completed", "unknown", "in_flight"]
    rows = OperationLedger(tmp_path).records()
    assert [row["operation_key"] for row in rows] == ["operation-1", "operation-2", "operation-3"]
    assert [row["state"] for row in rows] == ["completed", "unknown", "unknown"]
    assert rows[0]["reply"].payload["cleanup"]["native_session_release"] is False
    assert rows[1]["reply"].payload["cleanup"]["host_job_release"] is True and rows[2]["reply"] is None
    # Resources released by the Job; completion of operation-2 stays unknown and blocked.
    assert cleanup_assessment(rows[1]["reply"])["cleanup_verified"] is True
    assert OperationLedger(tmp_path).unresolved() == ["operation-2", "operation-3"]


def test_ledger_reservation_without_a_scope_still_binds_the_command():
    ledger = OperationLedger()
    command = solve_command()
    ledger.begin(command)
    reply = ledger.finish(command, fresh_reply(command))
    assert ledger.begin(command) is reply and ledger.reserved_scope("operation-1") is None


def test_reservations_record_the_original_request_identity_outside_the_intent(tmp_path):
    ledger = OperationLedger(tmp_path)
    command = solve_command()
    ledger.begin(command, scope=ROOT)
    recorded = ledger.reservation("operation-1")
    assert (recorded["session_id"], recorded["request_id"], recorded["operation"], recorded["state"]) == (
        "session-1", "request-1", "solve_fresh", "in_flight")
    assert recorded["scope"] == ROOT and ledger.reservation("operation-9") is None
    reply = ledger.finish(command, fresh_reply(command))
    # A retry replays under its own request id; the reservation keeps the original identity and intent.
    retry = solve_command(request_id="request-retry")
    assert_answers_retry(ledger.begin(retry, scope=ROOT), reply, retry)
    assert ledger.reservation("operation-1")["request_id"] == "request-1"
    assert ledger.intent(command, ROOT) == ledger.intent(retry, ROOT)
    reopened = OperationLedger(tmp_path).reservation("operation-1")
    assert (reopened["request_id"], reopened["state"], reopened["session_id"]) == ("request-1", "completed", "session-1")


def assert_root_refused(ledger, command, scope, owner):
    """A new key cannot adopt a root another key owns; the earlier key is named and nothing is reserved."""
    with pytest.raises(HfssApiError, match="already reserved by operation key " + owner) as caught:
        ledger.begin(command, scope=scope)
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    assert ledger.state(command.operation_key) is None


@pytest.mark.parametrize("prior", ["in_flight", "completed", "unknown"])
def test_a_new_key_never_adopts_a_run_root_another_key_reserved(prior):
    ledger = OperationLedger()
    owner = solve_command()
    ledger.begin(owner, scope=ROOT)
    if prior == "completed":
        ledger.finish(owner, fresh_reply(owner))
    elif prior == "unknown":
        ledger.finish(owner, error_reply(owner, HfssApiError("unknown_completion", "lost"),
                                         native_status=NativeStatus.UNKNOWN))
    # The same root under a new key: identical scope, another request identity, or an extraction.
    for second in (solve_command(operation_key="operation-2", request_id="request-2"),
                   solve_command(operation_key="operation-2", request_id="request-2", output_scope_sha256="e" * 64)):
        assert_root_refused(ledger, second, ROOT, "operation-1")
        assert_root_refused(ledger, second, dict(ROOT, request="0" * 64), "operation-1")
    extract = Command(request_id="request-3", operation_key="operation-3", operation="extract", session_id="session-1",
                      expected_source_sha256=SHA, output_scope_sha256=SHA, payload_ref="request.yaml")
    assert_root_refused(ledger, extract, ROOT, "operation-1")
    # Windows-equivalent spellings of one directory are the same root.
    unnormalized = dict(ROOT, run_root=os.path.abspath("run-one") + os.sep + ".")
    assert_root_refused(ledger, solve_command(operation_key="operation-4", request_id="request-4"), unnormalized,
                        "operation-1")
    if os.path.normcase("A") == "a":
        assert_root_refused(ledger, solve_command(operation_key="operation-5", request_id="request-5"),
                            dict(ROOT, run_root=ROOT["run_root"].upper()), "operation-1")
    # The owning key keeps its own semantics: retry replay, in-flight or unknown refusal.
    retry = solve_command(request_id="request-retry")
    if prior == "completed":
        assert ledger.begin(retry, scope=ROOT).payload["idempotent_replay"]["original_request_id"] == "request-1"
    else:
        with pytest.raises(HfssApiError) as caught:
            ledger.begin(retry, scope=ROOT)
        assert caught.value.code is (ErrorCode.RESOURCE_UNAVAILABLE if prior == "in_flight"
                                     else ErrorCode.UNKNOWN_COMPLETION)
    # Another root is free, and a read-only inspection may name the owned root without owning it.
    free = solve_command(operation_key="operation-6", request_id="request-6")
    assert ledger.begin(free, scope=scoped("run-two")) is None
    inspect = Command(request_id="request-7", operation_key="operation-7", operation="inspect", session_id="session-1",
                      payload_ref="payload.json")
    assert ledger.begin(inspect, scope={"run_root": ROOT["run_root"], "original_run_root": None,
                                        "plan_identity": None}) is None
    assert [row["operation_key"] for row in ledger.records()] == ["operation-1", "operation-6", "operation-7"]


def test_a_read_only_reservation_never_blocks_a_later_owner():
    ledger = OperationLedger()
    inspect = Command(request_id="request-1", operation_key="operation-1", operation="inspect", session_id="session-1",
                      payload_ref="payload.json")
    ledger.begin(inspect, scope={"run_root": ROOT["run_root"], "original_run_root": None, "plan_identity": None})
    assert ledger.begin(solve_command(operation_key="operation-2", request_id="request-2"), scope=ROOT) is None
    # A scope without a root owns nothing either.
    rootless = solve_command(operation_key="operation-3", request_id="request-3")
    assert ledger.begin(rootless, scope=dict(ROOT, run_root=None)) is None


@pytest.mark.parametrize("prior", ["in_flight", "completed", "unknown"])
def test_durable_reopening_refuses_a_new_key_for_a_root_reserved_by_an_earlier_process(tmp_path, prior):
    owner = solve_command()
    earlier = OperationLedger(tmp_path)
    earlier.begin(owner, scope=ROOT)
    if prior == "completed":
        earlier.finish(owner, fresh_reply(owner))
    elif prior == "unknown":
        earlier.finish(owner, error_reply(owner, HfssApiError("unknown_completion", "lost"),
                                          native_status=NativeStatus.UNKNOWN))
    # The next process never touched operation-1 in memory; the durable record still owns the root.
    reopened = OperationLedger(tmp_path)
    second = solve_command(operation_key="operation-2", request_id="request-2")
    assert_root_refused(reopened, second, ROOT, "operation-1")
    assert not list(tmp_path.glob("*.partial")) and reopened.records()[0]["operation_key"] == "operation-1"
    assert len(reopened.records()) == 1
    # The retry of the owning key keeps its durable semantics in the new process.
    retry = solve_command(request_id="request-retry")
    if prior == "completed":
        assert_answers_retry(reopened.begin(retry, scope=ROOT), fresh_reply(owner), retry)
    else:
        with pytest.raises(HfssApiError) as caught:
            reopened.begin(retry, scope=ROOT)
        assert caught.value.code is ErrorCode.UNKNOWN_COMPLETION
    assert OperationLedger(tmp_path).begin(second, scope=scoped("run-two")) is None


GENERIC = {"run_root": ROOT["run_root"], "request": "9" * 64, "diagnostic": None, "kind": "generic_simir_compat"}


def generic_command(operation, key, request="request-" + "x", *, session="session-1"):
    bindings = {} if operation == "prepare" else dict(expected_model_sha256=SHA, expected_source_sha256="b" * 64,
                                                      output_scope_sha256="c" * 64)
    return Command(request_id=request + "-" + key, operation_key=key, operation=operation, session_id=session,
                   payload_ref="generic-simir-request.yaml", **bindings)


def test_only_the_generic_prepare_then_solve_pair_shares_one_root():
    ledger = OperationLedger()
    prepare = generic_command("prepare", "generic-1-prepare")
    ledger.begin(prepare, scope=GENERIC)
    ledger.finish(prepare, Reply(request_id=prepare.request_id, operation="prepare", execution_kind="plan_only",
                                 native_status="not_run", payload={}))
    # A changed request identity, a repeated stage or another session never inherits the prepared root.
    assert_root_refused(ledger, generic_command("solve_fresh", "generic-2-solve"), dict(GENERIC, request="8" * 64),
                        "generic-1-prepare")
    assert_root_refused(ledger, generic_command("prepare", "generic-1-prepare-again"), GENERIC, "generic-1-prepare")
    assert_root_refused(ledger, generic_command("solve_fresh", "foreign-solve", session="session-2"), GENERIC,
                        "generic-1-prepare")
    # Neither does a canonical reservation at the same root, in either direction.
    assert_root_refused(ledger, solve_command(operation_key="canonical-1", request_id="request-c"), ROOT,
                        "generic-1-prepare")
    # The exact same-request solve stage of the same session is the one admitted pair.
    solve = generic_command("solve_fresh", "generic-1-solve")
    assert ledger.begin(solve, scope=GENERIC) is None
    unqualified = error_reply(solve, HfssApiError("native_failure", "unqualified"), native_status=NativeStatus.FAILED)
    ledger.finish(solve, unqualified)
    # The pair is complete: a second solve under a new key is refused, the same key replays.
    assert_root_refused(ledger, generic_command("solve_fresh", "generic-1-solve-again"), GENERIC, "generic-1-solve")
    replay = ledger.begin(generic_command("solve_fresh", "generic-1-solve", "request-retry"), scope=GENERIC)
    assert replay.payload["idempotent_replay"]["original_request_id"] == solve.request_id
    assert [row["operation_key"] for row in ledger.records()] == ["generic-1-prepare", "generic-1-solve"]


def test_a_generic_solve_never_adopts_a_canonical_root_and_the_pair_survives_reopening(tmp_path):
    canonical = OperationLedger()
    canonical.begin(solve_command(), scope=ROOT)
    assert_root_refused(canonical, generic_command("prepare", "generic-1-prepare"), GENERIC, "operation-1")
    assert_root_refused(canonical, generic_command("solve_fresh", "generic-1-solve"), GENERIC, "operation-1")
    prepare = generic_command("prepare", "generic-1-prepare")
    OperationLedger(tmp_path).begin(prepare, scope=GENERIC)
    # The durable prepare reservation of the same session still admits exactly its solve stage.
    reopened = OperationLedger(tmp_path)
    assert_root_refused(reopened, generic_command("solve_fresh", "generic-1-solve", session="session-2"), GENERIC,
                        "generic-1-prepare")
    assert reopened.begin(generic_command("solve_fresh", "generic-1-solve"), scope=GENERIC) is None
    # With the pair complete (the solve stage durably reserved), a further process gets no third owner.
    assert_root_refused(OperationLedger(tmp_path), generic_command("solve_fresh", "generic-1-solve-2"), GENERIC,
                        "generic-1-solve")
