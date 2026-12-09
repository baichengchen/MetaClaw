"""Closed-roster JSON worker: one command, one create-only typed reply."""
import json
from pathlib import Path

import pytest

from metaclaw_solvers.hfss import client, protocol, worker
from metaclaw_solvers.hfss.protocol import Command, NativeStatus, decode_reply, encode_command
from simulation.simir.design_builders import build_hollow_cube_unit_cell

UNIT = dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25, pitch_lambda=.6, material_name="PLA",
            eps_r=2.55, loss_tangent=.01)


def unit_cell():
    return build_hollow_cube_unit_cell(UNIT, created_at="2026-09-08T00:00:00Z")["simir"]


def staged(tmp_path, operation, payload=None, **bindings):
    commands = tmp_path / "commands"
    commands.mkdir(exist_ok=True)
    reference = None
    if payload is not None:
        reference = operation + "-payload.json"
        (commands / reference).write_text(json.dumps(payload), encoding="utf-8")
    command = Command(request_id="request-" + operation, operation_key="operation-" + operation,
                      operation=operation, session_id="session-worker", payload_ref=reference, **bindings)
    path = commands / (operation + ".json")
    path.write_bytes(encode_command(command))
    return command, path


def forbidden(*args, **kwargs):
    pytest.fail("managed host reached")


def native_bindings(simir):
    identity = client.plan(simir)["identity"]
    return dict(expected_model_sha256=identity["physical"], expected_source_sha256=identity["source"],
                output_scope_sha256=identity["output_scope"])


def test_pure_operations_answer_with_the_command_identity(tmp_path):
    command, path = staged(tmp_path, "capabilities")
    reply = worker.answer(path, executor=forbidden)
    assert reply.request_id == command.request_id and reply.payload["schema"] == client.CAPABILITIES_SCHEMA
    command, path = staged(tmp_path, "plan", {"simir": unit_cell()})
    reply = worker.answer(path, executor=forbidden)
    assert reply.succeeded and reply.payload["family"] == "hollow_cube_unit_cell"
    plan = reply.payload
    _, path = staged(tmp_path, "classify_reuse", {"old_plan": plan, "new_plan": plan})
    assert worker.answer(path, executor=forbidden).payload["reuse_class"] == "identical_request_new_run"


def test_native_commands_require_explicit_authorization_and_bound_digests(tmp_path):
    simir = unit_cell()
    _, path = staged(tmp_path, "solve_fresh", {"simir": simir, "run_root": str(tmp_path / "run")},
                     **native_bindings(simir))
    reply = worker.answer(path, executor=forbidden)
    assert reply.native_status is NativeStatus.NOT_RUN and reply.error["code"] == "invalid_input"
    assert "allow_launch" in reply.error["message"]
    wrong = dict(native_bindings(simir), expected_source_sha256="0" * 64)
    other = tmp_path / "other"
    other.mkdir()
    _, path = staged(other, "solve_fresh", {"simir": simir, "run_root": str(tmp_path / "run"), "allow_launch": True},
                     **wrong)
    reply = worker.answer(path, executor=forbidden)
    assert reply.error["code"] == "ownership_mismatch" and "does not bind" in reply.error["message"]


def test_authorized_native_command_runs_through_the_managed_host_seam(tmp_path):
    simir = unit_cell()
    seen = {}
    def host(value, run_root, *, allow_launch, timeout_seconds, log, progress, cancellation,
             api_command_identity=None):
        Path(run_root).mkdir()
        seen.update(allow_launch=allow_launch, cancellation=cancellation, identity=api_command_identity)
        return {"success": True, "execution_id": "design-" + "5" * 32, "execution_kind": "fresh_solve",
                "solver_execution_verified": True, "production_exports": {"selected": {}},
                "native_report": {}, "host_execution": {"accepted": True, "process_release_verified": True}}
    command, path = staged(tmp_path, "solve_fresh",
                           {"simir": simir, "run_root": str(tmp_path / "run"), "allow_launch": True},
                           **native_bindings(simir))
    reply = worker.answer(path, executor=host)
    assert reply.request_id == command.request_id and reply.native_status is NativeStatus.COMPLETED
    assert reply.solve_id == "design-" + "5" * 32 and seen["allow_launch"] is True
    assert seen["cancellation"] is not None and not seen["cancellation"].is_set()
    # The Rust-dispatched command's exact identity rides into the managed host request as data.
    assert seen["identity"] == client.command_identity(command)
    # The reply the Rust client records carries the observed release facts, and
    # a completed status without a native release receipt is not cleanup.
    assert reply.payload["cleanup"] == protocol.cleanup_record(supervisor_job_release=True)
    assert protocol.cleanup_assessment(reply)["missing"] == ["native_session_release"]


def test_cancel_and_close_are_typed_for_a_per_command_worker(tmp_path):
    _, path = staged(tmp_path, "cancel")
    reply = worker.answer(path, executor=forbidden)
    assert reply.error["code"] == "unsupported" and reply.native_status is NativeStatus.NOT_RUN
    # A one-command worker owns no persistent session ledger, so a wire close is refused instead of being
    # answered from an empty ledger as cleanup_verified. No native or IPC cleanup is claimed either way.
    command, path = staged(tmp_path, "close")
    reply = worker.answer(path, executor=forbidden)
    assert reply.request_id == command.request_id and reply.operation is protocol.Operation.CLOSE
    assert reply.error["code"] == "unsupported" and reply.native_status is NativeStatus.NOT_RUN
    assert reply.payload is None and "owns no persistent session ledger" in reply.error["message"]
    # Explicit close of an owned Python session keeps judging its own ledger.
    closing = client.HfssSession(executor=forbidden).close()
    assert closing.succeeded and closing.payload["cleanup_verified"] is True and closing.payload["native_runs"] == []


def test_missing_payload_is_a_typed_reply_and_undecodable_commands_get_none(tmp_path):
    command = Command(request_id="request-plan", operation_key="operation-plan", operation="plan",
                      session_id="session-worker", payload_ref="absent.json")
    path = tmp_path / "plan.json"
    path.write_bytes(encode_command(command))
    reply = worker.answer(path, executor=forbidden)
    assert reply.error["code"] == "invalid_input"
    bad = tmp_path / "bad.json"
    bad.write_bytes(b'{"schema":"metaclaw.hfss.command/1","operation":"eval"}')
    replies = tmp_path / "replies"
    replies.mkdir()
    assert worker.main(["--command", str(bad), "--reply-dir", str(replies)]) == 2
    assert not (replies / worker.REPLY_NAME).exists()


def test_reply_file_is_create_only_and_decodes_strictly(tmp_path):
    command, path = staged(tmp_path, "capabilities")
    replies = tmp_path / "replies"
    replies.mkdir()
    assert worker.main(["--command", str(path), "--reply-dir", str(replies)]) == 0
    reply = decode_reply((replies / worker.REPLY_NAME).read_bytes(), command=command)
    assert reply.succeeded
    with pytest.raises(FileExistsError):
        worker.write_reply(replies, reply)


def test_cancellation_file_becomes_a_cooperative_event(tmp_path):
    marker = tmp_path / "cancel.requested.json"
    with worker.CancellationWatch(marker, interval=0.01) as watch:
        assert not watch.event.wait(0.05)
        marker.write_text("{}")
        assert watch.event.wait(5)
    with worker.CancellationWatch(None) as idle:
        assert not idle.event.is_set()
    # A request written before the worker starts is observed on entry, not after a poll interval.
    with worker.CancellationWatch(marker, interval=3600) as early:
        assert early.event.is_set()


def test_preexisting_cancellation_request_never_dispatches_native_work(tmp_path):
    simir = unit_cell()
    marker = tmp_path / "cancel.requested.json"
    marker.write_text('{"schema":"metaclaw.worker.cancel/1","requested":true}', encoding="utf-8")
    command, path = staged(tmp_path, "solve_fresh",
                           {"simir": simir, "run_root": str(tmp_path / "run"), "allow_launch": True},
                           **native_bindings(simir))
    reply = worker.answer(path, cancel_path=marker, executor=forbidden)
    assert reply.request_id == command.request_id and reply.native_status is NativeStatus.NOT_RUN
    assert reply.error["code"] == "cancelled" and not (tmp_path / "run").exists()


def test_supplied_plan_identity_must_bind_the_simir(tmp_path):
    simir = unit_cell()
    identity = dict(client.plan(simir)["identity"], numerics="0" * 64)
    _, path = staged(tmp_path, "solve_fresh", {"simir": simir, "run_root": str(tmp_path / "run"),
                                               "allow_launch": True, "plan_identity": identity},
                     **native_bindings(simir))
    reply = worker.answer(path, executor=forbidden)
    assert reply.error["code"] == "ownership_mismatch" and "plan_identity" in reply.error["message"]
