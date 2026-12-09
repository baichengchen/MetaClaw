"""Managed-host result transport with generated fake results; no AEDT, license or process."""
from copy import deepcopy
import hashlib
import os
import stat
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io

from metaclaw_solvers.hfss import client, protocol, result_transport as rt
from metaclaw_solvers.hfss.errors import ErrorCode, HfssApiError

REQUEST = hashlib.sha256(b"generated fake host request").hexdigest()
OTHER_REQUEST = hashlib.sha256(b"another run's generated host request").hexdigest()
RUN_ID, ORIGINAL_ID = "design-" + "a" * 32, "design-" + "b" * 32
# The h60f01 host envelope size that the 16 MiB verification reread refused.
OBSERVED_BYTES = 26_420_208
SMALL = rt.Limits(inline_max_bytes=8192, max_bytes=256 * 1024)
# A quoted scalar placeholder; spliced bulk of the same alphabet keeps its quoting.
FILLER = "0fffffff"
OWNERSHIP, PROTOCOL = ErrorCode.OWNERSHIP_MISMATCH, ErrorCode.PROTOCOL_MISMATCH


def stage_for(base, name="native"):
    root, stage = base / name, base / (name + "-host")
    stage.mkdir()
    return root, stage


def antenna_rf(pairs):
    """Generated complex RF with the mandatory independent power integrals."""
    return {"schema": "metaclaw.hfss-antenna-complex-rf/1",
            "scene": {"id": "generated-scene", "frequencies_hz": [60e9]}, "candidate": {"id": "generated-candidate"},
            "frequencies_hz": [60e9], "s11": [[-0.25, 0.125]], "impedance_ohm": [[48.5, -3.25]],
            "reference_ohm": 50.0, "solution": "study_design : Sweep", "native_expressions": {"s11": "S(1,1)"},
            "power": {"method": "independent_native_integrals", "incident_w": [1.0e-3], "accepted_w": [9.375e-4],
                      "radiated_w": [8.75e-4], "conductor_loss_w": [6.25e-5], "dielectric_loss_w": [0.0]},
            "port_current_observation": {"complex_pairs": [[0.001 * i, -0.0005 * i] for i in range(pairs)],
                                         "filler": FILLER}}


def logical(run_root, *, pairs=4):
    """A retained-extraction result linked to its original solve owner."""
    export = str(run_root / "exports/antenna-complex-rf.yaml")
    return {"schema": "metaclaw.hfss-simir-result/1", "engine": "hfss_simir", "success": True, "stage": "completed",
            "message": "Saved fields extracted without Analyze.", "run_dir": str(run_root), "execution_id": RUN_ID,
            "operational_completion_observed": True, "artifact_integrity_observed": True,
            "solver_execution_verified": False, "retained_solution_export_verified": True,
            "execution_kind": "extraction_only",
            "execution_classification": {"execution_kind": "extraction_only", "original_solve_id": ORIGINAL_ID},
            "convergence_verified": False, "scientific_validation_verified": False,
            "paths": {"native_report": str(run_root / "evidence/hfss-run-report.yaml")},
            "artifact_evidence": {"exports/antenna-complex-rf.yaml": {"sha256": "c" * 64, "size_bytes": 22_676_188}},
            "native_report": {"run_id": RUN_ID, "construction": {"original_native_run_id": ORIGINAL_ID}},
            "antenna_rf": antenna_rf(pairs),
            "production_exports": {"selected": {"production_complex_rf": {
                "path": export, "sha256": "c" * 64, "size": 22_676_188}}},
            "host_execution": {"accepted": True, "process_release_verified": True}}


def envelope(result, request=REQUEST):
    return {"schema": rt.RESULT_SCHEMA, "requestSha256": request, "result": result}


def spliced(value, size):
    """``(envelope, raw)``: the canonical encoding of the envelope, exactly ``size`` bytes."""
    base = yaml_io.dumps(value, sort_keys=True).encode("utf-8")
    token = ("'" + FILLER + "'").encode("ascii")
    assert base.count(token) == 1
    length = size - (len(base) - len(FILLER))
    assert length >= len(FILLER)
    bulk = "0" + "f" * (length - 1)
    raw = base.replace(token, ("'" + bulk + "'").encode("ascii"))
    assert len(raw) == size
    value = deepcopy(value)
    value["result"]["antenna_rf"]["port_current_observation"]["filler"] = bulk
    return value, raw


def small_reference(base, *, name="native", request=REQUEST, pairs=600, message=None):
    root, stage = stage_for(base, name)
    result = logical(root, pairs=pairs)
    if message is not None:
        result["message"] = message
    value = envelope(result, request)
    pin = rt.publish(stage, value, request_sha256=request, limits=SMALL)
    assert pin["mode"] == "reference"
    return root, stage, value, pin


def admit_small(stage, pin, root):
    return rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=REQUEST, run_root=root, limits=SMALL)


def rewrite(path, raw):
    path.chmod(stat.S_IREAD | stat.S_IWRITE)
    path.write_bytes(raw)


def tampered_reference(stage, mutate):
    """Edit the reference and return its new digest, isolating checks behind the terminal gate."""
    path = stage / rt.RESULT_NAME
    document = yaml_io.loads(path.read_bytes())
    mutate(document)
    raw = yaml_io.dumps(document, sort_keys=True).encode("utf-8")
    rewrite(path, raw)
    return hashlib.sha256(raw).hexdigest()


def forge(stage, value, *, limits):
    """A payload/reference pair written directly, as a foreign writer could."""
    raw = rt.encode_result(value)
    (stage / rt.PAYLOAD_NAME).write_bytes(raw)
    reference = {"schema": rt.REFERENCE_SCHEMA, "requestSha256": REQUEST,
                 "payload": {"path": rt.PAYLOAD_NAME, "schema": rt.RESULT_SCHEMA,
                             "sha256": hashlib.sha256(raw).hexdigest(), "byte_count": len(raw)},
                 "limits": limits.to_mapping(), "summary": rt.result_summary(value["result"])}
    document = yaml_io.dumps(reference, sort_keys=True).encode("utf-8")
    (stage / rt.RESULT_NAME).write_bytes(document)
    return hashlib.sha256(document).hexdigest()


def reparse_at(target):
    """An ``lstat`` that reports one path as an NTFS reparse point."""
    real = os.lstat

    def lstat(path):
        info = real(path)
        if os.path.normcase(os.fspath(path)) != os.path.normcase(os.fspath(target)):
            return info
        return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=getattr(info, "st_file_attributes", 0) | 0x400,
                               st_nlink=info.st_nlink, st_size=info.st_size, st_dev=info.st_dev, st_ino=info.st_ino)
    return lstat


def failure_record(stage):
    return yaml_io.loads((stage / rt.FAILURE_NAME).read_bytes())


def test_declared_policy_matches_the_existing_control_and_codec_bounds():
    from metaclaw_hfss.runtime import design_host, native_protocol
    assert rt.INLINE_MAX_BYTES == design_host._MAX_JSON == 16 * 1024 * 1024
    assert rt.LOGICAL_MAX_BYTES == native_protocol.MAX_BYTES == 64 * 1024 * 1024
    assert (rt.MAX_DEPTH, rt.MAX_NODES) == (yaml_io.MAX_DEPTH, yaml_io.MAX_NODES)
    assert rt.POLICY.to_mapping() == {"inline_max_bytes": rt.INLINE_MAX_BYTES, "max_bytes": rt.LOGICAL_MAX_BYTES,
                                      "max_depth": rt.MAX_DEPTH, "max_nodes": rt.MAX_NODES}
    assert rt.POLICY.reference_max_bytes == rt.REFERENCE_MAX_BYTES < protocol.MAX_MESSAGE_BYTES


@pytest.mark.parametrize("change", [dict(max_bytes=rt.LOGICAL_MAX_BYTES + 1), dict(inline_max_bytes=rt.INLINE_MAX_BYTES + 1),
                                    dict(max_nodes=rt.MAX_NODES + 1), dict(max_depth=rt.MAX_DEPTH + 1),
                                    dict(max_bytes=True), dict(inline_max_bytes=0),
                                    dict(inline_max_bytes=4096, max_bytes=4096)])
def test_limits_can_only_tighten_the_declared_policy(change):
    with pytest.raises(HfssApiError) as caught:
        rt.Limits(**change)
    assert caught.value.code is ErrorCode.INVALID_INPUT


def test_small_result_stays_inline_and_byte_identical_to_the_native_document(tmp_path):
    from metaclaw_hfss.runtime import native_protocol
    root, stage = stage_for(tmp_path)
    value = envelope(logical(root))
    assert rt.encode_result(value) == native_protocol.document_bytes(value)
    pin = rt.publish(stage, value, request_sha256=REQUEST)
    raw = (stage / rt.RESULT_NAME).read_bytes()
    assert pin["mode"] == "inline" and raw == native_protocol.document_bytes(value)
    # The unchanged terminal contract: the stdout digest names result.yaml bytes.
    assert pin["sha256"] == hashlib.sha256(raw).hexdigest() and pin["byte_count"] == len(raw)
    assert rt.terminal_line(pin) == rt.TERMINAL_PREFIX + pin["sha256"] + "\n"
    assert sorted(path.name for path in stage.iterdir()) == [rt.RESULT_NAME]
    assert not (stage / rt.RESULT_NAME).stat().st_mode & stat.S_IWUSR
    admitted, identity = rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=REQUEST, run_root=root)
    assert admitted == value
    assert identity == {"path": rt.RESULT_NAME, "sha256": pin["sha256"], "byte_count": len(raw)}


def test_observed_26_mib_extraction_result_is_transported_through_one_owned_payload(tmp_path):
    root, stage = stage_for(tmp_path)
    value, raw = spliced(envelope(logical(root, pairs=4096)), OBSERVED_BYTES)
    # ``encode`` is how design_host supplies its existing envelope encoding.
    pin = rt.publish(stage, value, request_sha256=REQUEST, encode=lambda _: raw)
    reference = (stage / rt.RESULT_NAME).read_bytes()
    assert pin["mode"] == "reference" and pin["byte_count"] == len(reference)
    assert pin["payload"] == {"path": rt.PAYLOAD_NAME, "sha256": pin["payload"]["sha256"], "byte_count": OBSERVED_BYTES}
    assert (stage / rt.PAYLOAD_NAME).read_bytes() == raw
    assert sorted(path.name for path in stage.iterdir()) == [rt.PAYLOAD_NAME, rt.RESULT_NAME]
    assert all(not (stage / name).stat().st_mode & stat.S_IWUSR for name in (rt.RESULT_NAME, rt.PAYLOAD_NAME))
    # Compact control: one small reference and one short stdout line, no copy of the data.
    assert len(reference) <= 4096 and len(rt.terminal_line(pin).encode("ascii")) <= 128
    assert b"complex_pairs" not in reference and b"f" * 64 not in reference
    admitted, identity = rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=REQUEST, run_root=root)
    assert admitted == value
    result = admitted["result"]
    assert result["antenna_rf"] == value["result"]["antenna_rf"]
    assert result["antenna_rf"]["power"] == antenna_rf(0)["power"]
    assert result["execution_id"] == RUN_ID
    assert result["execution_classification"]["original_solve_id"] == ORIGINAL_ID
    assert result["native_report"]["construction"]["original_native_run_id"] == ORIGINAL_ID
    assert identity == {"path": rt.RESULT_NAME, "sha256": pin["sha256"], "byte_count": len(reference),
                        "payload": pin["payload"]}
    summary = rt.reference_summary(yaml_io.loads(reference))
    assert summary == rt.result_summary(value["result"])
    assert (summary["execution_id"], summary["original_solve_id"], summary["run_dir"]) == (RUN_ID, ORIGINAL_ID, str(root))


@pytest.mark.parametrize("size, mode", [(rt.INLINE_MAX_BYTES, "inline"), (rt.INLINE_MAX_BYTES + 1, "reference"),
                                        (rt.LOGICAL_MAX_BYTES, "reference")])
def test_declared_bounds_are_exact_and_inclusive(tmp_path, size, mode):
    root, stage = stage_for(tmp_path)
    value, raw = spliced(envelope(logical(root)), size)
    pin = rt.publish(stage, value, request_sha256=REQUEST, encode=lambda _: raw)
    assert pin["mode"] == mode
    assert (stage / (rt.RESULT_NAME if mode == "inline" else rt.PAYLOAD_NAME)).stat().st_size == size
    admitted, identity = rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=REQUEST, run_root=root)
    assert admitted == value and ("payload" in identity) == (mode == "reference")


def test_over_bound_result_is_refused_before_any_publication(tmp_path):
    root, stage = stage_for(tmp_path)
    value, raw = spliced(envelope(logical(root)), rt.LOGICAL_MAX_BYTES + 1)
    with pytest.raises(HfssApiError, match="nothing was published") as caught:
        rt.publish(stage, value, request_sha256=REQUEST, encode=lambda _: raw)
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert sorted(path.name for path in stage.iterdir()) == [rt.FAILURE_NAME]
    record = failure_record(stage)
    assert record["step"] == "bound" and record["attempted_byte_count"] == rt.LOGICAL_MAX_BYTES + 1
    assert record["published"] == {rt.RESULT_NAME: False, rt.PAYLOAD_NAME: False}
    assert record["terminal_digest_emitted"] is False and record["result_admitted"] is False
    with pytest.raises(HfssApiError, match="missing"):
        rt.admit(stage, terminal_sha256="0" * 64, request_sha256=REQUEST, run_root=root)


def test_encoder_node_limit_refuses_before_publication(tmp_path):
    root, stage = stage_for(tmp_path)
    limits = rt.Limits(inline_max_bytes=8192, max_bytes=256 * 1024, max_nodes=100)
    with pytest.raises(HfssApiError, match="item limit") as caught:
        rt.publish(stage, envelope(logical(root)), request_sha256=REQUEST, limits=limits)
    assert caught.value.code is ErrorCode.INVALID_INPUT
    assert sorted(path.name for path in stage.iterdir()) == [rt.FAILURE_NAME]
    assert failure_record(stage)["step"] == "encode" and failure_record(stage)["attempted_byte_count"] is None


def test_failed_payload_write_removes_only_its_staged_file_and_publishes_nothing(tmp_path, monkeypatch):
    root, stage = stage_for(tmp_path)
    calls = []

    def fsync(descriptor):
        calls.append(descriptor)
        if len(calls) == 1:
            raise OSError(28, "No space left on device (simulated)")
        os.fsync(descriptor)
    monkeypatch.setattr(rt, "_fsync", fsync)
    with pytest.raises(OSError, match="simulated"):
        rt.publish(stage, envelope(logical(root, pairs=600)), request_sha256=REQUEST, limits=SMALL)
    assert sorted(path.name for path in stage.iterdir()) == [rt.FAILURE_NAME]
    record = failure_record(stage)
    assert record["step"] == "payload" and record["error_type"] == "OSError"
    assert record["published"] == {rt.RESULT_NAME: False, rt.PAYLOAD_NAME: False}
    assert set(record["staged_members_remaining"].values()) == {False}
    assert record["result_admitted"] is False
    with pytest.raises(HfssApiError, match="missing"):
        rt.admit(stage, terminal_sha256="0" * 64, request_sha256=REQUEST, limits=SMALL)


def test_failed_reference_leaves_an_unreferenced_payload_that_is_never_admitted(tmp_path, monkeypatch):
    root, stage = stage_for(tmp_path)
    real = rt._document

    def document(value, *, maximum):
        if value.get("schema") == rt.REFERENCE_SCHEMA:
            raise HfssApiError(ErrorCode.IO, "simulated reference serialization failure")
        return real(value, maximum=maximum)
    monkeypatch.setattr(rt, "_document", document)
    with pytest.raises(HfssApiError, match="simulated"):
        rt.publish(stage, envelope(logical(root, pairs=600)), request_sha256=REQUEST, limits=SMALL)
    assert sorted(path.name for path in stage.iterdir()) == sorted([rt.FAILURE_NAME, rt.PAYLOAD_NAME])
    record = failure_record(stage)
    assert record["step"] == "reference"
    assert record["published"] == {rt.RESULT_NAME: False, rt.PAYLOAD_NAME: True}
    with pytest.raises(HfssApiError, match="missing"):
        rt.admit(stage, terminal_sha256="0" * 64, request_sha256=REQUEST, limits=SMALL)


def test_publication_is_create_only_and_never_replaces(tmp_path):
    root, stage, value, pin = small_reference(tmp_path)
    before = {path.name: path.read_bytes() for path in stage.iterdir()}
    with pytest.raises(HfssApiError, match="create-only") as caught:
        rt.publish(stage, value, request_sha256=REQUEST, limits=SMALL)
    assert caught.value.code is OWNERSHIP
    assert {path.name: path.read_bytes() for path in stage.iterdir() if path.name != rt.FAILURE_NAME} == before
    assert failure_record(stage)["step"] == "payload"
    assert admit_small(stage, pin, root)[0] == value


def test_existing_staged_name_is_neither_reused_nor_removed(tmp_path):
    root, stage = stage_for(tmp_path)
    foreign = stage / (rt.RESULT_NAME + rt.PARTIAL_SUFFIX)
    foreign.write_bytes(b"not this writer's file")
    with pytest.raises(HfssApiError, match="create-only"):
        rt.publish(stage, envelope(logical(root)), request_sha256=REQUEST, limits=SMALL)
    assert foreign.read_bytes() == b"not this writer's file"
    assert not (stage / rt.RESULT_NAME).exists()
    assert failure_record(stage)["staged_members_remaining"][rt.RESULT_NAME + rt.PARTIAL_SUFFIX] is True


REFERENCE_ATTACKS = {
    "parent_traversal": (lambda d: d["payload"].update(path="../" + rt.PAYLOAD_NAME), OWNERSHIP, "fixed owned payload"),
    "nested_path": (lambda d: d["payload"].update(path="sub/" + rt.PAYLOAD_NAME), OWNERSHIP, "fixed owned payload"),
    "backslash_traversal": (lambda d: d["payload"].update(path="..\\" + rt.PAYLOAD_NAME), OWNERSHIP,
                            "fixed owned payload"),
    "absolute_path": (lambda d: d["payload"].update(path=os.path.abspath(rt.PAYLOAD_NAME)), OWNERSHIP,
                      "fixed owned payload"),
    "foreign_request": (lambda d: d.update(requestSha256=OTHER_REQUEST), OWNERSHIP, "another request"),
    "size_mismatch": (lambda d: d["payload"].update(byte_count=d["payload"]["byte_count"] + 1), PROTOCOL,
                      "size differs"),
    "inline_sized_claim": (lambda d: d["payload"].update(byte_count=SMALL.inline_max_bytes), PROTOCOL,
                           "outside the declared"),
    "oversized_claim": (lambda d: d["payload"].update(byte_count=SMALL.max_bytes + 1), PROTOCOL, "outside the declared"),
    "boolean_size": (lambda d: d["payload"].update(byte_count=True), PROTOCOL, "outside the declared"),
    "other_digest": (lambda d: d["payload"].update(sha256="0" * 64), OWNERSHIP, "pinned reference"),
    "malformed_digest": (lambda d: d["payload"].update(sha256="Z" * 64), PROTOCOL, "malformed"),
    "payload_schema": (lambda d: d["payload"].update(schema="metaclaw.hfss-design-host-result/1"), PROTOCOL,
                       "malformed"),
    "policy_drift": (lambda d: d["limits"].update(max_nodes=SMALL.max_nodes - 1), PROTOCOL, "another transport policy"),
    "extra_field": (lambda d: d.update(module="os"), PROTOCOL, "fields differ"),
    "missing_field": (lambda d: d.pop("summary"), PROTOCOL, "fields differ"),
    "run_identity": (lambda d: d["summary"].update(execution_id="design-" + "c" * 32), OWNERSHIP, "summary differs"),
    "original_owner": (lambda d: d["summary"].update(original_solve_id="design-" + "d" * 32), OWNERSHIP,
                       "summary differs"),
    "summary_type": (lambda d: d["summary"].update(success=1), PROTOCOL, "summary is malformed"),
    "summary_keys": (lambda d: d["summary"].pop("run_dir"), PROTOCOL, "summary is malformed"),
}


@pytest.mark.parametrize("attack", sorted(REFERENCE_ATTACKS))
def test_reference_attacks_are_refused_before_admission(tmp_path, attack):
    mutate, code, message = REFERENCE_ATTACKS[attack]
    root, stage, _, _ = small_reference(tmp_path)
    digest = tampered_reference(stage, mutate)
    with pytest.raises(HfssApiError, match=message) as caught:
        rt.admit(stage, terminal_sha256=digest, request_sha256=REQUEST, run_root=root, limits=SMALL)
    assert caught.value.code is code


def test_terminal_digest_and_caller_request_bind_the_reference(tmp_path):
    root, stage, _, pin = small_reference(tmp_path)
    with pytest.raises(HfssApiError, match="terminal result changed"):
        rt.admit(stage, terminal_sha256="f" * 64, request_sha256=REQUEST, run_root=root, limits=SMALL)
    with pytest.raises(HfssApiError, match="no terminal digest"):
        rt.admit(stage, terminal_sha256=None, request_sha256=REQUEST, run_root=root, limits=SMALL)
    with pytest.raises(HfssApiError, match="another request"):
        rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=OTHER_REQUEST, run_root=root, limits=SMALL)
    tampered_reference(stage, lambda d: d["summary"].update(message="edited after the terminal digest"))
    # Existing design_host handlers and tests catch ValueError with this text.
    with pytest.raises(ValueError, match="terminal result changed"):
        admit_small(stage, pin, root)


def test_missing_payload_is_refused(tmp_path):
    root, stage, _, pin = small_reference(tmp_path)
    payload = stage / rt.PAYLOAD_NAME
    payload.chmod(stat.S_IREAD | stat.S_IWRITE)
    payload.unlink()
    with pytest.raises(HfssApiError, match="missing") as caught:
        admit_small(stage, pin, root)
    assert caught.value.code is ErrorCode.IO


@pytest.mark.parametrize("change, message", [("truncated", "size differs"), ("extended", "size differs"),
                                             ("same_size_edit", "pinned reference")])
def test_truncated_extended_or_edited_payload_is_refused(tmp_path, change, message):
    root, stage, _, pin = small_reference(tmp_path)
    payload = stage / rt.PAYLOAD_NAME
    raw = payload.read_bytes()
    edited = {"truncated": raw[:-7], "extended": raw + b"\n",
              "same_size_edit": raw.replace(RUN_ID.encode(), ("design-" + "c" * 32).encode(), 1)}[change]
    assert edited != raw
    rewrite(payload, edited)
    with pytest.raises(HfssApiError, match=message):
        admit_small(stage, pin, root)


def test_hard_linked_payload_is_refused(tmp_path):
    root, stage, _, pin = small_reference(tmp_path)
    payload = stage / rt.PAYLOAD_NAME
    payload.chmod(stat.S_IREAD | stat.S_IWRITE)
    os.link(payload, tmp_path / "second-name.yaml")
    with pytest.raises(HfssApiError, match="hard link") as caught:
        admit_small(stage, pin, root)
    assert caught.value.code is OWNERSHIP


def test_payload_that_is_not_a_regular_file_is_refused(tmp_path):
    root, stage, _, pin = small_reference(tmp_path)
    payload = stage / rt.PAYLOAD_NAME
    payload.chmod(stat.S_IREAD | stat.S_IWRITE)
    payload.unlink()
    payload.mkdir()
    with pytest.raises(HfssApiError, match="not a regular file"):
        admit_small(stage, pin, root)


def test_symbolic_link_payload_is_refused(tmp_path):
    root, stage, _, pin = small_reference(tmp_path)
    payload, outside = stage / rt.PAYLOAD_NAME, tmp_path / "outside.yaml"
    payload.chmod(stat.S_IREAD | stat.S_IWRITE)
    os.replace(payload, outside)
    try:
        os.symlink(outside, payload)
    except (OSError, NotImplementedError) as exc:
        pytest.skip("Symbolic links are not permitted for this account: " + str(exc))
    with pytest.raises(HfssApiError, match="reparse-backed") as caught:
        admit_small(stage, pin, root)
    assert caught.value.code is OWNERSHIP


@pytest.mark.parametrize("where", ["payload", "stage", "ancestor"])
def test_reparse_points_anywhere_on_the_path_are_refused(tmp_path, monkeypatch, where):
    root, stage, _, pin = small_reference(tmp_path)
    target = {"payload": stage / rt.PAYLOAD_NAME, "stage": stage, "ancestor": tmp_path}[where]
    monkeypatch.setattr(rt, "_lstat", reparse_at(target))
    with pytest.raises(HfssApiError, match="reparse-backed") as caught:
        admit_small(stage, pin, root)
    assert caught.value.code is OWNERSHIP


def test_publication_refuses_a_reparse_backed_stage(tmp_path, monkeypatch):
    root, stage = stage_for(tmp_path)
    monkeypatch.setattr(rt, "_lstat", reparse_at(tmp_path))
    with pytest.raises(HfssApiError, match="reparse-backed"):
        rt.publish(stage, envelope(logical(root)), request_sha256=REQUEST, limits=SMALL)
    assert list(stage.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="NTFS junctions are Windows reparse points")
def test_real_junction_ancestor_is_refused(tmp_path):
    import _winapi
    real = tmp_path / "real"
    real.mkdir()
    _, _, value, pin = small_reference(real)
    junction = tmp_path / "junction"
    _winapi.CreateJunction(str(real), str(junction))
    try:
        assert rt.admit(real / "native-host", terminal_sha256=pin["sha256"], request_sha256=REQUEST,
                        limits=SMALL)[0] == value
        with pytest.raises(HfssApiError, match="reparse-backed"):
            rt.admit(junction / "native-host", terminal_sha256=pin["sha256"], request_sha256=REQUEST, limits=SMALL)
    finally:
        os.rmdir(junction)


def test_reference_and_payload_from_another_run_are_refused(tmp_path):
    root, stage, _, pin = small_reference(tmp_path)
    _, foreign_stage, _, foreign_pin = small_reference(tmp_path, name="foreign", request=OTHER_REQUEST)
    # The other run's payload under this run's reference.
    payload = stage / rt.PAYLOAD_NAME
    payload.chmod(stat.S_IREAD | stat.S_IWRITE)
    payload.unlink()
    payload.write_bytes((foreign_stage / rt.PAYLOAD_NAME).read_bytes())
    with pytest.raises(HfssApiError, match="size differs|pinned reference"):
        admit_small(stage, pin, root)
    # The other run's complete reference and payload: a stale or foreign request.
    rewrite(stage / rt.RESULT_NAME, (foreign_stage / rt.RESULT_NAME).read_bytes())
    with pytest.raises(HfssApiError, match="another request") as caught:
        rt.admit(stage, terminal_sha256=foreign_pin["sha256"], request_sha256=REQUEST, run_root=root, limits=SMALL)
    assert caught.value.code is OWNERSHIP
    # The other run admitted under this run's root binding.
    with pytest.raises(HfssApiError, match="another native run root"):
        rt.admit(foreign_stage, terminal_sha256=foreign_pin["sha256"], request_sha256=OTHER_REQUEST, run_root=root,
                 limits=SMALL)


@pytest.mark.parametrize("pairs, mode", [(4, "inline"), (600, "reference")])
def test_result_naming_another_native_run_root_is_refused(tmp_path, pairs, mode):
    root, stage = stage_for(tmp_path)
    value = envelope(logical(tmp_path / "elsewhere", pairs=pairs))
    pin = rt.publish(stage, value, request_sha256=REQUEST, limits=SMALL)
    assert pin["mode"] == mode
    with pytest.raises(HfssApiError, match="another native run root") as caught:
        rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=REQUEST, run_root=root, limits=SMALL)
    assert caught.value.code is OWNERSHIP
    assert rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=REQUEST, limits=SMALL)[0] == value


def test_inline_envelope_binding_is_exact(tmp_path):
    root, stage = stage_for(tmp_path)
    raw = rt.encode_result(envelope(logical(root), OTHER_REQUEST))
    (stage / rt.RESULT_NAME).write_bytes(raw)
    with pytest.raises(HfssApiError, match="binding differs") as caught:
        rt.admit(stage, terminal_sha256=hashlib.sha256(raw).hexdigest(), request_sha256=REQUEST, run_root=root,
                 limits=SMALL)
    assert caught.value.code is OWNERSHIP


@pytest.mark.parametrize("raw, message", [(b"- not\n- a mapping\n", "must be a mapping"),
                                          (b"schema: one\nschema: two\n", "inert YAML"),
                                          (b"key: !!python/object x\n", "inert YAML"),
                                          (b"key: \x00\n", "inert YAML"),
                                          (b"x" * (SMALL.inline_max_bytes + 1), "exceeds its")])
def test_malformed_or_oversized_terminal_document_is_refused(tmp_path, raw, message):
    root, stage = stage_for(tmp_path)
    (stage / rt.RESULT_NAME).write_bytes(raw)
    with pytest.raises(HfssApiError, match=message):
        rt.admit(stage, terminal_sha256=hashlib.sha256(raw).hexdigest(), request_sha256=REQUEST, run_root=root,
                 limits=SMALL)


def test_reference_over_its_compact_bound_is_refused(tmp_path):
    root, stage, _, _ = small_reference(tmp_path)
    digest = tampered_reference(stage, lambda d: d.update(padding="p" * (70 * 1024)))
    with pytest.raises(HfssApiError, match="compact bound"):
        rt.admit(stage, terminal_sha256=digest, request_sha256=REQUEST, run_root=root)


@pytest.mark.parametrize("limit", ["max_depth", "max_nodes"])
def test_payload_parser_limits_are_explicit(tmp_path, limit):
    root, stage = stage_for(tmp_path)
    limits = rt.Limits(inline_max_bytes=2048, max_bytes=256 * 1024, **{limit: 16 if limit == "max_depth" else 2000})
    result = logical(root, pairs=64)
    observation = result["antenna_rf"]["port_current_observation"]
    if limit == "max_depth":
        nested = "leaf"
        for _ in range(24):
            nested = {"level": nested}
        observation["nested"] = nested
    else:
        observation["samples"] = list(range(4000))
    digest = forge(stage, envelope(result), limits=limits)
    with pytest.raises(HfssApiError, match="item limit") as caught:
        rt.admit(stage, terminal_sha256=digest, request_sha256=REQUEST, run_root=root, limits=limits)
    assert caught.value.code is PROTOCOL


def test_reference_summary_is_bounded_declared_inspection_metadata(tmp_path):
    message = "Saved fields extracted.\nDetail: retained owner checked. " * 40
    root, stage, value, pin = small_reference(tmp_path, message=message)
    document = yaml_io.loads((stage / rt.RESULT_NAME).read_bytes())
    summary = rt.reference_summary(document, limits=SMALL)
    assert summary == rt.result_summary(value["result"]) and set(summary) == set(rt.SUMMARY_KEYS)
    assert summary["message"] == message[:512]
    assert admit_small(stage, pin, root)[0]["result"]["message"] == message
    with pytest.raises(HfssApiError):
        rt.reference_summary(value, limits=SMALL)


def test_summary_is_deterministic_and_reads_the_original_owner_like_the_client():
    summary = rt.result_summary({"message": "x" * 5000, "success": True, "execution_id": 7,
                                 "execution_classification": {"original_solve_id": None},
                                 "native_report": {"construction": {"original_native_run_id": ORIGINAL_ID}}})
    assert summary["message"] == "x" * 512 and summary["execution_id"] is None and summary["stage"] is None
    assert summary["original_solve_id"] == ORIGINAL_ID and summary["success"] is True


def test_public_reply_stays_compact_for_an_admitted_result_larger_than_its_bound(tmp_path):
    root, stage = stage_for(tmp_path)
    limits = rt.Limits(inline_max_bytes=8192, max_bytes=4 * 1024 * 1024)
    value, raw = spliced(envelope(logical(root, pairs=600)), 2 * protocol.MAX_MESSAGE_BYTES)
    pin = rt.publish(stage, value, request_sha256=REQUEST, encode=lambda _: raw, limits=limits)
    admitted, _ = rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=REQUEST, run_root=root, limits=limits)
    command = protocol.Command(request_id="hfss-request-1", operation_key="hfss-operation-1",
                               operation=protocol.Operation.EXTRACT, session_id="hfss-session-1",
                               payload_ref="request.yaml", expected_source_sha256="1" * 64,
                               output_scope_sha256="2" * 64)
    # Whatever the classification, the public reply never carries the logical data.
    encoded = protocol.encode_reply(client.reply_for_result(command, admitted["result"]))
    assert len(encoded) <= protocol.MAX_MESSAGE_BYTES
    assert b"port_current_observation" not in encoded and b"filler" not in encoded


def test_execution_record_is_unchanged_within_the_ordinary_bound(tmp_path):
    result = dict(logical(tmp_path / "native"), hfss_api_reply={"schema": protocol.REPLY_SCHEMA})
    assert rt.execution_record(result) is result


def test_execution_record_omits_only_bulk_logical_members_beyond_its_bound(tmp_path):
    result = dict(logical(tmp_path / "native", pairs=2000), hfss_api_reply={"schema": protocol.REPLY_SCHEMA,
                                                                            "run_id": RUN_ID})
    original = deepcopy(result)
    bound = 16 * 1024
    assert len(rt.encode_result(result)) > bound
    record = rt.execution_record(result, max_bytes=bound)
    assert result == original
    assert {key: value for key, value in record.items() if key != rt.OMISSION_KEY} == {
        key: value for key, value in result.items() if key not in rt.BULK_KEYS}
    omission = record[rt.OMISSION_KEY]
    assert omission["schema"] == rt.OMISSION_SCHEMA and omission["omitted_keys"] == list(rt.BULK_KEYS)
    assert omission["ordinary_byte_count"] == len(rt.encode_result(result)) and omission["bound_bytes"] == bound
    assert len(yaml_io.dumps(record).encode("utf-8")) <= bound
    # Keys read by the HARP evidence/workbench readers of hfss-execution.yaml.
    for key in ("success", "execution_id", "artifact_integrity_observed", "host_execution", "hfss_api_reply",
                "paths", "production_exports"):
        assert record[key] == result[key]


def test_execution_record_fails_closed_when_omission_is_not_enough(tmp_path):
    evidence = {f"exports/field-{index}.fld": {"sha256": "c" * 64, "size_bytes": index} for index in range(400)}
    result = dict(logical(tmp_path / "native"), artifact_evidence=evidence)
    with pytest.raises(HfssApiError, match="still exceeds"):
        rt.execution_record(result, max_bytes=8192)
    with pytest.raises(HfssApiError, match="without omittable"):
        rt.execution_record({key: value for key, value in result.items() if key not in rt.BULK_KEYS}, max_bytes=8192)


# Recovery from the sealed managed-host release.

def remove(path):
    path.chmod(stat.S_IREAD | stat.S_IWRITE)
    path.unlink()


def snapshot(stage):
    """Names, bytes, modes and modification times; recovery changes none of them."""
    return {path.name: (path.read_bytes(), stat.S_IMODE(path.stat().st_mode), path.stat().st_mtime_ns)
            for path in stage.iterdir()}


def write_document(path, value):
    if path.exists():
        path.chmod(stat.S_IREAD | stat.S_IWRITE)
    path.write_bytes(yaml_io.dumps(value, sort_keys=True).encode("utf-8"))


def edit_document(path, **changes):
    value = yaml_io.loads(path.read_bytes())
    value.update(changes)
    write_document(path, value)


def host_request(root):
    return {"schema": rt.REQUEST_SCHEMA, "simir": {"metadata": {"id": "generated-recovery"}}, "run_root": str(root),
            "allow_launch": True, "timeout_seconds": 60, "descriptor": {"profile": "generated"}, "source_files": {}}


def sealed_run(base, *, pairs=4, result=None, completion=None):
    """A stage sealed as design_host.launch seals one: its request, the published
    and admitted result, then the release recording that admitted identity."""
    root, stage = stage_for(base)
    write_document(stage / rt.REQUEST_NAME, host_request(root))
    request_sha256 = hashlib.sha256((stage / rt.REQUEST_NAME).read_bytes()).hexdigest()
    value = envelope(logical(root, pairs=pairs) if result is None else result(root), request_sha256)
    pin = rt.publish(stage, value, request_sha256=request_sha256, limits=SMALL)
    _, identity = rt.admit(stage, terminal_sha256=pin["sha256"], request_sha256=request_sha256, run_root=root,
                           limits=SMALL)
    release = {"requestSha256": request_sha256, **rt.HOST_COMPLETION, "elapsedSeconds": 12.5,
               "controlPreparationSeconds": 0.5, "totalElapsedSeconds": 13.0,
               "phaseBudget": {"schema": "metaclaw.hfss-managed-host-phase-budget/1"}, "arrayMemory": None,
               "frozenRequestDeadlineUtc": None, "resultIdentity": identity, **(completion or {})}
    write_document(stage / rt.RELEASE_NAME, release)
    return root, stage, value, release


def recover_refused(root, code, message):
    with pytest.raises(HfssApiError, match=message) as caught:
        rt.recover(root, limits=SMALL)
    assert caught.value.code is code
    return caught.value


def test_host_completion_fields_are_those_design_host_launch_writes():
    import inspect
    from metaclaw_hfss.runtime import design_host
    source = inspect.getsource(design_host.launch)
    assert all('"' + key + '"' in source for key in (*rt.HOST_COMPLETION, "requestSha256", "resultIdentity"))
    assert rt.NOT_ADMITTED == {ErrorCode.UNKNOWN_COMPLETION, ErrorCode.CLEANUP_FAILED, ErrorCode.NATIVE_FAILURE}
    assert not {OWNERSHIP, PROTOCOL, ErrorCode.IO} & rt.NOT_ADMITTED


@pytest.mark.parametrize("pairs, mode", [(4, "inline"), (600, "reference")])
def test_sealed_inline_and_reference_results_are_recovered_through_admit(tmp_path, pairs, mode):
    root, stage, value, release = sealed_run(tmp_path, pairs=pairs)
    before = snapshot(stage)
    recovered, receipt = rt.recover(root, limits=SMALL)
    assert recovered == value
    assert receipt == {"schema": rt.RECOVERY_SCHEMA, "run_root": str(root), "request_sha256": release["requestSha256"],
                       "transport": mode, "result_identity": release["resultIdentity"],
                       "host_completion": rt.HOST_COMPLETION, "result_admitted": True, "scope": receipt["scope"]}
    # Idempotent and read-only: the same answer again, and no stage file changed.
    assert rt.recover(root, limits=SMALL) == (recovered, receipt)
    assert snapshot(stage) == before


def test_recovered_extraction_keeps_its_original_solve_owner(tmp_path):
    root, stage, _, _ = sealed_run(tmp_path, pairs=600)
    recovered, receipt = rt.recover(root, limits=SMALL)
    result = recovered["result"]
    assert (result["execution_kind"], result["execution_id"]) == ("extraction_only", RUN_ID)
    assert result["execution_classification"]["original_solve_id"] == ORIGINAL_ID
    assert result["native_report"]["construction"]["original_native_run_id"] == ORIGINAL_ID
    assert rt.reference_summary(yaml_io.loads((stage / rt.RESULT_NAME).read_bytes()),
                                limits=SMALL)["original_solve_id"] == ORIGINAL_ID
    # Recovery invents no solve; the canonical classification still links the original owner.
    assert not {"solve_id", "original_solve_id", "success", "solver_execution_verified"} & set(receipt)
    command = protocol.Command(request_id="hfss-request-1", operation_key="hfss-operation-1",
                               operation=protocol.Operation.EXTRACT, session_id="hfss-session-1",
                               payload_ref="request.yaml", expected_source_sha256="1" * 64,
                               output_scope_sha256="2" * 64)
    reply = client.reply_for_result(command, result, run_root=root)
    assert (reply.run_id, reply.solve_id, reply.original_solve_id) == (RUN_ID, None, ORIGINAL_ID)


def test_failed_lifecycle_with_an_unadmitted_large_result_is_refused_unread(tmp_path):
    """h60f01 shape: the child wrote an over-bound inline result.yaml whose verification
    reread failed, so no terminal digest was emitted; the owned process release was
    verified and the host exited 1. That file is never read, let alone admitted."""
    root, stage = stage_for(tmp_path)
    write_document(stage / rt.REQUEST_NAME, host_request(root))
    request_sha256 = hashlib.sha256((stage / rt.REQUEST_NAME).read_bytes()).hexdigest()
    unadmitted = rt.encode_result(envelope(logical(root, pairs=600), request_sha256))
    assert len(unadmitted) > SMALL.inline_max_bytes
    (stage / rt.RESULT_NAME).write_bytes(unadmitted)
    write_document(stage / rt.RELEASE_NAME, {"requestSha256": request_sha256, "exitCode": 1, "timedOut": False,
                                             "processReleaseVerified": True, "jobTerminationPerformed": False,
                                             "resultIdentity": None, "failure": {"type": "ValueError",
                                             "message": "Host input is not a bounded single-link file"}})
    before = snapshot(stage)
    error = recover_refused(root, ErrorCode.NATIVE_FAILURE, "admitted no result")
    assert error.code in rt.NOT_ADMITTED and "exitCode=1" in error.message
    assert snapshot(stage) == before


def test_unverified_owned_process_release_is_refused_even_with_an_identity(tmp_path):
    root, _, _, _ = sealed_run(tmp_path, completion={"processReleaseVerified": False})
    assert recover_refused(root, ErrorCode.CLEANUP_FAILED, "process release is not verified").code in rt.NOT_ADMITTED


@pytest.mark.parametrize("completion", [{"exitCode": 1}, {"exitCode": None}, {"exitCode": True}, {"timedOut": True},
                                        {"jobTerminationPerformed": True},
                                        {"failure": {"type": "ValueError", "message": "resolve_result refused"}}])
def test_timed_out_terminated_nonzero_or_failed_hosts_are_refused(tmp_path, completion):
    root, _, _, _ = sealed_run(tmp_path, completion=completion)
    assert recover_refused(root, ErrorCode.NATIVE_FAILURE, "admitted no result").code in rt.NOT_ADMITTED


def test_missing_host_completion_is_unknown_and_never_read_from_native_files(tmp_path):
    recover_refused(tmp_path / "never-hosted", ErrorCode.UNKNOWN_COMPLETION, "completion is unknown")
    root, stage, _, _ = sealed_run(tmp_path)
    remove(stage / rt.RELEASE_NAME)
    recover_refused(root, ErrorCode.UNKNOWN_COMPLETION, "completion is unknown")
    with pytest.raises(HfssApiError, match="absolute") as caught:
        rt.recover("relative/native", limits=SMALL)
    assert caught.value.code is ErrorCode.INVALID_INPUT


REQUEST_BINDING_ATTACKS = {
    "missing_request": (lambda stage, root: remove(stage / rt.REQUEST_NAME), ErrorCode.IO, "missing"),
    "edited_request": (lambda stage, root: rewrite(stage / rt.REQUEST_NAME,
                                                   (stage / rt.REQUEST_NAME).read_bytes() + b"# edited\n"),
                       OWNERSHIP, "another request"),
    "foreign_release_request": (lambda stage, root: edit_document(stage / rt.RELEASE_NAME,
                                                                  requestSha256=OTHER_REQUEST),
                                OWNERSHIP, "another request"),
    "request_for_another_root": (lambda stage, root: edit_document(stage / rt.REQUEST_NAME,
                                                                   run_root=str(root.parent / "elsewhere")),
                                 OWNERSHIP, "another native run root"),
    "request_schema": (lambda stage, root: edit_document(stage / rt.REQUEST_NAME,
                                                         schema="metaclaw.hfss-design-host-request/1"),
                       PROTOCOL, "request schema"),
    # The earlier unsealed fixture shape: release flags but no request or identity binding.
    "release_without_binding": (lambda stage, root: write_document(stage / rt.RELEASE_NAME, {
        "exitCode": 0, "timedOut": False, "processReleaseVerified": True, "jobTerminationPerformed": False}),
                                PROTOCOL, "completion fields"),
}


@pytest.mark.parametrize("attack", sorted(REQUEST_BINDING_ATTACKS))
def test_release_request_and_run_root_binding_is_exact(tmp_path, attack):
    mutate, code, message = REQUEST_BINDING_ATTACKS[attack]
    root, stage, _, _ = sealed_run(tmp_path, pairs=600)
    mutate(stage, root)
    recover_refused(root, code, message)


IDENTITY_ATTACKS = {
    "absent_identity": (lambda identity: None, PROTOCOL, "no admitted result identity"),
    "foreign_result_name": (lambda identity: dict(identity, path="result.json"), OWNERSHIP, "fixed owned files"),
    "foreign_payload_name": (lambda identity: dict(identity, payload=dict(identity["payload"],
                                                                         path="../" + rt.PAYLOAD_NAME)),
                             OWNERSHIP, "fixed owned files"),
    "extra_field": (lambda identity: dict(identity, module="os"), PROTOCOL, "malformed"),
    "boolean_byte_count": (lambda identity: dict(identity, byte_count=True), PROTOCOL, "malformed"),
    "result_byte_count": (lambda identity: dict(identity, byte_count=identity["byte_count"] + 1), PROTOCOL,
                          "size differs"),
    "result_digest": (lambda identity: dict(identity, sha256="0" * 64), PROTOCOL, "terminal result changed"),
    "payload_byte_count": (lambda identity: dict(identity, payload=dict(
        identity["payload"], byte_count=identity["payload"]["byte_count"] + 1)), OWNERSHIP, "sealed release identity"),
    "payload_digest": (lambda identity: dict(identity, payload=dict(identity["payload"], sha256="0" * 64)),
                       OWNERSHIP, "sealed release identity"),
    "payload_dropped": (lambda identity: {key: identity[key] for key in ("path", "sha256", "byte_count")},
                        OWNERSHIP, "sealed release identity"),
}


@pytest.mark.parametrize("attack", sorted(IDENTITY_ATTACKS))
def test_sealed_result_identity_must_match_the_retained_result(tmp_path, attack):
    mutate, code, message = IDENTITY_ATTACKS[attack]
    root, stage, _, release = sealed_run(tmp_path, pairs=600)
    edit_document(stage / rt.RELEASE_NAME, resultIdentity=mutate(release["resultIdentity"]))
    recover_refused(root, code, message)


def test_inline_identity_cannot_claim_a_payload(tmp_path):
    root, stage, _, release = sealed_run(tmp_path)
    phantom = {"path": rt.PAYLOAD_NAME, "sha256": "0" * 64, "byte_count": SMALL.inline_max_bytes + 1}
    edit_document(stage / rt.RELEASE_NAME, resultIdentity=dict(release["resultIdentity"], payload=phantom))
    recover_refused(root, OWNERSHIP, "sealed release identity")


@pytest.mark.parametrize("change, code, message", [("same_size_edit", OWNERSHIP, "pinned reference"),
                                                   ("truncated", PROTOCOL, "size differs"),
                                                   ("missing", ErrorCode.IO, "missing")])
def test_payload_altered_after_sealing_is_refused(tmp_path, change, code, message):
    root, stage, _, _ = sealed_run(tmp_path, pairs=600)
    payload = stage / rt.PAYLOAD_NAME
    raw = payload.read_bytes()
    if change == "missing":
        remove(payload)
    else:
        rewrite(payload, raw[:-9] if change == "truncated"
                else raw.replace(RUN_ID.encode(), ("design-" + "c" * 32).encode(), 1))
    recover_refused(root, code, message)


def test_release_record_is_a_bounded_single_link_mapping_on_an_unlinked_stage(tmp_path, monkeypatch):
    root, stage, _, _ = sealed_run(tmp_path)
    path = stage / rt.RELEASE_NAME
    sealed = path.read_bytes()
    rewrite(path, b"- not\n- a mapping\n")
    recover_refused(root, PROTOCOL, "must be a mapping")
    rewrite(path, sealed + b"#" + b"p" * rt.RELEASE_MAX_BYTES + b"\n")
    recover_refused(root, PROTOCOL, "exceeds its")
    rewrite(path, sealed)
    assert rt.recover(root, limits=SMALL)[0]["result"]["execution_id"] == RUN_ID
    monkeypatch.setattr(rt, "_lstat", reparse_at(stage))
    recover_refused(root, OWNERSHIP, "reparse-backed")
    monkeypatch.undo()
    os.link(path, tmp_path / "second-release.yaml")
    recover_refused(root, OWNERSHIP, "hard link")


def test_a_sealed_stage_presented_for_another_run_root_is_refused(tmp_path):
    _, stage, _, _ = sealed_run(tmp_path)
    os.rename(stage, tmp_path / "moved-host")
    recover_refused(tmp_path / "moved", OWNERSHIP, "another native run root")


def test_native_failure_result_is_recovered_without_promotion(tmp_path):
    def failed(root):
        return {"schema": "metaclaw.hfss-simir-result/1", "engine": "hfss_simir", "success": False,
                "stage": "native_worker_failed", "run_dir": str(root), "execution_id": RUN_ID,
                "message": "Native worker failed without sealed terminal artifacts.",
                "operational_completion_observed": False, "artifact_integrity_observed": False,
                "solver_execution_verified": False, "convergence_verified": False,
                "scientific_validation_verified": False, "artifact_evidence": {}}
    root, _, value, _ = sealed_run(tmp_path, result=failed)
    recovered, receipt = rt.recover(root, limits=SMALL)
    assert recovered == value and recovered["result"]["success"] is False
    # Host completion and the result's own native status are distinct facts.
    assert receipt["result_admitted"] is True and receipt["host_completion"]["processReleaseVerified"] is True
    assert not {"success", "solver_execution_verified", "convergence_verified",
                "scientific_validation_verified"} & set(receipt)
