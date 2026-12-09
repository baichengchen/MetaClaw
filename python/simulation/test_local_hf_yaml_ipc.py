"""Mocked IPC only: no model, checkpoint verification or GPU calls."""
import io
import types

import pytest
import local_hf_worker as worker
from metaclaw_core.yaml_io import dumps, loads


def frame(value):
    data = dumps(value).encode("utf-8")
    return worker.FRAME_PREFIX + str(len(data)).encode("ascii") + b"\n" + data


def run_frames(monkeypatch, data):
    output = io.BytesIO()
    seen = []
    monkeypatch.setattr(worker.sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(data)))
    monkeypatch.setattr(worker.sys, "stdout", types.SimpleNamespace(buffer=output))
    monkeypatch.setattr(worker, "_handle", lambda value: seen.append(value) or {"id": value["id"], "ok": True, "text": value["prompt"]})
    status = worker.main()
    replies = []
    output.seek(0)
    while header := output.readline():
        assert header.startswith(worker.FRAME_PREFIX)
        replies.append(loads(output.read(int(header.split()[1]))))
    return status, seen, replies


def test_multiline_unicode_and_request_identity(monkeypatch):
    values = [{"id": "first", "prompt": "铜\n😀 second line"}, {"id": "next", "prompt": "done"}]
    status, seen, replies = run_frames(monkeypatch, b"".join(map(frame, values)))
    assert status == 0 and seen == values
    assert [row["id"] for row in replies] == ["first", "next"]
    assert replies[0]["text"] == values[0]["prompt"]


@pytest.mark.parametrize("data,error", [
    (b'{"id":"legacy"}\n', "framing"),
    (b"METACLAW-YAML/1 1048577\n", "exceeds"),
    (b"METACLAW-YAML/1 20\nid: short\n", "truncated"),
    (b"METACLAW-YAML/1 12\na: 1\na: 2\nxx", "UTF-8 YAML"),
    (b"METACLAW-YAML/1 1\n\xff", "UTF-8 YAML"),
])
def test_invalid_frames_stop_before_dispatch_without_replay(monkeypatch, data, error):
    status, seen, replies = run_frames(monkeypatch, data)
    assert status == 2 and not seen
    assert len(replies) == 1 and replies[0]["ok"] is False and error in replies[0]["error"]


def test_oversized_response_has_a_bounded_error_frame(monkeypatch):
    output = io.BytesIO()
    monkeypatch.setattr(worker.sys, "stdout", types.SimpleNamespace(buffer=output))
    worker._write({"id": "huge", "ok": True, "text": "x" * worker.MAX_REQUEST_BYTES})
    output.seek(0)
    length = int(output.readline().split()[1])
    assert length < 256
    assert loads(output.read(length)) == {"id": "huge", "ok": False, "error": "response exceeds the YAML data limit"}
