import io
import threading
import types
import pytest
from metaclaw_core.yaml_frame import encode_frame, read_frame
import wechat_bot


def test_yaml_frames_round_trip_and_distinguish_failure_from_eof():
    data = {'type': 'message', 'sender': 'λ', 'text': 'line one\nline two'}
    stream = io.BytesIO(encode_frame(data) + encode_frame({'type': 'stop'}))
    assert read_frame(stream) == (True, data)
    assert read_frame(stream) == (True, {'type': 'stop'})
    assert read_frame(stream) == (False, None)
    for raw in (b'{}\n', b'METACLAW-YAML/1 1048577\n', b'METACLAW-YAML/1 4\na:', b'METACLAW-YAML/1 10\na: 1\na: 2\n'):
        with pytest.raises(ValueError):
            read_frame(io.BytesIO(raw))


def test_invalid_command_stops_without_a_message_send(monkeypatch):
    monkeypatch.setattr(wechat_bot.sys, 'stdin', types.SimpleNamespace(buffer=io.BytesIO(encode_frame({'type': 'send', 'to': 'fixture', 'text': 7}))))
    emitted = []
    monkeypatch.setattr(wechat_bot, '_emit', emitted.append)
    wx = types.SimpleNamespace(SendMsg=lambda *_args, **_kwargs: pytest.fail('No messaging permitted'))
    stopped = threading.Event()
    wechat_bot._read_commands(wx, 'fixture', stopped)
    assert stopped.is_set()
    assert emitted[0]['type'] == 'error'
