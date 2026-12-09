"""Owned IPC only: never import/start the vendor helper or send a message."""
import io
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_core.yaml_frame import encode_frame, read_frames
from simulation.whatsapp_bridge import WhatsAppBridge


def test_node_python_frames_and_bridge_preserve_unicode_multiline():
    module = (Path(__file__).resolve().parents[2] / 'src/utils/yaml-frame.mjs').as_uri()
    script = f'''import {{ encodeYamlFrame, YamlFrameReader }} from {module!r};
const reader = new YamlFrameReader(value => process.stdout.write(encodeYamlFrame(value)));
process.stdin.on('data', chunk => {{
  for (let i=0; i<chunk.length; i++) reader.push(chunk.subarray(i,i+1));
}});
process.stdin.on('end', () => reader.finish());'''
    values = [{'event':'message', 'sender':'fixture', 'text':'λ\nsecond line'}, {'event':'ready'}]
    raw = b''.join(encode_frame(value) for value in values)
    result = subprocess.run([shutil.which('node'), '--input-type=module', '-e', script], input=raw, capture_output=True, check=True)
    bridge = WhatsAppBridge('unused')
    assert list(bridge._read_events(io.BytesIO(result.stdout))) == values
    pipe = io.BytesIO()
    bridge._process = SimpleNamespace(stdin=pipe, poll=lambda: None)
    bridge._send_to_node({'action':'send', 'to':'fixture', 'text':'λ\nsecond line'})
    assert list(read_frames(io.BytesIO(pipe.getvalue()))) == [{'action':'send','to':'fixture','text':'λ\nsecond line'}]


def test_invalid_frame_or_event_stops_without_repair():
    invalid = [b'{}\n', b'METACLAW-YAML/1 1048577\n', b'METACLAW-YAML/1 5\nx:',
               b'METACLAW-YAML/1 10\na: 1\na: 2\n', encode_frame({'event':'message', 'text':7})]
    for raw in invalid:
        bridge = WhatsAppBridge('unused')
        assert list(bridge._read_events(io.BytesIO(raw + encode_frame({'event':'ready'})))) == []
        assert bridge.status['state'] == 'error'
    with pytest.raises(ValueError, match='Truncated'):
        list(read_frames(io.BytesIO(b'METACLAW-YAML/1 10\na: 1\n')))
