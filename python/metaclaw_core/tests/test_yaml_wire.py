"""No-server transport bounds; the codec owns data validation."""
from io import BytesIO

import pytest

from metaclaw_core import yaml_io, yaml_wire as wire


@pytest.mark.parametrize("accept", ["application/json", "application/yaml;q=0,*/*;q=1", "text/*", "application/yaml;q=NaN"])
def test_explicit_unacceptable_response_is_rejected(accept):
    with pytest.raises(wire.WireError) as exc:
        wire.require_accept(accept)
    assert exc.value.status == 406


def test_wire_roundtrip_advertises_but_does_not_require_extra_header():
    raw = wire.encode_payload({"type": "actual wire fixture", "values": (1, 2.5, None)})
    headers = {"Content-Type": wire.CONTENT_TYPE, "Content-Length": str(len(raw))}
    assert wire.read_request(headers, BytesIO(raw), max_bytes=512) == {
        "type": "actual wire fixture", "values": [1, 2.5, None]}
    for accept in (None, "*/*", "application/*", "application/json,application/yaml;q=0.2"):
        wire.require_accept(accept)
    assert wire.FORMAT_VERSION == "yaml-v1"


@pytest.mark.parametrize("raw,media,expected", [
    (b"{}", "application/json", 415), (b"{}", "application/yaml;charset=utf-16", 415),
    (b"a: 1\na: 2\n", wire.MEDIA_TYPE, 400), (b"a: .nan\n", wire.MEDIA_TYPE, 400),
    (b"[]", wire.MEDIA_TYPE, 400), (b"x" * 65, wire.MEDIA_TYPE, 413)])
def test_bad_requests_fail_with_sanitized_structured_errors(raw, media, expected):
    with pytest.raises(wire.WireError) as exc:
        wire.decode_body(raw, content_type=media, max_bytes=64)
    assert exc.value.status == expected
    assert set(exc.value.payload) == {"error", "code"}


def test_truncated_and_encoded_requests_are_not_executed():
    headers = {"Content-Type": wire.MEDIA_TYPE, "Content-Length": "4"}
    with pytest.raises(wire.WireError, match="completely"):
        wire.read_request(headers, BytesIO(b"{}"), max_bytes=16)
    headers["Content-Encoding"] = "gzip"
    with pytest.raises(wire.WireError) as exc:
        wire.read_request(headers, BytesIO(b"{}"), max_bytes=16)
    assert exc.value.status == 415
    with pytest.raises(yaml_io.YamlError):
        wire.encode_payload({"bad": float("inf")})
