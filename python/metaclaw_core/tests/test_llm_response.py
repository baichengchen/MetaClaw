"""Provider-free TOML contract checks; no model or file mutation required."""

from datetime import datetime
import math
import tomllib

import pytest

from metaclaw_core.llm_response import (
    TOMLResponseError,
    TOMLResponseSyntaxError,
    parse_toml_response,
    render_toml,
)


def test_mesh_context_round_trip_preserves_strings_and_nested_arrays():
    context = {
        "prompt": 'Move onto the "left" side.\nKeep C:\\models\\glasses.glb and µm units. 🕶',
        "mmPerUnit": 1000.0,
        "selectedSurfaceId": None,
        "geometry": {
            "name": 'customer [frame] "A"',
            "bounds": {"min": [-0.01, -0.02, 0.0], "max": [0.01, 0.02, 0.1]},
            "surfaces": [
                {"id": "mesh:0", "center": [0.0, 0.0, 0.1], "normal": [0, 1, 0], "metadata": {"visible": True}},
                {"id": "mesh:1", "center": [0.01, 0.01, 0.01], "normal": [1, 0, 0], "metadata": {"visible": False}},
            ],
        },
        "history": [{"role": "user", "content": "Please move it.\tA\bB\fC\rD\x00\x7f"}],
    }
    rendered = render_toml(context)
    expected = {key: value for key, value in context.items() if value is not None}
    assert tomllib.loads(rendered) == expected
    assert parse_toml_response(rendered) == expected
    assert "[[geometry.surfaces]]" in rendered
    assert 'selectedSurfaceId' not in rendered
    assert context["selectedSurfaceId"] is None


def test_quoted_keys_empty_tables_and_mixed_inline_arrays_round_trip():
    data = {"odd.key": {"a\"b": "value", "": {}}, "items": [3, {"inner": [{"x": 2}]}], "empty": [], "absent": None}
    assert parse_toml_response(render_toml(data)) == {key: value for key, value in data.items() if value is not None}
    assert parse_toml_response(render_toml({})) == {}


@pytest.mark.parametrize("raw", ['message = "ready"', '\n```toml\nmessage = "ready"\n```\n', '```TOML\nmessage = "ready"\n```'])
def test_bare_or_one_toml_fence_are_accepted(raw):
    assert parse_toml_response(raw) == {"message": "ready"}


@pytest.mark.parametrize("raw", ["", "message =", '{"message":"ready"}', 'Here is the result:\nmessage = "ready"', '```toml\nmessage = "ready"', '```json\nmessage = "ready"\n```'])
def test_only_syntax_and_single_fence_errors_can_request_repair(raw):
    with pytest.raises(TOMLResponseSyntaxError):
        parse_toml_response(raw)


@pytest.mark.parametrize("raw", [
    'message = "one"\nmessage = "two"',
    '[region]\nx = 1\n[region]\ny = 2',
    'x = 1\nx.y = 2',
    '```toml\na = 1\n```\n```toml\na = 2\n```',
])
def test_duplicate_or_ambiguous_documents_fail_without_repair(raw):
    with pytest.raises(TOMLResponseError) as caught:
        parse_toml_response(raw)
    assert not isinstance(caught.value, TOMLResponseSyntaxError)


@pytest.mark.parametrize("raw", ["value = nan", "value = -inf", "value = 1e1000", "value = 2026-09-09", "value = 12:00:00", "value = 2026-09-09T12:00:00Z", "value = 9223372036854775808"])
def test_unsupported_toml_value_types_and_ranges_are_rejected(raw):
    with pytest.raises(TOMLResponseError) as caught:
        parse_toml_response(raw)
    assert not isinstance(caught.value, TOMLResponseSyntaxError)


def test_byte_limit_counts_utf8_including_enclosing_fence():
    raw = 'message = "µ"'
    assert parse_toml_response(raw, max_bytes=len(raw.encode("utf-8"))) == {"message": "µ"}
    with pytest.raises(TOMLResponseError, match="byte limit"):
        parse_toml_response(raw, max_bytes=len(raw))
    with pytest.raises(TOMLResponseError, match="byte limit"):
        parse_toml_response("```toml\n" + raw + "\n```", max_bytes=len(raw.encode("utf-8")))


@pytest.mark.parametrize("data", [{"items": [None]}, {"x": math.inf}, {"x": datetime(2026, 9, 9)}, {"x": b"text"}, {1: "key"}, {"x": "\ud800"}])
def test_serializer_rejects_unsupported_values(data):
    with pytest.raises(TOMLResponseError):
        render_toml(data)


def test_deep_or_cyclic_data_and_invalid_unicode_fail_closed():
    with pytest.raises(TOMLResponseError, match="nesting"):
        parse_toml_response("x = " + "[" * 30 + "1" + "]" * 30)
    cycle = {}
    cycle["self"] = cycle
    with pytest.raises(TOMLResponseError, match="cycle"):
        render_toml(cycle)
    with pytest.raises(TOMLResponseError, match="Unicode"):
        parse_toml_response('message = "\ud800"')


def test_error_messages_do_not_echo_untrusted_model_content():
    with pytest.raises(TOMLResponseError) as caught:
        parse_toml_response('"private fixture string" = 1\n"private fixture string" = 2')
    assert "private fixture string" not in str(caught.value)


def test_multiline_strings_and_hash_comments_are_parsed_as_data():
    assert parse_toml_response('message = """First line\nSecond line"""\n# comment\n') == {"message": "First line\nSecond line"}
