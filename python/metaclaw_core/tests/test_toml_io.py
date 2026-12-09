"""Data fidelity and refusals for the owned TOML codec."""
import datetime
import math
from collections import UserDict

import pytest

from metaclaw_core.toml_io import TomlError, dumps, loads


# The Node interop tests read this literal using ast.literal_eval.
FIXTURES = [
    ('minimal', {'schema': 'metahz.test/1'}),
    ('scalars', {
        'schema': 'metahz.test/1',
        'ints': [0, 1, -42, 9007199254740991, -9007199254740991],
        'floats': [
            0.5, -0.0, 1e21, 1e-7, 1e20, 5e-324, 1.7976931348623157e308,
            0.30000000000000004, 1.5e-6, 9007199254740992.0,
        ],
        'bools': [True, False],
        'frequency_hz': 2.45e9,
        'x_mm': -0.125,
        'reference_ohms': 50,
    }),
    ('strings', {
        'values': [
            '', '铜 π 😀 𠜎', 'D:\\MetaClaw\\x', 'say "hi"', 'tab\there',
            'ctl\x01\x7f', 'a\nb\n', '\n', '\n\nx', 'line\r\nnext',
            "it's # not a comment", '"""', '2026-12-02', 'nan', 'inf',
        ],
    }),
    ('keys', {
        'schema': 'metahz.test/1',
        '': 1, 'a.b': 2, 'spaced key': 3, 'ünï': 4, 'x-y_z': 5, '1': 6,
    }),
    ('nesting', {
        'four_levels': {'second': {'third': {'fourth': {'value': 10}}}},
        'only_subtables': {'left': {'value': True}, 'right': {'value': False}},
        'empty_table': {},
        'empty_array': [],
        'records': [
            {'summary': {'text': 'a\nb'}, 'points': [{'x': 1}, {'x': 2}]},
            {'summary': {'text': 'c'}, 'points': [{'x': 3}]},
        ],
        'matrix': [[1, 2], ['a'], []],
        'mixed': [{'a': 1, 'text': 'a\nb'}, 2],
        'empty_records': [{}, {}],
    }),
    ('design_like', {
        'schema': 'metahz.board/1',
        'name': 'Reference patch antenna',
        'frequency_hz': 2.45e9,
        'layers': [
            {'name': 'top', 'material': 'copper', 'thickness_mm': 0.035},
            {'name': 'substrate', 'material': 'FR-4', 'thickness_mm': 1.6},
        ],
        'ports': [
            {'name': 'feed', 'reference_ohms': 50, 'position_mm': [1.5, 0, 1.6]},
        ],
        'materials': {'copper': {'conductivity_s_per_m': 58000000}},
    }),
]


def _check_zero_sign(expected, actual):
    if type(expected) is float and expected == 0:
        assert math.copysign(1, actual) == math.copysign(1, expected)
    elif isinstance(expected, list):
        for original, restored in zip(expected, actual, strict=True):
            _check_zero_sign(original, restored)
    elif isinstance(expected, dict):
        for key, item in expected.items():
            _check_zero_sign(item, actual[key])


@pytest.mark.parametrize(('name', 'value'), FIXTURES, ids=[name for name, _ in FIXTURES])
def test_fixture_round_trip(name, value):
    text = dumps(value)
    parsed = loads(text)
    assert parsed == value
    _check_zero_sign(value, parsed)
    assert dumps(parsed) == text


@pytest.mark.parametrize(('value', 'text'), [
    (1e21, '1e+21'),
    (1e-7, '1e-7'),
    (1e20, '100000000000000000000.0'),
    (1e16, '10000000000000000.0'),
    (0.000001, '0.000001'),
    (1.5e-6, '0.0000015'),
    (5e-324, '5e-324'),
    (float(2**53), '9007199254740992.0'),
    (1.7976931348623157e308, '1.7976931348623157e+308'),
    (0.1 + 0.2, '0.30000000000000004'),
    (-1e-300, '-1e-300'),
    (123.0, '123'),
    (-0.0, '-0.0'),
    (123456789.125, '123456789.125'),
    (1.5, '1.5'),
])
def test_js_number_text_matches_ecmascript(value, text):
    assert dumps({'value': value}) == f'value = {text}\n'


def test_exact_layout():
    value = {'b': [{'id': 1}, {'id': 2}], 'a': {'enabled': True}, 'x': {}, 'odd key': 'a\nb\n'}
    assert dumps(value) == (
        'x = {}\n'
        '"odd key" = """\na\nb\n"""\n'
        '\n[a]\nenabled = true\n'
        '\n[[b]]\nid = 1\n'
        '\n[[b]]\nid = 2\n'
    )


def test_none_omitted_and_refused_in_arrays():
    assert dumps(UserDict({'missing': None, 'blank': {'missing': None}, 'array': (1,)})) == (
        'blank = {}\narray = [1]\n'
    )
    assert dumps({'missing': None}, max_nodes=1, max_bytes=0) == ''
    with pytest.raises(TomlError, match='null'):
        dumps({'array': [None]})


@pytest.mark.parametrize(('codec', 'value', 'options', 'message'), [
    (loads, 'a = 1979-05-27T07:32:00Z', {}, 'date and time values are not supported'),
    (loads, 'a = 1979-05-27', {}, 'date and time values are not supported'),
    (loads, 'a = 07:32:00', {}, 'date and time values are not supported'),
    (loads, 'a = 1979-05-27T07:32:00', {}, 'date and time values are not supported'),
    (loads, 'a = nan', {}, 'non-finite'),
    (loads, 'a = +inf', {}, 'non-finite'),
    (loads, 'a = -inf', {}, 'non-finite'),
    (loads, 'a = 9007199254740992', {}, r'2\^53'),
    (loads, 'a = -9007199254740992', {}, r'2\^53'),
    (loads, 'a = 1\na = 2', {}, ''),
    (loads, '__proto__ = 1', {}, ''),
    (loads, '[constructor]', {}, ''),
    (loads, 'a.prototype = 1', {}, ''),
    (loads, '\ufeffa = 1', {}, ''),
    (loads, b'\xef\xbb\xbfa = 1', {}, ''),
    (loads, b'a = "\xff"', {}, ''),
    (loads, 'a = "\ud800"', {}, ''),
    (loads, 'a = "π"', {'max_bytes': 7}, ''),
    (loads, 'a = ' + '[' * 32 + '0' + ']' * 32, {}, 'depth'),
    (loads, 'a = 1\nb = 2', {'max_nodes': 2}, 'node'),
    (dumps, {'a': '\ud800'}, {}, ''),
    (dumps, {'\udfff': 1}, {}, ''),
    (dumps, {'a': float('nan')}, {}, 'non-finite'),
    (dumps, {'a': 2**53}, {}, r'2\^53'),
    (dumps, {'a': [None]}, {}, 'null'),
    (dumps, {'a': b'x'}, {}, ''),
    (dumps, {'a': {1, 2}}, {}, ''),
    (dumps, [], {}, ''),
    (dumps, {'a': datetime.datetime(1979, 5, 27, 7, 32)}, {}, 'date and time values are not supported'),
    (dumps, {'constructor': None}, {}, ''),
    (dumps, {'a': 'π'}, {'max_bytes': 8}, ''),
    (dumps, {'a': [1]}, {'max_depth': 1}, 'depth'),
    (dumps, {'a': [1]}, {'max_nodes': 2}, 'node'),
])
def test_refusals(codec, value, options, message):
    with pytest.raises(TomlError, match=message or None):
        codec(value, **options)


def test_reader_accepts_toml_forms():
    text = (
        '# comment\r\n'
        "'literal.key' = 'a\\b'\n"
        "multiline = '''\nfirst\nsecond'''\n"
        'continued = """\na\\  \n   \n  b"""\n'
        'numbers = [0xFF, 0o10, 0b11, +12_345, -2.5_0e+0_2, # comment\ntrue,]\n'
        'a . "b" = { c.d = 1, e = "\\b\\t\\n\\f\\r\\\"\\\\\\u03C0\\U0001F600" }\n'
    )
    assert loads(text.encode('utf-8')) == {
        'literal.key': r'a\b',
        'multiline': 'first\nsecond',
        'continued': 'ab',
        'numbers': [255, 8, 3, 12345, -250.0, True],
        'a': {'b': {'c': {'d': 1}, 'e': '\b\t\n\f\r"\\π😀'}},
    }


def test_limit_boundaries_and_cycles():
    assert loads('', max_nodes=1, max_depth=1, max_bytes=0) == {}
    text = 'a = ' + '[' * 31 + '0' + ']' * 31
    assert dumps(loads(text, max_nodes=33), max_nodes=33) == text + '\n'
    cyclic = {}
    cyclic['a'] = [cyclic]
    with pytest.raises(TomlError, match='Cyclic'):
        dumps(cyclic)


def test_writer_byte_budget_includes_repeated_values_and_escaped_keys():
    alias = {'a': 'π'}
    value = {'\t': [alias, alias, 1], 'omitted' * 100: None}
    text = '"\\u0009" = [{ a = "π" }, { a = "π" }, 1]\n'
    limit = len(text.encode('utf-8'))
    assert dumps(value, max_bytes=limit) == text
    with pytest.raises(TomlError, match='byte'):
        dumps(value, max_bytes=limit - 1)
