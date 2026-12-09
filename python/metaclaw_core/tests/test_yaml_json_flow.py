"""Legacy JSON-compatible flow acceleration keeps the existing YAML contract."""
import json
import math
import pytest
from metaclaw_core import yaml_io


def test_json_compatible_flow_avoids_character_lexer(monkeypatch):
    class NoLexer:
        def __init__(self,*args):raise AssertionError('Compatible flow fell through to slow YAML lexer')
    monkeypatch.setattr(yaml_io,'_Reader',NoLexer)
    result=yaml_io.loads('{"large":9007199254740993,"zero":-0,"pair":"\\ud83d\\ude80","a":[true,null,1.25e-6]}')
    assert result['large']==9007199254740993 and math.copysign(1,result['zero'])==-1
    assert result['pair']=='🚀' and result['a']==[True,None,1.25e-6]


@pytest.mark.parametrize('text',[
    '{"a":1,"a":2}', '{"a":1,"\\u0061":2}', '{"x":{"z":1,"z":2}}',
    '[NaN]', '[Infinity]', '[-Infinity]', '[1e9999]', '["\\ud800"]',
    '{"\\udfff":1}', ' [1]', '\t[1]', '[1]\n\t',
])
def test_strict_rejections_are_not_relaxed(text):
    with pytest.raises(yaml_io.YamlError):yaml_io.loads(text)


@pytest.mark.parametrize('text',[
    '{a: 1, trailing: [true, FALSE, ~, +2, -0,],}',
    '{"a": 1} # YAML comment\n', '[NaNfoo, Infinity_name, 1e9999suffix]',
    "{'single': 'literal', 'value': .25}",
    '{"escaped": "\\x41\\N"}', '{"text": "literal\ttab"}',
    '\n{"a": 1}\n', '{"a": 1}\t\n', '{"a":1}\r\n',
    '---\n{"a": 1}\n...\n', ' \n{"a": 1}\n',
])
def test_yaml_semantics_are_identical_to_original_lexer(text,monkeypatch):
    actual=yaml_io.loads(text)
    monkeypatch.setattr(yaml_io,'_json_flow',lambda *args:yaml_io._NOT_JSON_FLOW)
    assert yaml_io.loads(text)==actual


def test_exact_node_and_depth_limits_count_mapping_keys(monkeypatch):
    values=[{},[],[1,2],{'a':1},{'a':{'b':[1,None]}}]
    for value in values:
        text=json.dumps(value)
        for depth in range(5):
            for count in range(1,12):
                try:fast=('value',yaml_io.loads(text,max_depth=depth,max_nodes=count))
                except yaml_io.YamlError:fast=('rejected',)
                with monkeypatch.context() as context:
                    context.setattr(yaml_io,'_json_flow',lambda *args:yaml_io._NOT_JSON_FLOW)
                    try:original=('value',yaml_io.loads(text,max_depth=depth,max_nodes=count))
                    except yaml_io.YamlError:original=('rejected',)
                assert fast==original,(value,depth,count)


def test_byte_bom_integer_and_extreme_nesting_guards():
    assert yaml_io.loads(b'\xef\xbb\xbf{"a":1}')=={'a':1}
    with pytest.raises(yaml_io.YamlError):yaml_io.loads('{"a":1}',max_bytes=3)
    with pytest.raises(yaml_io.YamlError):yaml_io.loads('['*2000+'0'+']'*2000)
    long='1'*5000
    with pytest.raises(yaml_io.YamlError):yaml_io.loads('['+long+']')
    assert yaml_io.loads('['+long+'suffix]')==[long+'suffix']


def test_legacy_flow_fastpath_does_not_change_block_writer():
    data={'a':[1,2], 'b':{'c':False}}
    written=yaml_io.dumps(data)
    assert written.startswith('a:\n') and not written.startswith('{')
    assert yaml_io.loads(written)==data
