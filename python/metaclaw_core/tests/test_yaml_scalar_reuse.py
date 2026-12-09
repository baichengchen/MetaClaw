"""Canonical YAML scalar formatting, bounded reuse, and validation lifetime.

These tests import production only. Historical byte-for-byte differential
tests and the actual retained-data timing workload remain execution evidence.
"""
from collections import Counter
import pytest
from metaclaw_core import yaml_io as subject
from metaclaw_core.rfdesign import records


def observe_formatter(monkeypatch):
    calls=Counter();original=subject._string
    def observed(value,*,key=False):
        calls[(str(value),key)]+=1
        return original(value,key=key)
    monkeypatch.setattr(subject,'_string',observed)
    return calls


@pytest.mark.parametrize(('value','scalar'),[
    ('plain','plain'),('','\'\''),('true',"'true'"),('null',"'null'"),('yes',"'yes'"),
    ('01',"'01'"),('-0',"'-0'"),('1e3',"'1e3'"),('1e9999',"'1e9999'"),
    ('a: b',"'a: b'"),("don't","don't"),('has # literal',"'has # literal'"),
    (' leading',"' leading'"),('天线 🚀','天线 🚀'),('\x00','"\\u0000"'),
    ('\u2028','"\\u2028"'),('---',"'---'"),('<<',"'<<'"),
])
def test_repeated_scalar_bytes_match_documented_writer_contract(value,scalar):
    assert subject.dumps([value]*3)==('- '+scalar+'\n')*3
    assert subject.dumps({'value':value,'again':value},sort_keys=True)=='again: '+scalar+'\nvalue: '+scalar+'\n'


def test_numeric_and_multiline_representations_do_not_change_with_repeated_keys():
    value=[dict(integer=1,number=1.0,negative_zero=-0.0,false=False,nothing=None,text='line\nnext\n')]*2
    one=("- 'false': false\n  integer: 1\n  negative_zero: -0.0\n  nothing: null\n"
        '  number: 1.0\n  text: |2\n    line\n    next\n')
    assert subject.dumps(value,sort_keys=True)==one*2
    assert records.same({'value':1},{'value':1.0}) is False
    assert records.same({'value':False},{'value':0}) is False
    assert records.same({'value':-0.0},{'value':0.0}) is False


def test_repeated_field_and_value_format_once_each_but_all_nodes_are_checked(monkeypatch):
    calls=observe_formatter(monkeypatch);value=[{'same':'same'}]*50
    assert subject.dumps(value)==('- same: same\n')*50
    assert calls=={('same',True):1,('same',False):1}
    assert subject.dumps(value,max_nodes=151)==('- same: same\n')*50
    with pytest.raises(subject.YamlError,match='nesting or item limit'):
        subject.dumps(value,max_nodes=150)


def test_bounded_scalar_roster_is_local_to_each_dump(monkeypatch):
    calls=observe_formatter(monkeypatch);words=['word_'+str(i) for i in range(140)]
    value=words+words;expected=''.join('- '+word+'\n' for word in value)
    assert subject.dumps(value)==expected
    assert all(calls[(word,False)]==(1 if i<128 else 2) for i,word in enumerate(words))
    assert subject.dumps(value)==expected
    assert all(calls[(word,False)]==(2 if i<128 else 4) for i,word in enumerate(words))
    value[0]='changed'
    assert subject.dumps(value).startswith('- changed\n')


def test_long_builtin_strings_keep_the_original_uncached_formatter(monkeypatch):
    calls=observe_formatter(monkeypatch);value='x'*1025
    assert subject.dumps([value,value])==('- '+value+'\n')*2
    assert calls[(value,False)]==2


def test_subclass_validation_side_effects_cannot_be_hidden_by_equal_text():
    class Observed(str):
        calls=0
        def encode(self,*a,**kwargs):
            type(self).calls+=1
            if type(self).calls==3:raise UnicodeError('third validation remains visible')
            return super().encode(*a,**kwargs)
    with pytest.raises(subject.YamlError,match='Unpaired Unicode surrogate'):
        subject.dumps([Observed('same')]*4)
    assert Observed.calls==3


@pytest.mark.parametrize('defect',['nonfinite','unicode','list_cycle','dict_cycle','bad_key','unsupported'])
def test_prior_scalar_success_never_suppresses_later_validation(defect):
    if defect=='nonfinite':bad=float('nan')
    elif defect=='unicode':bad='bad\ud800'
    elif defect=='list_cycle':bad=[];bad.append(bad)
    elif defect=='dict_cycle':bad={};bad['self']=bad
    elif defect=='bad_key':bad={1:'same'}
    else:bad=('same','same')
    with pytest.raises(subject.YamlError):subject.dumps(['same','same',bad])


def test_all_repeated_utf8_output_bytes_still_count_toward_limit():
    value=[{'名称':'天线 🚀'}]*100;expected='- 名称: 天线 🚀\n'*100
    bound=len(expected.encode('utf-8'))
    assert subject.dumps(value,max_bytes=bound)==expected
    with pytest.raises(subject.YamlError,match='YAML byte limit exceeded'):
        subject.dumps(value,max_bytes=bound-1)


def test_repeated_strings_do_not_skip_depth_or_key_node_limits():
    assert subject.dumps([['same','same']],max_depth=2)=='-\n  - same\n  - same\n'
    with pytest.raises(subject.YamlError,match='nesting or item limit'):
        subject.dumps([['same','same']],max_depth=1)
    with pytest.raises(subject.YamlError,match='YAML item limit'):
        subject.dumps({'same':'same'},max_nodes=1)


def test_exception_disposes_scalar_reuse_before_next_call(monkeypatch):
    calls=observe_formatter(monkeypatch)
    with pytest.raises(subject.YamlError):subject.dumps(['same',float('nan')])
    assert subject.dumps(['same'])=='- same\n' and calls[('same',False)]==2


def test_original_formatter_receives_distinct_key_and_value_flags(monkeypatch):
    original=subject._string;calls=[]
    def marked(text,*,key=False):
        calls.append((text,key));return original(text,key=key)+('_key' if key else '_value')
    monkeypatch.setattr(subject,'_string',marked)
    assert subject.dumps([{'same':'same'}]*3)=='- same_key: same_value\n'*3
    assert calls==[('same',True),('same',False)]
