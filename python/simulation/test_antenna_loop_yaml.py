"""Historical read and emitted-writer fixture; no native imports or execution."""
import ast
import json
from pathlib import Path

import pytest
from metaclaw_core import yaml_io
import antenna_design_loop as loop


def test_original_state_is_readonly_and_invalid_current_is_error(tmp_path):
    folder=tmp_path/'.metaclaw'/'runtime';folder.mkdir(parents=True)
    original=folder/'antenna_design_state.json';raw=json.dumps({'status':'retained','iteration_count':7}).encode();original.write_bytes(raw)
    assert loop.load_latest_antenna_state(tmp_path)['status']=='retained'
    current=folder/'antenna_design_state.yaml';current.write_text('status: good\nstatus: changed\n')
    loaded=loop.load_latest_antenna_state(tmp_path)
    assert loaded['status']=='error' and 'Duplicate' in loaded['message']
    assert original.read_bytes()==raw


def test_emitted_readback_writer_is_standalone_and_exact(tmp_path):
    rendered=ast.parse(loop.render_pyaedt_hfss_script({}))
    # Extract only the trusted canonical codec bootstrap and writer. No PyAEDT import.
    selected=[]
    for node in rendered.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_yaml_namespace' for t in node.targets):selected.append(node)
        elif isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='exec':selected.append(node)
        elif isinstance(node,ast.FunctionDef) and node.name=='write_readback':selected.append(node)
    assert len(selected)==3
    namespace={'Path':Path,'__name__':'readback_fixture'}
    exec(compile(ast.Module(body=selected,type_ignores=[]),'readback-fixture','exec'),namespace)
    value={'case':'fixture: 铜','native_execution':False,'counter':9007199254740993,'result':None}
    path=namespace['write_readback'](tmp_path,value)
    assert path.suffix=='.yaml' and yaml_io.read_yaml(path)==value
    result=loop._extract_hfss_readback('METACLAW_HFSS_READBACK='+str(path))
    assert result['counter']==value['counter'] and result['native_execution'] is False
    assert not list(tmp_path.glob('*.json'))
