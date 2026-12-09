"""Synthetic staging/wire/reader fixtures; no native import or child process."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace
import runpy

import pytest

from simulation.capsule_resonator_hfss import data_protocol as data
from simulation.capsule_resonator_hfss import native_stage

HERE = Path(native_stage.__file__).parent


def function(name, namespace):
    source = (HERE / 'build_aedt.py').read_text(encoding='utf8')
    parsed = ast.parse(source)
    item = next(node for node in parsed.body if isinstance(node,ast.FunctionDef) and node.name==name)
    module = ast.Module(body=[item],type_ignores=[])
    exec(compile(module,'synthetic-build-function','exec'),namespace)
    return namespace[name]


def test_projected_writer_roundtrip_bound_completion_rejects_original(tmp_path):
    receipt = native_stage.stage_native(HERE/'spec_gap_native.py',tmp_path/'stage')
    source = Path(receipt['staged_script']).read_text(encoding='utf8')
    prefix = source.split('# Original experiment body follows;',1)[0]
    scope = {}
    exec(compile(prefix,'projected-fixture-writer','exec'),scope)
    done = tmp_path/'native_done.yaml'
    payload = {'status':'ok','exported':['synthetic.s2p'],'frequency_hz':[58e9,60e9], 's11':[[0.1,-0.2],[0.0,0.5]]}
    scope['capsule_write_record'](str(done),payload)
    assert data.read_native_record(done,receipt['execution_id']) == payload
    with pytest.raises(ValueError):
        data.read_native_record(done,'different-staging')
    with pytest.raises(RuntimeError):
        scope['capsule_write_record'](str(done),payload)
    original = tmp_path/'native_done.json'; original.write_bytes(b'{"status":"ok"}')
    assert data.read_record(original)==payload  # The current sibling is authoritative.
    historical = tmp_path/'historical_done.json'; historical.write_bytes(b'{"status":"ok"}')
    assert data.read_record(historical)=={'status':'ok'}
    with pytest.raises(ValueError):
        data.read_native_record(original,receipt['execution_id'])
    with pytest.raises(FileExistsError):
        native_stage.stage_native(HERE/'spec_gap_native.py',tmp_path/'stage')


def test_staging_constants_are_data_and_invalid_specs_write_nothing(tmp_path):
    specs = [{'name':"quote'\\\u03a9", 'gap_mm':0.1}]
    receipt = native_stage.stage_native(HERE/'aedt_native_build.py',tmp_path/'stage',specs=specs)
    source = Path(receipt['staged_script']).read_text(encoding='utf8').split('# Original experiment body follows;',1)[0]
    scope = {};exec(compile(source,'projected-fixture-constants','exec'),scope)
    assert scope['CAPSULE_SPECS'] == specs
    assert receipt['solver_authorization'] is False
    with pytest.raises(ValueError):
        native_stage.stage_native(HERE/'aedt_native_build.py',tmp_path/'invalid',specs=[{'gap_mm':float('inf')}])
    assert not (tmp_path/'invalid').exists()


def test_owned_progress_retains_steps_and_refuses_previous_or_changed_view(tmp_path):
    path = tmp_path/'summary.yaml'
    data.write_progress(path,[{'step':1,'s11':[0.1,-0.2]}])
    data.write_progress(path,[{'step':1,'s11':[0.1,-0.2]},{'step':2,'s11':[0.2,-0.1]}])
    assert data.read_record(tmp_path/'summary.step-000001.yaml') == [{'step':1,'s11':[0.1,-0.2]}]
    assert len(data.read_record(path))==2
    path.write_text(data.document(['external-change']),encoding='utf8')
    with pytest.raises(ValueError):
        data.write_progress(path,[])
    prior=tmp_path/'prior.yaml';data.write_record(prior,{'original':True})
    with pytest.raises(FileExistsError):
        data.write_progress(prior,[])


def test_actual_build_launcher_selects_staged_script_and_bound_manifest(tmp_path):
    project=tmp_path/'new.aedt'
    def fake_run(command, **kwargs):
        assert 'native-stage' in command[-1]
        stage = data.read_record(Path(command[-1]).parent/'staging.yaml')
        env=kwargs['env'];project.write_bytes(b'synthetic test placeholder, not an AEDT result')
        document={'storage_schema':data.NATIVE_SCHEMA,'encoding':data.ENCODING,'execution_id':stage['execution_id'],'payload':{'project':str(project)}}
        Path(env['METACLAW_CAPSULE_AEDT_MANIFEST']).write_text(data.dumps(document),encoding='utf8')
    namespace={'Path':Path,'argparse':argparse,'Any':object,'data_protocol':data,'runpy':runpy,
               'NATIVE_SCRIPT':HERE/'aedt_native_build.py','MANIFEST_NAME':'capsule_resonators_60ghz_manifest.yaml',
               'ROOT':tmp_path,'os':SimpleNamespace(environ={}), 'find_ansysedt':lambda:Path('synthetic-ansysedt.exe'),
               'subprocess':SimpleNamespace(run=fake_run),'time':SimpleNamespace(time=lambda:1.0,sleep=lambda _:None)}
    function('clean_aedt_output',namespace)
    launch=function('build_project_native',namespace)
    args=argparse.Namespace(output=str(project),tags=['fixture'],fill_epsr=3.0,fill_tand=.05,shell_epsr=3.2,shell_tand=.02,graphical=False,native_wait_sec=0)
    result=launch(args)
    assert result['saved'] is True
    assert Path(result['manifest']).suffix=='.yaml'
    with pytest.raises(FileExistsError):
        launch(args)


def test_embedded_spec_main_consumes_staged_constants_without_parser(tmp_path):
    script = HERE/'aedt_native_fresh_floquet_broadside.py'
    specs = [{'name': 'synthetic only', 'gap_mm': 0.125}]
    receipt = native_stage.stage_native(script, tmp_path/'stage', specs=specs)
    source = Path(receipt['staged_script']).read_text(encoding='utf8')
    namespace = {}
    exec(compile(source.split('# Original experiment body follows;', 1)[0], 'staged-prefix', 'exec'), namespace)
    calls = []
    namespace.update(OUTPUT_DIR=str(tmp_path/'new-output'),
                     ScriptEnv=SimpleNamespace(Initialize=lambda value: calls.append(value)),
                     oDesktop=object(), build_one=lambda desktop, spec: calls.append(spec))
    node = next(n for n in ast.parse(script.read_text(encoding='utf8')).body
                if isinstance(n, ast.FunctionDef) and n.name == 'main')
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'mocked-main', 'exec'), namespace)
    namespace['main']()
    assert calls == ['Ansoft.ElectronicsDesktop', specs[0]]
    assert 'json.loads' not in source and 'METACLAW_NATIVE_SPECS_JSON' not in source


def test_embedded_progress_preserves_steps_and_detects_external_change(tmp_path):
    receipt = native_stage.stage_native(HERE/'aedt_native_side_cavity_notch.py', tmp_path/'stage')
    source = Path(receipt['staged_script']).read_text(encoding='utf8')
    namespace = {}
    exec(compile(source.split('# Original experiment body follows;', 1)[0], 'staged-prefix', 'exec'), namespace)
    with pytest.raises(RuntimeError, match='current YAML'):
        namespace['capsule_write_progress'](str(tmp_path/'invalid.json'), [])
    with pytest.raises(ValueError, match='current YAML'):
        data.write_progress(tmp_path/'invalid.json', [])
    assert not (tmp_path/'invalid.step-000001.yaml').exists()
    path = tmp_path/'progress.yaml'
    namespace['capsule_write_progress'](str(path), [{'s11': [0.1, -0.2]}])
    namespace['capsule_write_progress'](str(path), [{'s11': [0.1, -0.2]}, {'s11': [0.2, -0.1]}])
    assert len(data.read_native_record(path, receipt['execution_id'])) == 2
    assert len(data.read_native_record(tmp_path/'progress.step-000001.yaml', receipt['execution_id'])) == 1
    path.write_bytes(b'external alteration')
    with pytest.raises(RuntimeError, match='changed outside'):
        namespace['capsule_write_progress'](str(path), [])
