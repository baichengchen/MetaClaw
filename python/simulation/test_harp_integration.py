"""Source-runtime isolation/admission tests; the worker is mocked here."""
from contextlib import contextmanager
from pathlib import Path
import ast
import json
import subprocess

import pytest
from metaclaw_core.harp_contract import RESULT_SCHEMA
from simulation.modules import harp_integration as integration
from simulation.modules.engine_registry import load_skill_json, resolve_engine_for_skill
from simulation.modules.simulation_outcome import outcome_contract_error


def case():
    return dict(schema='metahz.harp-case/1',id='runtime-test',
        mesh=dict(shape=[3,3,3],spacing_m=[.001]*3,boundary='periodic'),
        dt_s=1e-13,steps=12,sources=[dict(electric_index=0,amplitude=1.)],
        waveform=dict(kind='gaussian',center_s=2e-13,width_s=1e-13),monitor_e_indices=[0])


def test_profile_routes_to_evidence_only_engine():
    profile=load_skill_json('harp_passive')
    assert resolve_engine_for_skill('harp_passive')=='harp_v1'
    assert profile['implemented'] is True and profile['ui_enabled'] is False


@pytest.mark.parametrize('extra', [{'command':['python']},{'project':'C:/private'},
    {'out':'D:/outside'},{'resource_plan':'other'},{'engine':'witwin'}, {'pattern_type':'other'}])
def test_paths_commands_and_foreign_routing_rejected(extra):
    with pytest.raises(ValueError):
        integration.validate_runtime_request('harp_passive',dict(harp_case=case(),**extra))


def test_runtime_limits_are_stricter_than_cli():
    project=case();project['steps']=2049
    with pytest.raises(ValueError,match='2048 steps'):
        integration.validate_runtime_request('harp_passive',dict(harp_case=project))
    project=case();project['physical_scope']='claimed_full_die'
    with pytest.raises(ValueError,match='unsupported fields'):
        integration.validate_runtime_request('harp_passive',dict(harp_case=project))
    project=case();project['initialization']=dict(kind='arrays',e=[[0.]]*81,h=[[0.]]*81)
    with pytest.raises(ValueError,match='separate qualified CLI'):
        integration.validate_runtime_request('harp_passive',dict(harp_case=project))


@pytest.fixture
def owned_worker(tmp_path,monkeypatch):
    monkeypatch.setattr(integration,'JOBS_ROOT',tmp_path/'jobs')
    plan=tmp_path/'resource-plan.yaml';plan.write_text('source admission checked by child')
    monkeypatch.setattr(integration,'RESOURCE_PLAN',plan)
    worker=tmp_path/integration.GENERIC_WORKER_NAME;worker.write_bytes(b'fixture executable')
    monkeypatch.setenv(integration.GENERIC_WORKER_ENV,str(worker))
    launches=[];controls={}
    @contextmanager
    def launch(command,**options):
        launches.append((command,options))
        project=json.loads(Path(command[command.index('--project')+1]).read_text(encoding='utf-8'))
        output=Path(command[command.index('--out')+1]);output.mkdir()
        (output/'fields.npz').write_bytes(b'fixture')
        result=dict(schema=RESULT_SCHEMA,engine='harp_v1',backend_id='harp_v1',
            input_case=project,requested_mode='direct',selected_mode='direct',
            region_mode_map={'bulk':'explicit'},status='completed',
            external_em_imports_disabled=True,fields_artifact=str((output/'fields.npz').resolve()))
        if controls.get('mismatch'):result['input_case']['steps']+=1
        (output/'result.json').write_text(json.dumps(result),encoding='utf-8')
        class Child:
            def wait(self,timeout):
                if controls.get('timeout'):raise subprocess.TimeoutExpired(command,timeout)
                return controls.get('exit_code',0)
        try:yield Child()
        finally:controls['closed']=True
    monkeypatch.setattr(integration,'popen',launch)
    return launches,controls


def test_atomic_owned_worker_returns_bound_native_evidence(owned_worker):
    launches,controls=owned_worker
    backend=integration.HarpEngineBackend()
    response=backend.simulate_skill('harp_passive',{'harp_case':case()},lambda _:None)
    assert response['stage']=='evidence_retained' and response['success'] is False
    assert response['solver_execution_verified'] is True
    assert response['result_semantics_verified'] is False
    assert outcome_contract_error(response) is None
    command,options=launches[0]
    assert command[1:4]==['-B','-m','simulation.modules.harp_resources']
    separator=command.index('--')
    assert command[separator+1]==str(integration.generic_worker_path()) and command[separator+2]=='run'
    assert not any('metaclaw_solvers' in part for part in command)
    assert response['result_path'].endswith('result.json')
    assert options['env']['OPENBLAS_NUM_THREADS']=='1' and controls['closed']
    assert Path(response['evidence_directory'],'dispatch.yaml').is_file()
    second=backend.simulate_skill('harp_passive',{'harp_case':case()},lambda _:None)
    assert second['evidence_directory']!=response['evidence_directory']


@pytest.mark.parametrize('failure', ['mismatch','timeout','exit_code'])
def test_bad_result_failure_and_timeout_fail_closed(owned_worker,failure):
    _,controls=owned_worker;controls[failure]=True
    response=integration.HarpEngineBackend().simulate_skill('harp_passive',{'harp_case':case()},lambda _:None)
    assert response['success'] is False and response['solver_execution_verified'] is False
    assert response['stage'] in ('worker_evidence_rejected','worker_failed')
    assert controls['closed'] and outcome_contract_error(response) is None


def test_missing_rust_worker_fails_closed_without_python_fallback(tmp_path,monkeypatch):
    plan=tmp_path/'resource-plan.yaml';plan.write_text('source admission checked by child')
    monkeypatch.setattr(integration,'RESOURCE_PLAN',plan)
    monkeypatch.setattr(integration,'JOBS_ROOT',tmp_path/'jobs')
    monkeypatch.setenv(integration.GENERIC_WORKER_ENV,str(tmp_path/'absent-worker.exe'))
    monkeypatch.setattr(integration,'popen',lambda *a,**k:pytest.fail('Unexpected launch'))
    result=integration.HarpEngineBackend().simulate_skill('harp_passive',{'harp_case':case()},lambda _:None)
    assert result['stage']=='rust_worker_unavailable' and 'metaclaw-harp-generic-worker' in result['message']
    assert result['solver_execution_verified'] is False and not (tmp_path/'jobs').exists()
    assert outcome_contract_error(result) is None


def test_absent_plan_does_not_create_allocation(tmp_path,monkeypatch):
    monkeypatch.setattr(integration,'RESOURCE_PLAN',tmp_path/'absent')
    monkeypatch.setattr(integration,'popen',lambda *a,**k:pytest.fail('Unexpected launch'))
    result=integration.HarpEngineBackend().simulate_skill('harp_passive',{'harp_case':case()},lambda _:None)
    assert result['stage']=='resource_plan_unavailable'


@pytest.mark.parametrize('layout', ['environment', 'installation', 'suite_bundle'])
def test_generic_worker_finds_installed_suite_without_launching(tmp_path, monkeypatch, layout):
    monkeypatch.delenv(integration.GENERIC_WORKER_ENV, raising=False)
    monkeypatch.delenv('METACLAW_INSTALL_DIR', raising=False)
    suite = tmp_path / 'installation' / 'metaclaw-suite'
    worker = suite / 'bin' / integration.GENERIC_WORKER_NAME
    worker.parent.mkdir(parents=True)
    worker.write_bytes(b'fixture executable')
    monkeypatch.setattr(integration, 'REPOSITORY_ROOT', tmp_path / 'checkout')
    if layout == 'environment':
        monkeypatch.setenv('METACLAW_INSTALL_DIR', str(suite.parent))
    elif layout == 'installation':
        monkeypatch.setattr(integration, 'REPOSITORY_ROOT', suite.parent)
    else:
        monkeypatch.setattr(integration, '__file__',
                            str(suite / 'designer' / 'filter-python' / 'modules' / 'harp_integration.py'))
    assert integration.generic_worker_path() == worker.resolve()
    # An explicit missing worker stays authoritative even when a suite exists.
    monkeypatch.setenv(integration.GENERIC_WORKER_ENV, str(tmp_path / 'missing-worker'))
    with pytest.raises(FileNotFoundError, match='missing-worker'):
        integration.generic_worker_path()


def test_generic_worker_keeps_source_build_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv(integration.GENERIC_WORKER_ENV, raising=False)
    monkeypatch.setattr(integration, 'REPOSITORY_ROOT', tmp_path)
    built = tmp_path / 'tmp' / 'rust-target' / 'release' / integration.GENERIC_WORKER_NAME
    installed = tmp_path / 'metaclaw-suite' / 'bin' / integration.GENERIC_WORKER_NAME
    for worker in (built, installed):
        worker.parent.mkdir(parents=True)
        worker.write_bytes(b'fixture executable')
    monkeypatch.setenv('METACLAW_INSTALL_DIR', str(tmp_path))
    assert integration.generic_worker_path() == built.resolve()


def test_numerical_modules_are_not_imported_by_flask_adapter():
    tree=ast.parse(Path(integration.__file__).read_text())
    imports=[node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
    imports += [alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names]
    assert not any(name and name.startswith(('numpy','scipy','torch','metaclaw_solvers')) for name in imports)
