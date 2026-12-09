"""Source/schema contracts and inert preparation doubles; never launch native."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from metaclaw_solvers.rfic_inverse import project_pipeline as pipeline
from metaclaw_solvers.rfic_inverse.contract60 import validate_native_inputs
from simulation import canonical_project_pipeline as shared
from simulation.adapters.hfss_adapter import _node_bounds
from simulation.adapters.hfss_construction.material_assignment import rfic60_finite_volume_policy
from simulation.adapters.hfss_construction.quantities import quantities_equal, source_values_equal
from simulation.simir.validate import validate_simir


DEFAULT = {'input_meander_height_um': 30, 'output_meander_height_um': 30,
           'input_line_width_um': 2, 'output_line_width_um': 2}
VARIED = {'input_meander_height_um': 35, 'output_meander_height_um': 25,
          'input_line_width_um': 2.5, 'output_line_width_um': 3}


@pytest.fixture(scope='module')
def packages():
    return [pipeline.preview_tool({'tool': pipeline.TOOL, 'parameters': p}) for p in (DEFAULT, VARIED)]


def test_actual_two_parameter_sets_have_bound_source_geometry_and_no_rf_output(packages):
    first, second = packages
    assert first['canonical']['schema'] == 'metahz.rfic-physical60/1'
    assert first['canonical']['parameters'] != second['canonical']['parameters']
    assert first['geometry_manifest']['objects'] != second['geometry_manifest']['objects']
    for package in packages:
        source, simir, facts = package['canonical'], package['simir'], package['facts']
        assert validate_simir(simir) == [] and package['assessment']['compatible'] is True
        assert len(facts['geometry']['solids']) == len(package['geometry_manifest']['objects']) == 243
        assert facts['source']['compact_device_count'] == len(source['partition']['devices']) == 6
        assert facts['source']['compact_mask_count'] == 2605
        assert facts['source']['finite_contact_count'] == 13 and facts['source']['unresolved_contact_count'] == 3
        assert source_values_equal(package['generation']['parameters'], source['parameters'])
        assert source_values_equal(facts['parameters'], source['parameters'])
        assert package['native_launches'] == package['analyze_calls'] == 0
        assert simir['excitations'] == simir['boundaries'] == []
        assert 'canonical_design' not in simir['metadata']
        assert simir['metadata']['project_file_only'] == pipeline.MARKER
        study, = simir['studies']
        assert study['frequency'] == {'value': 60, 'unit': 'GHz'}
        assert study['solver_hints']['evidence_policy']['max_delta_energy'] == .01
        assert 'max_delta_s' not in study['solver_hints']['evidence_policy']
        assert simir['metadata']['rfic60']['cad_setup_policy'] == pipeline.CAD_SETUP_POLICY
        assert 'sweeps' not in study and study['outputs'] == [pipeline.NATIVE_OUTPUT]
        assert facts['setup_state'] == 'unsolved_cad_only_unexcited'
        assert facts['requested_modes_per_port'] == 0
        with pytest.raises(ValueError, match='unqualified|unresolved'):
            validate_native_inputs(source, purpose='qualification')


def test_rfic_unexcited_policy_reaches_strict_saved_setup_reader(packages, tmp_path):
    from simulation.adapters.hfss_construction import setups
    from simulation.test_hfss_construction_materials_setups import backend as make_backend, FakeHfss, context
    backend, hfss = make_backend.__wrapped__(), FakeHfss()
    from types import SimpleNamespace
    hfss.oboundary = SimpleNamespace(GetExcitations=lambda: [])
    source = packages[0]['simir']
    report = setups.apply(hfss, source, backend, context(source))
    assert hfss.created_setups[0].props['MaxDeltaE'] == .01
    assert 'MaxDeltaS' not in hfss.created_setups[0].props
    def saved(metric='MaxDeltaE', value='1e-2', extra=''):
        return ("$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n"
            "$begin 'Setup1'\nFrequency='60000MHz'\n"+metric+'='+value+'\nMinimumPasses=2\nMinimumConvergedPasses=2\n'
            'MaximumPasses=12\nPercentRefinement=30\nBasisOrder=1\n'+extra+
            "$begin 'Sweeps'\nNextUniqueID=0\n$end 'Sweeps'\n$end 'Setup1'\n$end 'SolveSetups'\n"
            "$end 'AnalysisSetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n").encode()
    path = tmp_path/'rfic.aedt'; path.write_bytes(saved())
    checked = setups.verify_saved_setups(path, report['setups'])
    assert checked['verified'] is True and checked['convergence_verified'] is False
    assert checked['setups'][0]['saved_convergence_properties'] == {'MaxDeltaE': '1e-2'}
    for data in (saved(value='.02'), saved(metric='MaxDeltaS'), saved(extra='MaxDeltaS=.01\n'),
                 saved(value='NaN'), saved(value='1e-999'), saved().replace(b'MaxDeltaE=1e-2\n', b'')):
        path.write_bytes(data)
        with pytest.raises(RuntimeError, match='property mismatch'):
            setups.verify_saved_setups(path, report['setups'])


def test_actual_manifest_geometry_materials_and_guides_are_not_reconstructed_or_guessed(packages):
    package = packages[0]
    simir, geometry = package['simir'], package['facts']['geometry']
    nodes, frames = {n['id']: n for n in simir['nodes']}, {f['id']: f for f in simir['frames']}
    materials = {m['id']: m for m in simir['materials']}
    bindings = rfic60_finite_volume_policy(simir)
    assert set(bindings) == set(nodes)
    for solid, row in zip(geometry['solids'], package['geometry_manifest']['objects']):
        bounds = _node_bounds(nodes[solid['name']], frames, simir)
        assert bounds[0] + bounds[1] == pytest.approx(row['bounds_um'], abs=1e-12)
        assert solid['canonical_object_id'] == row['canonical_object_id']
        assert bindings[solid['name']]['canonical_object_id'] == row['canonical_object_id']
        material = materials[solid['material']]['domains']['em']
        assert material['conductivity']['value'] == row['material']['conductivity_S_m']
        assert material['relative_permittivity']['value'] == row['material']['relative_permittivity']
    finite = [p for p in package['canonical']['ports'] if p['aperture_um'] is not None]
    for guide, port in zip(geometry['contact_guides'], finite):
        assert guide['vertices_um'] == port['aperture_um']
        assert guide['integration_line_um'] == port['integration_line_um']
        assert guide['native_created'] is False and guide['source_reference_only'] is True
        assert guide['name'] not in nodes
    # Native quantities can serialize equivalently without changing source units.
    assert quantities_equal('60GHz', '60000MHz', dimension='frequency', allow_unit_conversion=True)
    assert not quantities_equal('60GHz', '60MHz', dimension='frequency', allow_unit_conversion=True)


@pytest.mark.parametrize('change', [
    ('canonical', lambda p: p['canonical']['numerical_geometry']['conductors'][0].update(thickness_um=.2)),
    ('geometry_manifest', lambda p: p['geometry_manifest']['objects'][0]['bounds_um'].__setitem__(0, 0.)),
    ('simir', lambda p: p['simir']['materials'][0]['domains']['em']['conductivity'].update(value=1e7)),
    ('simir', lambda p: p['simir']['studies'][0]['frequency'].update(value=61)),
    ('facts', lambda p: p['facts']['geometry']['contact_guides'][0]['vertices_um'][0].__setitem__(0, 999)),
    ('adapter_options', lambda p: p['adapter_options'].update(finite_volume_solve_inside=False)),
    ('generation', lambda p: p['generation']['parameters'].update(input_line_width_um=2.5)),
])
def test_source_geometry_material_setup_guide_and_copied_parameter_tampering_refused(packages, change):
    key, mutate = change
    package = deepcopy(packages[0]); mutate(package)
    with pytest.raises(ValueError, match='changed'):
        pipeline.recompile(package)


@pytest.mark.parametrize('bad', [{}, {**DEFAULT, 'path': 'anything'}, {**DEFAULT, 'input_line_width_um': True},
                                {**DEFAULT, 'input_line_width_um': '2um'}, {**DEFAULT, 'input_line_width_um': 2.1},
                                {**DEFAULT, 'input_line_width_um': float('inf')}, {**DEFAULT, 'input_line_width_um': float('nan')}])
def test_closed_numeric_tool_and_fabrication_lattice_refuse_invalid_requests(bad):
    with pytest.raises(ValueError):
        pipeline.preview_tool({'tool': pipeline.TOOL, 'parameters': bad})


def test_bounded_raw_json_preserves_equivalent_literals_and_refuses_numeric_loss(tmp_path):
    path = tmp_path/'request.json'
    request = json.dumps({'tool': pipeline.TOOL, 'parameters': DEFAULT})
    path.write_text(request.replace('30', '3e1'), encoding='utf-8')
    parsed = shared.read_json(path, max_bytes=pipeline.MAX_REQUEST_BYTES)
    assert parsed['parameters'] == DEFAULT
    for literal in ('1e-999', '-1e-999', '1e999', 'NaN', 'Infinity'):
        path.write_text('{"loss":'+literal+'}', encoding='utf-8')
        with pytest.raises(ValueError):
            shared.read_json(path, max_bytes=pipeline.MAX_PACKAGE_BYTES)
    path.write_text('{"loss":0e-999}', encoding='utf-8')
    assert shared.read_json(path) == {'loss': 0}
    path.write_text('{"tool":"a","tool":"b"}', encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate'):
        shared.read_json(path)
    path.write_bytes(b' '*(pipeline.MAX_REQUEST_BYTES+1))
    with pytest.raises(ValueError, match='byte limit'):
        shared.read_json(path, max_bytes=pipeline.MAX_REQUEST_BYTES)


def test_large_trusted_package_does_not_enlarge_model_or_antenna_limits(packages, tmp_path):
    path = tmp_path/'bound.json'
    path.write_text(json.dumps(packages[0], separators=(',', ':'), allow_nan=False), encoding='utf-8')
    assert 1024*1024 < path.stat().st_size < pipeline.MAX_PACKAGE_BYTES
    with pytest.raises(ValueError, match='byte limit'):
        shared.read_json(path)
    assert pipeline.recompile(shared.read_json(path, max_bytes=pipeline.MAX_PACKAGE_BYTES))['facts'] == packages[0]['facts']
    oversized = {'padding': 'x'*pipeline.MAX_PACKAGE_BYTES}
    with pytest.raises(ValueError, match='exceeds8MiB'):
        pipeline.recompile(oversized)


def test_actual_cli_preview_uses_bounded_model_input_and_emits_the_bound_package(monkeypatch, capsys):
    monkeypatch.setattr('sys.stdin', io.StringIO(json.dumps({'tool': pipeline.TOOL, 'parameters': VARIED})))
    assert pipeline.main(['preview']) == 0
    captured = capsys.readouterr()
    assert captured.err == ''
    assert len(captured.out.encode('utf-8')) < pipeline.MAX_PACKAGE_BYTES
    result = json.loads(captured.out)
    assert result['generation']['parameters'] == VARIED
    assert result['canonical']['schema'] == pipeline.SOURCE_SCHEMA
    assert result['native_launches'] == result['analyze_calls'] == 0


def test_explicit_export_reuses_source_owned_recompiler_and_shared_zero_analysis_owner(packages, tmp_path):
    target, native = tmp_path/'IHP_RFIC_Physical60.aedt', tmp_path/'native'
    calls = []
    def stage(simir_path, root, **kwargs):
        calls.append(('stage', json.loads(Path(simir_path).read_text(encoding='utf-8'))))
        Path(root).mkdir()
    def run(root, **kwargs):
        calls.append(('run', kwargs))
        path = Path(root)/'prepared.aedt'
        path.write_text("$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n", encoding='utf-8')
        return {'accepted': True, 'status': 'prepared_saved_reopened', 'analyze_calls': 0,
                'native_reopened': True, 'owned_desktop_released': True, 'project_path': str(path)}
    for call in (lambda: pipeline.export_package(packages[0], target, native),
                 lambda: pipeline.export_package(packages[0], target, native, timeout_seconds=1801, allow_native_prepare=True),
                 lambda: shared.export_package(packages[0], target, native, timeout_seconds=601, allow_native_prepare=True),
                 lambda: shared.export_package(packages[0], target, native, timeout_seconds=1800, timeout_ceiling_seconds=1800, allow_native_prepare=True)):
        with pytest.raises(ValueError): call()
    assert not target.exists() and not native.exists()
    result = pipeline.export_package(packages[0], target, native, allow_native_prepare=True,
        stage_function=stage, run_function=run)
    assert [name for name, _ in calls] == ['stage', 'run']
    assert calls[0][1] == packages[0]['simir']
    assert calls[1][1] == {'timeout_seconds': 1800}
    assert result['canonical_model_id'] == packages[0]['canonical']['candidate_id']
    assert result['generation']['parameters'] == DEFAULT
    assert result['analyze_calls'] == result['mesh_generation_calls'] == 0
    assert result['solve_requested'] is False and result['scientifically_qualified'] is False
    assert target.exists()
    with pytest.raises(ValueError, match='New absolute'):
        pipeline.export_package(packages[0], target, native, allow_native_prepare=True)


@pytest.mark.parametrize('callback_kind', ['other', 'spoofed_metadata', 'partial'])
def test_extended_budget_requires_the_registered_function_object(packages, tmp_path, callback_kind):
    from functools import partial
    def other(_):
        raise AssertionError('An unregistered callback must never execute')
    callback = partial(pipeline.recompile) if callback_kind == 'partial' else other
    if callback_kind == 'spoofed_metadata':
        callback.__module__ = pipeline.__name__
        callback.__name__ = 'recompile'
    with pytest.raises(ValueError, match='trusted RFIC recompiler'):
        shared.export_package(packages[0], tmp_path/'refused.aedt', tmp_path/'refused-native',
            timeout_seconds=1800, timeout_ceiling_seconds=1800, allow_native_prepare=True, recompiler=callback)
    assert list(tmp_path.iterdir()) == []


def test_actual_python_m_export_has_canonical_callback_identity_and_one_inert_dispatch(packages, tmp_path):
    harness = tmp_path/'harness'; harness.mkdir()
    events = tmp_path/'events.jsonl'
    # CPython's normal startup hook injects only the preparation boundary. The
    # child still executes the real `python -m ...project_pipeline export`.
    # No product code or environment-selected production test hook is added.
    (harness/'sitecustomize.py').write_text(r'''
import importlib.abc, json, os, pathlib, sys, types
events=pathlib.Path(os.environ['METACLAW_TEST_CLI_EVENTS'])
def record(value):
    with events.open('a',encoding='utf-8') as stream: stream.write(json.dumps(value)+'\n')
class NoNative(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'ansys','pyaedt','pythonnet','clr','win32com'}:
            record({'event':'native_import_refused','module':fullname})
            raise AssertionError('Native imports are forbidden in this inert CLI regression')
sys.meta_path.insert(0,NoNative())
stub=types.ModuleType('simulation.adapters.hfss_construction.project_preparation_cli')
def stage(simir_path,run_root,**kwargs):
    module=sys.modules['metaclaw_solvers.rfic_inverse.project_pipeline']
    source=json.loads(pathlib.Path(simir_path).read_text(encoding='utf-8'))
    record({'event':'stage','registered_callback_module':module.recompile.__module__,
        'callback_globals_are_registered':module.recompile.__globals__ is vars(module),
        'body_count':len(source['nodes']),'excitations':source['excitations'],'boundaries':source['boundaries']})
    pathlib.Path(run_root).mkdir()
def run_staged(run_root,**kwargs):
    record({'event':'run','timeout_seconds':kwargs['timeout_seconds']})
    path=pathlib.Path(run_root)/'inert.aedt'
    path.write_text("$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n",encoding='utf-8')
    return {'accepted':True,'status':'prepared_saved_reopened','analyze_calls':0,
        'native_reopened':True,'owned_desktop_released':True,'project_path':str(path)}
stub.stage=stage;stub.run_staged=run_staged
sys.modules[stub.__name__]=stub
record({'event':'harness_installed','python_args':sys.orig_argv})
''', encoding='utf-8')
    package_path = tmp_path/'bound.json'
    package_path.write_text(json.dumps(packages[0], separators=(',', ':'), allow_nan=False), encoding='utf-8')
    target, run_root = tmp_path/'IHP_RFIC_Physical60.aedt', tmp_path/'native'
    repo = Path(__file__).resolve().parents[4]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(harness), str(repo/'python'))),
               PYTHONDONTWRITEBYTECODE='1', METACLAW_TEST_CLI_EVENTS=str(events))
    completed = subprocess.run([sys.executable, '-m', pipeline.__name__, 'export', '--input', str(package_path),
        '--output', str(target), '--run-root', str(run_root), '--timeout-seconds', '1800', '--allow-native-prepare'],
        cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    rows = [json.loads(line) for line in events.read_text(encoding='utf-8').splitlines()]
    assert [row['event'] for row in rows] == ['harness_installed', 'stage', 'run']
    assert rows[0]['python_args'][1:3] == ['-m', pipeline.__name__]
    assert rows[1]['registered_callback_module'] == pipeline.__name__
    assert rows[1]['callback_globals_are_registered'] is True
    assert rows[1]['body_count'] == 243 and rows[1]['excitations'] == rows[1]['boundaries'] == []
    assert rows[2]['timeout_seconds'] == 1800
    assert result['accepted'] is True and result['generation']['parameters'] == DEFAULT
    assert result['analyze_calls'] == result['mesh_generation_calls'] == 0
    assert target.is_file() and Path(result['receipt_path']).is_file()
