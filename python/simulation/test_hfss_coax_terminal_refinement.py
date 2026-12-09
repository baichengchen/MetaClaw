"""No-native complete copied/reopened terminal consumer and closed-Q contracts.

The ordinary test uses a typed numerical boundary double. The same consumer
accepts the independent Rust-generated analytic wire fixture and real helper
for a separate full codec replay; neither path is native RF evidence.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import subprocess
import sys
import tempfile
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax, quantities
from simulation.adapters.hfss_construction import coax_field_loss_recovery as old
from simulation.adapters.hfss_construction import coax_terminal_recovery as recovery
from simulation.adapters.hfss_construction import coax_terminal_refinement as run
from simulation.test_hfss_coax_field_loss_recovery import records
from simulation.test_hfss_coax_resume_observation import exercise_full_observation_consumer, native_project_text
from simulation.test_hfss_coax_curvature import native_text
from simulation.test_hfss_coax_saved_fields import native_database
from simulation.adapters.hfss_construction.backend import load_backend


def requalification_receipt():
    proof=dict(measured_w=[.1]*6,predicted_w=[.1]*6,relative_error=[0.]*6,
        exact_zero_consistency_only=[False]*6,relative_limit=.001,native_null_authority=False)
    return dict(schema='metaclaw.closed-coax-loss-reference-requalification/2',accepted=True,
        all_eight_rows_processed=True,new_six_power_relative_gate=.001,added_floor=0,added_slack=0,
        historical_input_unchanged=True,native_analysis_performed=False,physical_qualified=False,
        rows=[dict(frequency_hz=f,replayed=True,new_coherent_gate_accepted=True,
            all_historical_fields_unchanged=True,six_power_consistency=deepcopy(proof))for f in[1e8]+[2e9*k for k in range(1,8)]])


def test_new_requalification_caller_cannot_trust_old_flags_or_global_accepted_only():
    assert recovery.validate_requalification(requalification_receipt())['accepted']
    for mutate in [lambda v:v['rows'][0]['six_power_consistency']['relative_error'].__setitem__(2,.002),
        lambda v:v['rows'][1].pop('six_power_consistency'),lambda v:v['rows'].pop(),
        lambda v:v.update(schema='metaclaw.closed-coax-loss-reference-replay/1'),
        lambda v:v['rows'][2].update(all_historical_fields_unchanged=False)]:
        changed=requalification_receipt();mutate(changed)
        with pytest.raises(ValueError):recovery.validate_requalification(changed)


def test_requalification_dispatch_retains_all_row_refusals_before_temporary_cleanup(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    def child(argv,**options):
        request=json.loads(Path(argv[1]).read_text())
        assert request['operation']['action']=='requalify_closed_reference'
        value=requalification_receipt();value['rows'][0]['six_power_consistency']['relative_error'][0]=.002
        Path(argv[2]).write_text(json.dumps(dict(schema='metaclaw.coax-field-loss-reference-operation/1',
            result=value,physical_qualified=False,native_authority_verified=False)))
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(recovery.subprocess,'run',child)
    with pytest.raises(ValueError,match='retained complete refusal'):
        recovery.replay_fixed_reference('bound-no-native-double',dict(original_native_run_id='original',export_owner_run_id='export'))
    paths=list((tmp_path/'tmp').glob('*-REFUSAL.json'));assert len(paths)==1
    retained=json.loads(paths[0].read_text())
    assert len(retained['result']['result']['rows'])==8
    assert retained['result']['result']['rows'][0]['six_power_consistency']['relative_error'][0]==.002


def terminal_records():
    simir, original, profile = records()
    proof = old.validate(simir, original, profile, load_backend())
    simir['metadata']['coax_coupling']['retained_export'].update(
        action=recovery.ACTION, closed_loss_reference_root='C:/synthetic-closed03/m0')
    simir = coax.canonical_input(simir)
    reference = dict(schema='metaclaw.coax-native-field-loss-reference/1',
        all_eight_frequencies_complete=True, native_analysis_performed=False,
        forbidden_operation_attempts=[], source_restored_before_save={'verified': True},
        original_native_run_id=proof['original_native_run_id'], export_owner_run_id='synthetic-closed03',
        rows=[{'frequency_hz': f} for f in simir['metadata']['coax_coupling']['observation_frequencies_hz']])
    report = dict(run_id='synthetic-closed03', coax_field_loss_reference=reference,
        construction={'coax_retained_source_proof': proof},
        release_desktop=dict(api_release_returned_true=True, owned_processes_exit_verified=True,
            grpc_listener_closed_verified=True), retained_solution_export_verified=True,
        coax_retained_solution_export_only=True,
        native_reopen={'verified': True, 'coax_global_curvature': {'verified': True}})
    values = {recovery.FILES[0]: dict(success=True, process_release_verified=True,
        terminal_artifacts_verified=True, solver_execution_verified=False, native_report=report),
        recovery.FILES[1]: dict(protocol='coax-field-loss-reference-protocol-03', normal_completion=True,
            native_analyze_launches=0, charged_engine_seconds=0, stop_reason=None, terminal={'active_pids': []}),
        recovery.FILES[2]: {k: True for k in ['owned_native_drained', 'normal_API_cleanup_observed',
            'original_process_handles_waited', 'owned_Job_empty', 'P0_accepted', 'native_reference_acquisition_succeeded']},
        recovery.FILES[3]: dict(accepted=True, original_inventory_unchanged=True, lease_release_verified=True)}
    values[recovery.FILES[2]]['native_inventory'] = []
    return simir, original, profile, proof, values


def basis(reference):
    binding = dict(extraction_id=reference['export_owner_run_id'], geometry_id='synthetic-geometry',
        circuit_id='synthetic-circuit', port_names=['P1', 'P2'], reference_ohms=[50., 50.],
        reference_planes=['actual-annular-face:z=0m', 'actual-annular-face:z=0.001m'],
        wave_convention='power-rms:+jwt')
    provenance = dict(native_run_id=reference['export_owner_run_id'], geometry_artifact='synthetic-geometry',
        network_artifact='synthetic.s2p', source_kind='native_output', material_artifact='synthetic-material')
    return dict(schema='metaclaw.coax-field-loss-reference-request/1',
        operation=dict(action='raw_network', binding=binding, provenance=provenance, touchstone_path='synthetic.s2p'))


def test_new_exact_action_and_closed_reference_contract_are_additive():
    simir, _, _, proof, values = terminal_records()
    ref = recovery.validate_closed03(values, proof)
    assert recovery.request(simir)['action'] == recovery.ACTION
    assert coax.plan(simir)['retained_terminal_refinement_only']
    assert recovery.translated(simir)['metadata']['coax_coupling']['retained_export']['action'] == old.ACTION
    assert recovery.validate_source_basis(basis(ref), ref)['binding']['reference_ohms'] == [50., 50.]
    for mutate in [lambda v: v[recovery.FILES[1]].update(native_analyze_launches=1),
        lambda v: v[recovery.FILES[2]].update(owned_Job_empty=False),
        lambda v: v[recovery.FILES[0]]['native_report']['coax_field_loss_reference'].update(rows=[]),
        lambda v: v[recovery.FILES[0]]['native_report']['construction']['coax_retained_source_proof'].update(original_native_run_id='foreign')]:
        changed = deepcopy(values); mutate(changed)
        with pytest.raises(ValueError): recovery.validate_closed03(changed, proof)
    for key, value in [('reference_ohms', [50., 50.0001]), ('reference_planes', ['changed', 'changed']),
                       ('extraction_id', 'foreign'), ('wave_convention', 'peak')]:
        changed = basis(ref); changed['operation']['binding'][key] = value
        with pytest.raises(ValueError): recovery.validate_source_basis(changed, ref)


@pytest.mark.parametrize('name', ['Analyze', 'AnalyzeAll', 'InsertSetup', 'create_setup', 'create_linear_count_sweep', 'mesh', 'modeler'])
def test_terminal_proxy_refuses_native_construction_and_solve(name):
    def forbidden(*a, **k): raise AssertionError('Forbidden native mutator reached')
    proxy = run.TerminalPostprocessOnly(SimpleNamespace(**{name: forbidden}))
    with pytest.raises(ValueError): getattr(proxy, name)
    assert proxy.attempted


@pytest.mark.parametrize('name', ['EnterSurf', 'CalculatorWrite'])
def test_terminal_proxy_cannot_remeasure_loss(name):
    proxy = run.TerminalPostprocessOnly(SimpleNamespace(**{name: lambda *a: pytest.fail('Loss call reached')}), kind='FieldsReporter')
    with pytest.raises(ValueError): getattr(proxy, name)
    assert proxy.attempted


def exercise_terminal_consumer(monkeypatch, wire_fixture=None, rust_executable=None):
    portable = json.loads((Path(__file__).parent/'tests/fixtures/coax-port-plane-wire-fixture.json').read_text())
    fixture = wire_fixture or portable
    assert fixture['native_evidence'] is False
    real_run = subprocess.run
    result = {}
    def consumer(app, unused, project, unused_proof, backend, ids, calls):
        simir, original, profile, proof, values = terminal_records()
        reference = recovery.validate_closed03(values, proof)
        text = native_project_text(recovery.translated(simir), backend, ids)
        settings = native_text().split("$begin 'MeshSettings'", 1)[1].split("$end 'MeshSettings'", 1)[0]
        text = text.replace("$begin 'MeshSetup'", "\n".join(["$begin 'MeshSetup'", "$begin 'MeshSettings'", settings, "$end 'MeshSettings'"]), 1)
        previous = project.read_bytes(); original['preservation.yaml']['byte_count'] = len(text.encode())
        members = {old.PREFIX+k: json.dumps(v).encode() for k, v in original.items()}
        members[old.PREFIX+'complete.prof'] = profile
        members[old.PREFIX+'project/CanonicalDesign.aedt'] = text.encode()
        members.update({recovery.PREFIX+k: json.dumps(v).encode() for k, v in values.items()})
        members[recovery.PREFIX+recovery.BASIS_FILE] = json.dumps(basis(reference)).encode()
        class Backend:
            native_quantities = quantities
            def __getattr__(self, name): return getattr(backend, name)
            def retained_bound_member(self, bound, name):
                if name.endswith('coax-field-loss-reference.exe'): return Path(rust_executable or 'synthetic-helper.exe'), b''
                if name.endswith('closed03-network.s2p'): return network, network.read_bytes()
                return project.parent/name.replace('/', '_'), members[name]
        bound = {'manifest': {'files': list(members)}}
        wrapper = Backend()
        monkeypatch.setattr(old, 'helper_capabilities', lambda path: {'synthetic_no_native_test': True})
        monkeypatch.setattr(recovery, 'helper_capabilities', lambda path: {'synthetic_no_native_test': True})
        monkeypatch.setattr(recovery, 'replay_fixed_reference', lambda *a: requalification_receipt())
        project.unlink()
        built = recovery.recover_project(simir, bound, project, wrapper)
        assert project.read_text() == text and built['retained_copy_lineage']['create_only_copy_observed']
        before = recovery.observe_existing(app, simir, project, built, wrapper)
        after = recovery.observe_existing(app, simir, project, built, wrapper)
        assert before['accepted'] and after['accepted'] and after['terminal_integral_refinement_only']
        assert all(p['readback_verified'] for p in after['port_excitations'])
        assert {'source_power', 'area', 'boundary', 'material_GetData', 'mesh_assignment', 'sweep_roster'} <= set(calls)
        n = app.osolution; old_native = dict(n.__dict__); old_app = dict(app.__dict__)
        state = dict(role='P1_only', powers=['1W', '0W'], phases=['0deg', '0deg'])
        events = []
        n.GetNominalVariation = lambda: ''
        n.GetValidISolutionList = lambda unused: ['coax_full_network:ObservationFields']
        n.HasFields = lambda *a: True
        n.GetSolveRangeInfo = lambda *a: ['unknown diagnostic only']
        n.GetAllSourceMagnitudes = lambda: list(state['powers'])
        n.GetAllSourcePhases = lambda: list(state['phases'])
        n.GetExcitationScaling = lambda *a: ['synthetic scaling', *map(str, a)]
        drives = deepcopy([portable['patterns'][p]['source'] for p in ['P1_only', 'P2_only']])
        for role, phases in [('common', [0., 0.]), ('differential', [0., 180.])]:
            drive = deepcopy(drives[0]); drive.update(role=role, port_powers_w=[.5, .5], port_phases_deg=phases)
            drives.append(drive)
        def edit(assigned, **options):
            assert options == dict(include_port_post_processing=True, max_available_power=None, use_incident_voltage=False)
            powers = [assigned[p+':1'][0] for p in ['P1', 'P2']]
            phases = [assigned[p+':1'][1] for p in ['P1', 'P2']]
            for drive in drives:
                if all(quantities.quantities_equal(str(drive['port_powers_w'][i])+'W', powers[i], dimension='power', allow_unit_conversion=True)
                    and quantities.quantities_equal(str(drive['port_phases_deg'][i])+'deg', phases[i], dimension='angle', allow_unit_conversion=True) for i in range(2)):
                    state.update(role=drive['role'], powers=powers, phases=phases); events.append('source:'+drive['role']); return True
            raise AssertionError('Unexpected source pattern')
        app.edit_sources = edit
        n.CalcStack = lambda *a: None
        n.EnterQty = lambda vector: state.update(vector=vector)
        def op(value):
            if value.startswith('Scalar'): state['axis'] = 'XYZ'.index(value[-1])
            elif value in ['Real', 'Imag']: state['part'] = 're' if value == 'Real' else 'im'
        n.CalcOp = op
        def export(path, points, solution, intrinsics, options):
            roster = fixture['roster']['points_m']
            # A boundary double needs only real files; the separate real-Rust
            # replay supplies all four independently generated complex fields.
            role = state['role'] if wire_fixture else 'P1_only'
            rows = fixture['patterns'][role]['electric_peak' if state['vector']=='E' else 'magnetic_peak']
            lines = ['synthetic SI field fixture; no native evidence']
            for point, row in zip(roster, rows):
                lines.append(' '.join(format(v, '.17g') for v in point+[row[state['axis']][state['part']]]))
            Path(path).write_text('\n'.join(lines)+'\n'); events.append('field')
        n.ExportToFile = export
        n.EnterSurf = lambda *a: pytest.fail('New loss measurement reached')
        n.CalculatorWrite = lambda *a: pytest.fail('New loss measurement reached')
        app.save_project = lambda: events.append('save')
        app.release_desktop = lambda: events.append('release')
        native_database(project)
        network = project.parent/'synthetic.s2p'; network.write_text('synthetic raw network boundary')
        def boundary(argv, **options):
            operation = json.loads(Path(argv[1]).read_text())['operation']; action = operation['action']
            if rust_executable and action in ['roster_counts', 'initial_sources', 'integrate_native_counts']:
                returned = real_run([str(rust_executable), *argv[1:]], **options)
                assert returned.returncode == 0, returned.stderr
                return returned
            if action == 'requalify_closed_reference': value = requalification_receipt()
            elif action == 'roster_counts':
                value = deepcopy(portable['roster']); value['points_m'] = (value['points_m']*10)[:3840]
                value['groups'] = (value['groups']*2)[:16]
            elif action == 'initial_sources': value = {'drives': drives}
            elif action == 'raw_network': value = {'samples': [dict(frequency_hz=f, scattering=fixture['scattering']) for f in simir['metadata']['coax_coupling']['observation_frequencies_hz']]}
            elif action == 'integrate_native_counts':
                assert operation['counts'] == [64,128,256,512] and len(operation['channels']) == 12
                assert all(Path(c['path']).is_file() for c in operation['channels'])
                value = dict(source=operation['source'], counts=operation['counts'], all_level_calibrations_accepted=True, levels=[{'count':c} for c in operation['counts']])
            else: raise AssertionError(action)
            Path(argv[2]).write_text(json.dumps(dict(schema='metaclaw.coax-field-loss-reference-operation/1', physical_qualified=False, native_authority_verified=False, result=value)))
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        monkeypatch.setattr(run.subprocess, 'run', boundary)
        output = project.parent/'terminal-reference'
        try:
            report = run.export_reference(app, simir, after, project, output,
                bound_runtime=bound, backend=wrapper, run_id='synthetic-terminal-owner')
            assert report['all_eight_frequencies_complete'] and len(report['rows']) == 8
            assert all(set(row['patterns']) == set(run.ROLES) for row in report['rows'])
            assert report['fixed_closed_Q_unchanged'] and not report['new_loss_measurement_performed']
            assert not report['native_analysis_performed'] and report['forbidden_operation_attempts'] == []
            assert report['source_restored_before_save']['verified'] and state['powers'] == ['1W','0W']
            assert events.count('field') == 384
            app.save_project(); app.release_desktop()
            assert events[-3:] == ['source:P1_only', 'save', 'release']
            result.update(frequencies=8, patterns=32, vector_files=384, native_launches=0,
                copied_reopened_source_observed=True, normal_restoration_save_cleanup=True,
                real_Rust_field_codec=rust_executable is not None,
                bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
        finally:
            monkeypatch.setattr(run.subprocess, 'run', real_run)
            n.__dict__.clear(); n.__dict__.update(old_native)
            app.__dict__.clear(); app.__dict__.update(old_app); project.write_bytes(previous)
    exercise_full_observation_consumer(consumer)
    return result


def test_full_copied_reopened_source_asol_registry_all_patterns_restore_save_cleanup(monkeypatch):
    result = exercise_terminal_consumer(monkeypatch)
    assert result['patterns'] == 32 and result['native_launches'] == 0


def test_isolated_generated_terminal_preflight_has_no_host_imports():
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    root = Path(__file__).parents[2]/'tmp'; root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='terminal-isolated-', dir=root) as folder:
        path = Path(folder); (path/'runner.py').write_text(render_hfss_pyaedt_script(), encoding='utf-8')
        (path/'source.json').write_text(json.dumps(terminal_records()[0]))
        code = """import importlib.util,json,sys
from pathlib import Path
p=Path.cwd();s=importlib.util.spec_from_file_location('isolated_terminal',p/'runner.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
e=p/'evidence';e.mkdir();r=m.main(['--input',str(p/'source.json'),'--project',str(p/'CanonicalDesign.aedt'),'--preflight','--version','2024.2','--evidence-dir',str(e)])
v=m.native_data.loads((e/'hfss-run-report.yaml').read_bytes());checks={c['name']:c for c in v['checks']}
for n in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[n]['success'],(n,checks[n])
assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
assert r in (0,2);print('isolated terminal preflight PASS; native0')
"""
        value = subprocess.run([sys.executable, '-S', '-c', code], cwd=path,
            env=dict(os.environ, PYTHONPATH=''), capture_output=True, text=True, timeout=60)
        assert value.returncode == 0, value.stdout+'\n'+value.stderr
