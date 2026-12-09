"""Software contracts only; no native solver, model service or browser runs."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import os
import time
import io
import importlib
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from metaclaw_core.canonical_hex import build_metahawk_hex
from simulation.canonical_project_pipeline import TOOL, preview_tool, recompile, export_package, verify_failed_export_cleanup
from simulation.canonical_hfss_periodic import project_periodic_canonical
from simulation.canonical_hfss_projection import validate_canonical_v1, CanonicalHfssProjectionError
from simulation.adapters.hfss_adapter import _floquet_sheet_spec, _floquet_offset, _solver_domain_bounds
from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script


def parameters(**changes):
    return dict(aperture_mm=4.2, wall_mm=.8, thickness_mm=1.3, frequency_ghz=80.,
        sweep_start_ghz=77., sweep_stop_ghz=85., sweep_step_ghz=.1,
        eps_r=3., mu_r=1., conductivity_s_m=10., loss_tangent=0., **changes)


def package():
    return preview_tool({'tool': TOOL, 'parameters': parameters()})


def failed_license_gate(root):
    """Inert source-bound gate fixture; no process or licensing API is called."""
    root.mkdir(parents=True, exist_ok=True)
    (root/'runtime').mkdir(exist_ok=True)
    entrypoint = 'hfss/runner.py'
    records = {
        'package.yaml': {'preparation_only': True, 'native_launched': False,
                         'worker_root': str(root), 'manifest_sha256': 'opaque-input-binding'},
        'runtime/input-manifest.yaml': {'schema': 'metaclaw.hfss_bound_input_manifest/3.0',
            'preparation_only': True, 'entrypoint': entrypoint,
            'files': {entrypoint: 'opaque-runner-binding'}},
        'license.yaml': {'schema': 'metaclaw.hfss_v242_powershell_license_gate/2.0',
            'success': False, 'status': 'failed', 'launch_performed': False,
            'reason': 'arbitrary_admission_refusal',
            'run_binding': {'run_id': root.name, 'input_sha256': 'opaque-input-binding',
                            'runner_sha256': 'opaque-runner-binding'}},
        'license-gate.owned.yaml': {'schema': 'metaclaw.hfss_preparation_owned_dispatch/1',
            'role': 'license-gate', 'pid': 321, 'creation_time': 10.,
            'executable': str(Path(os.sys.executable).resolve()),
            'created_suspended': True, 'assigned_before_resume': True, 'resumed': True,
            'accepted': False, 'returncode': 2, 'cleanup_required': False,
            'started_at': '2026-11-03T14:29:18.284+00:00',
            'finished_at': '2026-11-03T14:29:19.399+00:00',
            'tree_before_close': {'active_processes': 0},
            'job_members_before_close': {'member_pids': [], 'members': []}},
    }
    for name, value in records.items():
        (root/name).write_text(json.dumps(value), encoding='utf-8')
    return records


class CanonicalProjectPipelineTests(unittest.TestCase):
    def test_pre_native_failed_gate_has_explicit_no_desktop_contract(self):
        with tempfile.TemporaryDirectory(prefix='canonical-early-cleanup-') as scratch:
            root = Path(scratch); began = time.time_ns()-1000000
            failed_license_gate(root)
            observed = []
            result = verify_failed_export_cleanup(root, began, 'opaque failure',
                process_gone=lambda *args: observed.append(args) or True)
            self.assertEqual(result['schema'], 'metaclaw.canonical-project-failure/2')
            self.assertEqual(result['failure_phase'], 'pre_native_license_gate')
            self.assertIs(result['cleanup_verified'], True)
            self.assertIs(result['native_dispatch_performed'], False)
            self.assertIs(result['owned_desktop_created'], False)
            self.assertIsNone(result['owned_desktop_released'])
            self.assertEqual(result['native_launches'], 0)
            self.assertEqual(len(observed), 1)
            receipt = json.loads(Path(result['cleanup_receipt_path']).read_text(encoding='utf-8'))
            self.assertEqual(receipt['schema'], 'metaclaw.canonical-project-cleanup/2')
            self.assertEqual(receipt['owned_job_member_pids'], [])
            # Fresh create-only evidence cannot be silently reused or replaced.
            self.assertIsNone(verify_failed_export_cleanup(root, began, 'again', process_gone=lambda *args: True))

    def test_pre_native_gate_proof_refuses_missing_ambiguous_foreign_or_native_evidence(self):
        mutations = [
            ('foreign_run', lambda r, x: x['license.yaml']['run_binding'].update(run_id='other-run')),
            ('foreign_source', lambda r, x: x['license.yaml']['run_binding'].update(input_sha256='other-input')),
            ('foreign_runner', lambda r, x: x['license.yaml']['run_binding'].update(runner_sha256='other-runner')),
            ('not_failed', lambda r, x: x['license.yaml'].update(success=True)),
            ('native_launched', lambda r, x: x['license.yaml'].update(launch_performed=True)),
            ('package_native_launched', lambda r, x: x['package.yaml'].update(native_launched=True)),
            ('unassigned', lambda r, x: x['license-gate.owned.yaml'].update(assigned_before_resume=False)),
            ('wrong_role', lambda r, x: x['license-gate.owned.yaml'].update(role='other-process')),
            ('success_code', lambda r, x: x['license-gate.owned.yaml'].update(returncode=0)),
            ('missing_terminal', lambda r, x: x['license-gate.owned.yaml'].pop('finished_at')),
            ('active_job', lambda r, x: x['license-gate.owned.yaml']['tree_before_close'].update(active_processes=1)),
            ('boolean_job_count', lambda r, x: x['license-gate.owned.yaml']['tree_before_close'].update(active_processes=False)),
            ('job_members', lambda r, x: x['license-gate.owned.yaml']['job_members_before_close'].update(member_pids=[321])),
            ('missing_members', lambda r, x: x['license-gate.owned.yaml'].pop('job_members_before_close')),
            ('cleanup_required', lambda r, x: x['license-gate.owned.yaml'].update(cleanup_required=True)),
            ('nonfinite_identity', lambda r, x: x['license-gate.owned.yaml'].update(creation_time=float('inf'))),
            ('relative_executable', lambda r, x: x['license-gate.owned.yaml'].update(executable='powershell.exe')),
        ]
        for label, mutate in mutations:
            with self.subTest(label=label), tempfile.TemporaryDirectory(prefix='canonical-early-bad-') as scratch:
                root = Path(scratch); began = time.time_ns()-1000000
                records = failed_license_gate(root); mutate(root, records)
                for name, value in records.items():
                    (root/name).write_text(json.dumps(value), encoding='utf-8')
                self.assertIsNone(verify_failed_export_cleanup(root, began, 'failure', process_gone=lambda *args: True))
                self.assertFalse((root/'canonical-cleanup.json').exists())
        for marker in ['preparation-dispatch.stdout.log', 'preparation-dispatch.owned.yaml',
                       'lease.yaml', 'native-report.yaml', 'supervisor-report.yaml',
                       'prepare-only-trace.yaml', 'worker.stdout.log']:
            with self.subTest(marker=marker), tempfile.TemporaryDirectory(prefix='canonical-native-marker-') as scratch:
                root = Path(scratch); began = time.time_ns()-1000000; failed_license_gate(root)
                (root/marker).write_text('{}', encoding='utf-8')
                self.assertIsNone(verify_failed_export_cleanup(root, began, 'failure', process_gone=lambda *args: True))
        for broken in ['missing', 'stale', 'malformed', 'live', 'unknown']:
            with self.subTest(proof=broken), tempfile.TemporaryDirectory(prefix='canonical-early-invalid-') as scratch:
                root = Path(scratch); began = time.time_ns()-1000000; failed_license_gate(root)
                path = root/'license-gate.owned.yaml'
                if broken == 'missing': path.unlink()
                elif broken == 'stale': os.utime(path, ns=(1,1))
                elif broken == 'malformed': path.write_text('not: [valid', encoding='utf-8')
                observer = lambda *args: False if broken == 'live' else (None if broken == 'unknown' else True)
                self.assertIsNone(verify_failed_export_cleanup(root, began, 'failure', process_gone=observer))

    def test_pre_native_process_observation_preserves_live_and_unobservable_owners(self):
        from simulation.canonical_project_pipeline import _recorded_process_gone
        import psutil
        with patch.object(psutil, 'Process', return_value=SimpleNamespace(create_time=lambda: 10.)):
            self.assertFalse(_recorded_process_gone(321, 10., 'gate.exe'))
        with patch.object(psutil, 'Process', return_value=SimpleNamespace(create_time=lambda: 11.)):
            self.assertTrue(_recorded_process_gone(321, 10., 'gate.exe'))  # New owner is preserved.
        with patch.object(psutil, 'Process', side_effect=psutil.NoSuchProcess(321)):
            self.assertTrue(_recorded_process_gone(321, 10., 'gate.exe'))
        with patch.object(psutil, 'Process', side_effect=psutil.AccessDenied(321)):
            self.assertFalse(_recorded_process_gone(321, 10., 'gate.exe'))

    def test_all_four_canonical_clis_share_pre_native_failure_proof(self):
        shared = importlib.import_module('simulation.canonical_project_pipeline')
        modules = ['simulation.canonical_project_pipeline',
                   'metaclaw_solvers.rfic_inverse.project_pipeline',
                   'metaclaw_solvers.rfic_array_em.project_pipeline',
                   'simulation.retained_triband_project']
        for name in modules:
            module = importlib.import_module(name)
            for drained in [True, False]:
                with self.subTest(module=name, drained=drained), tempfile.TemporaryDirectory(prefix='canonical-cli-early-') as scratch:
                    parent = Path(scratch); root = parent/'run'; incoming = parent/'input.json'
                    incoming.write_text('{}', encoding='utf-8')
                    def denied(*args, **kwargs):
                        records = failed_license_gate(root)
                        if not drained:
                            records['license-gate.owned.yaml']['tree_before_close']['active_processes'] = 1
                            (root/'license-gate.owned.yaml').write_text(json.dumps(records['license-gate.owned.yaml']), encoding='utf-8')
                        raise RuntimeError('Unrelated diagnostic text; classification is evidence-based')
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with patch.object(module, 'export_package', side_effect=denied), \
                         patch.object(shared, '_recorded_process_gone', return_value=True), \
                         redirect_stdout(stdout), redirect_stderr(stderr):
                        code = module.main(['export', '--input', str(incoming), '--output', str(parent/'new.aedt'),
                                            '--run-root', str(root), '--allow-native-prepare'])
                    self.assertEqual(code, 2)
                    if drained:
                        failure = json.loads(stdout.getvalue())
                        self.assertEqual(failure['schema'], 'metaclaw.canonical-project-failure/2')
                        self.assertEqual(failure['run_root'], str(root))
                        self.assertFalse(failure['owned_desktop_created'])
                        self.assertIsNone(failure['owned_desktop_released'])
                        self.assertEqual(stderr.getvalue(), '')
                    else:
                        self.assertEqual(stdout.getvalue(), '')
                        self.assertFalse((root/'canonical-cleanup.json').exists())
                        self.assertIn('Unrelated diagnostic', stderr.getvalue())

    def test_native_parameter_decimal_normalization_keeps_units_and_references_strict(self):
        namespace = {'__name__': '__canonical_parameter_test__', '__file__': __file__}
        exec(compile(render_hfss_pyaedt_script(), '<generated-hfss-helper>', 'exec'), namespace)
        match = namespace['parameter_expression_matches']
        self.assertTrue(match('5.029999999999999mm', '5.03mm'))
        self.assertFalse(match('AirHeight', 'AirHeight'))  # Independent parameters are closed literals.
        for actual in ['5.03cm', 'OtherHeight', 'AirHeight+0mm', '5.03000001mm']:
            self.assertFalse(match('5.029999999999999mm', actual))
        self.assertFalse(match('AirHeight', 'OtherHeight'))
        parameter = {'id': 'height', 'name': 'Height', 'dimension': 'length', 'unit': 'mm',
                     'value': 5.029999999999999, 'backend_names': {'hfss': 'mc_p_air_height_mm'}}
        class Variables:
            variables = {'mc_p_air_height_mm': SimpleNamespace(numeric_value=5.03, units='mm')}
            def set_variable(self, **kwargs): return True
        class App:
            variable_manager = Variables()
            oproject = SimpleNamespace(GetName=lambda:'Project')
            odesign = SimpleNamespace(GetName=lambda:'Model')
            def __getitem__(self, name): return '5.03mm'
        result = namespace['create_design_parameters'](App(), {'parameters': [parameter]})
        self.assertTrue(result['verified'])
        self.assertEqual(result['readbacks'][0]['exact_expression_readback'], '5.03mm')
        self.assertTrue(result['readbacks'][0]['native_decimal_canonicalization'])

    def test_failed_export_cleanup_requires_fresh_complete_terminal_identity_proof(self):
        with tempfile.TemporaryDirectory(prefix='canonical-cleanup-') as scratch:
            root = Path(scratch); began = time.time_ns()-1000000
            lease = {'pid': 101, 'creation_time': 10., 'executable': 'native.exe',
                     'runner_pid': 102, 'runner_creation_time': 20.}
            identity = {'pid': 101, 'created': 10., 'exe': 'native.exe'}
            native = {'schema': 'metaclaw.construction-pyaedt-save-reopen/3.0',
                      'status': 'completed', 'phase': 'finished', 'release': True,
                      'run_id': root.name, 'lease': lease}
            supervisor = {'schema': 'metaclaw.construction-supervisor/2.0', 'status': 'finished',
                          'finished_utc': '2026-11-03T00:51:53.990+00:00',
                          'client_pid': 102, 'client_creation_time': 20., 'native_identities': [identity]}
            dispatch = {'pid': 103, 'creation_time': 30., 'executable': 'python.exe',
                        'finished_at': '2026-11-03T00:51:53.990+00:00', 'assigned_before_resume': True,
                        'tree_before_close': {'active_processes': 0}}
            values = {'native-report.yaml': native, 'supervisor-report.yaml': supervisor,
                      'lease.yaml': lease, 'preparation-dispatch.owned.yaml': dispatch}
            def write():
                for name, value in values.items():
                    (root/name).write_text(json.dumps(value), encoding='utf-8')
            write()
            for broken in ['live_pid', 'release_false', 'unfinished', 'stale', 'identity_mismatch', 'unknown_terminal', 'forced_stop']:
                native['release'] = broken != 'release_false'
                native['status'] = 'unknown' if broken == 'unknown_terminal' else ('supervisor_stopped' if broken == 'forced_stop' else 'completed')
                supervisor['reason'] = 'timeout' if broken == 'forced_stop' else 'client_exited_with_nonzero_status'
                supervisor['status'] = 'starting' if broken == 'unfinished' else 'finished'
                supervisor['client_creation_time'] = 99. if broken == 'identity_mismatch' else 20.
                write()
                if broken == 'stale': os.utime(root/'native-report.yaml', ns=(1,1))
                observation = lambda *args: broken != 'live_pid'
                self.assertIsNone(verify_failed_export_cleanup(root, began, 'failure', process_gone=observation))
                self.assertFalse((root/'canonical-cleanup.json').exists())
            native['release'] = True; native['status'] = 'completed'; supervisor['status'] = 'finished'; supervisor['client_creation_time'] = 20.
            supervisor['reason'] = 'client_exited_with_nonzero_status'; write()
            clean = verify_failed_export_cleanup(root, began, 'native construction failed', process_gone=lambda *args: True)
            self.assertEqual(clean['schema'], 'metaclaw.canonical-project-failure/1')
            self.assertTrue(clean['cleanup_verified'])
            self.assertTrue(Path(clean['cleanup_receipt_path']).is_file())
            # Actual failed-construction terminal convention: nonzero client,
            # normal native release, drained Job and independently absent PIDs.
            # Reset only this test's own create-only receipt for the second case.
            Path(clean['cleanup_receipt_path']).unlink()
            native['status'] = 'supervisor_stopped'; write()
            clean = verify_failed_export_cleanup(root, began, 'model construction failed', process_gone=lambda *args: True)
            self.assertTrue(clean['cleanup_verified'])
            retained = json.loads(Path(clean['cleanup_receipt_path']).read_text(encoding='utf-8'))
            self.assertEqual(retained['native_terminal_status'], 'supervisor_stopped')
            self.assertEqual(retained['supervisor_reason'], 'client_exited_with_nonzero_status')

    def test_varied_dimensions_materials_and_setup_share_one_canonical_record(self):
        first = package()
        p = parameters(); p.update(aperture_mm=2.9, wall_mm=.6, thickness_mm=1.7,
            eps_r=4.1, conductivity_s_m=7.3, frequency_ghz=79.)
        second = preview_tool({'tool': TOOL, 'parameters': p})
        self.assertNotEqual(first['canonical'], second['canonical'])
        self.assertNotEqual(first['facts']['geometry'], second['facts']['geometry'])
        self.assertEqual(second['facts']['geometry']['hole_flat_to_flat_mm'], 2.9)
        self.assertEqual(second['facts']['geometry']['screen_polygons'][0]['z_mm'], [0., 1.7])
        self.assertEqual(second['facts']['material']['eps_r_real'], 4.1)
        self.assertEqual(second['simir']['studies'][0]['frequency']['value'], 79.)
        self.assertTrue(second['generation']['preview_derived_from_canonical'])
        self.assertEqual(second['native_launches'], 0)

    def test_derived_preview_and_native_input_tampering_refuse(self):
        for field in ['canonical', 'simir', 'facts', 'adapter_options']:
            x = package(); x[field] = {}
            with self.assertRaisesRegex(ValueError, 'changed'):
                recompile(x)

    def test_shared_projector_accepts_unrelated_geometry_and_domain_ids(self):
        x = package(); m = deepcopy(x['canonical'])
        domain = next(g for g in m['geometry'] if g['id'] == 'AirDomain')
        domain['id'] = 'Exterior'
        body = {'id': 'UnrelatedBody', 'kind': 'primitive', 'definition': {'primitive': 'box', 'size': [2, 3, 1], 'unit': 'mm'}, 'materialId': 'CondPLA'}
        m['id'] = 'IndependentBoxCase'; m['geometry'] = [domain, body]
        for selection in m['selections']:
            selection['ownerGeometryIds'] = ['Exterior']
        for study in m['studies']:
            study['geometryIds'] = ['UnrelatedBody', 'Exterior']
        result = project_periodic_canonical(m, x['adapter_options'])
        self.assertEqual({n['id'] for n in result['simir']['nodes']}, {'UnrelatedBody', 'Exterior'})
        self.assertEqual(result['simir']['studies'][0]['solver_hints']['hfss_domain_node'], 'Exterior')
        self.assertTrue(result['assessment']['compatible'])

    def test_domain_face_selections_and_material_tampering_refuse(self):
        for change in ['axis', 'owner', 'phase', 'tensor']:
            x = package(); m = x['canonical']
            if change == 'axis': m['selections'][0]['selector']['axis'] = 'y'
            elif change == 'owner': m['selections'][0]['ownerGeometryIds'] = ['HexWall']
            elif change == 'phase': m['boundaries'][0]['phaseShift']['value'] = 20
            else:
                mat = next(mat for mat in m['materials'] if mat['id'] == 'CondPLA')
                mat['electromagnetic']['relativePermittivity'] = {'representation': 'tensor', 'value': [[3, 0, 0], [0, 3, 0], [0, 0, 3]], 'unit': '1'}
            with self.assertRaises(ValueError): project_periodic_canonical(m, x['adapter_options'])

    def test_zero_offset_uses_declared_domain_and_old_undeclared_zero_rejects(self):
        x = package(); s = x['simir']; bounds = _solver_domain_bounds(s)
        top = next(e for e in s['excitations'] if e['waveform']['location'] == 'top')
        self.assertEqual(_floquet_offset(top, s), 0)
        self.assertEqual(_floquet_sheet_spec(top, s)['origin'][2], 15)
        self.assertEqual(bounds[0][2], -15)
        del s['studies'][0]['solver_hints']['hfss_domain_node']
        self.assertIsNone(_floquet_offset(top, s))

    def test_generated_helper_agrees_with_preflight_selected_domain_faces(self):
        s = package()['simir']; source = render_hfss_pyaedt_script()
        namespace = {'__name__': '__canonical_helper_test__', '__file__': __file__}
        exec(compile(source, '<generated-hfss-helper>', 'exec'), namespace)
        frames = {f['id']: f for f in s['frames']}
        for port in s['excitations']:
            self.assertEqual(namespace['floquet_sheet_spec'](port, s, frames, 'mm'), _floquet_sheet_spec(port, s))
        self.assertIsNone(namespace['solver_domain_bounds']({**s, 'studies': [{'solver_hints': {'hfss_domain_node': []}}]}, frames, 'mm'))

    def test_native_boundary_route_reuses_declared_domain_and_rejects_wrong_extents(self):
        from simulation.adapters.hfss_construction.boundaries import apply
        s = package()['simir']; a, b = _solver_domain_bounds(s); bounds = a+b
        domain = SimpleNamespace(name='AirDomain', bounding_box=bounds)
        hfss = SimpleNamespace(modeler={'AirDomain': domain})
        class Backend:
            def __getattr__(self, name):
                if name == 'create_solver_domain':
                    return lambda *args: (_ for _ in ()).throw(AssertionError('Duplicate air region'))
                return lambda *args: []
            def assignment_names(self, obj): return [obj.name]
            def solver_domain_padding(self, *args): return None
        context = {'frames': {f['id']: f for f in s['frames']}, 'length_unit': 'mm',
            'objects': {'AirDomain': domain}, 'phase': lambda name: nullcontext(),
            'measured_geometry': {'model_units': 'mm', 'objects': [
                {'name': 'AirDomain', 'node_id': 'AirDomain', 'bounds': bounds},
                {'name': 'HexWall', 'node_id': 'HexWall', 'bounds': [-1, -1, 0, 1, 1, 1.3]}]}}
        result = apply(hfss, s, Backend(), context)
        self.assertIs(context['domain'], domain)
        self.assertEqual(result['solver_domain']['reused_declared_node'], 'AirDomain')
        domain.bounding_box = [-1, -1, -1, 1, 1, 1]
        with self.assertRaisesRegex(RuntimeError, 'exactly enclose'):
            apply(hfss, s, Backend(), context)

    def test_missing_selection_owner_and_duplicate_selection_ids_refuse(self):
        x = build_metahawk_hex()
        x['selections'][0]['ownerGeometryIds'] = ['Missing']
        with self.assertRaises(CanonicalHfssProjectionError): validate_canonical_v1(x, capability_checks=False)
        x = build_metahawk_hex(); x['selections'][1]['id'] = x['selections'][0]['id']
        with self.assertRaises(CanonicalHfssProjectionError): validate_canonical_v1(x, capability_checks=False)

    def test_export_refuses_without_explicit_native_authorization_before_dispatch(self):
        with tempfile.TemporaryDirectory(prefix='canonical-export-') as scratch:
            root = Path(scratch)
            def never(*args, **kwargs): raise AssertionError('Unexpected native dispatch')
            with self.assertRaisesRegex(ValueError, 'explicit'):
                export_package(package(), root/'model.aedt', root/'native', stage_function=never, run_function=never)

    def test_export_requires_complete_native_receipt_and_publishes_create_only(self):
        with tempfile.TemporaryDirectory(prefix='canonical-export-') as scratch:
            root = Path(scratch); native = root/'prepared.aedt'
            native.write_text("$begin 'AnsoftProject'\n$begin 'HFSSModel'\nName='Model'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n", encoding='utf-8')
            events = []
            def stage(source, run_root, **kw):
                events.append('stage'); self.assertEqual(json.loads(source.read_text())['schema']['name'], 'metaclaw.simir')
            def run(run_root, **kw):
                events.append('run')
                return {'accepted': True, 'status': 'prepared_saved_reopened', 'analyze_calls': 0,
                        'native_reopened': True, 'owned_desktop_released': True, 'project_path': str(native)}
            target = root/'delivered.aedt'
            receipt = export_package(package(), target, root/'native', allow_native_prepare=True, stage_function=stage, run_function=run)
            self.assertEqual(events, ['stage', 'run']); self.assertEqual(target.read_bytes(), native.read_bytes())
            self.assertEqual(receipt['analyze_calls'], 0)
            with self.assertRaisesRegex(ValueError, 'New absolute'):
                export_package(package(), target, root/'native2', allow_native_prepare=True, stage_function=stage, run_function=run)


if __name__ == '__main__': unittest.main()
