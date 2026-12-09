"""Postsolve orchestration with real canonical parsers and fake native APIs."""
import copy
import hashlib
from simulation.adapters.hfss_construction import data_protocol as native_data
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from simulation.adapters.hfss_construction import field_export_session as session
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.test_hfss_construction_field_exports import NativeHfss, bound, request
from simulation import test_hfss_adapter as resource_fixtures


def saved_project():
    return b"""$begin 'AnsoftProject'
$begin 'HFSSModel'
Name='Model'
$begin 'BoundarySetup'
$begin 'Boundaries'
$begin 'port1'
ID=1
BoundType='Lumped Port'
$end 'port1'
$begin 'port2'
ID=2
BoundType='Lumped Port'
$end 'port2'
$end 'Boundaries'
$end 'BoundarySetup'
$begin 'Solutions'
FieldType='NoIncidentWave'
IncludePortPostProcessing=true
UsePerElementArrayPower=true
UseSpecifiedIncidentPower=false
SourceEntry(ID=1, Index=0, Terminal=false, Terminated=false, Magnitude='0.5W', Phase='30deg')
SourceEntry(ID=2, Index=0, Terminal=false, Terminated=false, Magnitude='0.25W', Phase='-10deg')
$begin 'Contexts'
NextUniqueID=1
$end 'Contexts'
$end 'Solutions'
$end 'HFSSModel'
$end 'AnsoftProject'
"""


@pytest.fixture
def case(tmp_path):
    backend = load_backend()
    source = {"units": {"length": "mm"}, "frames": [], "nodes": [],
        "excitations": [{"id": "port1", "kind": "lumped_port"}, {"id": "port2", "kind": "lumped_port"}],
        "studies": [{"id": "Setup1", "kind": "fem_frequency_domain", "frequency": {"value": 8, "unit": "GHz"},
            "solver_hints": {"evidence_policy": {"max_delta_s": .02, "minimum_passes": 2,
                "minimum_converged_passes": 2, "maximum_passes": 12, "basis_order": 1, "percent_refinement": 30,
                "current_adapter_applies_setup_policy": True}}}]}
    req = request(source, band=False)
    runtime = tmp_path / 'bound-runtime'; hfss_dir = runtime / 'hfss'; hfss_dir.mkdir(parents=True)
    for name, payload in [('runner.py', b'# fake test runner; never executed'),
                          ('simir_input.yaml', session._canonical(source)), ('field-request.yaml', session._canonical(req))]:
        (hfss_dir / name).write_bytes(payload)
    manifest = {'schema': 'metaclaw.hfss_bound_input_manifest/3.0', 'entrypoint': 'hfss/runner.py', 'python_import_root':'hfss',
                'files': {'hfss/' + p.name: bound(p)['sha256'] for p in hfss_dir.iterdir()}}
    manifest_path = runtime / 'bound-input-manifest.yaml'
    manifest_path.write_text(native_data.dumps(manifest, sort_keys=True) + '\n')
    manifest_canonical_sha = backend.canonical_json_sha256(manifest)
    assert manifest_canonical_sha != bound(manifest_path)['sha256']
    binding = {'run_id': 'test-fields', 'runtime_manifest_file': bound(manifest_path),
        'runner_file': bound(hfss_dir / 'runner.py'), 'source_file': bound(hfss_dir / 'simir_input.yaml'),
        'request_file': bound(hfss_dir / 'field-request.yaml')}
    project = tmp_path / 'model.aedt'; project.write_bytes(saved_project())
    result = tmp_path / 'solution.asol'; result.write_bytes(b'fake result artifact; not a solved model')
    profile_path = tmp_path / 'Setup1.prof'
    profile_path.write_text(resource_fixtures.HfssAdapterTest.canary_resource_profile_text(project='model', design='Model', setup='Setup1',
        frequency='8GHz', matrix_cores=(4, 4, 4)))
    profile = backend.assess_fresh_canary_resource_profile(profile_path.read_bytes(), expected_project='model',
        expected_design='Model', expected_setup='Setup1', expected_frequency='8GHz', minimum_adaptive_passes=2)
    assert profile['accepted']
    profile.update(path=str(profile_path), bound_input_manifest_sha256=manifest_canonical_sha,
                   runner_sha256=binding['runner_file']['sha256'])
    policy = backend.setup_evidence_policy_spec(source['studies'][0])
    setup = SimpleNamespace(name='Setup1', get_profile=lambda: {'Setup1': SimpleNamespace(status='Normal Completion',
        num_adaptive_passes=3, adaptive_pass=SimpleNamespace(steps={'2': SimpleNamespace(delta_s_max=.01), '3': SimpleNamespace(delta_s_max=.009)}))})
    convergence = backend.strict_convergence_evidence(setup, policy, [])
    assert convergence['accepted']
    selection = {'schema': backend.DSO_SELECTION_SCHEMA, 'encoding':native_data.ENCODING, 'accepted': True, 'transaction_id': 'test-tx',
        'selected_config_name': 'selected', 'selected_config_readback': 'selected', 'previous_active_config': 'original'}
    restore = {'schema': backend.DSO_RESTORE_SCHEMA, 'encoding':native_data.ENCODING, 'accepted': True, 'transaction_id': 'test-tx',
        'expected_restored_config': 'original', 'restored_config_readback': 'original', 'final_config_readback': 'original'}
    evidence_dir = tmp_path / 'evidence'; evidence_dir.mkdir()
    tx = tmp_path / 'transactions/test-tx'; tx.mkdir(parents=True)
    journal = {'transaction_id': 'test-tx', 'transaction_root': str(tx), 'host_terminal_required_after_release': True}
    for role, value in [('selection', selection), ('restore', restore)]:
        p = evidence_dir / ('hpc-config-' + role + '.yaml'); p.write_text(native_data.dumps(value))
        journal[role] = value; journal[role + '_artifact'] = bound(p)
    common = {'input_manifest_sha256': manifest_canonical_sha, 'runner_sha256': binding['runner_file']['sha256']}
    lease = {'schema': backend.CONTAINED_RUNNER_LEASE_SCHEMA, 'run_id': binding['run_id'], **common}
    lease_path = evidence_dir / 'contained-runner-lease.yaml'; lease_path.write_text(native_data.dumps(lease))
    intent = {'schema': backend.DSO_INTENT_SCHEMA, 'encoding':native_data.ENCODING, 'transaction_id': 'test-tx', 'attempt_root': str(tmp_path),
        'selected_config_name': 'selected', 'previous_config_name': 'original', **common}
    intent_path = tx / 'intent.yaml'; intent_path.write_text(native_data.dumps(intent))
    armed = {'schema': backend.DSO_ARMED_SCHEMA, 'encoding':native_data.ENCODING, 'transaction_id': 'test-tx', 'intent_sha256': bound(intent_path)['sha256'],
        'process_lease_relative_path': 'evidence/contained-runner-lease.yaml', 'process_lease_sha256': bound(lease_path)['sha256'], **common}
    armed_path = tx / 'armed.yaml'; armed_path.write_text(native_data.dumps(armed))
    for role, value, p in [('intent', intent, intent_path), ('armed', armed, armed_path)]:
        journal[role] = value; journal[role + '_artifact'] = {k:v for k,v in bound(p).items() if k != 'size'}
    resources = {'schema': 'metaclaw.hfss_resource_solve/1.0', 'accepted': True, 'analyze_setup_returned_true': True,
        'analyze_setup_arguments': {'name': 'Setup1', 'cores': 4, 'tasks': 1, 'gpus': None, 'use_auto_settings': False, 'blocking': True},
        'profile': profile, 'dso_journal': journal}
    native = NativeHfss(tmp_path); native.powers = {'port1': '.5W', 'port2': '.25W'}
    native.phases = ['30deg', '-10deg']; native.post_processing = True
    args = dict(path=tmp_path / 'solve-snapshot.yaml', run_binding=binding, project_file=bound(project),
                result_artifacts=[bound(result)], convergence=convergence, resource_solve=resources,
                analyze_setup_returned_true=True, backend=backend)
    return SimpleNamespace(root=tmp_path, source=source, request=req, backend=backend, args=args, native=native)


def snapshot(case):
    return session.write_solve_snapshot(case.source, case.request, **case.args)


def run(case):
    evidence = snapshot(case)
    return session.export_unit_basis_session(case.native, case.source, case.request, output_root=case.root / 'export-session',
                                            solve_evidence=evidence, backend=case.backend)


def test_real_parsers_export_two_bases_and_restore_nontrivial_baseline(case):
    before = copy.deepcopy((case.source, case.request))
    report = run(case)
    assert report['status'] == 'exports_verified_baseline_restored' and len(report['labels']) == 24
    assert {r['source_id'] for r in report['labels']} == {'port1', 'port2'}
    assert {r['channel'] for r in report['labels']} == set(case.backend.HFSS_COMPLEX_VECTOR_FIELD_CHANNELS)
    assert [r['field_unit'] for r in report['labels']].count('V/m') == 12
    assert len(case.native.edit_calls) == 3  # two bases, then the original .5/.25 W, 30/-10 degree state
    assert case.native.powers == {'port1': '.5W', 'port2': '.25W'} and case.native.phases == ['30deg', '-10deg']
    assert case.native.post_processing is True and report['restoration']['verified']
    assert report['bound_solve_files_unchanged'] and not report['training_admitted'] and not report['native_lifecycle_authenticated']
    assert not report['global_incident_power_native_getter_available'] and not report['project_saved']
    assert (case.source, case.request) == before
    assert (case.root / 'export-session/pre-export-solved.aedt').read_bytes() == saved_project()


def test_canonical_manifest_identity_is_separate_from_raw_file_binding(case):
    binding=case.args['run_binding']
    manifest_path=Path(binding['runtime_manifest_file']['path'])
    canonical=case.backend.canonical_json_sha256(native_data.loads(manifest_path.read_bytes()))
    value=session._run_binding(binding,case.source,case.request)
    assert value['bound_input_manifest_sha256']==canonical
    assert value['runtime_manifest_file']['sha256']==bound(manifest_path)['sha256']!=canonical
    snapshot(case)
    assert native_data.loads(Path(case.args['path']).read_bytes())['run_binding']['bound_input_manifest_sha256']==canonical


def test_raw_manifest_digest_cannot_substitute_for_resource_runtime_identity(case):
    case.args['resource_solve']['profile']['bound_input_manifest_sha256']=case.args['run_binding']['runtime_manifest_file']['sha256']
    with pytest.raises((ValueError, RuntimeError)): snapshot(case)


def test_equivalent_manifest_reserialization_still_requires_new_raw_file_binding(case):
    manifest_path=Path(case.args['run_binding']['runtime_manifest_file']['path'])
    value=native_data.loads(manifest_path.read_bytes())
    manifest_path.write_text(native_data.dumps(value,sort_keys=False))
    with pytest.raises(RuntimeError, match='file hash or size differs'): snapshot(case)


def test_native_integer_flags_survive_export_and_baseline_restoration(case):
    # v242's documented getter returns integers even though the setter takes bool.
    case.native.osolution.GetIncludePortPostProcessing = lambda: int(case.native.post_processing)
    report = run(case)
    assert len(report['labels']) == 24 and report['restoration']['verified']
    assert report['baseline_native']['include_port_post_processing'] is True
    before = report['baseline_native']['port_post_processing_readback']
    after = report['restoration']['native_after']['port_post_processing_readback']
    assert before == after
    assert before['raw_python_type'] == 'int' and type(before['raw_value']) is int
    assert before['raw_value'] == 1 and before['value'] is True
    assert len(case.native.edit_calls) == 3 and case.native.post_processing is True
    assert not report['training_admitted'] and not report['native_lifecycle_authenticated']


@pytest.mark.parametrize('raw', [None, '0', 'false', 0.0, 1.0, -1, 2])
def test_unsupported_native_flag_blocks_session_before_source_edits(case, raw):
    case.native.osolution.GetIncludePortPostProcessing = lambda: raw
    with pytest.raises(RuntimeError):
        run(case)
    assert case.native.edit_calls == []
    assert not (case.root / 'export-session').exists()


@pytest.mark.parametrize('fault', ['analyze_false', 'analyze_one', 'resource_false', 'resource_return_false', 'profile_false',
    'profile_sha', 'profile_native_cores', 'restore_false', 'restore_value', 'restore_file', 'convergence_false',
    'convergence_threshold', 'convergence_history', 'convergence_streak', 'convergence_fresh_errors', 'convergence_count',
    'source_binding', 'runner_binding', 'request_binding', 'result_missing', 'result_duplicate'])
def test_snapshot_rejects_missing_changed_or_forged_evidence(case, fault):
    a = case.args
    if fault == 'analyze_false': a['analyze_setup_returned_true'] = False
    if fault == 'analyze_one': a['analyze_setup_returned_true'] = 1
    if fault == 'resource_false': a['resource_solve']['accepted'] = False
    if fault == 'resource_return_false': a['resource_solve']['analyze_setup_returned_true'] = False
    if fault == 'profile_false': a['resource_solve']['profile']['accepted'] = False
    if fault == 'profile_sha': a['resource_solve']['profile']['sha256'] = '0' * 64
    if fault == 'profile_native_cores':
        p = Path(a['resource_solve']['profile']['path']); p.write_text(p.read_text().replace('Cores: 4', 'Cores: 2'))
        a['resource_solve']['profile'].update(sha256=bound(p)['sha256'], byte_count=p.stat().st_size)
    if fault == 'restore_false': a['resource_solve']['dso_journal']['restore']['accepted'] = False
    if fault == 'restore_value': a['resource_solve']['dso_journal']['restore']['final_config_readback'] = 'wrong'
    if fault == 'restore_file': Path(a['resource_solve']['dso_journal']['restore_artifact']['path']).write_bytes(b'{}')
    if fault == 'convergence_false': a['convergence']['accepted'] = False
    if fault == 'convergence_threshold': a['convergence']['criterion'] = .5
    if fault == 'convergence_history': a['convergence']['delta_s_values'] = [.2, .2]
    if fault == 'convergence_streak': a['convergence']['terminal_passing_streak'] = 99
    if fault == 'convergence_fresh_errors': a['convergence']['fresh_errors'] = ['solver failed']
    if fault == 'convergence_count': a['convergence']['adaptive_passes'] = 99
    if fault == 'source_binding': Path(a['run_binding']['source_file']['path']).write_bytes(b'{}')
    if fault == 'runner_binding': a['run_binding']['runner_file']['sha256'] = '0' * 64
    if fault == 'request_binding': case.request['project_name'] = 'other'
    if fault == 'result_missing': a['result_artifacts'] = []
    if fault == 'result_duplicate': a['result_artifacts'] *= 2
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        snapshot(case)
    assert not (case.root / 'solve-snapshot.yaml').exists() and case.native.edit_calls == []


def test_snapshot_create_only_and_bound_files_rechecked(case):
    evidence = snapshot(case)
    with pytest.raises(ValueError): snapshot(case)
    Path(case.args['resource_solve']['profile']['path']).write_bytes(b'drift')
    with pytest.raises((RuntimeError, ValueError)):
        session.export_unit_basis_session(case.native, case.source, case.request, output_root=case.root / 'out',
                                         solve_evidence=evidence, backend=case.backend)
    assert not (case.root / 'out').exists() and not case.native.edit_calls


@pytest.mark.parametrize('fault', ['system_power', 'field_type', 'extra_global', 'wrong_design', 'missing_port', 'negative_power'])
def test_saved_baseline_limits_are_explicit(case, fault):
    raw = saved_project()
    if fault == 'system_power': raw = raw.replace(b'UseSpecifiedIncidentPower=false', b'UseSpecifiedIncidentPower=true')
    if fault == 'field_type': raw = raw.replace(b'NoIncidentWave', b'IncidentFields')
    if fault == 'extra_global': raw = raw.replace(b'FieldType=', b'UnsupportedFlag=true\nFieldType=')
    if fault == 'wrong_design': raw = raw.replace(b"Name='Model'", b"Name='Other'")
    if fault == 'missing_port': raw = raw.replace(b'ID=2, Index=0', b'ID=3, Index=0')
    if fault == 'negative_power': raw = raw.replace(b"Magnitude='0.5W'", b"Magnitude='-0.5W'")
    with pytest.raises((ValueError, RuntimeError)):
        session.saved_source_state(raw, design_name='Model', native_port_names=case.request['native_port_names'])


def test_restores_baseline_after_actual_export_failure(case):
    case.native.fields.nonfinite = True
    with pytest.raises(session.FieldSessionFailure) as caught: run(case)
    report = caught.value.report
    assert report['restoration']['verified'] and report['failures'][0]['stage'] == 'export'
    assert report['partial_export_report']['status'] == 'failed_partial_evidence_retained'
    assert case.native.powers == {'port1': '.5W', 'port2': '.25W'} and case.native.post_processing is True
    assert (case.root / 'export-session/session-report.yaml').exists()


def test_keeps_export_and_restore_failure_causes(case):
    case.native.fields.nonfinite = True
    edit = case.native.edit_sources
    def fail_restore(assignment, **kwargs):
        if kwargs['include_port_post_processing'] is True: raise RuntimeError('restore transport failure')
        return edit(assignment, **kwargs)
    case.native.edit_sources = fail_restore
    with pytest.raises(session.FieldSessionFailure) as caught: run(case)
    assert [r['stage'] for r in caught.value.report['failures']] == ['export', 'restoration']
    assert caught.value.report['restoration']['verified'] is False


def test_successful_export_but_wrong_restore_readback_fails(case):
    edit = case.native.edit_sources
    def wrong_restore(assignment, **kwargs):
        result = edit(assignment, **kwargs)
        if kwargs['include_port_post_processing'] is True: case.native.powers['port1'] = '7W'
        return result
    case.native.edit_sources = wrong_restore
    with pytest.raises(session.FieldSessionFailure) as caught: run(case)
    assert [r['stage'] for r in caught.value.report['failures']] == ['restoration']


def test_native_baseline_must_match_saved_checkpoint_before_any_edit(case):
    case.native.powers['port1'] = '7W'
    with pytest.raises(ValueError, match='baseline differs'): run(case)
    assert not case.native.edit_calls and not (case.root / 'export-session').exists()


@pytest.mark.parametrize('fault', ['missing_case', 'wrong_source', 'wrong_frequency', 'duplicate_channel', 'duplicate_file', 'missing_file'])
def test_complete_label_mapping_rejects_mutated_bundle(case, fault):
    report = run(case); bundle = copy.deepcopy(report['exports']); plan = bundle['plan']
    if fault == 'missing_case': bundle['cases'].pop()
    if fault == 'wrong_source': bundle['cases'][0]['source_id'] = 'port2'
    if fault == 'wrong_frequency': bundle['cases'][0]['frequency_hz'] = 9e9
    if fault == 'duplicate_channel': bundle['cases'][0]['files'][0]['channel'] = 'Ex_imag'
    if fault == 'duplicate_file': bundle['cases'][1]['files'][0].update({k: bundle['cases'][0]['files'][0][k] for k in ('path','sha256','size')})
    if fault == 'missing_file': Path(bundle['cases'][0]['files'][0]['path']).unlink()
    with pytest.raises((ValueError, RuntimeError, OSError)):
        session.label_mapping(bundle, plan, root=case.root / 'export-session/fields', backend=case.backend)


@pytest.mark.parametrize('fault', ['intent_runtime', 'armed_runner', 'arm_intent', 'lease_run', 'lease_runtime',
    'lease_runner', 'lease_path', 'selection_other_attempt', 'restore_other_attempt', 'selected_name', 'transaction_root'])
def test_dso_observations_cannot_be_reused_from_another_run(case, fault):
    journal = case.args['resource_solve']['dso_journal']
    if fault == 'intent_runtime': journal['intent']['input_manifest_sha256'] = '0' * 64
    if fault == 'armed_runner': journal['armed']['runner_sha256'] = '0' * 64
    if fault == 'arm_intent': journal['armed']['intent_sha256'] = '0' * 64
    if fault == 'lease_path': journal['armed']['process_lease_relative_path'] = '../other.yaml'
    if fault == 'selected_name': journal['selection']['selected_config_readback'] = 'unrelated'
    if fault == 'transaction_root': journal['transaction_root'] = str(case.root)
    if fault.startswith('lease_') and fault != 'lease_path':
        path = case.root / 'evidence/contained-runner-lease.yaml'; value = native_data.loads(path.read_text())
        key = {'lease_run': 'run_id', 'lease_runtime': 'input_manifest_sha256', 'lease_runner': 'runner_sha256'}[fault]
        value[key] = 'wrong'; path.write_text(native_data.dumps(value)); journal['armed']['process_lease_sha256'] = bound(path)['sha256']
    for role in ('intent', 'armed', 'selection', 'restore'):
        path = Path(journal[role + '_artifact']['path']); path.write_text(native_data.dumps(journal[role]))
        journal[role + '_artifact'] = bound(path)
    if fault.endswith('_other_attempt'):
        role = fault.split('_')[0]; path = case.root / ('unrelated-' + role + '.yaml')
        path.write_text(native_data.dumps(journal[role])); journal[role + '_artifact'] = bound(path)
    with pytest.raises((ValueError, RuntimeError), match='DSO'):
        snapshot(case)


@pytest.mark.parametrize('destination', ['snapshot', 'session'])
def test_outputs_cannot_modify_immutable_runtime(case, destination):
    runtime = Path(case.args['run_binding']['runtime_manifest_file']['path']).parent
    if destination == 'snapshot':
        case.args['path'] = runtime / 'new-snapshot.yaml'
        with pytest.raises(ValueError, match='immutable'): snapshot(case)
        assert not case.args['path'].exists()
    else:
        evidence = snapshot(case)
        with pytest.raises(ValueError, match='immutable'):
            session.export_unit_basis_session(case.native, case.source, case.request, output_root=runtime / 'export',
                solve_evidence=evidence, backend=case.backend)
        assert not (runtime / 'export').exists() and not case.native.edit_calls


@pytest.mark.parametrize('fault', ['file_count', 'sample_count', 'grid', 'unit', 'quantity', 'component', 'finite', 'field_unit', 'phase'])
def test_label_semantic_metadata_must_reproduce_actual_raw_parser(case, fault):
    report = run(case); bundle = copy.deepcopy(report['exports']); semantics = bundle['cases'][0]['semantic_validation']
    if fault == 'file_count': semantics['expected_file_count'] = 11
    if fault == 'sample_count': semantics['files'][0]['point_count'] -= 1
    if fault == 'grid': semantics['grid']['start_m'][0] += 1
    if fault == 'unit': semantics['grid']['coordinate_unit'] = 'mm'
    if fault == 'quantity': semantics['files'][0]['quantity_name'] = 'another_Ex_real'
    if fault == 'component': semantics['files'][0]['channel'] = 'Hx_real'
    if fault == 'finite': semantics['files'][0]['all_values_finite'] = False
    if fault == 'field_unit': bundle['electric_field_unit'] = 'A/m'
    if fault == 'phase': bundle['phase_sign_or_conjugation_applied'] = True
    with pytest.raises((ValueError, RuntimeError)):
        session.label_mapping(bundle, bundle['plan'], root=case.root / 'export-session/fields', backend=case.backend)


@pytest.mark.parametrize('restore_failure', [False, True])
def test_cancellation_is_retained_after_restore_then_propagated(case, monkeypatch, restore_failure):
    def interrupted(*args, **kwargs):
        case.native.powers = {'port1': '1W', 'port2': '0W'}
        raise KeyboardInterrupt('cancelled by caller')
    monkeypatch.setattr(session.field_exports, 'export_unit_basis_fields', interrupted)
    if restore_failure:
        def restore(*args, **kwargs): raise RuntimeError('restore unavailable')
        case.native.edit_sources = restore
    with pytest.raises(KeyboardInterrupt) as caught: run(case)
    report = caught.value.field_session_report
    assert report['interrupted'] and report['failures'][0]['type'] == 'KeyboardInterrupt'
    assert report['restoration']['verified'] is not restore_failure
    assert len(report['failures']) == (2 if restore_failure else 1)
    saved = native_data.loads((case.root / 'export-session/session-report.yaml').read_text())
    assert saved == report


def test_malformed_current_source_values_do_not_prevent_baseline_restore(case, monkeypatch):
    def failed_export(*args, **kwargs):
        case.native.powers['port1'] = 'nanW'
        raise RuntimeError('bad current native source state')
    monkeypatch.setattr(session.field_exports, 'export_unit_basis_fields', failed_export)
    with pytest.raises(session.FieldSessionFailure) as caught: run(case)
    assert caught.value.report['restoration']['verified']
    assert case.native.powers == {'port1': '.5W', 'port2': '.25W'}
    assert [r['stage'] for r in caught.value.report['failures']] == ['export']


def test_actual_retained_microstrip_saved_baseline_and_rebound_request():
    fixture = Path(__file__).parent / 'fixtures/retained-field-pilot-v2.zip'
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == '638a8e7fafb5e9a6ce84af529dbe659ee14adcea0e6de275b43122e2dd2dedf6'
    with zipfile.ZipFile(fixture) as archive:
        raw = archive.read('workspace/model.aedt')
        source = native_data.loads(archive.read('simir_input.json'))
        req = native_data.loads(archive.read('request.json'))
    assert hashlib.sha256(raw).hexdigest() == '64f85c80ff82865732eb9767e31a4d487ed6e1859b44eb1b710431f95ac883eb'
    saved = session.saved_source_state(raw, design_name='Model', native_port_names=req['native_port_names'])
    assert [saved['sources'][name]['power_w'] for name in ('port1', 'port2')] == [1.0, 0.0]
    assert all(row['phase_deg'] == 0.0 for row in saved['sources'].values())
    assert not saved['include_port_post_processing'] and not saved['specify_system_power']
    assert not saved['global_incident_power_native_getter_available']
    plan = session.field_exports.plan_exports(source, req, backend=load_backend(), allow_legacy_request=True)
    assert plan['snapshot_count'] == 2 and plan['scalar_file_count'] == 24
    assert plan['field_spec']['grid_samples'] == [17, 17, 9]
    assert req['source_simir_sha256'] == '0c798186341e518d612bc7646472168c68534908d487ddc82b9dedadf40d5c6b'
