"""Exact completed-C26 reopen plus immutable closed03 loss/Q reference.

This is a distinct zero-Analyze terminal-quadrature owner. Original native
resource/source proof remains the existing completed-curved proof; the new
reference action and closed03 export identity are recorded separately.
"""
from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import tempfile
from . import coax_coupling as coax, coax_field_loss_recovery as original, data_protocol
from . import quantities

ACTION = 'reopen_completed_curved_coax_for_terminal_integral_refinement_only'
PREFIX = 'hfss/coax-terminal-refinement/'
FILES = ['closed03-host.json', 'closed03-owner.json', 'closed03-handoff.json', 'closed03-protection.json']
BASIS_FILE = 'closed03-network-request.json'


def require(ok, message):
    if not ok:
        raise ValueError('HFSS terminal-integral reference: '+message)


def selected(simir):
    return simir.get('metadata', {}).get('coax_coupling', {}).get('retained_export', {}).get('action') == ACTION


def request(simir):
    require(selected(simir), 'Exact typed terminal-integral action required')
    p = coax.plan(simir)
    require(p.get('accepted') is True and p.get('retained_terminal_refinement_only') is True,
            'Exact unchanged first curved source and closed03 dataset required')
    return simir['metadata']['coax_coupling']['retained_export']


def translated(simir):
    value = dict(request(simir))
    value.pop('closed_loss_reference_root')
    value['action'] = original.ACTION
    result = deepcopy(simir)
    result['metadata']['coax_coupling']['retained_export'] = value
    return result


def helper_capabilities(path):
    value = original.helper_capabilities(path)
    terminal = value.get('terminal_integral_refinement', {})
    require(terminal.get('schema') == 'metaclaw.coax-terminal-integral-helper/1'
        and terminal.get('operations') == ['roster_counts', 'integrate_native_counts',
            'compare_terminal_refinements', 'replay_closed_reference', 'requalify_closed_reference']
        and terminal.get('levels') == [64, 128, 256, 512]
        and terminal.get('maximum_count') == 512 and terminal.get('maximum_points') == 3840
        and terminal.get('matrix_refinement_gate') == .01 and terminal.get('model_agreement_gate') == .03
        and terminal.get('requires_final_two_pairs') is True
        and terminal.get('legacy_default_counts') == [32, 64] and terminal.get('physical_qualified') is False,
        'Bounded additive Rust four-level capability required before native access')
    return terminal


def validate_requalification(value):
    require(type(value)is dict and value.get('schema')=='metaclaw.closed-coax-loss-reference-requalification/2'
        and value.get('accepted')is True and value.get('all_eight_rows_processed')is True
        and value.get('new_six_power_relative_gate')==.001 and value.get('added_floor')==0
        and value.get('added_slack')==0 and value.get('historical_input_unchanged')is True
        and value.get('native_analysis_performed')is False and value.get('physical_qualified')is False,
        'Mandatory new six-power /2 requalification required')
    rows=value.get('rows')
    require(type(rows)is list and all(type(r)is dict for r in rows)
        and [r.get('frequency_hz')for r in rows]==[1e8]+[2e9*k for k in range(1,8)],
        'All eight exact new requalification rows required')
    for row in rows:
        proof=row.get('six_power_consistency',{})
        require(type(proof)is dict,'Typed coherent proof required')
        require(row.get('new_coherent_gate_accepted')is True and row.get('all_historical_fields_unchanged')is True
            and row.get('replayed')is True and proof.get('relative_limit')==.001
            and proof.get('native_null_authority')is False,
            'Each original row requires its new coherent proof and unchanged historical fields')
        for name in ['measured_w','predicted_w','relative_error']:
            values=proof.get(name)
            require(type(values)is list and len(values)==6 and all(quantities.finite_numeric(v)and v>=0 for v in values),
                'Complete finite six-power proof arrays required')
        require(all(v<=.001 for v in proof['relative_error'])and type(proof.get('exact_zero_consistency_only'))is list
            and len(proof['exact_zero_consistency_only'])==6 and all(type(v)is bool for v in proof['exact_zero_consistency_only']),
            'Unrelaxed new six-power error gate and explicit zero-consistency flags required')
    return value


def validate_closed03(values, source_proof):
    host, owner, handoff, protection = [values[k] for k in FILES]
    report = host.get('native_report', {})
    reference = report.get('coax_field_loss_reference', {})
    old = report.get('construction', {}).get('coax_retained_source_proof', {})
    release = report.get('release_desktop', {})
    require(all(host.get(k) is True for k in ['success', 'process_release_verified', 'terminal_artifacts_verified'])
        and host.get('solver_execution_verified') is False
        and report.get('retained_solution_export_verified') is True
        and report.get('coax_retained_solution_export_only') is True
        and report.get('native_reopen', {}).get('verified') is True
        and report.get('native_reopen', {}).get('coax_global_curvature', {}).get('verified') is True,
        'Completed source-bound closed03 retained export required')
    require(owner.get('protocol') == 'coax-field-loss-reference-protocol-03'
        and owner.get('normal_completion') is True and owner.get('native_analyze_launches') == 0
        and owner.get('charged_engine_seconds') == 0 and owner.get('stop_reason') is None
        and owner.get('terminal', {}).get('active_pids') == []
        and release.get('api_release_returned_true') is True
        and release.get('owned_processes_exit_verified') is True and release.get('grpc_listener_closed_verified') is True
        and all(handoff.get(k) is True for k in ['owned_native_drained', 'normal_API_cleanup_observed',
            'original_process_handles_waited', 'owned_Job_empty', 'P0_accepted', 'native_reference_acquisition_succeeded'])
        and handoff.get('native_inventory') == []
        and all(protection.get(k) is True for k in ['accepted', 'original_inventory_unchanged', 'lease_release_verified']),
        'Closed03 normal API/process/Job/P0/original-source closure required')
    require(old.get('kind') == 'completed_curved_coherent_loss_reference'
        and all(old.get(k) == source_proof.get(k) for k in
            ['original_native_run_id', 'original_project_path', 'original_source_request'])
        and reference.get('schema') == 'metaclaw.coax-native-field-loss-reference/1'
        and reference.get('all_eight_frequencies_complete') is True
        and reference.get('native_analysis_performed') is False
        and reference.get('forbidden_operation_attempts') == []
        and reference.get('source_restored_before_save', {}).get('verified') is True
        and reference.get('export_owner_run_id') == report.get('run_id')
        and reference.get('original_native_run_id') == source_proof.get('original_native_run_id')
        and len(reference.get('rows', [])) == 8,
        'Exact original C26 field solution and complete fixed closed03 loss/Q identities required')
    return reference


def validate_source_basis(value, reference):
    op = value.get('operation', {})
    binding = op.get('binding', {}); provenance = op.get('provenance', {})
    require(value.get('schema') == 'metaclaw.coax-field-loss-reference-request/1'
        and op.get('action') == 'raw_network'
        and binding.get('extraction_id') == reference['export_owner_run_id']
        and provenance.get('native_run_id') == reference['export_owner_run_id']
        and binding.get('geometry_id') == provenance.get('geometry_artifact')
        and op.get('touchstone_path') == provenance.get('network_artifact')
        and provenance.get('source_kind') == 'native_output'
        and binding.get('port_names') == ['P1', 'P2']
        and binding.get('reference_ohms') == [50., 50.]
        and binding.get('reference_planes') == ['actual-annular-face:z=0m', 'actual-annular-face:z=0.001m']
        and binding.get('wave_convention') == 'power-rms:+jwt',
        'Exact original closed03 source-scattering/real-reference binding required')
    return {'binding': binding, 'provenance': provenance}


def replay_fixed_reference(helper, reference):
    scratch = Path.cwd()/'tmp'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-closed-loss-replay-', dir=scratch) as folder:
        root = Path(folder)
        source = root/'request.json'; output = root/'result.json'
        source.write_text(json.dumps({'schema': 'metaclaw.coax-field-loss-reference-request/1',
            'operation': {'action': 'requalify_closed_reference', 'reference': reference}}, allow_nan=False))
        result = subprocess.run([str(helper), str(source), str(output)], capture_output=True, text=True,
            timeout=15, check=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        value={}
        try:
            require(output.is_file()and output.stat().st_size<=1024*1024,'Bounded requalification output required')
            value=json.loads(output.read_text())
            require(type(value)is dict,'Typed Rust requalification envelope required')
            replay=value.get('result',{})
            require(result.returncode==0 and value.get('schema')=='metaclaw.coax-field-loss-reference-operation/1'
                and value.get('physical_qualified')is False and value.get('native_authority_verified')is False,
                'Rust new coherent requalification refused')
            return validate_requalification(replay)
        except (ValueError, OSError)as error:
            retained=scratch/(root.name+'-REFUSAL.json')
            with retained.open('x',encoding='utf-8')as stream:
                json.dump(dict(schema='metaclaw.closed-coax-requalification-refusal/2',result=value,
                    exit_code=result.returncode,stderr=result.stderr[-4096:],stdout=result.stdout[-4096:],
                    original_native_run_id=reference.get('original_native_run_id'),
                    export_owner_run_id=reference.get('export_owner_run_id')),stream,allow_nan=False)
            raise ValueError(str(error)+'; retained complete refusal: '+str(retained))from error


def support(simir):
    if not selected(simir):
        return {}
    from .backend import load_backend
    legacy = translated(simir)
    files = original.support(legacy)
    backend = load_backend()
    values = {k: data_protocol.loads(files[original.PREFIX+k].read_bytes()) for k in original.FILES[:-1]}
    proof = original.validate(legacy, values, files[original.PREFIX+'complete.prof'].read_bytes(), backend)
    root = Path(request(simir)['closed_loss_reference_root']).resolve(strict=True)
    require(root.name == 'm0' and root.is_dir(), 'Exact closed03 case root required')
    fixed = {'closed03-host.json': root/'solve.json',
        'closed03-owner.json': root.parent/'m0-job.json',
        'closed03-handoff.json': root.parent/'FINAL_NATIVE_RESOURCE_HANDOFF.json',
        'closed03-protection.json': root.parent/'m0-original-source-protection.json'}
    require(all(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 32*1024*1024 for p in fixed.values()),
        'Bounded actual closed03 host/owner/handoff/source records required')
    closed = {k: data_protocol.loads(p.read_bytes()) for k, p in fixed.items()}
    reference = validate_closed03(closed, proof)
    basis = root/'native/exports/coax-field-loss-reference/raw-network-request.json'
    require(basis.is_file() and 0 < basis.stat().st_size <= 16384, 'Original raw source-basis request required')
    basis_value = data_protocol.loads(basis.read_bytes())
    validate_source_basis(basis_value, reference)
    network = Path(basis_value['operation']['touchstone_path']).resolve(strict=True)
    require(network.is_file() and network.is_relative_to((root/'native/exports').resolve())
        and not network.is_symlink() and 0 < network.stat().st_size <= 1024*1024,
        'Bounded original closed03 scattering file required')
    fixed[BASIS_FILE] = basis
    fixed['closed03-network.s2p'] = network
    helper = files[original.PREFIX+'rust/coax-field-loss-reference.exe']
    helper_capabilities(helper)
    replay_fixed_reference(helper, reference)  # Before license or Desktop.
    files.update({PREFIX+k: p for k, p in fixed.items()})
    return files


def bound_reference(simir, bound_runtime, backend, source_proof):
    request(simir)
    values = {k: data_protocol.loads(backend.retained_bound_member(bound_runtime, PREFIX+k)[1]) for k in FILES}
    return validate_closed03(values, source_proof)


def recover_project(simir, bound_runtime, project_path, backend):
    built = original.recover_project(translated(simir), bound_runtime, project_path, backend)
    reference = bound_reference(simir, bound_runtime, backend, built['coax_retained_source_proof'])
    helper, _ = backend.retained_bound_member(bound_runtime, original.PREFIX+'rust/coax-field-loss-reference.exe')
    capabilities = helper_capabilities(helper)
    replay = replay_fixed_reference(helper, reference)
    basis = data_protocol.loads(backend.retained_bound_member(bound_runtime, PREFIX+BASIS_FILE)[1])
    built['terminal_integral_refinement_source_basis'] = validate_source_basis(basis, reference)
    built['terminal_integral_refinement_reference'] = {
        'schema': 'metaclaw.closed03-terminal-refinement-binding/1', 'verified': True,
        'action': ACTION, 'original_native_run_id': reference['original_native_run_id'],
        'closed_loss_export_run_id': reference['export_owner_run_id'],
        'all_eight_Q_rows_replayed': replay['all_eight_rows_processed'],
        'fixed_closed_Q_unchanged': True, 'new_six_power_gate_accepted': True,
        'closed_loss_requalification': replay,
        'capabilities': capabilities, 'physical_qualified': False}
    return built


def observe_existing(hfss, simir, project_path, built, backend):
    observed = original.observe_existing(hfss, translated(simir), project_path, built, backend)
    observed['terminal_integral_refinement_reference'] = built['terminal_integral_refinement_reference']
    observed['terminal_integral_refinement_source_basis'] = built['terminal_integral_refinement_source_basis']
    observed['terminal_integral_refinement_only'] = True
    return observed
