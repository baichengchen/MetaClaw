"""Typed successful-curved-coax reopen for zero-Analyze coherent loss exports.

All source/physics settings and the original owned native result stay bound.
This is a distinct reference owner; it never admits the rejected network.
"""
from copy import deepcopy
from pathlib import Path
import re
import json
import os
import subprocess
from . import coax_coupling as coax, coax_resume, coax_dual_resources, data_protocol

ACTION = 'reopen_completed_curved_coax_for_coherent_loss_only'
PREFIX = 'hfss/coax-field-loss-reference/'
FILES = ['original.yaml', 'report.yaml', 'preservation.yaml', 'owner.json',
         'host.json', 'handoff.json', 'complete.prof']


def require(ok, message):
    if not ok:
        raise ValueError('HFSS successful coax field-loss reference: '+message)


def selected(simir):
    return simir.get('metadata', {}).get('coax_coupling', {}).get('retained_export', {}).get('action') == ACTION


def helper_capabilities(path):
    result=subprocess.run([str(path),'--describe-json'],capture_output=True,text=True,
        timeout=5,check=False,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt'else 0)
    require(result.returncode==0 and 0<len(result.stdout)<=16384 and not result.stderr.strip(),
            'Rust helper capability preflight failed before native access')
    value=json.loads(result.stdout)
    require(value.get('schema')=='metaclaw.coax-field-loss-helper-capability/1'
        and value.get('implementation')=='single-rust-solver'
        and value.get('request_schema')=='metaclaw.coax-field-loss-reference-request/1'
        and value.get('physical_qualified')is False
        and value.get('operations')==['raw_network','loss_total','roster','initial_sources',
            'resolution_floor','plan','calibrate_native','reduce']
        and value.get('port_plane_voltage_current_gate')==.01
        and value.get('port_plane_quadrature_gate')==.003
        and value.get('port_plane_incident_power_indicator_gate')==.005,
        'Exact source-only Rust operation and calibration contract required')
    return value


def request(simir):
    require(selected(simir), 'Exact typed zero-Analyze action required')
    plan = coax.plan(simir)
    require(plan['accepted'] and plan.get('retained_field_loss_only') is True,
            'Closed unchanged first curved source required')
    return simir['metadata']['coax_coupling']['retained_export']


def validate(simir, values, profile_raw, backend):
    value = request(simir)
    original, report, preservation, owner, host, handoff = [values[k] for k in FILES[:-1]]
    expected = deepcopy(simir)
    expected['metadata']['coax_coupling'].pop('retained_export')
    expected['metadata'].pop('canonical_design')
    actual = deepcopy(original)
    actual['metadata'].pop('canonical_design')
    require(expected == actual and coax.plan(original)['accepted']
        and coax.plan(original)['profile'] == coax.CURVED_PROFILE,
        'Every original geometry/material/source/mesh/setup/output setting must remain unchanged')
    require(report.get('run_id') == value['original_native_run_id']
        and report.get('success') is True and report.get('stage') == 'native_sweep_complete'
        and report.get('construction', {}).get('accepted') is True
        and report.get('construction', {}).get('lowered_simir') == original
        and report.get('native_reopen', {}).get('verified') is True
        and report.get('native_reopen', {}).get('coax_global_curvature', {}).get('verified') is True,
        'Actual completed and freshly reopened curved native source required')
    release = report.get('release_desktop', {})
    require(report.get('native_cleanup', {}).get('cleaned') is True
        and release.get('api_release_returned_true') is True
        and release.get('owned_processes_exit_verified') is True
        and release.get('grpc_listener_closed_verified') is True
        and owner.get('protocol') == 'coax-curved-surface-protocol-02'
        and owner.get('case') == 0 and owner.get('normal_completion') is True
        and owner.get('native_analyze_launches') == 1 and owner.get('stop_reason') is None
        and owner.get('terminal', {}).get('active_pids') == [],
        'Original successful C26 native/API/process/Job closure required')
    require(host.get('native_report') == report
        and all(host.get(k) is True for k in ['success', 'solver_execution_verified',
        'convergence_verified', 'terminal_artifacts_verified', 'process_release_verified'])
        and handoff.get('owned_native_drained') is True
        and handoff.get('normal_API_cleanup_observed') is True
        and handoff.get('original_process_handles_waited') is True
        and handoff.get('owned_Job_empty') is True
        and handoff.get('native_inventory') == [] and handoff.get('P0_accepted') is True,
        'Original actual native completion and accepted host handoff must remain explicit')
    require(preservation.get('analyze_setup_returned_true') is True
        and preservation.get('save_returned_true') is True
        and preservation.get('byte_count', 0) > 0,
        'Actual post-Analyze saved completed project required')
    contract = coax_dual_resources.from_study(original['studies'][0], excitation_count=2)
    from . import quantities
    basis = re.findall(r'^\s*Solution Basis Order:\s*(\S+)\s*$',
        profile_raw.decode('latin-1') if isinstance(profile_raw, bytes) else profile_raw, re.MULTILINE)
    require(len(basis) == 1 and quantities.integer_equal(2, basis[0]),
            'One actual native second-order source profile required')
    profile = backend.assess_fresh_canary_resource_profile(profile_raw,
        expected_project='CanonicalDesign', expected_design='HFSSDesign1',
        expected_setup='coax_full_network', expected_frequency='14.01GHz',
        minimum_adaptive_passes=2, discrete_profile_contract=contract)
    require(profile.get('accepted') is True, 'Original actual complete native resource profile must pass')
    return {'schema': 'metaclaw.coax-retained-source-proof/1', 'accepted': True,
        'kind': 'completed_curved_coherent_loss_reference', 'original_native_run_id': report['run_id'],
        'mesh_level_native_run_id': report['run_id'], 'original_analyze_completion_observed': True,
        'original_profile_resource_replay_accepted': True, 'fresh_solve_performed': False,
        'independent_new_mesh': False, 'original_source_request': original['metadata']['canonical_design'],
        'original_project_path': preservation['project_path'], 'profile_contract': contract,
        'profile': profile, 'original_network_physical_admission': False,
        'scope': 'Coherent saved-field reference only; original network passivity refusal remains.'}


def support(simir):
    if not selected(simir):
        return {}
    from .backend import load_backend
    value = request(simir)
    root = Path(value['source_run_root']).resolve(strict=True)
    fixed = {'original.yaml': root/'bound-runtime/hfss/simir_input.yaml',
        'report.yaml': root/'evidence/hfss-run-report.yaml',
        'preservation.yaml': root/'evidence/post-solve-project-preservation.yaml',
        'owner.json': root.parent.parent/(root.parent.name+'-job.json'),
        'host.json': root.parent/'solve.json',
        'handoff.json': Path(value['host_reconciliation_receipt']).resolve(strict=True),
        'complete.prof': root/'evidence/resource-profiles/coax_full_network.prof'}
    values = {k: data_protocol.loads(p.read_bytes()) for k, p in fixed.items() if k != 'complete.prof'}
    validate(simir, values, fixed['complete.prof'].read_bytes(), load_backend())
    helper = Path(value['rust_helper_executable']).resolve(strict=True)
    require(helper.name == 'coax-field-loss-reference.exe' and helper.is_file()
        and 0 < helper.stat().st_size <= 16*1024*1024 and not helper.is_symlink(),
        'Bound compiled single-solver Rust reference helper required')
    fixed['rust/coax-field-loss-reference.exe'] = helper
    helper_capabilities(helper)  # Before packaging, license checkout or Desktop.
    paths = sorted((root/'project').rglob('*'))
    require(paths and all(not p.is_symlink() and not getattr(p.lstat(), 'st_file_attributes', 0)&0x400
        for p in paths), 'No reparse retained project members')
    files = [p for p in paths if p.is_file()]
    require(1 < len(files) < 10000 and sum(p.stat().st_size for p in files) < 2*2**30
        and [p for p in files if p.suffix == '.aedt'] == [root/'project/CanonicalDesign.aedt']
        and any(p.suffix == '.asol' for p in files)
        and any(p.name == 'fields.evtrs' for p in files)
        and not any(p.name.casefold().endswith('.lock') for p in files),
        'Bounded closed project plus native saved fields/results required')
    fixed.update({'project/'+p.relative_to(root/'project').as_posix(): p for p in files})
    return {PREFIX+k: p for k, p in fixed.items()}


def recover_project(simir, bound_runtime, project_path, backend):
    request(simir)
    def read(k):
        return backend.retained_bound_member(bound_runtime, PREFIX+k)[1]
    values = {k: data_protocol.loads(read(k)) for k in FILES[:-1]}
    proof = validate(simir, values, read('complete.prof'), backend)
    helper,_=backend.retained_bound_member(bound_runtime,PREFIX+'rust/coax-field-loss-reference.exe')
    proof['bound_rust_helper_capabilities']=helper_capabilities(helper)
    target = Path(project_path)
    require(target.name == 'CanonicalDesign.aedt' and not target.exists()
        and target.resolve() != Path(proof['original_project_path']).resolve(),
        'Distinct create-only same-basename owned native project required')
    inventory = []
    for name in bound_runtime['manifest']['files']:
        if not name.startswith(PREFIX+'project/'):
            continue
        relative = Path(name[len(PREFIX+'project/'):])
        require(not relative.is_absolute() and '..' not in relative.parts
            and not relative.name.casefold().endswith('.lock'), 'Closed project member path required')
        _, raw = backend.retained_bound_member(bound_runtime, name)
        destination = target.parent/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(raw)
        inventory.append({'relative_path': relative.as_posix(), 'bytes': len(raw)})
    require(target.is_file() and target.stat().st_size == values['preservation.yaml']['byte_count'],
            'Exact saved completed project copy required')
    return {'accepted': True, 'coax_retained_source_proof': proof,
        'retained_copy_lineage': {'original_native_run_id': proof['original_native_run_id'],
            'original_project_path': proof['original_project_path'], 'owned_copy_path': str(target.resolve()),
            'create_only_copy_observed': True, 'fresh_solve_performed': False,
            'independent_new_mesh': False, 'copy_inventory': inventory}}


def observe_existing(hfss, simir, project_path, built, backend):
    request(simir)
    proof = deepcopy(built['coax_retained_source_proof'])
    observed = coax_resume.observe_existing(hfss, simir, project_path, proof, backend)
    from . import coax_curvature
    observed['coax_global_curvature'] = coax_curvature.verify_saved(
        simir, project_path, phase='saved_before_reopen')
    observed.update(schema='metaclaw.coax-observed-completed-curved-reference/1',
        coax_retained_source_proof=proof, retained_solution_reopened_only=True,
        retained_copy_lineage=built['retained_copy_lineage'])
    return observed
