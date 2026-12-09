"""Canonical design tools and explicit unsolved native AEDT materialization.

Preview/compile never launch or write files. Export delegates all licensing,
ownership, save/reopen, analysis fencing and cleanup to the existing shared
project-preparation command. It never constructs a second native controller.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

from .canonical_hfss_periodic import OPTIONS_SCHEMA, project_periodic_canonical
from .canonical_hfss_patch import OPTIONS_SCHEMA as PATCH_OPTIONS_SCHEMA, default_options as patch_options, project_patch_canonical
from .adapters.hfss_construction.quantities import parse_quantity, source_values_equal

TOOL = 'metahawk.create_design'
PATCH_TOOL = 'patch.create_design'
TOOL_FIELDS = {'aperture_mm', 'wall_mm', 'thickness_mm', 'frequency_ghz',
               'sweep_start_ghz', 'sweep_stop_ghz', 'sweep_step_ghz',
               'eps_r', 'mu_r', 'conductivity_s_m', 'loss_tangent'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path=None, *, max_bytes=1024*1024):
    require(type(max_bytes) is int and 1 <= max_bytes <= 8*1024*1024, 'JSON read bound must be within8MiB')
    if path:
        with Path(path).open('rb') as stream:
            raw = stream.read(max_bytes+1)
        require(len(raw) <= max_bytes, 'Canonical JSON exceeds its byte limit')
        text = raw.decode('utf-8')
    else:
        text = sys.stdin.read(max_bytes+1)
    require(len(text.encode('utf-8')) <= max_bytes, 'Canonical JSON exceeds its byte limit')
    def bad_number(_):
        raise ValueError('Nonfinite JSON numbers are forbidden')
    def finite_number(token):
        parsed = parse_quantity(token, dimension='dimensionless')
        require(parsed is not None, 'JSON numeric literal overflows or underflows finite representation')
        return parsed[0]
    def finite_integer(token):
        finite_number(token)
        return int(token)
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, 'Duplicate JSON key')
            value[key] = item
        return value
    return json.loads(text, parse_constant=bad_number, parse_float=finite_number,
                      parse_int=finite_integer, object_pairs_hook=unique)


def preview_tool(request):
    require(isinstance(request, dict) and set(request) == {'tool', 'parameters'} and request['tool'] in (TOOL, PATCH_TOOL),
            'One registered design tool and its parameters are required')
    p = request['parameters']
    if request['tool'] == PATCH_TOOL:
        from metaclaw_core.canonical_patch import DEFAULTS, build_rectangular_patch, describe_rectangular_patch
        require(isinstance(p, dict) and set(p) == set(DEFAULTS), 'Complete closed14numeric patch parameters required')
        canonical = build_rectangular_patch(p)
        options = patch_options()
        projected = project_patch_canonical(canonical, options)
        return {'canonical': canonical, 'adapter_options': options, 'simir': projected['simir'],
            'assessment': projected['assessment'], 'facts': describe_rectangular_patch(canonical),
            'limitations': projected['limitations'],
            'generation': {'kind': 'canonical', 'canonical_schema': 'metaclaw.canonical_simulation/1.0',
                'tool': PATCH_TOOL, 'parameters': dict(p), 'geometry_nodes': len(canonical['geometry']),
                'preview_derived_from_canonical': True}, 'native_launches': 0, 'analyze_calls': 0}
    require(isinstance(p, dict) and set(p) == TOOL_FIELDS, 'Complete closed numeric design parameters required')
    require(all(type(v) in (int, float) and math.isfinite(v) for v in p.values()), 'Finite numeric design parameters required')
    from metaclaw_core.canonical_hex import build_metahawk_hex, describe_metahawk_hex
    source = {**p, 'adaptive_frequency_ghz': p['frequency_ghz']}
    del source['frequency_ghz']
    canonical = build_metahawk_hex(source)
    facts = describe_metahawk_hex(canonical)
    # These are declared HFSS choices, separate from canonical physical fields.
    options = {'schema': OPTIONS_SCHEMA, 'adaptive_study_id': 'AdaptiveStudy',
        'sweep_study_id': 'SweepStudy', 'setup_name': 'Setup1', 'sweep_name': 'Sweep',
        'renormalize': False, 'reference_planes_z_mm': {'FloquetTop': p['thickness_mm'], 'FloquetBottom': 0.},
        'numerics': {'max_delta_s': .01, 'minimum_passes': 2, 'minimum_converged_passes': 2,
                     'maximum_passes': 12, 'percent_refinement': 30, 'basis_order': 1}}
    projected = project_periodic_canonical(canonical, options)
    return {'canonical': canonical, 'adapter_options': options, 'simir': projected['simir'],
        'assessment': projected['assessment'], 'facts': facts, 'limitations': projected['limitations'],
        'generation': {'kind': 'canonical', 'canonical_schema': 'metaclaw.canonical_simulation/1.0',
            'tool': TOOL, 'parameters': dict(p), 'geometry_nodes': len(canonical['geometry']),
            'preview_derived_from_canonical': True}, 'native_launches': 0, 'analyze_calls': 0}


def recompile(package):
    """Rebuild the retained package; never trust a preview's derived geometry."""
    require(isinstance(package, dict), 'Bound canonical package required')
    generation = package.get('generation')
    if isinstance(generation, dict):
        expected = preview_tool({'tool': generation.get('tool'), 'parameters': generation.get('parameters')})
    else:
        expected = compile_canonical(package.get('canonical'), package.get('adapter_options'))
    for key, value in expected.items():
        require(key in package and source_values_equal(value, package[key]), 'Bound canonical package changed: '+key)
    return expected


def compile_canonical(canonical, options):
    if isinstance(options, dict) and options.get('schema') == PATCH_OPTIONS_SCHEMA:
        return project_patch_canonical(canonical, options)
    return project_periodic_canonical(canonical, options)


def export_package(package, output, run_root, *, timeout_seconds=600, allow_native_prepare=False,
                   repository=None, stage_function=None, run_function=None, recompiler=None,
                   timeout_ceiling_seconds=600):
    require(allow_native_prepare is True, 'Native construction requires explicit --allow-native-prepare')
    require(type(timeout_ceiling_seconds) is int and 1 <= timeout_ceiling_seconds <= 1800,
            'Native preparation ceiling exceeds1800seconds')
    if timeout_ceiling_seconds > 600:
        # The solver-owned caller imports its own registered module before this
        # seam. Compare the actual function/global namespace, not writable name
        # metadata, without introducing a simulation -> solver import.
        registered = sys.modules.get('metaclaw_solvers.rfic_inverse.project_pipeline')
        require(registered is not None and recompiler is getattr(registered, 'recompile', None)
                and getattr(recompiler, '__globals__', None) is vars(registered),
                'Extended native budget is reserved for the trusted RFIC recompiler')
    require(type(timeout_seconds) is int and 1 <= timeout_seconds <= timeout_ceiling_seconds,
            'Native preparation budget exceeds its explicit ceiling')
    target, root = Path(output), Path(run_root)
    require(target.is_absolute() and target.suffix.lower() == '.aedt' and not target.exists(),
            'New absolute AEDT output required')
    receipt_path = Path(str(target)+'.preparation.json')
    require(target.parent.is_dir() and not receipt_path.exists(), 'Existing output parent and fresh receipt required')
    require(root.is_absolute() and not root.exists(), 'New short absolute native run root required')
    expected = (recompiler or recompile)(package)
    from .adapters.hfss_construction import project_preparation_cli as preparation
    stage = stage_function or preparation.stage
    run = run_function or preparation.run_staged
    repo = Path(repository or Path(__file__).resolve().parents[2])
    simir_path = target.with_suffix('.simir.json')
    with simir_path.open('x', encoding='utf-8') as stream:
        json.dump(expected['simir'], stream, allow_nan=False, indent=2)
    began = time.perf_counter()
    with redirect_stdout(sys.stderr):
        stage(simir_path, root, repository_root=repo, source_identity='canonical-project:'+str(target))
        native = run(root, timeout_seconds=timeout_seconds)
    require(native.get('accepted') is True and native.get('status') == 'prepared_saved_reopened'
            and native.get('analyze_calls') == 0 and native.get('native_reopened') is True
            and native.get('owned_desktop_released') is True, 'Native preparation proof is incomplete')
    prepared = Path(native['project_path'])
    require(prepared.is_file() and prepared.stat().st_size > 0, 'Native project file is absent')
    from metaclaw_core.aedt_edit.document import AedtDocument
    payload = prepared.read_bytes()
    AedtDocument(payload).select(('AnsoftProject', 'HFSSModel'))
    # Create-only publication; no replacement and no new native save operation.
    temporary = target.with_name('.'+target.name+'.'+uuid.uuid4().hex+'.publish')
    try:
        with temporary.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    result = {'schema': 'metaclaw.canonical-project-artifact/1', 'accepted': True,
        'status': 'prepared_saved_reopened', 'project_path': str(target), 'receipt_path': str(receipt_path),
        'native_launches': 1, 'analyze_calls': 0, 'mesh_generation_calls': 0,
        'native_open_checked_this_delivery': True, 'owned_desktop_released': True,
        'file_backend': 'canonical-hfss-prepare', 'elapsed_seconds': time.perf_counter()-began,
        'native_preparation': native, 'limitations': expected.get('limitations', []),
        'canonical_model_id': (expected['canonical'].get('id') or expected['canonical'].get('candidate_id')
                               or expected['canonical'].get('design_id')),
        'generation': expected.get('generation'),
        'adapter_options': expected['adapter_options'],
        'solve_requested': False, 'scientifically_qualified': False}
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    return result


def _recorded_process_gone(pid, created, executable):
    """Read-only identity observation; never attach to or control a process."""
    import psutil
    try:
        process = psutil.Process(pid)
        if process.create_time() != created:
            return True  # PID has been reused; preserve its new owner.
        return False
    except psutil.NoSuchProcess:
        return True
    except (psutil.AccessDenied, OSError):
        return False


def _verify_failed_license_gate_cleanup(root, attempt_started_ns, error, observer):
    """Prove a terminal licensing refusal without inventing a released Desktop.

    The source-owned controller starts preparation-dispatch only after a
    successful license gate. Its stdout/stderr files are created before process
    spawn, so *any* dispatch marker excludes this earlier-phase profile. Missing
    native reports alone are never positive cleanup evidence.
    """
    from metaclaw_core import yaml_io
    try:
        require(not root.is_symlink()
                and not (getattr(root.lstat(), 'st_file_attributes', 0) & 0x400), 'Linked run root')
        runtime = root / 'runtime'
        require(runtime.is_dir() and not runtime.is_symlink()
                and not (getattr(runtime.lstat(), 'st_file_attributes', 0) & 0x400), 'Linked runtime root')
        forbidden = ['lease.yaml', 'native-report.yaml', 'supervisor-report.yaml',
                     'prepare-only-trace.yaml', 'worker-bootstrap.yaml',
                     'supervisor-bootstrap.yaml', 'worker.stdout.log', 'worker.stderr.log']
        require(not any(os.path.lexists(root / name) for name in forbidden)
                and not any(root.glob('preparation-dispatch.*')),
                'Native dispatch was attempted or cannot be excluded')
        names = ['license.yaml', 'license-gate.owned.yaml', 'package.yaml',
                 'runtime/input-manifest.yaml']
        records = {}
        for name in names:
            path = root / name
            require(path.is_file() and not path.is_symlink()
                    and not (getattr(path.lstat(), 'st_file_attributes', 0) & 0x400)
                    and path.stat().st_mtime_ns >= attempt_started_ns
                    and path.stat().st_size <= 1024 * 1024,
                    'Pre-native ownership evidence is absent, stale or oversized')
            records[name] = yaml_io.loads(path.read_text(encoding='utf-8'))
            require(isinstance(records[name], dict), 'Pre-native evidence must be an object')
        gate, owned, package, manifest = (records[name] for name in names)
        require(package.get('preparation_only') is True
                and package.get('native_launched') is False
                and Path(package.get('worker_root', '')).is_absolute()
                and Path(package['worker_root']).resolve(strict=True) == root.resolve(strict=True)
                and manifest.get('schema') == 'metaclaw.hfss_bound_input_manifest/3.0'
                and manifest.get('preparation_only') is True,
                'Pre-native source/run binding differs')
        binding = gate.get('run_binding', {})
        require(gate.get('schema') == 'metaclaw.hfss_v242_powershell_license_gate/2.0'
                and gate.get('success') is False and gate.get('status') == 'failed'
                and gate.get('launch_performed') is False
                and binding.get('run_id') == root.name
                and isinstance(package.get('manifest_sha256'), str)
                and bool(package['manifest_sha256'])
                and binding.get('input_sha256') == package['manifest_sha256']
                and isinstance(manifest.get('files'), dict)
                and isinstance(manifest['files'].get(manifest.get('entrypoint')), str)
                and bool(manifest['files'][manifest['entrypoint']])
                and binding.get('runner_sha256') == manifest['files'][manifest['entrypoint']],
                'Fresh failed license admission is not bound to this source/run')
        require(gate.get('reason') is None
                or isinstance(gate.get('reason'), str) and bool(gate['reason'].strip()),
                'Malformed license gate reason')
        require(owned.get('schema') == 'metaclaw.hfss_preparation_owned_dispatch/1'
                and owned.get('role') == 'license-gate'
                and owned.get('created_suspended') is True
                and owned.get('assigned_before_resume') is True
                and owned.get('resumed') is True
                and owned.get('accepted') is False
                and type(owned.get('returncode')) is int and owned['returncode'] != 0
                and owned.get('cleanup_required') is False
                and isinstance(owned.get('started_at'), str) and bool(owned['started_at'])
                and isinstance(owned.get('finished_at'), str) and bool(owned['finished_at'])
                and owned.get('tree_before_close', {}).get('active_processes') == 0
                and type(owned.get('tree_before_close', {}).get('active_processes')) is int
                and owned.get('job_members_before_close', {}).get('member_pids') == []
                and owned.get('job_members_before_close', {}).get('members') == [],
                'Failed licensing Job is not positively drained')
        pid, created, executable = (owned.get(k) for k in ['pid', 'creation_time', 'executable'])
        require(type(pid) is int and pid > 0
                and type(created) in (int, float) and math.isfinite(created) and created > 0
                and isinstance(executable, str) and Path(executable).is_absolute(),
                'Incomplete licensing process identity')
        require(observer(pid, created, executable) is True,
                'Licensing process remains present or cannot be observed')
        path = root / 'canonical-cleanup.json'
        receipt = {'schema': 'metaclaw.canonical-project-cleanup/2',
                   'cleanup_verified': True, 'failure_phase': 'pre_native_license_gate',
                   'native_dispatch_performed': False, 'native_launches': 0,
                   'owned_desktop_created': False, 'owned_desktop_released': None,
                   'run_root': str(root), 'license_report': str(root / 'license.yaml'),
                   'owned_gate_report': str(root / 'license-gate.owned.yaml'),
                   'license_gate_reason': gate.get('reason'),
                   'observed_owned_gate_identity_gone_or_reused':
                       {'pid': pid, 'created': created, 'exe': executable},
                   'owned_job_active_processes': 0, 'owned_job_member_pids': [],
                   'checked_at_unix_ns': time.time_ns()}
        with path.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
        return {'schema': 'metaclaw.canonical-project-failure/2', 'accepted': False,
                'cleanup_verified': True, 'failure_phase': 'pre_native_license_gate',
                'native_dispatch_performed': False, 'native_launches': 0,
                'owned_desktop_created': False, 'owned_desktop_released': None,
                'run_root': str(root), 'error': str(error)[:2000] or 'License gate failed before native dispatch',
                'cleanup_receipt_path': str(path)}
    except Exception:
        return None


def verify_failed_export_cleanup(run_root, attempt_started_ns, error, *, process_gone=None):
    """Publish positive cleanup evidence only from fresh terminal owner records.

    Missing, stale, inconsistent or unreadable records never become a clean
    failure. The ordinary native owner remains responsible for cleanup.
    """
    from metaclaw_core import yaml_io
    root = Path(run_root)
    observer = process_gone or _recorded_process_gone
    try:
        require(root.is_absolute() and root.is_dir(), 'Native run root is absent')
        early = _verify_failed_license_gate_cleanup(root, attempt_started_ns, error, observer)
        if early is not None:
            return early
        paths = {name: root/name for name in ['native-report.yaml', 'supervisor-report.yaml',
                                               'lease.yaml', 'preparation-dispatch.owned.yaml']}
        for path in paths.values():
            require(path.is_file() and not path.is_symlink() and path.stat().st_mtime_ns >= attempt_started_ns,
                    'Cleanup evidence is absent or stale')
        records = {name: yaml_io.loads(path.read_text(encoding='utf-8')) for name, path in paths.items()}
        native, supervisor, lease, dispatch = (records[name] for name in paths)
        require(native.get('schema') == 'metaclaw.construction-pyaedt-save-reopen/3.0'
                and native.get('status') in {'completed', 'supervisor_stopped'} and native.get('phase') == 'finished'
                and native.get('release') is True and native.get('run_id') == root.name,
                'Terminal native release is not proven')
        require(supervisor.get('schema') == 'metaclaw.construction-supervisor/2.0'
                and supervisor.get('status') == 'finished' and supervisor.get('finished_utc'),
                'Supervisor has not finished')
        # The existing supervisor records a normally released but unsuccessful
        # construction as supervisor_stopped when its client exits nonzero.
        # That is a failed model, not evidence of unknown cleanup. Other stop
        # reasons stay fenced; every independent identity/Job check below is
        # still required before publishing any clean-failure receipt.
        require(native.get('status') != 'supervisor_stopped'
                or supervisor.get('reason') == 'client_exited_with_nonzero_status',
                'Supervisor stop is not a normal failed-client termination')
        require(native.get('lease') == lease and type(lease.get('pid')) is int
                and type(lease.get('runner_pid')) is int
                and supervisor.get('client_pid') == lease['runner_pid']
                and supervisor.get('client_creation_time') == lease['runner_creation_time'],
                'Native and worker ownership records differ')
        require(dispatch.get('finished_at') and dispatch.get('assigned_before_resume') is True
                and dispatch.get('tree_before_close', {}).get('active_processes') == 0,
                'Owned native dispatch Job has not drained')
        identities = [{'pid': lease['pid'], 'created': lease['creation_time'], 'exe': lease['executable']},
                      {'pid': lease['runner_pid'], 'created': lease['runner_creation_time'], 'exe': sys.executable},
                      {'pid': dispatch['pid'], 'created': dispatch['creation_time'], 'exe': dispatch['executable']}]
        registered = supervisor.get('native_identities')
        require(isinstance(registered, list) and identities[0] in registered,
                'Supervisor does not retain this exact native lease')
        identities.extend(registered)
        for record in identities:
            require(type(record.get('pid')) is int and record['pid'] > 0
                    and type(record.get('created')) in (int, float) and record['created'] > 0
                    and isinstance(record.get('exe'), str) and bool(record['exe']), 'Incomplete owned process identity')
            require(observer(record['pid'], record['created'], record['exe']) is True,
                    'An owned process remains present or cannot be observed')
        receipt_path = root/'canonical-cleanup.json'
        receipt = {'schema': 'metaclaw.canonical-project-cleanup/1', 'cleanup_verified': True,
                   'owned_desktop_released': True, 'run_root': str(root),
                   'native_report': str(paths['native-report.yaml']),
                   'supervisor_report': str(paths['supervisor-report.yaml']),
                   'native_terminal_status': native['status'],
                   'supervisor_reason': supervisor.get('reason'),
                   'observed_owned_identities_gone_or_reused': identities,
                   'checked_at_unix_ns': time.time_ns()}
        with receipt_path.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
        return {'schema': 'metaclaw.canonical-project-failure/1', 'accepted': False,
                'cleanup_verified': True, 'owned_desktop_released': True, 'run_root': str(root),
                'error': str(error)[:2000], 'cleanup_receipt_path': str(receipt_path)}
    except Exception:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('preview', help='Registered local design tool; JSON stdin, no files or native calls')
    sub.add_parser('compile', help='Existing canonical record and explicit adapter_options; JSON stdin')
    export = sub.add_parser('export', help='Materialize one bound canonical package without analysis')
    export.add_argument('--input', required=True, type=Path)
    export.add_argument('--output', required=True, type=Path)
    export.add_argument('--run-root', required=True, type=Path)
    export.add_argument('--timeout-seconds', type=int, default=600)
    export.add_argument('--allow-native-prepare', action='store_true')
    args = parser.parse_args(argv)
    attempt_started_ns = time.time_ns()
    fresh_export_root = args.command == 'export' and not args.run_root.exists()
    try:
        if args.command == 'preview':
            result = preview_tool(read_json())
        elif args.command == 'compile':
            value = read_json()
            require(isinstance(value, dict) and set(value) == {'canonical', 'adapter_options'}, 'Canonical record and explicit adapter_options required')
            result = compile_canonical(value['canonical'], value['adapter_options'])
        else:
            result = export_package(read_json(args.input), args.output, args.run_root,
                timeout_seconds=args.timeout_seconds, allow_native_prepare=args.allow_native_prepare)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        if fresh_export_root:
            clean = verify_failed_export_cleanup(args.run_root, attempt_started_ns, exc)
            if clean is not None:
                print(json.dumps(clean, ensure_ascii=False, allow_nan=False))
                return 2
        print(json.dumps({'accepted': False, 'error': str(exc),
                          'scope': 'canonical-project-preparation-no-analysis'}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
