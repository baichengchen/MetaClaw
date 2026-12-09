"""Supervised read-only Floquet observations using one reusable owned Desktop.

Importing is inert. The existing construction bootstrap, license gate and
supervisor own execution; this worker neither builds nor solves a model.
"""
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import socket
import sys
import time
import traceback

from . import floquet_observer as observer
from . import data_protocol

from .batch_worker import (AEDT_EXE, AEDT_SHA256, atomic_yaml, contained,
                           no_reparse, owned_process, read_data, sha,
                           validate_inputs, verify_module_bindings, _preflight_progress)

PURPOSE = 'retained-floquet-observation'
SCHEMA = 'metaclaw.floquet-observation-batch/2'


def verify_payload(root, rows, *, progress=None):
    root = no_reparse(root).resolve(strict=True)
    expected = {r['relative_path']: r for r in rows}
    if not expected or len(expected) != len(rows):
        raise ValueError('Empty or duplicated Floquet project payload')
    actual = set()
    for path in root.rglob('*'):
        no_reparse(path)
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError('Nonregular project payload')
    if actual != set(expected):
        raise ValueError('Floquet project payload roster differs')
    for index, (rel, row) in enumerate(expected.items()):
        path = contained(root, rel)
        if path.stat().st_size != row['size'] or sha(path) != row['sha256']:
            raise ValueError('Floquet project payload bytes differ')
        _preflight_progress(progress, scope=root, stage='project_payload', completed=index+1,
            total=len(rows), member=rel, content_verified=True)
    return {'file_count': len(rows), 'byte_count': sum(r['size'] for r in rows), 'verified': True}


def validate_batch(config, *, progress=None):
    descriptor = read_data(config['paths']['floquet-observation.yaml'])
    if descriptor.get('schema') != SCHEMA or descriptor.get('encoding') != data_protocol.ENCODING or descriptor.get('purpose') != PURPOSE:
        raise ValueError('Exact read-only Floquet purpose required')
    projects = descriptor['projects']
    if (not projects or len(projects) != len(config['jobs']) or
        [p['source_identity'] for p in projects] != [j['source_identity'] for j in config['jobs']]):
        raise ValueError('Floquet project and source job rosters differ')
    active_roots = set()
    for index, (project, job) in enumerate(zip(projects, config['jobs'], strict=True)):
        source = read_data(config['paths'][job['input']])
        plan = observer.plan_project(source, source_identity=job['source_identity'],
            design_name=project['plan']['design_name'], native_port_names=project['plan']['native_port_names'])
        if project['plan'] != plan:
            raise ValueError('Floquet source/port plan changed')
        checkpoint = contained(config['runtime'], project['checkpoint_relative'])
        active = contained(config['root'], project['active_relative'])
        if (checkpoint.name != 'model.aedt' or active.name != 'model.aedt' or
            not project['checkpoint_relative'].startswith('checkpoints/') or
            not project['active_relative'].startswith('active-projects/') or active.parent in active_roots):
            raise ValueError('Distinct protected Floquet project copies required')
        active_roots.add(active.parent)
        verify_payload(checkpoint.parent, project['payload'], progress=progress)
        verify_payload(active.parent, project['payload'], progress=progress)
        for row in project['payload']:
            rel = (checkpoint.parent / row['relative_path']).relative_to(config['runtime']).as_posix()
            if config['manifest']['files'].get(rel) != row['sha256']:
                raise ValueError('Companion file is not manifest-bound')
        if sha(checkpoint) != project['project_sha256']:
            raise ValueError('Checkpoint primary binding differs')
        _preflight_progress(progress, scope=config['root'], stage='project_plans', completed=index+1,
            total=len(projects), member=project['source_identity'], content_verified=True)
    return descriptor


def progress_members(config):
    """Plan ordered completed-work receipts from already bootstrap-bound bytes.

    This is a supervision plan, not validation of the project bytes themselves.
    """
    members=[]
    def add(**values):
        record={'schema':'metaclaw.hfss-preflight-progress/1', 'content_verified':True,
                'native_launched':False, **values}
        members.append(data_protocol.dumps(record, sort_keys=True))
    runtime=config['runtime'];files=config['manifest']['files'];jobs=config['jobs']
    for index,relative in enumerate(files):
        add(scope=str(runtime),stage='manifest_members',completed=index+1,total=len(files),member=relative)
    for index,job in enumerate(jobs):
        add(scope=str(runtime),stage='source_jobs',completed=index+1,total=len(jobs),member=job['input'])
    descriptor=read_data(config['paths']['floquet-observation.yaml'])
    if descriptor.get('schema')!=SCHEMA or descriptor.get('encoding')!=data_protocol.ENCODING or descriptor.get('purpose')!=PURPOSE:
        raise ValueError('Exact Floquet descriptor required for the progress plan')
    projects=descriptor['projects']
    for index,project in enumerate(projects):
        for scope,relative in ((runtime,project['checkpoint_relative']),
                               (config['root'],project['active_relative'])):
            parent=contained(scope,relative).parent
            for item,row in enumerate(project['payload']):
                add(scope=str(parent),stage='project_payload',completed=item+1,
                    total=len(project['payload']),member=row['relative_path'])
        add(scope=str(config['root']),stage='project_plans',completed=index+1,
            total=len(projects),member=project['source_identity'])
    return tuple(members)


def run(run_root, *, preflight_only=False, preflight_progress=None):
    """Native execution requires outer locks; explicit preflight never launches."""
    if type(preflight_only) is not bool:
        raise ValueError('Preflight-only selection must be an explicit Boolean')
    started_preflight = time.perf_counter()
    config = validate_inputs(run_root, progress=preflight_progress)
    verify_module_bindings(config)
    descriptor = validate_batch(config, progress=preflight_progress)
    root = config['root']
    if config['manifest'].get('preflight_only_snapshot') is True and not preflight_only:
        raise RuntimeError('This frozen snapshot permits filesystem preflight only')
    if preflight_only:
        path = root/'preflight-report.yaml'
        if path.exists():
            raise FileExistsError('Preflight already retained; use a new rehearsal root')
        result = {'schema': 'metaclaw.floquet-worker-preflight/2', 'encoding':data_protocol.ENCODING, 'status': 'preflight_verified',
            'input_manifest_sha256': sha(config['manifest_path']), 'runner_sha256': config['entrypoint_sha256'],
            'project_count': len(descriptor['projects']),
            'port_count': sum(p['plan']['port_count'] for p in descriptor['projects']),
            'elapsed_seconds': time.perf_counter()-started_preflight,
            'native_launched': False, 'license_probed': False, 'release': None,
            'native_ports_observed': False, 'training_admitted': False}
        atomic_yaml(path, result)
        return result
    if any((root / name).exists() for name in ('native-report.yaml', 'lease.yaml', 'STOP')):
        raise FileExistsError('Floquet observation batch already attempted or stopped')
    if (os.name != 'nt' or sys.version_info[:3] != (3, 11, 7) or
        importlib.metadata.version('pyaedt') != '1.0.1' or sha(AEDT_EXE) != AEDT_SHA256):
        raise RuntimeError('Pinned Windows CPython/PyAEDT/v242 runtime required')
    if any(os.environ.get(k) for k in ('PYAEDT_PROCESS_ID', 'PYAEDT_DESKTOP_PORT',
                                      'PYAEDT_SCRIPT_OBJECT', 'PYAEDT_DOC_GENERATION')):
        raise RuntimeError('Session redirection is present')
    from .dataset_export import validate_license
    def license_gate():
        validate_license(read_data(root/'license.yaml'), run_id=root.name,
                         manifest_sha256=sha(config['manifest_path']), runner_sha256=config['entrypoint_sha256'])
    license_gate()
    import psutil
    from . import process_scan
    if process_scan.native_desktop_pids():
        raise RuntimeError('Another native Desktop is active; retain this batch for the next idle boundary')
    os.environ['PYAEDT_USE_PRE_GRPC_ARGS'] = 'True'
    from ansys.aedt.core import Desktop
    from ansys.aedt.core.generic.settings import settings
    settings.use_grpc_api = True
    settings.grpc_secure_mode = settings.grpc_local = settings.grpc_listen_all = False
    settings.enable_screen_logs = settings.enable_error_handler = settings.release_on_exception = False
    settings.desktop_launch_timeout = 60
    settings.aedt_log_file = str(root/'observation.log')
    report = {'schema': SCHEMA, 'encoding':data_protocol.ENCODING, 'purpose': PURPOSE, 'status': 'running', 'phase': 'admission',
              'phase_sequence': 0, 'jobs': [], 'release': False, 'save_performed': False,
              'solve_performed': False, 'physics_setters_called': False, 'training_admitted': False,
              'input_manifest_sha256': sha(config['manifest_path']), 'runner_sha256': config['entrypoint_sha256']}
    desktop = lease = None
    def retain():
        report['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_yaml(root/'native-report.yaml', report)
    def stage(name):
        if (root/'STOP').exists():
            raise RuntimeError('Owned observation STOP requested')
        report.update(phase=name, phase_sequence=report['phase_sequence']+1)
        retain()
    def guard():
        if lease is None:
            raise RuntimeError('Native lease is absent')
        owned_process(psutil, lease)
    try:
        stage('desktop_start')
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
        license_gate()
        started = time.time()
        desktop = Desktop(version='2024.2', new_desktop=True, non_graphical=True,
                          close_on_exit=False, machine='127.0.0.1', port=port)
        process = psutil.Process(desktop.aedt_process_id)
        if (Path(process.exe()).resolve() != AEDT_EXE.resolve() or process.create_time() < started-2 or
            os.getpid() not in [p.pid for p in process.parents()] or desktop.port != port or
            str(desktop.aedt_version_id) != '2024.2' or not desktop.is_grpc_api):
            raise RuntimeError('Native owned process/version/transport differs')
        lease = {'pid': process.pid, 'creation_time': process.create_time(), 'executable': process.exe(),
                 'runner_pid': os.getpid(), 'runner_creation_time': psutil.Process().create_time(), 'port': port}
        report['lease'] = lease; atomic_yaml(root/'lease.yaml', lease)
        report['listeners'] = [{'ip': c.laddr.ip, 'port': c.laddr.port} for c in process.net_connections(kind='tcp')
                               if c.status == psutil.CONN_LISTEN]
        if not any(c['port'] == port for c in report['listeners']):
            raise RuntimeError('Owned gRPC listener missing')
        for index, (project, job) in enumerate(zip(descriptor['projects'], config['jobs'], strict=True)):
            stage('observe_project:'+job['source_identity'])
            report['current_job'] = {'index': index, 'source_identity': job['source_identity']}; retain()
            source = read_data(config['paths'][job['input']])
            output = root/'observations'/f'{index:04d}'
            output.mkdir(parents=True, exist_ok=False)
            def retain_port(value):
                path = output/(value['source_port_id']+'.yaml')
                if path.exists(): raise FileExistsError('Port observation exists')
                atomic_yaml(path, value)
                stage('retained_port:'+value['source_port_id'])
                return {'path': str(path), 'sha256': sha(path), 'size': path.stat().st_size}
            result = observer.observe_saved_project(desktop.odesktop, source, project['plan'],
                project_path=root/project['active_relative'], expected_project_sha256=project['project_sha256'],
                assert_ownership=guard, retain_port=retain_port)
            result['payload_after'] = verify_payload((root/project['active_relative']).parent, project['payload'])
            atomic_yaml(output/'project.yaml', result)
            report['jobs'].append({'source_identity': job['source_identity'], 'status': 'observed_not_admitted',
                'report_path': str(output/'project.yaml'), 'report_sha256': sha(output/'project.yaml'),
                'observed_port_count': result['observed_port_count']})
            retain()
        report['status'] = 'completed'
    except BaseException as error:
        report.update(status='failed', error=type(error).__name__+': '+str(error), traceback=traceback.format_exc())
    finally:
        report.update(phase='owned_desktop_release', phase_sequence=report['phase_sequence']+1); retain()
        if desktop is not None and lease is not None:
            try:
                guard()
                value = desktop.release_desktop(close_projects=True, close_on_exit=True)
                report['release_return'] = value
                gone, _ = psutil.wait_procs([process], timeout=30)
                report['release'] = value is True and bool(gone)
            except BaseException as error:
                report.update(release=False, release_error=str(error))
        if not report['release']:
            report['status'] = 'failed'
        report.update(phase='finished', phase_sequence=report['phase_sequence']+1); retain()
    return report
