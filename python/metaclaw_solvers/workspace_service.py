"""Owned asynchronous single-candidate native evaluation service.

The public request is inert geometry. Interpreter, device, native toolchain and
cache locations come only from deployment configuration. No model or GA runs
inside this service; the runtime orchestrates those workflows.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from . import workspace_records
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid

from metaclaw_core.antenna_scene import validate_scene, validate_candidate, validate_result
from .workspace_contract import describe


def atomic_yaml(path, value):
    return workspace_records.write(path, value)


# Retained import name only; destination validation requires current YAML.
atomic_json = atomic_yaml


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


class WorkspaceError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class WorkspaceService:
    def __init__(self, root, solver, configuration=None, *, lock=None, is_busy=lambda: False,
                 launcher=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.solver = solver
        self.configuration = configuration
        self.lock = lock or threading.RLock()
        self.is_busy = is_busy
        self.launcher = launcher
        self.active = None
        self.thread = None
        self.cancel_event = threading.Event()
        self.closed = False
        self.orphans = []
        # Owned process trees die with their prior owner. Never reinterpret an
        # interrupted receipt as success or resume its candidate automatically.
        for path in workspace_records.inventory(self.root, 'job'):
            row = workspace_records.read(path.with_suffix('.yaml'), original=True)
            if row.get('status') in ('queued','running'):
                from .witwin_fdtd.service import _process_may_be_alive
                if row.get('status')=='running' and _process_may_be_alive(row.get('owned_pid')):
                    self.orphans.append(row['id'])
                    continue
                row.update(status='failed', result=None, error='worker owner interrupted', completed_at=stamp())
                atomic_yaml(path.with_suffix('.yaml'), row)

    def busy(self):
        with self.lock:
            return self.active is not None or bool(self.orphans)

    def _configuration(self):
        config = self.configuration() if callable(self.configuration) else self.configuration
        if not isinstance(config, dict):
            raise ValueError('Workspace native toolchain is not configured on this solver server')
        config = deepcopy(config)
        allowed_env={'PYTHONPATH','PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','PATH','LD_LIBRARY_PATH',
                     'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','TORCH_EXTENSIONS_DIR'}
        if not isinstance(config.get('env',{}),dict) or set(config.get('env',{}))-allowed_env:
            raise ValueError('Native launch environment may contain only explicit library/module and thread settings')
        if not Path(config.get('python_executable','')).is_file():
            raise ValueError('Configured native Python interpreter is unavailable')
        if self.solver == 'pngf':
            for key in ('template_dir','template_receipt'):
                if not Path(config.get(key,'')).exists():
                    raise ValueError('Configured PNGF source template/receipt is unavailable')
            if not isinstance(config.get('toolchain'), dict) or not Path(config['toolchain'].get('compiler','')).is_file():
                raise ValueError('Configured PNGF cuDSS compiler is unavailable')
        elif not Path(config.get('native_package_dir','')).is_dir():
            raise ValueError('Configured WiTwin native overlay is unavailable')
        return config

    def readiness(self, request):
        if not isinstance(request, dict) or set(request)-{'scene','solver','settings'}:
            raise WorkspaceError('Readiness requires scene, solver and optional settings')
        requirements = []
        limits = resource = None
        try:
            if request.get('solver') != self.solver:
                raise ValueError(f'This endpoint is the {self.solver} worker')
            lowered, limits, resource = describe(request.get('scene'), self.solver, request.get('settings'))
            from .workspace_geometry import candidate_mask
            candidate_mask(lowered,{'id':'initial','conductor_ids':lowered['scene']['initial_conductor_ids']})
        except (ValueError, KeyError, TypeError) as exc:
            requirements.append({'code':'PHYSICAL_OR_RESOURCE_CONTRACT','message':str(exc)})
        try:
            self._configuration()
        except (ValueError, OSError) as exc:
            requirements.append({'code':'NATIVE_WORKER_CONFIGURATION','message':str(exc)})
        with self.lock:
            if self.closed or self.busy() or self.is_busy():
                requirements.append({'code':'SOLVER_BUSY','message':'The solver is closed or another native job owns this worker'})
        return {'solver':self.solver,'ready':not requirements,'requirements':requirements,
                'limits':limits,'resource':resource}

    def start(self, request):
        if not isinstance(request, dict) or set(request) != {'scene','candidate','solver','settings','operation'}:
            raise WorkspaceError('Evaluation requires exactly scene, candidate, solver, settings and operation')
        if request['operation'] not in ('prepare','evaluate'):
            raise WorkspaceError('operation must be prepare or evaluate')
        scene = validate_scene(request['scene'])
        candidate = validate_candidate(scene, request['candidate'])
        from .workspace_geometry import candidate_mask
        lowered, limits, _ = describe(scene, self.solver, request['settings'])
        candidate_mask(lowered, candidate)
        with self.lock:
            admission = self.readiness({k:request[k] for k in ('scene','solver','settings')})
            if not admission['ready']:
                raise WorkspaceError('; '.join(r['message'] for r in admission['requirements']), 409)
            config = self._configuration()
            ident = uuid.uuid4().hex
            folder = self.root/ident
            folder.mkdir()
            private = dict(request, scene=scene, candidate=candidate, settings=limits,
                           configuration=config, id=ident)
            atomic_yaml(folder/'request.yaml', private)
            row = {'id':ident,'status':'queued','result':None,'error':None,'progress':{'stage':'queued'},
                   'created_at':stamp(),'solver':self.solver,'operation':request['operation']}
            atomic_yaml(folder/'job.yaml',row)
            self.active = ident
            self.cancel_event.clear()
            self.thread = threading.Thread(target=self._run, args=(private,folder,row), daemon=True)
            self.thread.start()
            return deepcopy(row)

    def get(self, ident):
        if not isinstance(ident,str) or not re.fullmatch('[0-9a-f]{32}',ident):
            raise WorkspaceError('Invalid workspace evaluation id',404)
        with self.lock:
            path = workspace_records.selected(self.root/ident/'job.yaml', original=True)
            if not path.is_file():
                raise WorkspaceError('Unknown workspace evaluation',404)
            row = workspace_records.read(path.with_suffix('.yaml'), original=True)
            progress = workspace_records.selected(path.with_name('progress.yaml'), original=True)
            if row['status'] == 'running' and progress.is_file():
                row['progress'] = workspace_records.read(progress.with_suffix('.yaml'), original=True)
            return row

    def cancel(self, ident):
        with self.lock:
            row = self.get(ident)
            if row['status'] in ('queued','running') and self.active == ident:
                self.cancel_event.set()
                (self.root/ident/'cancel').touch()
                row['progress'] = {'stage':'cancellation_requested'}
                atomic_yaml(self.root/ident/'job.yaml',row)
            return row

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel_event.set()
        if self.thread:
            self.thread.join(timeout=15)
            if self.thread.is_alive():
                raise RuntimeError('Owned workspace worker did not complete cleanup')

    def _run(self, request, folder, row):
        from metaclaw_core.owned_process import popen
        import psutil
        began = time.monotonic()
        process = None
        peak = 0
        try:
            with self.lock:
                row.update(status='running',started_at=stamp(),progress={'stage':'loading'})
                atomic_yaml(folder/'job.yaml',row)
            environment = os.environ.copy()
            environment.update(request['configuration'].get('env',{}))
            environment['PYTHONDONTWRITEBYTECODE'] = '1'
            environment.pop('WITWIN_MAXWELL_FDTD_CUDA_SKIP_PREBUILT',None)
            # The explicit server configuration may map a physical device, but
            # browsers cannot choose CUDA ordinals or alter the environment.
            environment['CUDA_VISIBLE_DEVICES'] = str(request['configuration'].get('device',0))
            args = [request['configuration']['python_executable'],'-B','-m',
                    'metaclaw_solvers.workspace_worker','--request',str(folder/'request.yaml')]
            with (folder/'worker.log').open('xb') as log:
                process = (self.launcher or popen)(args, cwd=str(folder), env=environment,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                row['owned_pid'] = process.pid
                atomic_yaml(folder/'job.yaml',row)
                while process.poll() is None:
                    if self.cancel_event.wait(.2):
                        raise InterruptedError('user cancellation or service shutdown')
                    if time.monotonic()-began >= request['settings']['seconds']:
                        raise TimeoutError('Native evaluation exceeded its complete wall-time allowance')
                    try:
                        parent = psutil.Process(process.pid)
                        resident = sum(p.memory_info().rss for p in [parent,*parent.children(recursive=True)] if p.is_running())
                        peak = max(peak,resident)
                        if resident > request['settings']['host_memory_bytes']:
                            raise MemoryError('Owned native process tree exceeded host memory allowance')
                    except psutil.NoSuchProcess:
                        pass
                if self.cancel_event.is_set():
                    raise InterruptedError('cancellation arrived before result admission')
                receipt = workspace_records.read(folder/'worker-result.yaml')
                if process.returncode or receipt.get('status') != 'succeeded':
                    raise RuntimeError(receipt.get('error','Native worker failed; see retained worker.log'))
                result = receipt['result']
                if request['operation'] == 'evaluate':
                    result = validate_result(request['scene'],request['candidate'],self.solver,result)
                elif not (result.get('prepared') is True and result.get('scene') == request['scene'] and
                          result.get('candidate') == request['candidate'] and result.get('solver') == self.solver):
                    raise ValueError('Native preparation receipt lost its exact request binding')
                row.update(status='succeeded',result=result,progress={'stage':'completed'})
        except Exception as exc:
            row.update(status='cancelled' if isinstance(exc,InterruptedError) else 'failed',
                       result=None,error=str(exc),progress={'stage':'stopped'})
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
                process.close()
            row.update(completed_at=stamp(),wall_seconds=time.monotonic()-began,
                       peak_owned_host_bytes=peak,owned_process_released=True)
            with self.lock:
                atomic_yaml(folder/'job.yaml',row)
                self.active = None

    def dispatch(self, method, parts, payload=None):
        if method == 'POST' and parts == ['workspace','readiness']:
            return 200,self.readiness(payload)
        if method == 'POST' and parts == ['workspace','evaluations']:
            return 202,self.start(payload)
        if len(parts) == 3 and parts[:2] == ['workspace','evaluations'] and method == 'GET':
            return 200,self.get(parts[2])
        if len(parts) == 4 and parts[:2] == ['workspace','evaluations'] and parts[3] == 'cancel' and method == 'POST':
            if payload not in (None,{}):
                raise WorkspaceError('Cancellation accepts no additional fields')
            return 200,self.cancel(parts[2])
        raise WorkspaceError('Unknown workspace endpoint',404)
