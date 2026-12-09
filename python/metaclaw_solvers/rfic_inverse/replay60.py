"""Owned, bounded original-evidence replay; never launches a native solver.

The caller's campaign reservation must include this entire invocation, including
source capture and cleanup. Windows Job ownership precedes the first worker
instruction. Saved verification remains conditional physical evidence.
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

import psutil
from metaclaw_core import owned_process

OUTPUT_BYTES = 32 * 2**20
RESERVE_BYTES = 128 * 1024
SOURCE_BYTES = 16 * 2**20
SOURCE_ROOT = Path(__file__).resolve().parents[2]


class ReplayFailure(RuntimeError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def _regular(path):
    for item in (path, *path.parents):
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Redirected replay path refused')


def _inventory(root):
    total = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue  # A worker may finish an atomic temporary file.
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Redirected replay output refused')
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


def _write(root, name, value):
    payload = json.dumps(value, allow_nan=False, indent=2).encode('utf-8') + b'\n'
    if _inventory(root) + len(payload) > OUTPUT_BYTES - RESERVE_BYTES:
        raise MemoryError('Replay prewrite output ceiling')
    with (root / name).open('xb') as stream:
        stream.write(payload)


def _capture_sources(destination, check):
    """Capture eager imports and the closed reader's reviewed deferred imports.

    Imported modules also contain solver/build entrypoints that this reader
    never calls. Capturing those latent closures would unnecessarily import
    native adapters. A missing future reader dependency fails closed in the
    captured-only finder instead of falling back to the live checkout.
    """
    todo = ['metaclaw_solvers.rfic_inverse.replay60',
            'metaclaw_solvers.rfic_inverse.native_evidence60']
    seen = set(); rows = []; total = 0
    deferred = {'replay60', 'native_evidence60', 'conditional_native_bias60',
                'conditional_bias60', 'conditional_dc60', 'conditional_interface60',
                'conditional_material_contacts60', 'native60'}

    def imports(tree, all_scopes):
        if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and not all_scopes:
            return
        if isinstance(tree, (ast.Import, ast.ImportFrom)):
            yield tree
        for child in ast.iter_child_nodes(tree):
            yield from imports(child, all_scopes)

    def locate(name):
        base = SOURCE_ROOT.joinpath(*name.split('.'))
        if base.with_suffix('.py').is_file():
            return base.with_suffix('.py')
        if (base / '__init__.py').is_file():
            return base / '__init__.py'
        return None

    def add(name):
        if name and name.split('.')[0] in {'metaclaw_core', 'metaclaw_hfss', 'metaclaw_solvers', 'metamaxwell', 'simulation'}:
            if locate(name) is not None:
                todo.append(name)

    while todo:
        check(); name = todo.pop()
        if name in seen:
            continue
        seen.add(name); path = locate(name)
        if path is None:
            raise ImportError('Missing captured reader source: ' + name)
        _regular(path)
        size = path.stat().st_size
        if size > 2**20 or total + size > SOURCE_BYTES or len(seen) > 512:
            raise MemoryError('Reader source closure ceiling')
        raw = path.read_bytes(); total += len(raw)
        if _inventory(destination.parent)+len(raw) > OUTPUT_BYTES-RESERVE_BYTES:
            raise MemoryError('Captured source prewrite output ceiling')
        relative = path.relative_to(SOURCE_ROOT)
        target = destination / relative; target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
        rows.append(dict(module=name, path=relative.as_posix(), bytes=len(raw)))
        parts = name.split('.')
        for length in range(1, len(parts)):
            add('.'.join(parts[:length]))
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        for node in imports(ast.parse(raw, filename=str(path)), name.rpartition('.')[2] in deferred):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    base = importlib.util.resolve_name('.' * node.level + base, package)
                add(base)
                for alias in node.names:
                    if alias.name != '*':
                        add(base + '.' + alias.name)
    return rows


def _worker_script():
    # Fixed source-owned bootstrap. No request can select a module or callback.
    # A meta-path finder keeps -I isolation without modifying sys.path.
    return '''from pathlib import Path
import importlib.abc, importlib.util, sys
root = Path(__file__).resolve().parent
source = root / "source"
class Captured(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] not in {"metaclaw_core","metaclaw_hfss","metaclaw_solvers","metamaxwell","simulation"}:
            return None
        base = source.joinpath(*fullname.split("."))
        file = base / "__init__.py" if (base / "__init__.py").is_file() else base.with_suffix(".py")
        if not file.is_file(): raise ImportError("Captured source absent: " + fullname)
        return importlib.util.spec_from_file_location(fullname, file)
sys.meta_path.insert(0, Captured())
from metaclaw_solvers.rfic_inverse.replay60 import _worker
_worker(root)
'''


def _validate_proof(proof, scene):
    if not isinstance(proof, dict) or proof.get('schema') != 'metahz.rfic60-portable-conditional-native-replay/1':
        raise ValueError('Original native-evidence verification schema required')
    if proof.get('candidate_id') != scene['candidate_id']:
        raise ValueError('Replayed candidate identity differs')
    for name in ('independent_replay_passed', 'original_native_DC_replayed', 'all_six_devices_replayed'):
        if proof.get(name) is not True:
            raise ValueError('Complete original replay proof required: ' + name)
    for name, count in (('independent_native_columns', 18), ('native_runs', 0), ('factorization_runs', 0)):
        if type(proof.get(name)) is not int or proof[name] != count:
            raise ValueError('Original operation count differs: ' + name)
    for name in ('physical_interface_qualified', 'full_layout_RF_verified',
                 'physical_amplifier_qualified', 'joint_stability_admitted'):
        if proof.get(name) is not False:
            raise ValueError('Conditional replay cannot promote physical qualification')
    if proof.get('frequencies_hz') != [58e9, 59e9, 60e9, 61e9, 62e9]:
        raise ValueError('Original frequency roster differs')
    json.dumps(proof, allow_nan=False)


def _worker(root):
    request = json.loads((root / 'request.json').read_text(encoding='utf-8'))
    if psutil.Process().cpu_affinity() != request['cpus']:
        raise RuntimeError('Reader worker CPU affinity differs from owner')
    # Initialize supported numerical libraries before closing process access:
    # their Windows platform discovery can query OS information at import.
    # The already owned Job contains those descendants as well.
    from .native_evidence60 import read_packet
    def guard(event, args):
        if event in {'subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn', 'socket.connect', 'socket.bind'}:
            raise PermissionError('Original replay cannot launch processes or network work')
    sys.addaudithook(guard)
    scene = json.loads((root / 'expected-scene.json').read_text(encoding='utf-8'))
    def checkpoint():
        if time.monotonic() >= request['work_deadline_monotonic']:
            raise TimeoutError('Owned original-reader deadline')
    result = read_packet(request['packet'], expected_scene=scene,
        memory_budget_bytes=request['child_memory_bytes'],
        timeout_seconds=max(.001, request['work_deadline_monotonic']-time.monotonic()), checkpoint=checkpoint)
    checkpoint(); _validate_proof(result['verification'], scene)
    origins = {}
    for name, module in tuple(sys.modules.items()):
        if name.split('.')[0] in {'metaclaw_core', 'metaclaw_hfss', 'metaclaw_solvers', 'metamaxwell', 'simulation'}:
            file = Path(module.__file__).resolve()
            if not file.is_relative_to(root / 'source'):
                raise ImportError('Reader import escaped captured source: ' + name)
            origins[name] = file.relative_to(root / 'source').as_posix()
    _write(root, 'import-origins.json', origins)
    _write(root, 'verification.json', result['verification'])


def run_owned_reader(packet, *, expected_scene, memory_budget_bytes, timeout_seconds, output, checkpoint=None):
    """Read original evidence inside one finite owned process, retaining failures.

    ``output`` must be a new direct child of the saved study directory. The
    caller's memory allocation includes this parent process and the worker tree.
    Local Windows committed-memory protection is independent of sampled RSS.
    """
    if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
            or not 30 <= timeout_seconds <= 600):
        raise ValueError('Owned replay requires30..600seconds including cleanup')
    if type(memory_budget_bytes) is not int or memory_budget_bytes < 256*2**20:
        raise ValueError('Owned replay requires at least256MiB including parent')
    if not isinstance(expected_scene, dict) or not isinstance(expected_scene.get('candidate_id'), str):
        raise ValueError('Explicit original candidate required')
    if checkpoint is not None and not callable(checkpoint):
        raise ValueError('Caller checkpoint must be callable')
    started = time.monotonic(); issued = datetime.now(timezone.utc)
    parent = psutil.Process(); cpus = parent.cpu_affinity()
    path = Path(output).absolute(); _regular(path.parent)
    scene_path = path.parent / 'candidate.json'; _regular(scene_path)
    if scene_path.stat().st_size > 16*2**20 or json.loads(scene_path.read_text(encoding='utf-8')) != expected_scene:
        raise ValueError('Output must belong to the exact saved study candidate')
    packet = Path(packet).absolute(); _regular(packet)
    packet = packet.resolve(strict=True)
    if not packet.is_dir():
        raise ValueError('Existing extracted original packet directory required')
    path.mkdir(exist_ok=False)
    deadline = started + timeout_seconds; work_deadline = deadline - 10.
    receipt = dict(schema='metahz.rfic60-owned-replay/1', issued_at_utc=issued.isoformat(timespec='milliseconds'),
        deadline_utc=(issued+timedelta(seconds=timeout_seconds)).isoformat(timespec='milliseconds'),
        timeout_seconds=timeout_seconds, cleanup_reserve_seconds=10, memory_budget_bytes=memory_budget_bytes,
        output_limit_bytes=OUTPUT_BYTES, cpus=cpus, sample_interval_seconds=.05,
        native_launches=0, model_calls=0, worker_processes=0, passed=False, failure=None,
        peak_parent_and_child_rss_bytes=0, peak_child_rss_bytes=0, process_identities=[], cleanup_errors=[])
    process = None; log = None; identities = {}; proof = None

    def sample():
        total = parent.memory_info().rss; child_total = 0
        if process is not None:
            try:
                owner = psutil.Process(process.pid)
                created = identities.get(process.pid)
                if created is None or owner.create_time() == created:
                    for child in [owner] + owner.children(recursive=True):
                        try:
                            identities.setdefault(child.pid, child.create_time())
                            if child.create_time() == identities[child.pid]:
                                child_total += child.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
            except psutil.NoSuchProcess:
                pass
        receipt['peak_child_rss_bytes'] = max(receipt['peak_child_rss_bytes'], child_total)
        receipt['peak_parent_and_child_rss_bytes'] = max(receipt['peak_parent_and_child_rss_bytes'], total+child_total)
        if total+child_total > memory_budget_bytes:
            raise MemoryError('Parent plus owned replay tree RSS ceiling exceeded')
        if _inventory(path) > OUTPUT_BYTES-RESERVE_BYTES:
            raise MemoryError('Owned replay output ceiling exceeded')
        if time.monotonic() >= work_deadline:
            raise TimeoutError('Owned replay work deadline; cleanup reserve retained')
        if checkpoint:
            checkpoint()

    try:
        sample()
        _write(path, 'intent.json', receipt)
        _write(path, 'expected-scene.json', expected_scene)
        sources = _capture_sources(path / 'source', sample)
        _write(path, 'source-roster.json', sources)
        script = _worker_script().encode('utf-8')
        if _inventory(path)+len(script) > OUTPUT_BYTES-RESERVE_BYTES:
            raise MemoryError('Worker bootstrap output admission')
        (path / 'worker.py').write_bytes(script)
        child_memory = memory_budget_bytes-parent.memory_info().rss
        if child_memory < 128*2**20:
            raise MemoryError('Insufficient original allocation for reader worker')
        _write(path, 'request.json', dict(packet=str(packet), child_memory_bytes=child_memory,
            work_deadline_monotonic=work_deadline, cpus=cpus))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        # -I ignores inherited Python search-path environment settings; do not
        # add an import-path mutation to the runtime environment contract.
        log = (path / 'worker.log').open('xb')
        process = owned_process.popen([sys.executable, '-I', '-B', str(path / 'worker.py')], cwd=path,
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            max_memory_bytes=child_memory)
        receipt['worker_processes'] = 1
        receipt['child_commit_limit_bytes'] = child_memory
        receipt['assigned_before_resume'] = getattr(process, 'assigned_before_resume', False)
        identities[process.pid] = psutil.Process(process.pid).create_time()
        while True:
            sample(); code = process.poll()
            if code is not None:
                receipt['child_exit_code'] = code
                if code != 0:
                    raise RuntimeError('Original reader worker failed with exit code ' + str(code))
                break
            time.sleep(.05)
        proof_path = path / 'verification.json'; _regular(proof_path)
        if not proof_path.is_file() or not 0 < proof_path.stat().st_size <= 2**20:
            raise ValueError('Bounded original verification output absent')
        proof = json.loads(proof_path.read_text(encoding='utf-8'))
        _validate_proof(proof, expected_scene)
        sample()
    except BaseException as exc:
        receipt['failure'] = type(exc).__name__ + ': ' + str(exc)[:2000]
    finally:
        if process is not None:
            try:
                # Closing the Job kills descendants even when the root exited0.
                process.close()
                receipt['child_exit_code'] = process.returncode
                receipt['job_memory'] = process.resource_usage()
            except BaseException as exc:
                receipt['cleanup_errors'].append(type(exc).__name__ + ': ' + str(exc)[:500])
                try:
                    process.kill(); process.close()
                except BaseException as retry:
                    receipt['cleanup_errors'].append(str(retry)[:500])
        if log is not None:
            log.close()
        try:
            receipt['final_output_bytes_before_receipt'] = _inventory(path)
            if receipt['final_output_bytes_before_receipt'] > OUTPUT_BYTES-RESERVE_BYTES:
                receipt['cleanup_errors'].append('Final output ceiling exceeded')
        except BaseException as exc:
            receipt['cleanup_errors'].append('Final inventory: ' + str(exc)[:500])
        remaining = []
        while True:
            remaining = []
            for pid, created in identities.items():
                try:
                    child = psutil.Process(pid)
                    if child.create_time() == created and child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                        remaining.append(pid)
                except psutil.NoSuchProcess:
                    pass
                except psutil.Error as exc:
                    remaining.append(pid)
                    receipt['cleanup_errors'].append(str(exc)[:500])
            if not remaining or time.monotonic() >= deadline-.1 or receipt['cleanup_errors']:
                break
            time.sleep(.02)
        receipt['process_identities'] = [dict(pid=pid, created_at_unix=value) for pid, value in identities.items()]
        receipt['remaining_owned_pids'] = remaining
        receipt['elapsed_seconds'] = time.monotonic()-started
        receipt['completed_at_utc'] = _timestamp()
        receipt['passed'] = (proof is not None and receipt['failure'] is None and not remaining
            and not receipt['cleanup_errors'] and time.monotonic() <= deadline)
        if not receipt['passed'] and receipt['failure'] is None:
            receipt['failure'] = 'Owned replay cleanup/deadline verification failed'
        payload = json.dumps(receipt, allow_nan=False, indent=2).encode('utf-8')
        if len(payload) > RESERVE_BYTES:
            raise RuntimeError('Owned replay receipt exceeded reserved space')
        with (path / 'supervision.json').open('xb') as stream:
            stream.write(payload)
    if not receipt['passed']:
        raise ReplayFailure(receipt['failure'], receipt)
    return dict(verification=proof, supervision=receipt)
