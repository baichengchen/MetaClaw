"""Atomic, evidence-only source-runtime bridge to an isolated HARP worker.

Only the dependency-free case contract is imported here. Numerical code lives
in the owned child, beneath the already admitted shared campaign resource plan:
the Rust generic worker ``metaclaw-harp-generic-worker`` (route L of
``metaclaw_harp::generic``). The retired Python HARP solver is never launched.
Client input can choose a bounded inline case and mode, never an executable,
filesystem path, resource allocation, or a claim of physical qualification.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from metaclaw_core import yaml_io
from metaclaw_core.harp_contract import BACKEND_ID, MODES, RESULT_SCHEMA, validate_case
from metaclaw_core.owned_process import popen
from .engine_registry import EngineBackend
from .simulation_outcome import evidence_only_outcome, failure_outcome, preparation_outcome


PYTHON_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PYTHON_ROOT.parent
RESOURCE_PLAN = REPOSITORY_ROOT / 'tmp/harp/resource-plan.yaml'
RESOURCE_MODULE = 'simulation.modules.harp_resources'
GENERIC_WORKER_ENV = 'METACLAW_HARP_GENERIC_WORKER'
GENERIC_WORKER_NAME = 'metaclaw-harp-generic-worker' + ('.exe' if os.name == 'nt' else '')
JOBS_ROOT = REPOSITORY_ROOT / 'tmp/harp/runtime-jobs'
SKILL_KEY = 'harp_passive'
MAX_INPUT_BYTES = 1024 * 1024
MAX_RESULT_BYTES = 32 * 1024 * 1024
WORKER_TIMEOUT_SECONDS = 60
CASE_FIELDS = {'schema', 'id', 'mesh', 'dt_s', 'steps', 'frequencies_hz',
    'sources', 'waveform', 'implicit_e_indices', 'monitor_e_indices',
    'initialization', 'expected_reuses', 'execution'}


def validate_runtime_request(skill_key, overrides):
    if skill_key != SKILL_KEY:
        raise ValueError('HARP runtime requires the harp_passive profile')
    if not isinstance(overrides, dict) or set(overrides) - {'harp_case', 'mode', 'engine', 'pattern_type'}:
        raise ValueError('HARP accepts only inline harp_case and mode plus matching routing metadata')
    if overrides.get('engine', BACKEND_ID) != BACKEND_ID or overrides.get('pattern_type', SKILL_KEY) != SKILL_KEY:
        raise ValueError('HARP routing metadata does not match this backend/profile')
    # Bounded serialization precedes copying or numerical allocation. No aliases,
    # objects, nonfinite values or unbounded nesting enter the worker document.
    yaml_io.dumps(overrides, max_bytes=MAX_INPUT_BYTES, max_depth=12, max_nodes=150000)
    raw = overrides.get('harp_case')
    if not isinstance(raw, dict) or set(raw) - CASE_FIELDS:
        raise ValueError('Runtime HARP case has unknown or unsupported fields')
    case = validate_case(raw)
    mode = overrides.get('mode', 'direct')
    if mode not in MODES:
        raise ValueError('Unsupported HARP mode')
    if math.prod(case['mesh']['shape']) > 4096 or case['steps'] > 2048:
        raise ValueError('Source-runtime lane is bounded to 4096 cells and 2048 steps')
    if (not isinstance(case.get('sources', []), list) or len(case.get('sources', [])) > 32 or
            len(case.get('monitor_e_indices', [])) > 128 or len(case.get('implicit_e_indices', [])) > 512):
        raise ValueError('Runtime lane exceeds 32 sources, 128 monitors or 512 local states')
    execution=case['execution']
    if execution['device']=='cuda' and mode!='direct':
        raise ValueError('CUDA source-runtime execution currently supports direct mode only')
    if execution['output_format']=='none':
        raise ValueError('Runtime evidence requires requested physical field artifacts')
    lanes=max(1,len(case.get('sources',[])));monitors=len(case.get('monitor_e_indices',[]))
    observation_bytes=lanes*monitors*(len(case.get('frequencies_hz',[]))*(8 if execution['spectral_precision']=='complex64' else 16)
        +(case['steps']*(4 if execution['precision']=='float32' else 8) if execution['record_history'] else 0))
    if observation_bytes>MAX_RESULT_BYTES:
        raise ValueError('Source-runtime observation artifact exceeds its finite output bound')
    if case.get('initialization', {'kind': 'zero'})['kind'] == 'arrays':
        raise ValueError('Runtime array initial conditions require the separate qualified CLI path')
    return case, mode


def generic_worker_path():
    """Locate the Rust generic HARP worker without launching it.

    METACLAW_HARP_GENERIC_WORKER is authoritative when set; otherwise the
    checkout's cargo release output, then the installed suite's bin directory.
    There is no Python-solver fallback.
    """
    explicit = os.environ.get(GENERIC_WORKER_ENV)
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        candidates = [REPOSITORY_ROOT / 'tmp' / 'rust-target' / 'release' / GENERIC_WORKER_NAME]
        install = os.environ.get('METACLAW_INSTALL_DIR', '').strip()
        if install:
            candidates.append(Path(install).expanduser() / 'metaclaw-suite' / 'bin' / GENERIC_WORKER_NAME)
        candidates.append(REPOSITORY_ROOT / 'metaclaw-suite' / 'bin' / GENERIC_WORKER_NAME)
        # Suite-local Python bundles can discover their sibling bin directory
        # without an inherited installer environment.
        candidates.extend(parent / 'bin' / GENERIC_WORKER_NAME
                          for parent in Path(__file__).resolve().parents if parent.name == 'metaclaw-suite')
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError('Rust HARP generic worker not found at ' + ' or '.join(map(str, candidates))
                            + '; build it with cargo build -p metaclaw-harp --release '
                            + f'--bin metaclaw-harp-generic-worker or set {GENERIC_WORKER_ENV}')


def _read_json(path, max_bytes):
    with Path(path).open('rb') as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f'{Path(path).name} exceeds its finite output bound')
    def nonfinite(token):
        raise ValueError('Worker result contains a nonfinite value')
    return json.loads(raw.decode('utf-8'), parse_constant=nonfinite)


def _failure(reason, *, directory=None, message=None):
    return dict(success=False, engine=BACKEND_ID, stage=reason,
        solver_execution_verified=False, result_semantics_verified=False,
        execution_mode='source_evidence_only', message=message or reason,
        evidence_directory=str(directory) if directory else None,
        outcome_contract=failure_outcome(reason))


class HarpEngineBackend(EngineBackend):
    engine_name = BACKEND_ID

    def model(self, skill_key, overrides, log, phase=None):
        case, mode = validate_runtime_request(skill_key, overrides)
        log('[harp_v1] Bounded passive case validated; no numerical work performed.')
        return dict(success=True, engine=BACKEND_ID, stage='input_prepared',
            case_id=case['id'], requested_mode=mode, allow_launch=False,
            solver_execution_verified=False, result_semantics_verified=False,
            outcome_contract=preparation_outcome())

    def solve(self, log, phase=None):
        return _failure('atomic_request_required', message='Use simulate_skill with its complete inline case.')

    def report(self, log, phase=None):
        return _failure('atomic_request_required', message='Results belong to their atomic HARP job.')

    def simulate_skill(self, skill_key, overrides, log, phase=None):
        case, mode = validate_runtime_request(skill_key, self.merge_skill_overrides(skill_key, overrides))
        if not RESOURCE_PLAN.is_file():
            return _failure('resource_plan_unavailable', message='No admitted source HARP campaign plan is available.')
        try:
            worker = generic_worker_path()
        except OSError as exc:
            return _failure('rust_worker_unavailable', message=str(exc))
        # A new immutable directory binds this input, resource receipt, worker
        # checkpoints and result. No backend-global "last model" is retained.
        directory = JOBS_ROOT / ('harp_runtime_' + uuid.uuid4().hex)
        directory.mkdir(parents=True, exist_ok=False)
        project = directory / 'case.json'
        output = directory / 'output'
        # The Rust worker reads JSON projects; the case is already bounded above.
        encoded = json.dumps(case, allow_nan=False).encode('utf-8')
        if len(encoded) > MAX_INPUT_BYTES:
            return _failure('input_rejected', directory=directory, message='Runtime HARP case exceeds its input bound')
        with project.open('xb') as stream:
            stream.write(encoded)
        command = [sys.executable, '-B', '-m', RESOURCE_MODULE,
            '--case', directory.name, '--timeout', str(WORKER_TIMEOUT_SECONDS),
            '--log', str(directory / 'worker.log'), '--', str(worker), 'run',
            '--project', str(project), '--mode', mode, '--out', str(output)]
        environment = os.environ.copy()
        environment.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
        environment['PYTHONPATH'] = str(PYTHON_ROOT)
        started = time.perf_counter()
        log('[harp_v1] Starting isolated passive evidence job under the shared resource plan.')
        if phase:
            phase('HARP passive execution', 'Native discrete evidence; physical RFIC qualification remains separate.', .2)
        try:
            with (directory / 'controller.log').open('xb') as controller_log:
                options = dict(cwd=str(PYTHON_ROOT), stdout=controller_log,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment)
                if os.name == 'nt':
                    options['max_memory_bytes'] = 8 * 1024 ** 3
                with popen(command, **options) as child:
                    # The inner resource process owns numerical timeout and the
                    # aggregate accounting. Outer grace permits receipt writing.
                    code = child.wait(timeout=WORKER_TIMEOUT_SECONDS + 20)
            if code:
                return _failure('worker_failed', directory=directory,
                    message=f'Owned worker exited {code}; retained logs describe admission or execution failure.')
            result = _read_json(output / 'result.json', MAX_RESULT_BYTES)
            if (not isinstance(result, dict) or result.get('schema') != RESULT_SCHEMA or
                    result.get('engine') != BACKEND_ID or result.get('backend_id') != BACKEND_ID or
                    result.get('input_case') != case or result.get('requested_mode') != mode or
                    result.get('selected_mode') not in MODES or not result.get('region_mode_map') or
                    result.get('status') != 'completed' or result.get('external_em_imports_disabled') is not True):
                raise ValueError('Worker result is missing exact case, engine, mode, completion or isolation evidence')
            fields = output / 'fields.npz'
            # The Rust worker records the path under the --out it was given;
            # bind by resolved identity rather than by spelling.
            artifact = result.get('fields_artifact')
            if (not isinstance(artifact, str) or Path(artifact).resolve() != fields.resolve() or not fields.is_file()
                    or fields.stat().st_size > MAX_RESULT_BYTES):
                raise ValueError('Worker fields do not bind this bounded job')
            response = dict(success=False, engine=BACKEND_ID, stage='evidence_retained',
                execution_mode='source_evidence_only', solver_execution_verified=True,
                result_semantics_verified=False, evidence_directory=str(directory),
                results_dir=str(output),
                result_path=str(output / 'result.json'), fields_path=str(fields),
                case_id=case['id'], requested_mode=mode, selected_mode=result['selected_mode'],
                region_mode_map=result['region_mode_map'],
                artifacts=dict(case=str(project),result=str(output/'result.json'),fields=str(fields),
                    resource_log=str(directory/'worker.log'),region_mode_map=result['region_mode_map'],
                    requested_mode=mode,selected_mode=result['selected_mode']),
                elapsed_seconds=time.perf_counter() - started,
                scientific_claim_blockers=['physical_geometry_material_ports_and_convergence_not_qualified'],
                outcome_contract=evidence_only_outcome('bounded_native_discrete_passive_execution'),
                worker_executable=str(worker),
                message='MetaHz HARP native passive execution completed in the Rust generic worker; physical RFIC acceptance remains unqualified.')
            yaml_io.write_yaml(directory / 'dispatch.yaml', response)
            if phase:
                phase('HARP evidence retained', 'Exact input, result, fields and checkpoints retained.', 1.)
            return response
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            # owned_process closes only this child tree, including on timeout.
            return _failure('worker_evidence_rejected', directory=directory, message=str(exc))
