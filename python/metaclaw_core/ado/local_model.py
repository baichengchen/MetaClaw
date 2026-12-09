"""Stdlib-only provider for a local resident selection-model worker.

``LocalModelProvider`` implements the bounded-campaign ``SelectionModel`` surface
(``discover``/``warm``/``select``/``count_tokens``) over one hidden child process
that speaks JSON lines on stdin/stdout. The worker lives in the optional model
runtime (``python/simulation/ado_local_model_worker.py`` for Transformers); this
module imports nothing from torch, transformers, numpy, any solver or ``tmp/``.

What the provider guarantees in code, never by prompt:

* every request carries a unique request id; replies with another id are
  discarded as stale and counted, never returned;
* startup, per-call, cancel and shutdown deadlines; on a call deadline the
  worker is asked to cancel the in-flight id and is kept only if it
  acknowledges, otherwise the provider terminates its own child and nothing
  else;
* request bounds (output tokens, context tokens, prompt bytes) before sending
  and reply bounds (reply bytes, line bytes) after receiving;
* model identity bound to the configured path, the checkpoint ``config.json``
  architecture and model type, and the configured parameter count, compared
  against the worker's ready receipt (no hashing);
* request-id-bound cost receipts separating warm, select, count and ping.

The wire is JSON because the worker runs as a standalone script in an external
model runtime and the model reply itself is JSON object text by the core
contract; worker lines are decoded with the bounded external-JSON codec, whose
documented external consumer is that worker process. Schema conformance of a
reply is checked by ``validate_selection_reply`` (or the core's own validator);
a non-``stop`` finish is rejected before any parse. Decoding in the reference
worker is greedy, so ``seed`` is recorded but does not vary the output.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

from metaclaw_core import external_json

CODES = ('CONFIG_INVALID', 'MODEL_PATH_MISSING', 'MODEL_NOT_LISTED', 'PREFLIGHT_REFUSED', 'PREFLIGHT_UNAVAILABLE',
         'STARTUP_TIMEOUT', 'IDENTITY_MISMATCH', 'NOT_WARM', 'BUSY', 'REQUEST_BOUNDS', 'INPUT_TOO_LARGE',
         'OUTPUT_TOO_LARGE', 'CALL_TIMEOUT', 'WORKER_ERROR', 'WORKER_EXITED', 'PROTOCOL_ERROR',
         'REPLY_TRUNCATED', 'REPLY_MALFORMED', 'REPLY_UNKNOWN_EXPERIMENT', 'REPLY_INVALID_REF',
         'REPLY_DUPLICATE_REF', 'REPLY_EXPLANATION_TOO_LONG')
HARD_MAX_OUTPUT_TOKENS, HARD_MAX_INPUT_TOKENS = 200, 32768
DEFAULTS = {'device': 'cuda', 'dtype': 'bfloat16', 'attn': 'sdpa', 'worker_args': [], 'env': {},
            'max_output_tokens': 200, 'max_input_tokens': 4096, 'max_call_seconds': 120.0,
            'startup_timeout_seconds': 180.0, 'cancel_grace_seconds': 10.0, 'stop_timeout_seconds': 30.0,
            'count_timeout_seconds': 30.0, 'max_output_bytes': 16384, 'max_line_bytes': 262144,
            'max_prompt_bytes': 65536, 'stderr_path': None, 'preflight': None, 'request_prefix': 'lm'}
REQUIRED = ('model_name', 'model_path', 'python_executable', 'worker_script', 'expected_parameter_count')
SELECT_KEYS = ('content', 'done_reason', 'model', 'elapsed_seconds', 'prompt_tokens', 'output_tokens')
REPLY_KEYS = ('experiment_id', 'evidence_refs', 'explanation')
MAX_EVIDENCE_REFS, MAX_EXPLANATION = 8, 240
SHORT_OUTPUT_INSTRUCTION = (
    'Reply with one JSON object only, exactly {"experiment_id": <one listed experiment_id>, '
    '"evidence_refs": [<one to eight listed ref ids>], "explanation": <at most 12 words>}. '
    'Every listed experiment is already legal; pick the one the cited evidence favours. '
    'Decide silently: no reasoning, comparison or arithmetic inside any field, no text outside the object.')
_EOF, _TOO_LONG = object(), object()


class LocalModelError(ValueError):
    def __init__(self, code: str, message: str, **detail):
        if code not in CODES:
            raise ValueError(f'unknown local model error code {code!r}')
        super().__init__(message)
        self.code, self.detail = code, detail


def repair_instruction(code: str, message: str) -> str:
    """Fixed caller-owned repair text (route without a decoder grammar)."""
    return (f'Your previous reply was rejected ({code}: {message}). Return only the corrected JSON object with '
            'exactly experiment_id, evidence_refs and explanation; explanation at most 12 words; no reasoning text.')


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def validate_selection_reply(content, done_reason, *, experiment_ids, ref_ids, max_explanation=MAX_EXPLANATION) -> dict:
    """Closed check of a provider reply; the finish reason is judged before the text."""
    if done_reason != 'stop':
        raise LocalModelError('REPLY_TRUNCATED', f'finish reason {done_reason!r} is not stop; the reply is not trusted')
    if not isinstance(content, str) or not content.strip():
        raise LocalModelError('REPLY_MALFORMED', 'reply text is empty')
    try:
        reply = external_json.loads(content, max_bytes=65536)
    except ValueError as exc:
        raise LocalModelError('REPLY_MALFORMED', f'reply is not one JSON object: {exc}') from None
    if not isinstance(reply, dict) or set(reply) != set(REPLY_KEYS):
        raise LocalModelError('REPLY_MALFORMED', 'reply must contain exactly experiment_id, evidence_refs, explanation')
    experiment_id, refs, explanation = reply['experiment_id'], reply['evidence_refs'], reply['explanation']
    if not isinstance(experiment_id, str) or experiment_id not in set(experiment_ids):
        raise LocalModelError('REPLY_UNKNOWN_EXPERIMENT', f'{experiment_id!r} is not a listed experiment')
    if not isinstance(refs, list) or not 1 <= len(refs) <= MAX_EVIDENCE_REFS:
        raise LocalModelError('REPLY_MALFORMED', f'evidence_refs must hold 1..{MAX_EVIDENCE_REFS} references')
    allowed, seen = set(ref_ids), set()
    for ref in refs:
        if not isinstance(ref, str) or ref not in allowed:
            raise LocalModelError('REPLY_INVALID_REF', f'{ref!r} was not supplied as evidence')
        if ref in seen:
            raise LocalModelError('REPLY_DUPLICATE_REF', f'{ref!r} is cited twice')
        seen.add(ref)
    if not isinstance(explanation, str) or not explanation.strip():
        raise LocalModelError('REPLY_MALFORMED', 'explanation must be nonblank text')
    if len(explanation) > max_explanation:
        raise LocalModelError('REPLY_EXPLANATION_TOO_LONG', f'explanation exceeds {max_explanation} characters')
    return {'experiment_id': experiment_id, 'evidence_refs': list(refs), 'explanation': explanation}


def nvidia_smi_snapshot(*, run=subprocess.run, timeout_seconds=20.0) -> dict:
    """Read GPU memory/utilisation through nvidia-smi; unavailable is reported, never guessed."""
    try:
        completed = run(['nvidia-smi', '--query-gpu=memory.total,memory.used,utilization.gpu',
                         '--format=csv,noheader,nounits'], capture_output=True, text=True,
                        timeout=timeout_seconds, check=False)
        fields = [field.strip() for field in completed.stdout.strip().splitlines()[0].split(',')]
        if completed.returncode != 0 or len(fields) != 3:
            raise ValueError(f'nvidia-smi exit {completed.returncode}: {completed.stdout[:200]!r}')
        return {'available': True, 'total_mib': int(fields[0]), 'used_mib': int(fields[1]),
                'util_pct': int(fields[2]), 'source': 'nvidia-smi', 'at': stamp()}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        return {'available': False, 'detail': f'{type(exc).__name__}: {exc}', 'source': 'nvidia-smi', 'at': stamp()}


def _config(config: dict) -> dict:
    if not isinstance(config, dict):
        raise LocalModelError('CONFIG_INVALID', 'config must be a mapping')
    unknown = set(config) - set(REQUIRED) - set(DEFAULTS)
    if unknown:
        raise LocalModelError('CONFIG_INVALID', f'unknown config keys: {sorted(unknown)}')
    merged = {**DEFAULTS, **config}
    for key in REQUIRED:
        if key not in merged:
            raise LocalModelError('CONFIG_INVALID', f'config.{key} is required')
    for key in ('model_name', 'model_path', 'python_executable', 'worker_script', 'device', 'dtype', 'attn', 'request_prefix'):
        if not isinstance(merged[key], str) or not merged[key].strip():
            raise LocalModelError('CONFIG_INVALID', f'config.{key} must be nonblank text')
    if type(merged['expected_parameter_count']) is not int or merged['expected_parameter_count'] <= 0:
        raise LocalModelError('CONFIG_INVALID', 'config.expected_parameter_count must be a positive integer')
    for key, low, high in (('max_output_tokens', 1, HARD_MAX_OUTPUT_TOKENS), ('max_input_tokens', 1, HARD_MAX_INPUT_TOKENS),
                           ('max_output_bytes', 1, 1 << 20), ('max_line_bytes', 1024, 8 << 20), ('max_prompt_bytes', 1, 4 << 20)):
        if type(merged[key]) is not int or not low <= merged[key] <= high:
            raise LocalModelError('CONFIG_INVALID', f'config.{key} must be an integer {low}..{high}')
    if merged['max_output_bytes'] > merged['max_line_bytes']:
        raise LocalModelError('CONFIG_INVALID', 'config.max_output_bytes cannot exceed max_line_bytes')
    for key in ('max_call_seconds', 'startup_timeout_seconds', 'cancel_grace_seconds', 'stop_timeout_seconds', 'count_timeout_seconds'):
        value = merged[key]
        if type(value) not in (int, float) or not 0 < value <= 86400:
            raise LocalModelError('CONFIG_INVALID', f'config.{key} must be a positive number of seconds')
    if not isinstance(merged['worker_args'], list) or not all(isinstance(item, str) for item in merged['worker_args']):
        raise LocalModelError('CONFIG_INVALID', 'config.worker_args must be a list of text')
    if not isinstance(merged['env'], dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in merged['env'].items()):
        raise LocalModelError('CONFIG_INVALID', 'config.env must map text to text')
    if merged['stderr_path'] is not None and not isinstance(merged['stderr_path'], str):
        raise LocalModelError('CONFIG_INVALID', 'config.stderr_path must be a file path or null')
    preflight = merged['preflight']
    if preflight is not None and (not isinstance(preflight, dict) or set(preflight) != {'max_used_mib', 'max_util_pct'}
                                  or any(type(preflight[k]) is not int or preflight[k] < 0 for k in preflight)):
        raise LocalModelError('CONFIG_INVALID', 'config.preflight must be null or {max_used_mib, max_util_pct} integers')
    return merged


class LocalModelProvider:
    """One hidden resident worker, strictly serial requests, own-child process ownership only."""

    def __init__(self, config: dict, *, preflight=nvidia_smi_snapshot, popen=subprocess.Popen):
        self.config = _config(config)
        self._preflight, self._popen = preflight, popen
        self._lock = threading.RLock()
        self._process = self._reader = self._queue = self._stderr = None
        self._ready = self._observed = None
        self._dead = None
        self._counter = 0
        self._requests: list[dict] = []
        self._totals = {'warm_calls': 0, 'select_calls': 0, 'select_completed': 0, 'select_failed': 0,
                        'prompt_tokens': 0, 'output_tokens': 0, 'generate_seconds': 0.0, 'wall_seconds': 0.0,
                        'count_calls': 0, 'ping_calls': 0, 'stale_replies': 0, 'cancels': 0,
                        'cancels_acknowledged': 0, 'terminations': 0}

    # ------------------------------------------------------------------ SelectionModel surface
    def discover(self) -> list[dict]:
        """List the configured model only when its local checkpoint config resolves; never substitutes."""
        try:
            self._model_config()
        except LocalModelError as exc:
            if exc.code == 'MODEL_PATH_MISSING':
                return []
            raise
        return [{'name': self.config['model_name'], 'digest': None}]

    def warm(self, name: str) -> dict:
        if name != self.config['model_name']:
            raise LocalModelError('MODEL_NOT_LISTED', f'{name!r} is not the configured local model; no substitution')
        with self._lock:
            if self.alive() and self._ready is not None:
                receipt = self._begin('warm')
                self._finish(receipt, outcome='already_resident', elapsed=0.0)
                return {**self._ready, 'elapsed_seconds': 0.0, 'request_id': receipt['request_id'],
                        'already_resident': True, 'preflight': {'status': 'not_repeated'}}
            expected = self._model_config()
            receipt = self._begin('warm')
            self._totals['warm_calls'] += 1
            started = time.perf_counter()
            try:
                preflight = self._run_preflight()
                self._spawn()
                ready = self._recv(receipt['request_id'], want='ready', deadline=started + self.config['startup_timeout_seconds'],
                                   timeout_code='STARTUP_TIMEOUT', startup=True)
                self._check_identity(ready, expected)
            except LocalModelError as exc:
                self._finish(receipt, outcome=f'error:{exc.code}', elapsed=time.perf_counter() - started)
                self._terminate('startup failure ' + exc.code)
                self._close()
                raise
            elapsed = time.perf_counter() - started
            self._ready = {key: value for key, value in ready.items() if key != 'event'}
            self._observed = {key: self._ready.get(key) for key in (
                'model_path', 'architecture', 'model_type', 'parameter_count', 'dtype', 'device', 'attn_implementation',
                'tokenizer_class', 'torch', 'transformers', 'pid')}
            self._finish(receipt, outcome='ok', elapsed=elapsed)
            return {**self._ready, 'elapsed_seconds': round(elapsed, 3), 'request_id': receipt['request_id'],
                    'already_resident': False, 'preflight': preflight}

    def select(self, *, system: str, user: str, schema: dict, seed: int, output_tokens: int, context_tokens: int,
               timeout_seconds: float, request_id: str | None = None) -> dict:
        cfg = self.config
        if not isinstance(system, str) or not system.strip() or not isinstance(user, str) or not user.strip():
            raise LocalModelError('REQUEST_BOUNDS', 'system and user must be nonblank text')
        if not isinstance(schema, dict):
            raise LocalModelError('REQUEST_BOUNDS', 'schema must be a mapping (recorded; validation is code-side)')
        if type(seed) is not int or seed < 0:
            raise LocalModelError('REQUEST_BOUNDS', 'seed must be a nonnegative integer')
        if type(output_tokens) is not int or not 1 <= output_tokens <= cfg['max_output_tokens']:
            raise LocalModelError('REQUEST_BOUNDS', f'output_tokens must be 1..{cfg["max_output_tokens"]}')
        if type(context_tokens) is not int or not 1 <= context_tokens <= cfg['max_input_tokens']:
            raise LocalModelError('REQUEST_BOUNDS', f'context_tokens must be 1..{cfg["max_input_tokens"]}')
        if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= cfg['max_call_seconds']:
            raise LocalModelError('REQUEST_BOUNDS', f'timeout_seconds must be within 0..{cfg["max_call_seconds"]}')
        prompt_bytes = len(system.encode('utf-8')) + len(user.encode('utf-8'))
        if prompt_bytes > cfg['max_prompt_bytes']:
            raise LocalModelError('REQUEST_BOUNDS', f'prompt is {prompt_bytes} bytes; bound is {cfg["max_prompt_bytes"]}')
        if not self._lock.acquire(blocking=False):
            raise LocalModelError('BUSY', 'another request is in flight; requests are strictly serial')
        try:
            self._require_warm()
            receipt = self._begin('select', request_id=request_id, seed=seed)
            self._totals['select_calls'] += 1
            started = time.perf_counter()
            try:
                self._send({'op': 'generate', 'id': receipt['request_id'],
                            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                            'max_new_tokens': output_tokens, 'max_input_tokens': context_tokens, 'seed': seed})
                try:
                    result = self._recv(receipt['request_id'], want='result', deadline=started + float(timeout_seconds),
                                        timeout_code='CALL_TIMEOUT')
                except LocalModelError as exc:
                    if exc.code == 'CALL_TIMEOUT':
                        acknowledged = self._cancel(receipt['request_id'])
                        receipt['cancel_acknowledged'] = acknowledged
                        raise LocalModelError('CALL_TIMEOUT', f'no reply within {timeout_seconds} s; cancel acknowledged={acknowledged}',
                                              cancel_acknowledged=acknowledged) from None
                    raise
                text = result.get('text')
                if not isinstance(text, str):
                    raise LocalModelError('PROTOCOL_ERROR', 'result.text must be text')
                reply_bytes = len(text.encode('utf-8'))
                if reply_bytes > cfg['max_output_bytes']:
                    raise LocalModelError('OUTPUT_TOO_LARGE', f'reply is {reply_bytes} bytes; bound is {cfg["max_output_bytes"]}')
                finish = result.get('finish_reason')
                done_reason = {'eos': 'stop', 'length': 'length'}.get(finish, str(finish))
                prompt_tokens = result.get('input_tokens') if type(result.get('input_tokens')) is int else None
                out_tokens = result.get('output_tokens') if type(result.get('output_tokens')) is int else None
                generate_seconds = float(result.get('generate_s') or 0.0)
            except LocalModelError as exc:
                self._totals['select_failed'] += 1
                self._finish(receipt, outcome=f'error:{exc.code}', elapsed=time.perf_counter() - started)
                raise
            elapsed = time.perf_counter() - started
            self._totals['select_completed'] += 1
            self._totals['prompt_tokens'] += prompt_tokens or 0
            self._totals['output_tokens'] += out_tokens or 0
            self._totals['generate_seconds'] += generate_seconds
            self._finish(receipt, outcome='ok', elapsed=elapsed, input_tokens=prompt_tokens, output_tokens=out_tokens,
                         done_reason=done_reason, generate_seconds=generate_seconds, reply_bytes=reply_bytes,
                         worker_peak_gpu_alloc_mib=result.get('peak_gpu_alloc_mib'), worker_rss_mib=result.get('rss_mib'))
            return {'content': text, 'done_reason': done_reason, 'model': cfg['model_name'],
                    'elapsed_seconds': round(elapsed, 3), 'prompt_tokens': prompt_tokens, 'output_tokens': out_tokens}
        finally:
            self._lock.release()

    def count_tokens(self, text: str) -> int:
        if not isinstance(text, str):
            raise LocalModelError('REQUEST_BOUNDS', 'text must be a string')
        return self._count({'text': text})

    def count_prompt_tokens(self, system: str, user: str) -> int:
        """Exact token count of the framed chat prompt, as the worker's generate will see it."""
        if not isinstance(system, str) or not isinstance(user, str):
            raise LocalModelError('REQUEST_BOUNDS', 'system and user must be strings')
        return self._count({'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]})

    # ------------------------------------------------------------------ lifecycle and receipts
    def ping(self, timeout_seconds: float = 5.0) -> dict:
        with self._lock:
            self._require_warm()
            receipt = self._begin('ping')
            self._totals['ping_calls'] += 1
            started = time.perf_counter()
            try:
                self._send({'op': 'ping', 'id': receipt['request_id']})
                pong = self._recv(receipt['request_id'], want='pong', deadline=started + float(timeout_seconds),
                                  timeout_code='CALL_TIMEOUT')
            except LocalModelError as exc:
                self._finish(receipt, outcome=f'error:{exc.code}', elapsed=time.perf_counter() - started)
                raise
            self._finish(receipt, outcome='ok', elapsed=time.perf_counter() - started)
            return {'busy': bool(pong.get('busy')), 'request_id': receipt['request_id']}

    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None and self._dead is None

    def identity(self) -> dict:
        expected = {'model_name': self.config['model_name'], 'model_path': self.config['model_path'],
                    'expected_parameter_count': self.config['expected_parameter_count'], 'digest': None,
                    'python_executable': self.config['python_executable'], 'worker_script': self.config['worker_script']}
        try:
            expected.update(self._model_config())
        except LocalModelError as exc:
            expected['config_error'] = exc.code
        observed = self._observed  # retained after stop() so cost receipts keep the identity they were charged against
        return {'expected': expected, 'observed': observed, 'bound': observed is not None, 'resident': self._ready is not None}

    def costs(self) -> dict:
        return {'model': self.config['model_name'], 'identity': self.identity(), 'requests': [dict(r) for r in self._requests],
                'totals': dict(self._totals), 'alive': self.alive(), 'dead_reason': self._dead}

    def stop(self, timeout_seconds: float | None = None) -> dict:
        timeout = float(self.config['stop_timeout_seconds'] if timeout_seconds is None else timeout_seconds)
        with self._lock:
            if self._process is None:
                return {'status': 'not_running', 'exit_code': None}
            receipt = self._begin('shutdown')
            started = time.perf_counter()
            status, exit_code = 'graceful', None
            try:
                if self._dead is None and self._process.poll() is None:
                    self._send({'op': 'shutdown', 'id': receipt['request_id']})
                    self._recv(receipt['request_id'], want='bye', deadline=started + timeout, timeout_code='CALL_TIMEOUT')
                exit_code = self._process.wait(timeout=max(0.1, timeout - (time.perf_counter() - started)))
            except (LocalModelError, subprocess.TimeoutExpired) as exc:
                status = f'terminated:{getattr(exc, "code", type(exc).__name__)}'
                exit_code = self._terminate('shutdown failure')
            self._close()
            self._finish(receipt, outcome=status, elapsed=time.perf_counter() - started, exit_code=exit_code)
            return {'status': status, 'exit_code': exit_code, 'request_id': receipt['request_id']}

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.stop()

    # ------------------------------------------------------------------ internals
    def _model_config(self) -> dict:
        path = Path(self.config['model_path'])
        config_path = path / 'config.json'
        if not path.is_dir() or not config_path.is_file():
            raise LocalModelError('MODEL_PATH_MISSING', f'{path} has no config.json; nothing is downloaded or guessed')
        try:
            data = external_json.loads(config_path.read_bytes(), max_bytes=1 << 20)
        except (OSError, ValueError) as exc:
            raise LocalModelError('CONFIG_INVALID', f'unreadable model config.json: {exc}') from None
        architectures = data.get('architectures') if isinstance(data, dict) else None
        if not isinstance(architectures, list) or not architectures or not isinstance(architectures[0], str):
            raise LocalModelError('CONFIG_INVALID', 'model config.json declares no architectures')
        model_type = data.get('model_type')
        return {'architecture': architectures[0], 'model_type': model_type if isinstance(model_type, str) else None,
                'resolved_model_path': str(path.resolve())}

    def _check_identity(self, ready: dict, expected: dict) -> None:
        mismatches = {}
        if ready.get('architecture') != expected['architecture']:
            mismatches['architecture'] = [expected['architecture'], ready.get('architecture')]
        if expected['model_type'] is not None and ready.get('model_type') != expected['model_type']:
            mismatches['model_type'] = [expected['model_type'], ready.get('model_type')]
        if ready.get('parameter_count') != self.config['expected_parameter_count']:
            mismatches['parameter_count'] = [self.config['expected_parameter_count'], ready.get('parameter_count')]
        observed_path = ready.get('model_path')
        try:
            same_path = isinstance(observed_path, str) and Path(observed_path).resolve() == Path(expected['resolved_model_path'])
        except OSError:
            same_path = False
        if not same_path:
            mismatches['model_path'] = [expected['resolved_model_path'], observed_path]
        if mismatches:
            raise LocalModelError('IDENTITY_MISMATCH', f'worker identity differs from configuration: {mismatches}',
                                  mismatches=mismatches)

    def _run_preflight(self) -> dict:
        limits = self.config['preflight']
        if limits is None:
            return {'status': 'not_configured'}
        snapshot = self._preflight()
        if not isinstance(snapshot, dict) or not snapshot.get('available'):
            raise LocalModelError('PREFLIGHT_UNAVAILABLE', f'resource preflight unavailable: {snapshot!r}; refusing to spawn')
        used, util = snapshot.get('used_mib'), snapshot.get('util_pct')
        if type(used) is not int or type(util) is not int:
            raise LocalModelError('PREFLIGHT_UNAVAILABLE', f'resource preflight incomplete: {snapshot!r}')
        if used > limits['max_used_mib'] or util > limits['max_util_pct']:
            raise LocalModelError('PREFLIGHT_REFUSED', f'GPU busy: {used} MiB used / {util} % util exceeds {limits}',
                                  snapshot=snapshot)
        return {'status': 'passed', 'limits': dict(limits), 'snapshot': snapshot}

    def _spawn(self) -> None:
        cfg = self.config
        command = [cfg['python_executable'], '-X', 'utf8', '-u', cfg['worker_script'], *cfg['worker_args'],
                   '--model-path', cfg['model_path'], '--device', cfg['device'], '--dtype', cfg['dtype'], '--attn', cfg['attn'],
                   '--max-new-tokens-cap', str(cfg['max_output_tokens']), '--max-input-tokens-cap', str(cfg['max_input_tokens'])]
        env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUTF8': '1', **cfg['env']}
        if self._process is not None:  # a dead or abandoned earlier child: release it before any respawn
            self._terminate('respawn')
            self._close()
        stderr_target = cfg['stderr_path'] or os.devnull
        self._stderr = open(stderr_target, 'ab')
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
        self._dead, self._ready = None, None
        try:
            self._process = self._popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
                                        creationflags=creationflags, env=env, shell=False, close_fds=True)
        except OSError as exc:
            self._close()
            raise LocalModelError('WORKER_EXITED', f'worker could not be started: {exc}') from None
        self._queue = queue.Queue()
        self._reader = threading.Thread(target=_read_lines, args=(self._process.stdout, self._queue, cfg['max_line_bytes']),
                                        name='local-model-reader', daemon=True)
        self._reader.start()

    def _send(self, message: dict) -> None:
        if self._dead is not None:
            raise LocalModelError('WORKER_EXITED', f'worker is not usable: {self._dead}')
        try:
            self._process.stdin.write((json.dumps(message, ensure_ascii=True) + '\n').encode('utf-8'))
            self._process.stdin.flush()
        except (OSError, ValueError) as exc:
            self._dead = f'stdin closed: {exc}'
            raise LocalModelError('WORKER_EXITED', f'worker stdin is closed (exit code {self._process.poll()})') from None

    def _recv(self, request_id, *, want: str, deadline: float, timeout_code: str, startup: bool = False) -> dict:
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise LocalModelError(timeout_code, f'no {want!r} for {request_id} before the deadline')
            try:
                item = self._queue.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                continue
            if item is _EOF:
                code = self._process.poll() if self._process.poll() is not None else self._wait_exit(2.0)
                self._dead = f'stdout EOF, exit code {code}'
                raise LocalModelError('WORKER_EXITED', f'worker exited (code {code}) while awaiting {want!r} for {request_id}',
                                      exit_code=code)
            if item is _TOO_LONG:
                self._terminate('worker line exceeded max_line_bytes')
                raise LocalModelError('PROTOCOL_ERROR', f'worker line exceeded {self.config["max_line_bytes"]} bytes; worker terminated')
            try:
                message = external_json.loads(item, max_bytes=self.config['max_line_bytes'])
            except ValueError as exc:
                self._terminate('worker line is not JSON')
                raise LocalModelError('PROTOCOL_ERROR', f'worker line is not valid JSON: {exc}; worker terminated') from None
            if not isinstance(message, dict) or not isinstance(message.get('event'), str):
                self._terminate('worker line is not an event object')
                raise LocalModelError('PROTOCOL_ERROR', 'worker line is not an event object; worker terminated')
            event, reply_id = message['event'], message.get('id')
            if startup and event == 'error' and reply_id is None:
                raise LocalModelError('WORKER_ERROR', f'worker failed at startup: {message.get("error")}', worker=message)
            if startup and event == 'ready':
                return message
            if reply_id != request_id:
                self._totals['stale_replies'] += 1
                self._requests.append({'request_id': request_id, 'kind': 'stale_reply', 'at': stamp(), 'event': event,
                                       'stale_id': reply_id})
                continue
            if event == 'error':
                code = 'INPUT_TOO_LARGE' if message.get('code') == 'input_too_large' else 'WORKER_ERROR'
                raise LocalModelError(code, f'worker error for {request_id}: {message.get("error")}', worker=message)
            if event != want:
                raise LocalModelError('PROTOCOL_ERROR', f'expected {want!r} for {request_id}, got {event!r}')
            return message

    def _cancel(self, request_id) -> bool:
        """Ask the worker to abandon the in-flight id; keep it only if it acknowledges in time."""
        self._totals['cancels'] += 1
        try:
            self._send({'op': 'cancel', 'id': request_id})
            deadline = time.perf_counter() + self.config['cancel_grace_seconds']
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    item = self._queue.get(timeout=min(remaining, 0.5))
                except queue.Empty:
                    continue
                if item is _EOF or item is _TOO_LONG:
                    break
                try:
                    message = external_json.loads(item, max_bytes=self.config['max_line_bytes'])
                except ValueError:
                    break
                if isinstance(message, dict) and message.get('id') == request_id and message.get('event') in ('cancelled', 'result'):
                    self._totals['cancels_acknowledged'] += 1
                    self._requests.append({'request_id': request_id, 'kind': 'cancel', 'at': stamp(),
                                           'acknowledged_event': message.get('event'),
                                           'output_tokens': message.get('output_tokens')})
                    return True
        except LocalModelError:
            pass
        self._requests.append({'request_id': request_id, 'kind': 'cancel', 'at': stamp(), 'acknowledged_event': None})
        self._terminate(f'cancel of {request_id} not acknowledged')
        return False

    def _count(self, payload: dict) -> int:
        with self._lock:
            self._require_warm()
            receipt = self._begin('count')
            self._totals['count_calls'] += 1
            started = time.perf_counter()
            try:
                self._send({'op': 'count', 'id': receipt['request_id'], **payload})
                reply = self._recv(receipt['request_id'], want='count', deadline=started + self.config['count_timeout_seconds'],
                                   timeout_code='CALL_TIMEOUT')
                tokens = reply.get('tokens')
                if type(tokens) is not int or tokens < 0:
                    raise LocalModelError('PROTOCOL_ERROR', 'count reply must carry a nonnegative integer tokens field')
            except LocalModelError as exc:
                self._finish(receipt, outcome=f'error:{exc.code}', elapsed=time.perf_counter() - started)
                raise
            self._finish(receipt, outcome='ok', elapsed=time.perf_counter() - started, tokens=tokens, framed=bool(reply.get('framed')))
            return tokens

    def _require_warm(self) -> None:
        if self._process is None or self._ready is None:
            raise LocalModelError('NOT_WARM', 'call warm(name) first')
        if self._dead is not None or self._process.poll() is not None:
            self._dead = self._dead or f'exited with code {self._process.poll()}'
            raise LocalModelError('WORKER_EXITED', f'worker is not usable: {self._dead}; warm() again')

    def _terminate(self, reason: str):
        """Stop the provider's own child only; never any other process."""
        process = self._process
        if process is None:
            return None
        self._dead = self._dead or reason
        exit_code = process.poll()
        if exit_code is None:
            self._totals['terminations'] += 1
            try:
                process.terminate()
                exit_code = process.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                    exit_code = process.wait(timeout=5.0)
                except (OSError, subprocess.TimeoutExpired):
                    exit_code = None
        return exit_code

    def _wait_exit(self, timeout: float):
        try:
            return self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def _close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            for stream in (process.stdin, process.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
        if self._stderr is not None:
            try:
                self._stderr.close()
            except OSError:
                pass
            self._stderr = None
        if self._reader is not None:
            self._reader.join(timeout=2.0)
            self._reader = None
        self._queue, self._ready = None, None
        self._dead = self._dead or 'stopped'

    def _begin(self, kind: str, *, request_id=None, **extra) -> dict:
        self._counter += 1
        rid = request_id if isinstance(request_id, str) and request_id.strip() else f'{self.config["request_prefix"]}-{kind}-{self._counter:05d}'
        receipt = {'request_id': rid, 'kind': kind, 'started_at': stamp(), **extra}
        self._requests.append(receipt)
        return receipt

    def _finish(self, receipt: dict, *, outcome: str, elapsed: float, **fields) -> None:
        receipt.update({'outcome': outcome, 'elapsed_seconds': round(elapsed, 3), **fields})
        if receipt['kind'] in ('warm', 'select'):
            self._totals['wall_seconds'] += elapsed


def _read_lines(stream, out: queue.Queue, max_line_bytes: int) -> None:
    """Background reader: bounded lines into a queue; EOF and overlong lines are sentinels."""
    try:
        while True:
            line = stream.readline(max_line_bytes + 1)
            if not line:
                out.put(_EOF)
                return
            if len(line) > max_line_bytes or not line.endswith(b'\n'):
                if len(line) > max_line_bytes:
                    out.put(_TOO_LONG)
                    return
                out.put(_EOF)  # partial final line without newline: the writer went away
                return
            out.put(line)
    except (OSError, ValueError):
        out.put(_EOF)
