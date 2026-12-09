"""LocalModelProvider contract tests against a fake stdlib worker: no model, no GPU, no scratch imports."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from metaclaw_core.ado import local_model
from metaclaw_core.ado.local_model import (LocalModelError, LocalModelProvider, nvidia_smi_snapshot,
                                           repair_instruction, validate_selection_reply)

FAKE_WORKER = r'''
import json, os, queue, sys, threading, time
mode = sys.argv[1]
model_path = sys.argv[sys.argv.index("--model-path") + 1]
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
inbox, cancel, state = queue.Queue(), threading.Event(), {"current": None}
def reader():
    for raw in sys.stdin:
        try:
            m = json.loads(raw)
        except Exception:
            emit({"event": "error", "id": None, "code": "bad_request", "error": "bad json"}); continue
        op = m.get("op")
        if op == "ping":
            emit({"event": "pong", "id": m.get("id"), "busy": state["current"] is not None}); continue
        if op == "cancel":
            if mode != "ignore-cancel" and m.get("id") == state["current"]:
                cancel.set()
            continue
        if op == "shutdown":
            cancel.set()
        inbox.put(m)
    inbox.put(None)
threading.Thread(target=reader, daemon=True).start()
if mode == "slow-ready":
    time.sleep(30)
if mode == "exit-before-ready":
    sys.exit(3)
if mode == "startup-error":
    emit({"event": "error", "id": None, "code": "startup", "error": "no such architecture"}); sys.exit(3)
if mode == "garbage-ready":
    sys.stdout.write("not json at all\n"); sys.stdout.flush(); time.sleep(5); sys.exit(0)
ready = {"event": "ready", "pid": os.getpid(), "model_path": model_path, "architecture": "FakeForConditionalGeneration",
         "model_type": "fake", "parameter_count": 1234, "dtype": "torch.bfloat16", "device": "cpu",
         "attn_implementation": "sdpa", "tokenizer_class": "FakeTokenizer", "has_chat_template": True,
         "eos_token_ids": [2], "pad_token_id": 0, "caps": {"max_new_tokens": 200, "max_input_tokens": 4096},
         "cold_load_total_s": 0.01, "torch": "fake", "transformers": "fake"}
if mode == "wrong-identity":
    ready["parameter_count"] = 99
if mode == "wrong-architecture":
    ready["architecture"] = "OtherModel"
emit(ready)
while True:
    m = inbox.get()
    if m is None:
        sys.exit(0)
    op, rid = m.get("op"), m.get("id")
    if op == "shutdown":
        if mode == "no-bye":
            time.sleep(30)
        emit({"event": "bye", "id": rid}); sys.exit(0)
    if op == "count":
        text = m.get("text") if "text" in m else " ".join(x["content"] for x in m["messages"])
        emit({"event": "count", "id": rid, "tokens": len(text.split()), "framed": "messages" in m}); continue
    if op != "generate":
        emit({"event": "error", "id": rid, "code": "unknown_op", "error": "unknown op"}); continue
    user = m["messages"][-1]["content"]
    if mode == "die-mid-request":
        os._exit(5)
    if mode == "error-event":
        emit({"event": "error", "id": rid, "code": "generation", "error": "boom"}); continue
    if mode == "input-too-large":
        emit({"event": "error", "id": rid, "code": "input_too_large", "error": "input_tokens 5000 exceeds cap"}); continue
    if mode == "long-line":
        sys.stdout.write("x" * 70000 + "\n"); sys.stdout.flush(); continue
    if mode == "wrong-event":
        emit({"event": "pong", "id": rid}); continue
    if mode == "stale-first":
        emit({"event": "result", "id": "stale-0001", "text": "{}", "input_tokens": 1, "output_tokens": 1,
              "finish_reason": "eos", "generate_s": 0.0})
    sleep = float(user.split("SLEEP:")[1].split()[0]) if "SLEEP:" in user else 0.0
    state["current"] = rid; cancel.clear(); t0 = time.time()
    while time.time() - t0 < sleep and not cancel.is_set():
        time.sleep(0.02)
    state["current"] = None
    if cancel.is_set():
        emit({"event": "cancelled", "id": rid, "output_tokens": 3, "generate_s": round(time.time() - t0, 3)}); continue
    if mode == "huge-output":
        text = "x" * 300
    else:
        text = json.dumps({"experiment_id": "exp-a", "evidence_refs": ["obs:p"], "explanation": "synthetic fake"})
    emit({"event": "result", "id": rid, "text": text, "input_tokens": len(user.split()) + 7, "output_tokens": 7,
          "finish_reason": "length" if "FINISH:length" in user else "eos", "generate_s": round(time.time() - t0, 3),
          "tokens_per_s": 1.0, "seed": m.get("seed")})
'''


@pytest.fixture
def fixture_paths(tmp_path):
    worker = tmp_path / 'fake_worker.py'
    worker.write_text(FAKE_WORKER, encoding='utf-8')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps({'architectures': ['FakeForConditionalGeneration'], 'model_type': 'fake'}),
                                       encoding='utf-8')
    return {'worker': worker, 'model': model, 'stderr': tmp_path / 'worker-stderr.txt'}


def make_config(paths, mode='normal', **overrides):
    config = {'model_name': 'fake-local', 'model_path': str(paths['model']), 'python_executable': sys.executable,
              'worker_script': str(paths['worker']), 'worker_args': [mode], 'expected_parameter_count': 1234,
              'device': 'cpu', 'stderr_path': str(paths['stderr']), 'startup_timeout_seconds': 20.0,
              'max_call_seconds': 30.0, 'cancel_grace_seconds': 3.0, 'stop_timeout_seconds': 5.0, 'count_timeout_seconds': 5.0,
              'max_line_bytes': 65536, 'max_output_bytes': 200}
    config.update(overrides)
    return config


def provider_for(paths, mode='normal', **overrides):
    return LocalModelProvider(make_config(paths, mode, **overrides))


def select(provider, user='pick one', timeout=10.0, **overrides):
    arguments = {'system': 'system text', 'user': user, 'schema': {'type': 'object'}, 'seed': 7, 'output_tokens': 50,
                 'context_tokens': 4096, 'timeout_seconds': timeout}
    arguments.update(overrides)
    return provider.select(**arguments)


def pid_alive(pid):
    if os.name == 'nt':
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True, check=False).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def await_gone(pid, timeout=10.0):
    deadline = time.monotonic() + timeout
    while pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not pid_alive(pid), f'own worker {pid} still alive'


# ----------------------------------------------------------------------------- configuration and identity
def test_config_rejects_unknown_keys_missing_required_and_bad_bounds(fixture_paths):
    with pytest.raises(LocalModelError) as error:
        LocalModelProvider(make_config(fixture_paths, bogus=1))
    assert error.value.code == 'CONFIG_INVALID'
    for key in local_model.REQUIRED:
        config = make_config(fixture_paths)
        del config[key]
        with pytest.raises(LocalModelError, match=key):
            LocalModelProvider(config)
    for key, value in (('max_output_tokens', 201), ('max_input_tokens', 0), ('max_call_seconds', 0), ('preflight', {'max_used_mib': 1}),
                       ('expected_parameter_count', 12.0), ('worker_args', 'x'), ('env', {'A': 1}), ('max_output_bytes', 70000)):
        with pytest.raises(LocalModelError) as error:
            LocalModelProvider(make_config(fixture_paths, **{key: value}))
        assert error.value.code == 'CONFIG_INVALID', key
    assert LocalModelProvider(make_config(fixture_paths)).config['max_output_tokens'] == 200


def test_discover_reads_config_json_and_is_empty_without_checkpoint(fixture_paths, tmp_path):
    provider = provider_for(fixture_paths)
    assert provider.discover() == [{'name': 'fake-local', 'digest': None}]
    identity = provider.identity()
    assert identity['expected']['architecture'] == 'FakeForConditionalGeneration'
    assert identity['expected']['model_type'] == 'fake' and identity['expected']['digest'] is None
    assert identity['observed'] is None and identity['bound'] is False
    missing = provider_for(fixture_paths, model_path=str(tmp_path / 'absent'))
    assert missing.discover() == []
    with pytest.raises(LocalModelError) as error:
        missing.warm('fake-local')
    assert error.value.code == 'MODEL_PATH_MISSING'
    (fixture_paths['model'] / 'config.json').write_text('{"model_type": "fake"}', encoding='utf-8')
    with pytest.raises(LocalModelError) as error:
        provider.discover()
    assert error.value.code == 'CONFIG_INVALID'


def test_warm_rejects_other_names_and_binds_identity(fixture_paths):
    provider = provider_for(fixture_paths)
    with pytest.raises(LocalModelError) as error:
        provider.warm('some-other-model')
    assert error.value.code == 'MODEL_NOT_LISTED'
    with provider:
        receipt = provider.warm('fake-local')
        assert receipt['architecture'] == 'FakeForConditionalGeneration' and receipt['parameter_count'] == 1234
        assert receipt['already_resident'] is False and receipt['elapsed_seconds'] > 0
        assert receipt['preflight'] == {'status': 'not_configured'} and receipt['request_id'] == 'lm-warm-00001'
        assert provider.alive() and provider.identity()['bound'] is True and provider.identity()['resident'] is True
        again = provider.warm('fake-local')
        assert again['already_resident'] is True and again['elapsed_seconds'] == 0.0
        assert provider.costs()['totals']['warm_calls'] == 1
    assert not provider.alive()
    identity = provider.costs()['identity']  # retained after stop: receipts stay bound to the charged identity
    assert identity['bound'] is True and identity['resident'] is False
    assert identity['observed']['architecture'] == 'FakeForConditionalGeneration' and identity['observed']['parameter_count'] == 1234


@pytest.mark.parametrize('mode,field', [('wrong-identity', 'parameter_count'), ('wrong-architecture', 'architecture')])
def test_identity_mismatch_fails_closed_and_stops_own_child(fixture_paths, mode, field):
    provider = provider_for(fixture_paths, mode)
    with pytest.raises(LocalModelError) as error:
        provider.warm('fake-local')
    assert error.value.code == 'IDENTITY_MISMATCH' and field in error.value.detail['mismatches']
    assert not provider.alive()
    assert provider.costs()['requests'][0]['outcome'] == 'error:IDENTITY_MISMATCH'


def test_preflight_refuses_busy_gpu_and_unavailable_tool(fixture_paths):
    limits = {'max_used_mib': 4000, 'max_util_pct': 20}
    busy = LocalModelProvider(make_config(fixture_paths, preflight=limits),
                              preflight=lambda: {'available': True, 'used_mib': 9000, 'util_pct': 1, 'total_mib': 32000})
    with pytest.raises(LocalModelError) as error:
        busy.warm('fake-local')
    assert error.value.code == 'PREFLIGHT_REFUSED' and not busy.alive()
    missing = LocalModelProvider(make_config(fixture_paths, preflight=limits), preflight=lambda: {'available': False, 'detail': 'no nvidia-smi'})
    with pytest.raises(LocalModelError) as error:
        missing.warm('fake-local')
    assert error.value.code == 'PREFLIGHT_UNAVAILABLE'
    idle = LocalModelProvider(make_config(fixture_paths, preflight=limits),
                              preflight=lambda: {'available': True, 'used_mib': 1300, 'util_pct': 1, 'total_mib': 32000})
    with idle:
        receipt = idle.warm('fake-local')
    assert receipt['preflight']['status'] == 'passed' and receipt['preflight']['snapshot']['used_mib'] == 1300


def test_nvidia_smi_snapshot_parses_and_reports_unavailable():
    def run_ok(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout='32607, 1315, 1\n', stderr='')
    snapshot = nvidia_smi_snapshot(run=run_ok)
    assert snapshot['available'] and snapshot['used_mib'] == 1315 and snapshot['util_pct'] == 1

    def run_missing(*args, **kwargs):
        raise FileNotFoundError('nvidia-smi')
    assert nvidia_smi_snapshot(run=run_missing)['available'] is False


# ----------------------------------------------------------------------------- select contract
def test_select_round_trip_costs_and_token_counts(fixture_paths):
    with provider_for(fixture_paths) as provider:
        provider.warm('fake-local')
        reply = select(provider, user='alpha beta gamma')
        assert set(reply) == set(local_model.SELECT_KEYS)
        assert reply['done_reason'] == 'stop' and reply['model'] == 'fake-local'
        assert reply['prompt_tokens'] == 10 and reply['output_tokens'] == 7
        assert json.loads(reply['content'])['experiment_id'] == 'exp-a'
        truncated = select(provider, user='FINISH:length')
        assert truncated['done_reason'] == 'length'
        assert provider.count_tokens('one two three') == 3
        assert provider.count_prompt_tokens('sys', 'a b') == 3
        assert provider.ping()['busy'] is False
        explicit = select(provider, request_id='run1-select-00009')
        assert explicit['done_reason'] == 'stop'
    costs = provider.costs()
    kinds = [(r['request_id'], r['kind']) for r in costs['requests']]
    assert kinds[:2] == [('lm-warm-00001', 'warm'), ('lm-select-00002', 'select')]
    assert ('run1-select-00009', 'select') in kinds
    totals = costs['totals']
    assert totals['select_calls'] == 3 and totals['select_completed'] == 3 and totals['select_failed'] == 0
    assert totals['count_calls'] == 2 and totals['ping_calls'] == 1 and totals['warm_calls'] == 1
    assert totals['output_tokens'] == 21 and totals['stale_replies'] == 0
    select_rows = [r for r in costs['requests'] if r['kind'] == 'select']
    assert select_rows[0]['seed'] == 7 and select_rows[0]['done_reason'] == 'stop' and select_rows[1]['done_reason'] == 'length'
    assert costs['requests'][-1]['kind'] == 'shutdown' and costs['requests'][-1]['outcome'] == 'graceful'
    assert costs['requests'][-1]['exit_code'] == 0


def test_select_requires_warm_and_enforces_request_bounds(fixture_paths):
    provider = provider_for(fixture_paths)
    with pytest.raises(LocalModelError) as error:
        select(provider)
    assert error.value.code == 'NOT_WARM'
    with pytest.raises(LocalModelError) as error:
        provider.count_tokens('x')
    assert error.value.code == 'NOT_WARM'
    with provider:
        provider.warm('fake-local')
        for overrides in ({'output_tokens': 201}, {'output_tokens': 0}, {'context_tokens': 4097}, {'timeout_seconds': 31},
                          {'timeout_seconds': 0}, {'seed': -1}, {'user': '  '}, {'schema': []}, {'user': 'x' * 70000}):
            with pytest.raises(LocalModelError) as error:
                select(provider, **overrides)
            assert error.value.code == 'REQUEST_BOUNDS', overrides
        assert provider.costs()['totals']['select_calls'] == 0


def test_call_timeout_cancels_in_flight_request_and_keeps_worker(fixture_paths):
    with provider_for(fixture_paths) as provider:
        provider.warm('fake-local')
        pid = provider.costs()['identity']['observed']['pid']
        started = time.monotonic()
        with pytest.raises(LocalModelError) as error:
            select(provider, user='SLEEP:20', timeout=0.5)
        assert error.value.code == 'CALL_TIMEOUT' and error.value.detail['cancel_acknowledged'] is True
        assert time.monotonic() - started < 5
        assert provider.alive() and pid_alive(pid)
        assert provider.ping()['busy'] is False
        follow_up = select(provider, user='after cancel')
        assert follow_up['done_reason'] == 'stop'
        costs = provider.costs()
    totals = costs['totals']
    assert totals['cancels'] == 1 and totals['cancels_acknowledged'] == 1 and totals['terminations'] == 0
    assert totals['select_failed'] == 1 and totals['select_completed'] == 1
    failed = [r for r in costs['requests'] if r['kind'] == 'select'][0]
    assert failed['outcome'] == 'error:CALL_TIMEOUT' and failed['cancel_acknowledged'] is True
    assert any(r['kind'] == 'cancel' and r['acknowledged_event'] == 'cancelled' for r in costs['requests'])


def test_unacknowledged_cancel_terminates_only_own_child(fixture_paths):
    provider = provider_for(fixture_paths, 'ignore-cancel')
    provider.warm('fake-local')
    pid = provider.costs()['identity']['observed']['pid']
    with pytest.raises(LocalModelError) as error:
        select(provider, user='SLEEP:60', timeout=0.5)
    assert error.value.code == 'CALL_TIMEOUT' and error.value.detail['cancel_acknowledged'] is False
    await_gone(pid)
    assert not provider.alive()
    with pytest.raises(LocalModelError) as error:
        select(provider)
    assert error.value.code == 'WORKER_EXITED'
    totals = provider.costs()['totals']
    assert totals['terminations'] == 1 and totals['cancels'] == 1 and totals['cancels_acknowledged'] == 0
    assert provider.stop()['status'] == 'graceful'  # already dead: no shutdown line is sent, exit code is collected
    assert pid_alive(os.getpid())


def test_stale_reply_is_discarded_and_counted(fixture_paths):
    with provider_for(fixture_paths, 'stale-first') as provider:
        provider.warm('fake-local')
        reply = select(provider)
        assert json.loads(reply['content'])['experiment_id'] == 'exp-a'
        costs = provider.costs()
    assert costs['totals']['stale_replies'] == 1
    stale = [r for r in costs['requests'] if r['kind'] == 'stale_reply']
    assert stale == [{**stale[0], 'stale_id': 'stale-0001', 'event': 'result', 'request_id': 'lm-select-00002'}]


def test_oversize_reply_and_oversize_line_fail_closed(fixture_paths):
    with provider_for(fixture_paths, 'huge-output') as provider:
        provider.warm('fake-local')
        with pytest.raises(LocalModelError) as error:
            select(provider)
        assert error.value.code == 'OUTPUT_TOO_LARGE'
        assert provider.alive()  # bounded reply text: the worker itself is still healthy
    provider = provider_for(fixture_paths, 'long-line')
    provider.warm('fake-local')
    pid = provider.costs()['identity']['observed']['pid']
    with pytest.raises(LocalModelError) as error:
        select(provider)
    assert error.value.code == 'PROTOCOL_ERROR'
    await_gone(pid)
    assert not provider.alive() and provider.costs()['totals']['terminations'] == 1


def test_worker_error_events_map_to_codes_and_keep_worker(fixture_paths):
    with provider_for(fixture_paths, 'input-too-large') as provider:
        provider.warm('fake-local')
        with pytest.raises(LocalModelError) as error:
            select(provider)
        assert error.value.code == 'INPUT_TOO_LARGE' and provider.alive()
    with provider_for(fixture_paths, 'error-event') as provider:
        provider.warm('fake-local')
        with pytest.raises(LocalModelError) as error:
            select(provider)
        assert error.value.code == 'WORKER_ERROR' and error.value.detail['worker']['error'] == 'boom'
        assert provider.alive() and provider.costs()['totals']['select_failed'] == 1
    with provider_for(fixture_paths, 'wrong-event') as provider:
        provider.warm('fake-local')
        with pytest.raises(LocalModelError) as error:
            select(provider)
        assert error.value.code == 'PROTOCOL_ERROR'


def test_dead_worker_is_reported_and_requires_rewarm(fixture_paths):
    provider = provider_for(fixture_paths, 'die-mid-request')
    provider.warm('fake-local')
    with pytest.raises(LocalModelError) as error:
        select(provider)
    assert error.value.code == 'WORKER_EXITED' and error.value.detail['exit_code'] == 5
    assert not provider.alive()
    with pytest.raises(LocalModelError) as error:
        select(provider)
    assert error.value.code == 'WORKER_EXITED'
    with pytest.raises(LocalModelError) as error:
        provider.ping()
    assert error.value.code == 'WORKER_EXITED'
    # re-warm without an explicit stop releases the old child handles and spawns a new worker
    provider.config['worker_args'] = ['normal']
    receipt = provider.warm('fake-local')
    assert receipt['already_resident'] is False and provider.alive()
    assert select(provider)['done_reason'] == 'stop'
    assert provider.stop()['status'] == 'graceful'
    assert provider.costs()['totals']['warm_calls'] == 2


@pytest.mark.parametrize('mode,code', [('slow-ready', 'STARTUP_TIMEOUT'), ('exit-before-ready', 'WORKER_EXITED'),
                                       ('startup-error', 'WORKER_ERROR'), ('garbage-ready', 'PROTOCOL_ERROR')])
def test_startup_failures_fail_closed_without_orphans(fixture_paths, mode, code):
    provider = provider_for(fixture_paths, mode, startup_timeout_seconds=1.0)
    with pytest.raises(LocalModelError) as error:
        provider.warm('fake-local')
    assert error.value.code == code
    assert not provider.alive() and provider.identity()['bound'] is False
    assert provider.costs()['requests'][0]['outcome'] == f'error:{code}'
    with pytest.raises(LocalModelError) as error:
        select(provider)
    assert error.value.code == 'NOT_WARM'


def test_missing_worker_script_or_interpreter_is_reported(fixture_paths, tmp_path):
    provider = provider_for(fixture_paths, python_executable=str(tmp_path / 'no-such-python.exe'))
    with pytest.raises(LocalModelError) as error:
        provider.warm('fake-local')
    assert error.value.code == 'WORKER_EXITED' and not provider.alive()


def test_stop_without_bye_terminates_own_child_and_is_idempotent(fixture_paths):
    provider = provider_for(fixture_paths, 'no-bye', stop_timeout_seconds=1.0)
    provider.warm('fake-local')
    pid = provider.costs()['identity']['observed']['pid']
    result = provider.stop()
    assert result['status'].startswith('terminated:')
    await_gone(pid)
    assert provider.stop() == {'status': 'not_running', 'exit_code': None}
    assert provider.costs()['totals']['terminations'] == 1


def test_concurrent_select_is_refused_as_busy(fixture_paths):
    with provider_for(fixture_paths) as provider:
        provider.warm('fake-local')
        outcomes = {}

        def slow():
            outcomes['slow'] = select(provider, user='SLEEP:1.5', timeout=10.0)
        thread = threading.Thread(target=slow)
        thread.start()
        time.sleep(0.3)
        with pytest.raises(LocalModelError) as error:
            select(provider)
        assert error.value.code == 'BUSY'
        thread.join(10)
        assert outcomes['slow']['done_reason'] == 'stop'


def test_worker_env_is_offline_and_stderr_goes_to_file(fixture_paths):
    captured = {}

    def popen(command, **kwargs):
        captured['command'], captured['env'], captured['stderr'] = command, kwargs['env'], kwargs['stderr']
        return subprocess.Popen(command, **kwargs)
    provider = LocalModelProvider(make_config(fixture_paths, env={'CUDA_VISIBLE_DEVICES': '0'}), popen=popen)
    with provider:
        provider.warm('fake-local')
    assert captured['env']['HF_HUB_OFFLINE'] == '1' and captured['env']['TRANSFORMERS_OFFLINE'] == '1'
    assert captured['env']['CUDA_VISIBLE_DEVICES'] == '0'
    assert captured['command'][:4] == [sys.executable, '-X', 'utf8', '-u']
    assert captured['command'][4] == str(fixture_paths['worker']) and captured['command'][5] == 'normal'
    assert '--max-new-tokens-cap' in captured['command'] and captured['command'][captured['command'].index('--max-new-tokens-cap') + 1] == '200'
    assert captured['stderr'].name == str(fixture_paths['stderr'])
    assert 'trust' not in ' '.join(captured['command'])


# ----------------------------------------------------------------------------- code-side reply validation
GOOD = json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:p', 'effect:p:exp-a'], 'explanation': 'cited effect favours b'})
IDS, REFS = ['exp-a', 'exp-b'], ['obs:p', 'effect:p:exp-a']


def test_validate_selection_reply_accepts_only_closed_contract():
    assert validate_selection_reply(GOOD, 'stop', experiment_ids=IDS, ref_ids=REFS) == {
        'experiment_id': 'exp-b', 'evidence_refs': ['obs:p', 'effect:p:exp-a'], 'explanation': 'cited effect favours b'}
    cases = [
        (GOOD, 'length', 'REPLY_TRUNCATED'), (GOOD, 'cancelled', 'REPLY_TRUNCATED'), ('', 'stop', 'REPLY_MALFORMED'),
        ('{"experiment_id": "exp-b", "evidence_refs": ["obs:p"], "explanation": "unterminated', 'stop', 'REPLY_MALFORMED'),
        ('```json\n' + GOOD + '\n```', 'stop', 'REPLY_MALFORMED'), ('[1]', 'stop', 'REPLY_MALFORMED'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:p'], 'explanation': 'x', 'extra': 1}), 'stop', 'REPLY_MALFORMED'),
        (json.dumps({'experiment_id': 'exp-z', 'evidence_refs': ['obs:p'], 'explanation': 'x'}), 'stop', 'REPLY_UNKNOWN_EXPERIMENT'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': [], 'explanation': 'x'}), 'stop', 'REPLY_MALFORMED'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:p'] * 9, 'explanation': 'x'}), 'stop', 'REPLY_MALFORMED'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:nope'], 'explanation': 'x'}), 'stop', 'REPLY_INVALID_REF'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:p', 'obs:p'], 'explanation': 'x'}), 'stop', 'REPLY_DUPLICATE_REF'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:p'], 'explanation': '  '}), 'stop', 'REPLY_MALFORMED'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:p'], 'explanation': 'x' * 241}), 'stop', 'REPLY_EXPLANATION_TOO_LONG'),
        (json.dumps({'experiment_id': 'exp-b', 'evidence_refs': ['obs:p'], 'explanation': 'x', 'experiment_id ': 1}), 'stop', 'REPLY_MALFORMED'),
    ]
    for content, done_reason, code in cases:
        with pytest.raises(LocalModelError) as error:
            validate_selection_reply(content, done_reason, experiment_ids=IDS, ref_ids=REFS)
        assert error.value.code == code, (content, done_reason)


def test_fixed_texts_and_error_codes_are_closed():
    assert 'at most 12 words' in local_model.SHORT_OUTPUT_INSTRUCTION
    text = repair_instruction('REPLY_TRUNCATED', 'finish reason length')
    assert text.startswith('Your previous reply was rejected (REPLY_TRUNCATED: finish reason length)')
    with pytest.raises(ValueError):
        LocalModelError('NOT_A_CODE', 'x')
    assert len(set(local_model.CODES)) == len(local_model.CODES)
