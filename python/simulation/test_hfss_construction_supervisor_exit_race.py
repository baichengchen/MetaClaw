"""No-launch regression for the retained gm01 client-exit lookup race."""
from metaclaw_hfss.runtime import native_protocol as native_data
from pathlib import Path
import sys
import types

import pytest

from simulation.adapters.hfss_construction import supervisor as s


class NoSuchProcess(Exception):
    pass


def test_lookup_race_requires_owned_popen_exit():
    def missing(_):
        raise NoSuchProcess()
    api = types.SimpleNamespace(Process=missing, NoSuchProcess=NoSuchProcess)
    identity = {'pid': 77, 'created': 1.25, 'exe': str(Path(sys.executable))}
    assert s.client_children_or_exited(api, types.SimpleNamespace(poll=lambda: 0), identity) is None
    with pytest.raises(NoSuchProcess):
        s.client_children_or_exited(api, types.SimpleNamespace(poll=lambda: None), identity)


def test_pid_reuse_is_never_an_exit_race():
    process = types.SimpleNamespace(create_time=lambda: 3.0, exe=lambda: str(Path(sys.executable)))
    api = types.SimpleNamespace(Process=lambda _: process, NoSuchProcess=NoSuchProcess)
    with pytest.raises(RuntimeError, match='PID was reused'):
        s.client_children_or_exited(api, types.SimpleNamespace(poll=lambda: 0),
                                   {'pid': 77, 'created': 1.25, 'exe': str(Path(sys.executable))})


def test_client_children_lookup_can_race_after_identity_check():
    def children(**_):
        raise NoSuchProcess()
    process = types.SimpleNamespace(create_time=lambda: 1.25, exe=lambda: str(Path(sys.executable)), children=children)
    api = types.SimpleNamespace(Process=lambda _: process, NoSuchProcess=NoSuchProcess)
    assert s.client_children_or_exited(api, types.SimpleNamespace(poll=lambda: 0),
                                      {'pid': 77, 'created': 1.25, 'exe': str(Path(sys.executable))}) is None


@pytest.mark.parametrize('terminal,returncode,expected_reason', [
    (True, 0, None), (False, 0, 'client_exited_without_terminal_report'),
    (True, 1, 'client_exited_with_nonzero_status'),
])
def test_real_supervisor_control_flow_reconciles_exit_without_native_launch(tmp_path, monkeypatch,
                                                                         terminal, returncode, expected_reason):
    entry = tmp_path / 'run_batch.py'
    entry.write_text('# inert')
    jobs = tmp_path / 'jobs.yaml'
    jobs.write_text('[]')
    config = {'root': tmp_path, 'entrypoint': entry, 'entrypoint_sha256': s.sha(entry), 'jobs': [{}],
              'paths': {'jobs.yaml': jobs}, 'manifest': {'files': {'jobs.yaml': s.sha(jobs)}}}
    monkeypatch.setattr(s, 'validate_inputs', lambda _: config)
    monkeypatch.setattr(s, 'validate_license', lambda _: None)
    # These process-race tests start after admission; bootstrap binding has its
    # own real-fixture tests, while this child and its process tree are inert.
    monkeypatch.setattr(s, 'worker_arguments', lambda candidate, **_: [
        sys.executable, str(candidate['entrypoint']), str(candidate['root'])])
    if terminal:
        (tmp_path / 'native-report.yaml').write_text(native_data.dumps({'phase': 'finished', 'status': 'completed',
                                                              'release': True, 'jobs': []}))
    client = types.SimpleNamespace(pid=77, returncode=None)
    polls = iter([None, returncode, returncode])
    def poll():
        value = next(polls, returncode)
        client.returncode = value
        return value
    client.poll = poll
    client.wait = lambda timeout: returncode
    monkeypatch.setattr(s.subprocess, 'Popen', lambda *args, **kwargs: client)
    process = types.SimpleNamespace(pid=77, create_time=lambda: 1.25, exe=lambda: sys.executable)
    calls = []
    def lookup(pid):
        calls.append(pid)
        if len(calls) == 1:
            return process
        raise NoSuchProcess()
    api = types.SimpleNamespace(Process=lookup, NoSuchProcess=NoSuchProcess)
    monkeypatch.setitem(sys.modules, 'psutil', api)
    result = s.run(tmp_path)
    assert result['reason'] == expected_reason
    assert result['returncode'] == returncode
    assert result['status'] == 'finished'
    if expected_reason is None:
        assert result['cleanup'] == []
        assert not (tmp_path / 'STOP').exists()
        saved = native_data.loads((tmp_path / 'native-report.yaml').read_text())
        assert saved == {'phase': 'finished', 'status': 'completed', 'release': True, 'jobs': []}
    else:
        assert (tmp_path / 'STOP').read_text() == expected_reason


def test_live_native_survivor_still_rejects_clean_client_exit(tmp_path, monkeypatch):
    entry = tmp_path / 'run_batch.py'
    entry.write_text('# inert')
    jobs = tmp_path / 'jobs.yaml'
    jobs.write_text('[]')
    config = {'root': tmp_path, 'entrypoint': entry, 'entrypoint_sha256': s.sha(entry), 'jobs': [{}],
              'paths': {'jobs.yaml': jobs}, 'manifest': {'files': {'jobs.yaml': s.sha(jobs)}}}
    monkeypatch.setattr(s, 'validate_inputs', lambda _: config)
    monkeypatch.setattr(s, 'validate_license', lambda _: None)
    monkeypatch.setattr(s, 'worker_arguments', lambda candidate, **_: [
        sys.executable, str(candidate['entrypoint']), str(candidate['root'])])
    monkeypatch.setattr(s.time, 'sleep', lambda _: None)
    (tmp_path / 'native-report.yaml').write_text(native_data.dumps({'phase': 'finished', 'status': 'completed', 'release': True}))
    state = {'client_present': True, 'children_calls': 0, 'native_terminated': False}
    client = types.SimpleNamespace(pid=77, returncode=None)
    def poll():
        client.returncode = None if state['client_present'] else 0
        return client.returncode
    client.poll = poll
    client.wait = lambda timeout: 0
    native = types.SimpleNamespace(pid=88, create_time=lambda: 2.5, exe=lambda: str(s.AEDT_EXE),
                                   name=lambda: 'ansysedt.exe', wait=lambda timeout: 0)
    native.terminate = lambda: state.update(native_terminated=True)
    def children(**_):
        state['children_calls'] += 1
        if state['children_calls'] == 1:
            return [native]
        state['client_present'] = False
        raise NoSuchProcess()
    process = types.SimpleNamespace(pid=77, create_time=lambda: 1.25, exe=lambda: sys.executable, children=children)
    def lookup(pid):
        if pid == 88:
            return native
        if state['client_present']:
            return process
        raise NoSuchProcess()
    api = types.SimpleNamespace(Process=lookup, NoSuchProcess=NoSuchProcess, TimeoutExpired=TimeoutError)
    monkeypatch.setitem(sys.modules, 'psutil', api)
    monkeypatch.setattr(s.subprocess, 'Popen', lambda *args, **kwargs: client)
    result = s.run(tmp_path)
    assert result['reason'] == 'owned_native_survived_client_exit'
    assert result['returncode'] == 0
    assert state['native_terminated'] is True
    assert result['cleanup'][0]['pid'] == 88
    assert result['cleanup'][0]['action'] == 'terminated_owned_run_process'
