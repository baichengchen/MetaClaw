"""Runtime bridge configuration and owned-process tests with inert numerics."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import threading
import time

import pytest
import psutil

from metaclaw_core import yaml_io
from simulation import antenna_local as local


def deployment(tmp_path, **changes):
    return {'python_executable': sys.executable, 'threads': 1,
            'cache_root': str(tmp_path/'cache'), **changes}


def document(tmp_path, solvers):
    path = tmp_path/'configuration.yaml'
    yaml_io.write_yaml(path, {'schema': local.SCHEMA, 'solvers': solvers})
    return path


def test_missing_config_fails_closed_toward_the_rust_runtime_without_a_worker(tmp_path):
    """HARP-033: no Python HARP session is started; HARP belongs to the Rust runtime."""
    root = tmp_path/'owners'
    adapters = local.load_local_adapters(tmp_path/'absent.yaml', root)
    assert set(adapters) == {'harp_v1'}
    owner = adapters['harp_v1']
    assert isinstance(owner, local.RustRuntimeRequired) and owner.rust_runtime_required
    readiness = owner.capabilities({}, {})
    assert readiness['ready'] is False and readiness['requirements'][0]['code'] == 'RUST_RUNTIME_REQUIRED'
    assert 'metaclaw-studio-runtime' in readiness['requirements'][0]['message']
    with pytest.raises(ValueError, match='Rust MetaClaw runtime'):
        owner.evaluate({}, {}, {}, tmp_path, None, None)
    assert not root.exists()


def test_local_bridge_has_no_default_python_worker(tmp_path):
    config = local._configuration('harp_v1', deployment(tmp_path), tmp_path)
    owner = local.LocalAdapter('harp_v1', config, tmp_path/'owner')
    with pytest.raises(RuntimeError, match='retired Python antenna evaluation worker'):
        owner._command()
    readiness = owner.capabilities({'id': 'scene'}, {'seconds': 5})
    assert readiness['ready'] is False and readiness['requirements'][0]['code'] == 'LOCAL_RUNTIME_UNAVAILABLE'
    assert owner.process is None
    assert 'metaclaw_solvers.antenna_evaluation.runtime_worker' not in Path(local.__file__).read_text(encoding='utf-8')


def test_existing_configuration_is_authoritative_even_when_harp_is_omitted(tmp_path):
    assert local.load_local_adapters(document(tmp_path/'empty', {}), tmp_path/'owners') == {}
    adapters = local.load_local_adapters(document(tmp_path/'pngf', {'pngf': deployment(tmp_path)}), tmp_path/'owners')
    assert set(adapters) == {'pngf'}


@pytest.mark.parametrize('value', [None, {}, {'schema': 'wrong', 'solvers': {}},
                                  {'schema': local.SCHEMA, 'solvers': {'shell': {}}}])
def test_malformed_root_blocks_every_local_route(tmp_path, value):
    path = tmp_path/'bad.yaml'
    yaml_io.write_yaml(path, value)
    adapters = local.load_local_adapters(path, tmp_path/'owners')
    assert set(adapters) == set(local.SOLVERS)
    assert all(not adapter.capabilities({}, {})['ready'] for adapter in adapters.values())


@pytest.mark.parametrize('changes', [{'worker_module': 'arbitrary.code'}, {'command': ['evil']},
    {'device': 'cuda:-1'}, {'precision': 'mixed'}, {'threads': 0}, {'sample_interval_s': 0},
    {'bank_builder': 'arbitrary:code'}, {'cache_root': 'relative'}, {'bank_directories': ['relative']}])
def test_bad_named_route_shadows_only_that_route(tmp_path, changes):
    path = document(tmp_path, {'harp_v1': deployment(tmp_path, **changes),
                              'pngf': deployment(tmp_path)})
    adapters = local.load_local_adapters(path, tmp_path/'owners')
    assert isinstance(adapters['harp_v1'], local.RustRuntimeRequired)
    # The accepted pngf deployment is not rejected; only its retired Python worker is unavailable.
    assert isinstance(adapters['pngf'], local.UnavailableAdapter) and 'configuration rejected' not in adapters['pngf'].message
    assert 'retired Python antenna evaluation worker' in adapters['pngf'].message
    assert 'witwin_maxwell' not in adapters


def test_witwin_cpu_is_explicitly_unavailable(tmp_path):
    path = document(tmp_path, {'witwin_maxwell': deployment(tmp_path)})
    assert not local.load_local_adapters(path, tmp_path)['witwin_maxwell'].capabilities({}, {})['ready']


def test_builtin_builder_only_and_unknown_builder_fields_fail(tmp_path):
    path = document(tmp_path, {'pngf': deployment(tmp_path, bank_builder=local.BUILDER,
                                               builder_configuration={'shell': 'bad'})})
    assert isinstance(local.load_local_adapters(path, tmp_path)['pngf'], local.UnavailableAdapter)


def adapter(tmp_path, monkeypatch):
    config = local._configuration('harp_v1', deployment(tmp_path), tmp_path)
    result = local.LocalAdapter('harp_v1', config, tmp_path/'owner')
    monkeypatch.setattr(result, '_command', lambda: [sys.executable, '-B', '-m',
        'simulation.test_antenna_local', '--fixture-directory', str(result.directory)])
    return result


def call(owner, ident='normal', seconds=5, cancellation=None):
    return owner.evaluate({'id': ident}, {'id': 'candidate', 'conductor_ids': []},
        {'seconds': seconds}, owner.root/ident, lambda event: None, cancellation or threading.Event())


def test_owned_bridge_reuses_process_and_each_request_runs(tmp_path, monkeypatch):
    owner = adapter(tmp_path, monkeypatch)
    try:
        first, second = call(owner), call(owner)
        assert first['counter'] == 1 and second['counter'] == 2
        assert first['pid'] == second['pid'] == owner.process.pid
        directories = list((owner.directory/'requests').iterdir())
        assert len(directories) == 2
        assert len({yaml_io.read_yaml(path/'request.yaml')['id'] for path in directories}) == 2
        assert all((path/'response.yaml').exists() for path in directories)
    finally:
        process = owner.process
        owner.close()
    assert process.poll() is not None


def test_preflight_closes_idle_bridge_and_preserves_resident_one(tmp_path, monkeypatch):
    owner = adapter(tmp_path, monkeypatch)
    assert owner.capabilities({'id': 'normal'}, {'seconds': 5})['ready']
    assert owner.process is None
    try:
        call(owner)
        process = owner.process
        assert owner.capabilities({'id': 'normal'}, {'seconds': 5})['ready']
        assert owner.process is process
    finally:
        owner.close()


def test_mismatched_reply_is_rejected_and_process_closed(tmp_path, monkeypatch):
    owner = adapter(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='identity mismatch'):
        call(owner, 'wrong-id')
    assert owner.process is None
    assert list(owner.directory.glob('requests/*/owner-failure.yaml'))


def test_timeout_and_restart(tmp_path, monkeypatch):
    owner = adapter(tmp_path, monkeypatch)
    with pytest.raises(TimeoutError):
        call(owner, 'hang', seconds=1)
    previous = owner.directory
    assert owner.process is None
    try:
        assert call(owner)['counter'] == 1
        assert owner.directory != previous
    finally:
        owner.close()


def test_cancellation_closes_owned_worker(tmp_path, monkeypatch):
    owner = adapter(tmp_path, monkeypatch)
    cancel = threading.Event()
    timer = threading.Timer(.4, cancel.set)
    timer.start()
    try:
        with pytest.raises(InterruptedError):
            call(owner, 'hang', cancellation=cancel)
    finally:
        timer.cancel()
        owner.close()
    assert list(owner.directory.glob('requests/*/cancel.yaml'))


def test_settings_cannot_supply_paths_or_unbounded_deadline(tmp_path, monkeypatch):
    owner = adapter(tmp_path, monkeypatch)
    for settings in ({'device': 'cuda:0'}, {'seconds': float('inf')}, {'seconds': 999999}):
        with pytest.raises(ValueError):
            owner.evaluate({}, {}, settings, tmp_path/'out', None, threading.Event())
    assert owner.process is None


def test_deadline_cleans_owned_descendant_even_if_bridge_ignores_stop(tmp_path, monkeypatch):
    owner = adapter(tmp_path, monkeypatch)
    with pytest.raises(TimeoutError):
        call(owner, 'tree-hang', seconds=2)
    child = yaml_io.read_yaml(owner.directory/'child.yaml')['pid']
    deadline = time.monotonic()+2
    while psutil.pid_exists(child) and time.monotonic() < deadline:
        time.sleep(.02)
    assert not psutil.pid_exists(child)


def fixture(directory):
    """Inert, fixed test program: no Session, native package or solver run."""
    directory = Path(directory)
    complete, counter = set(), 0
    while not (directory/'stop.yaml').exists():
        for path in sorted((directory/'requests').glob('*/request.yaml')):
            if path.parent.name in complete:
                continue
            request = yaml_io.read_yaml(path)
            if request['scene']['id'] == 'tree-hang':
                import subprocess
                from metaclaw_core.owned_process import popen
                with (directory/'child.log').open('wb') as output:
                    child = popen([sys.executable, '-B', '-c', 'import time; time.sleep(60)'],
                                  stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                    yaml_io.write_yaml(directory/'child.yaml', {'pid': child.pid})
                    time.sleep(60)  # Intentionally ignores stop to exercise forced tree cleanup.
                    child.close()
            if request['scene']['id'] == 'hang':
                continue
            counter += 1
            result = {'counter': counter, 'pid': os.getpid(), 'solver': 'harp_v1', 'ready': True}
            ident = '0'*32 if request['scene']['id'] == 'wrong-id' else request['id']
            yaml_io.write_yaml(path.parent/'response.yaml', {'id': ident, 'status': 'completed', 'result': result})
            complete.add(path.parent.name)
        time.sleep(.01)


if __name__ == '__main__':
    fixture(sys.argv[sys.argv.index('--fixture-directory')+1])
