"""HARP discovery composition: canonical static preparation and the product adapter factory.

The first test proves that the retired Python HARP numerics (HARP-033) fail closed
with a message naming the Rust runtime, before any import. The factory tests use an
injected stand-in numerics module and never spawn a model worker. None of this is
native solver evidence.
"""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import types

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.ado.bounded_campaign.spec import validate_spec

from simulation import harp_discovery_composition as composition
from simulation import harp_discovery_runtime as service
from simulation.harp_discovery_fakes import FakeCubeEvaluator, fake_adapters
from simulation.harp_discovery_runtime import DiscoveryError, HarpDiscoveryRuntime
from simulation.harp_discovery_session import SubprocessPreparer
from simulation.test_harp_discovery_runtime import (ALLOWANCE, InProcessPreparer, ThreadLauncher, command, config_document, draft, last_session,
                                                    make_fakes, runtime)

PYTHON_ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = {'max_used_mib': 4000, 'max_util_pct': 20}
CEILINGS = {'host_memory_limit_bytes': 16 * 1024 ** 3, 'device_memory_limit_bytes': 8 * 1024 ** 3}
NUMERICS = 'metaclaw_solvers.harp.metamaterial.campaign_adapter'


def test_retired_python_numerics_fail_closed_and_name_the_rust_runtime(tmp_path):
    """HARP-033: discovery numerics run only in the Rust runtime; the Python solver module is never imported."""
    from simulation import harp_discovery_worker as worker
    preloaded = NUMERICS in sys.modules
    config = config_document(static_preparation=NUMERICS + ':static_preparation',
                             adapter_factory='simulation.harp_discovery_composition:product_adapters',
                             model={**config_document()['model'], 'preflight': dict(PREFLIGHT)},
                             numerics={'adapter_module': NUMERICS, 'device': 'cpu', 'precision': 'float32', 'mesh_level': 0, 'duration_ns': 20, 'resource_limits': dict(CEILINGS)})
    problems = service.validate_config(config)
    retired = [p for p in problems if 'metaclaw-studio-runtime' in p]
    assert {p.split(':')[0] for p in retired} == {'static_preparation', 'numerics.adapter_module'}
    config_path = tmp_path / 'harp-discovery.yaml'
    yaml_io.write_yaml(config_path, config)
    launcher = ThreadLauncher(make_fakes())
    owner = HarpDiscoveryRuntime(tmp_path / 'discovery', config_path=config_path, launcher=launcher, preparer=SubprocessPreparer(PYTHON_ROOT))
    status = owner.dispatch(['status'], 'GET', None)
    assert status['configured'] is False and any('metaclaw-studio-runtime' in p for p in status['problems'])
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['compile'], 'POST', command())
    assert failure.value.code == 'RUNTIME_NOT_CONFIGURED' and failure.value.status == 503 and 'Rust' in str(failure.value)
    with pytest.raises(ValueError, match='metaclaw-studio-runtime'):
        composition.numerics_module({'numerics': {'adapter_module': NUMERICS}})
    with pytest.raises(ValueError, match='metaclaw-studio-runtime'):
        worker.load_callable(NUMERICS + ':static_preparation', 'static_preparation')
    with pytest.raises(ValueError, match='metaclaw-studio-runtime'):
        worker.load_callable('metaclaw_solvers.antenna_evaluation.runtime_worker:main', 'adapter_factory')
    assert preloaded or NUMERICS not in sys.modules
    assert not launcher.launches


def test_preparation_child_failure_and_timeout_are_reported_exactly(tmp_path):
    config_path = tmp_path / 'harp-discovery.yaml'
    yaml_io.write_yaml(config_path, config_document(static_preparation='simulation.harp_discovery_fakes:no_such_function'))
    owner = HarpDiscoveryRuntime(tmp_path / 'discovery', config_path=config_path, launcher=ThreadLauncher(make_fakes()),
                                 preparer=SubprocessPreparer(PYTHON_ROOT))
    blocked = owner.dispatch(['compile'], 'POST', command())
    assert blocked['status'] == 'blocked' and blocked['code'] == 'PREPARATION_FAILED' and 'not callable' in blocked['message']
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['runs'], 'POST', command())
    assert failure.value.code == 'PREPARATION_FAILED' and not owner.launcher.launches

    def slow(argv, **kwargs):
        import subprocess
        raise subprocess.TimeoutExpired(argv, kwargs['timeout'])
    owner.preparer = SubprocessPreparer(PYTHON_ROOT, run=slow, timeout_seconds=7)
    timed_out = owner.dispatch(['compile'], 'POST', command())
    assert timed_out['code'] == 'PREPARATION_FAILED' and 'exceeded 7 s' in timed_out['message']
    argv = owner.preparer.launcher.prepare_argv(python_executable=sys.executable, request_path='r.yaml', output_path='o.yaml', config_path=config_path)
    assert argv[:7] == [sys.executable, '-B', '-X', 'utf8', '-u', '-m', 'simulation.harp_discovery_worker'] and '--prepare-request' in argv


def test_product_factory_writes_numerics_deployment_once_and_offers_only_the_configured_local_model(tmp_path, monkeypatch):
    calls = []
    module = types.ModuleType('fake_numerics_campaign_adapter')

    def write_config(root, **kwargs):
        calls.append(kwargs)
        (Path(root) / 'numerics-config.json').write_text('{}', encoding='utf-8')

    def adapters(spec, root):
        made = fake_adapters(spec, root)
        return {'catalogue': made['catalogue'], 'evaluator': made['evaluator'], 'runtime': object(), 'model': 'numerics-side model must be ignored'}
    module.write_config, module.adapters = write_config, adapters
    monkeypatch.setitem(sys.modules, 'fake_numerics_campaign_adapter', module)
    owner = runtime(tmp_path)
    root = tmp_path / 'run'
    root.mkdir()
    spec = owner._compose(command(), owner._require_config(), 'hd-factory')[2]
    validate_spec(spec)
    settings = {'numerics': {'adapter_module': 'fake_numerics_campaign_adapter', 'device': 'cuda:0', 'native_cache_dir': 'cache', 'use_graph': True, 'resource_limits': dict(CEILINGS)},
                'model': {'model_name': 'fake-local-2b', 'model_path': str(tmp_path / 'no-checkpoint'), 'worker_script': 'worker.py',
                          'expected_parameter_count': 2213241664, 'preflight': dict(PREFLIGHT)}}
    # Ceilings and the model preflight are required before anything is built; a ceiling the numerical adapter cannot take is not a ceiling.
    limited = lambda value: {**settings, 'numerics': {**settings['numerics'], 'resource_limits': value}}
    for broken, reason in [({**settings, 'numerics': {k: v for k, v in settings['numerics'].items() if k != 'resource_limits'}}, 'must hold exactly host_memory_limit_bytes and device_memory_limit_bytes'),
                           (limited({}), 'must hold exactly'), (limited({'host_memory_limit_bytes': CEILINGS['host_memory_limit_bytes']}), 'must hold exactly'),
                           # Regression: a real write_config option that is not a memory ceiling must not admit a run without limits.
                           (limited({'catalogue_max_items': 16384}), 'must hold exactly'), (limited({**CEILINGS, 'catalogue_max_items': 16384}), 'must hold exactly'),
                           (limited({**CEILINGS, 'device_memory_limit_bytes': 0}), 'must hold exactly'),
                           ({**settings, 'model': {k: v for k, v in settings['model'].items() if k != 'preflight'}}, 'model.preflight .* is required')]:
        with pytest.raises(ValueError, match=reason):
            composition.product_adapters(spec, root, runtime=broken)
    module.write_config = lambda root, *, device, max_native_evaluations, confirm_native, python, native_cache_dir=None, use_graph=True, host_memory_limit_bytes: write_config(root)
    with pytest.raises(ValueError, match='does not accept the configured resource ceiling\\(s\\) device_memory_limit_bytes'):
        composition.product_adapters(spec, root, runtime=settings)
    module.write_config = write_config
    assert calls == [] and not (root / 'numerics-config.json').exists()
    made = composition.product_adapters(spec, root, runtime=settings)
    assert calls == [{'device': 'cuda:0', 'max_native_evaluations': ALLOWANCE['evaluations'], 'confirm_native': False, 'python': sys.executable,
                      'native_cache_dir': 'cache', 'use_graph': True, **CEILINGS}]
    assert provider_preflight(made['model']) == PREFLIGHT
    provider = made['model']
    assert type(provider).__name__ == 'LocalModelProvider' and provider.config['model_name'] == 'fake-local-2b'
    assert provider.config['startup_timeout_seconds'] > 0  # the core's provable warm bound (CORE_FINAL_INTERFACE A4)
    assert provider.config['stderr_path'] == str(root / 'model-worker-stderr.txt') and provider.discover() == []  # no checkpoint, no spawn
    composition.product_adapters(spec, root, runtime={**settings, 'numerics': {**settings['numerics'], 'confirm_native': True}})
    assert len(calls) == 1  # the deployment file is written once per run; a later session cannot raise the native cap or confirm natively
    with pytest.raises(ValueError, match='differs from the frozen run spec'):
        composition.product_adapters(spec, root, runtime={**settings, 'model': {**settings['model'], 'model_name': 'bigger-model'}})
    with pytest.raises(ValueError, match='adapter_module'):
        composition.product_adapters(spec, root, runtime={'numerics': {'device': 'cpu'}, 'model': settings['model']})
    control = owner._compose(command(arm='control', allowance={'evaluations': 8, 'wall_seconds': 7200, 'model_calls': 0}),
                             owner._require_config(), 'hd-control')[2]
    assert 'model' not in composition.product_adapters(control, root, runtime=settings)


def provider_preflight(provider):
    return provider.config['preflight']


def test_admission_failed_candidate_is_shown_as_failed_with_native_execution_completed_and_no_rf(tmp_path):
    def make(spec, root):
        adapters = fake_adapters(spec, root)
        adapters['evaluator'] = FakeCubeEvaluator(spec, root, window_suspect=('add:front:0:2',))
        return adapters
    launcher = ThreadLauncher(make)
    owner = HarpDiscoveryRuntime(tmp_path / 'discovery', config_path=runtime(tmp_path).config_path, launcher=launcher, preparer=InProcessPreparer())
    run_id = owner.dispatch(['runs'], 'POST', command())['id']
    last_session(owner, run_id).join()
    done = owner.dispatch(['runs', run_id], 'GET', None)
    failed = [c for c in done['candidates'] if c['status'] == 'failed']
    assert failed, done['candidates']
    record = owner.dispatch(['runs', run_id, 'candidates', failed[0]['candidate_id']], 'GET', None)
    assert record['label'] == 'failed' and record['samples'] is None and record['targets'] is None and record['field']['rows'] == []
    assert record['error'].startswith('WINDOW_SUSPECT') and record['failure_class'] == 'admission_failed'
    assert record['native_execution'] == 'completed' and record['geometry']['conductor_ids']
    assert done['core']['incumbent']['candidate_id'] != record['candidate_id']
    assert done['spent']['evaluations_admission_failed'] >= 1


def test_only_one_run_writes_at_a_time_across_runs(tmp_path):
    gate = threading.Event()
    owner = runtime(tmp_path, launcher=ThreadLauncher(make_fakes(gate=gate)))
    first = owner.dispatch(['runs'], 'POST', command())['id']
    with pytest.raises(DiscoveryError) as failure:
        owner.dispatch(['runs'], 'POST', command(draft=draft(tiles=['front:4:1'])))
    assert failure.value.code == 'SESSION_ACTIVE' and first in str(failure.value)
    assert [p.name for p in (tmp_path / 'discovery').iterdir() if p.is_dir() and (p / 'run.yaml').is_file()] == [first]
    gate.set()
    last_session(owner, first).join()
    assert service.session_alive(tmp_path / 'discovery' / first) is False
