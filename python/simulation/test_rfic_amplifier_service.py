"""Ownership, cancellation, restart and artifact bounds; no fake native acceptance."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from simulation.rfic_service import RficAmplifierService
from simulation import rfic_service as service_module
from contextlib import contextmanager
import threading
import time


def test_slow_description_does_not_block_job_catalog(tmp_path, monkeypatch):
    service = RficAmplifierService(tmp_path)
    entered, release = threading.Event(), threading.Event()
    def slow_description(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {'schema': service.DESCRIPTION_SCHEMA}
    monkeypatch.setattr(service, '_describe_worker', slow_description)
    failures = []
    def load_model():
        try: service.model()
        except Exception as exc: failures.append(exc)
    worker = threading.Thread(target=load_model)
    worker.start()
    try:
        assert entered.wait(2)
        start = time.monotonic()
        assert service.list('owner') == {'jobs': []}
        assert time.monotonic() - start < 1
    finally:
        release.set()
        worker.join(timeout=3)
    assert not worker.is_alive()
    assert not failures


def test_restart_and_owner_isolation(tmp_path):
    service = RficAmplifierService(tmp_path)
    job = dict(id='001122334455',input_id='aabbccddeeff',project_revision=2,status='queued')
    service.store.create(job,'owner-a')
    service.store.allocate_queue_sequence(job['id'],'owner-a',max_pending=1)
    restarted = RficAmplifierService(tmp_path)
    assert restarted.status(job['id'],'owner-a')['status'] == 'interrupted'
    assert restarted.list('owner-b') == {'jobs':[]}
    for action in (restarted.status,restarted.cancel,restarted.result):
        with pytest.raises(KeyError):
            action(job['id'],'owner-b')
    with pytest.raises(RuntimeError,match='no admitted'):
        restarted.result(job['id'],'owner-a')
    manifest = yaml_io.read_yaml(tmp_path/job['id']/'run.yaml')
    assert manifest['status'] == 'interrupted'
    assert manifest['input_id'] == job['input_id']


def test_cancel_is_terminal_without_numerical_result(tmp_path):
    service = RficAmplifierService(tmp_path)
    job = dict(id='001122334455',input_id='aabbccddeeff',project_revision=1,status='queued')
    service.store.create(job,'owner')
    (tmp_path/job['id']).mkdir()
    assert service.cancel(job['id'],'owner')['status'] == 'cancelled'
    assert (tmp_path/job['id']/'cancel.requested').exists()
    assert service.cancel(job['id'],'owner')['status'] == 'cancelled'
    with pytest.raises(RuntimeError):
        service.result(job['id'],'owner')


def test_native_artifact_paths_are_closed(tmp_path):
    service = RficAmplifierService(tmp_path)
    run = tmp_path/'001122334455'
    run.mkdir()
    (run/'native.log').write_text('native log')
    assert service._bounded(run.name,'native.log').name == 'native.log'
    for name in ('../outside','nested/native.log','C:/file','request.yaml'):
        with pytest.raises(ValueError):
            service._bounded(run.name,name)
    with pytest.raises(ValueError):
        service._bounded(run.name,'native.log',limit=1)


def test_missing_engine_description_is_not_ready(tmp_path,monkeypatch):
    service = RficAmplifierService(tmp_path)
    def missing(*args):
        raise RuntimeError('Specific model include unavailable')
    monkeypatch.setattr(service,'_describe_worker',missing)
    result = service.readiness()
    assert result['ready'] is False
    assert result['preset'] is None
    assert 'include unavailable' in result['error']
    assert all(not cap['ready'] for cap in result['capabilities'].values())


def test_local_native_configuration_is_explicit_and_worker_scoped(tmp_path, monkeypatch):
    monkeypatch.setenv('RFIC_UNRELATED_SETTING', 'preserved')
    service = RficAmplifierService(tmp_path)
    config = dict(schema='metaclaw.rfic-native-worker/1',
        qualification_root=str(tmp_path/'qualification'), run_plan=str(tmp_path/'allocation.yaml'),
        run_ledger=str(tmp_path/'ledger'), dependencies_root=str(tmp_path/'dependencies'))
    yaml_io.write_yaml(tmp_path/'native-worker.yaml', config)
    env = service._worker_environment()
    assert env['METACLAW_RFIC_QUALIFICATION_ROOT'] == config['qualification_root']
    assert env['METACLAW_RFIC_RUN_PLAN'] == config['run_plan']
    assert env['METACLAW_RFIC_RUN_LEDGER'] == config['run_ledger']
    assert env['METACLAW_RFIC_DEPENDENCIES'] == config['dependencies_root']
    assert env['RFIC_UNRELATED_SETTING'] == 'preserved'
    assert not (tmp_path/'allocation.yaml').exists()
    assert not (tmp_path/'ledger').exists()
    assert 'PYTHONPATH' in env


@pytest.mark.parametrize('change', [
    {'qualification_root': '../checkout/docs'}, {'run_plan': None},
    {'PYTHONPATH': '/unreviewed/code'}, {'schema': 'unknown'},
])
def test_native_configuration_rejects_relative_missing_or_arbitrary_environment(tmp_path, change):
    service = RficAmplifierService(tmp_path)
    config = dict(schema='metaclaw.rfic-native-worker/1',
        qualification_root=str(tmp_path/'qualification'), run_plan=str(tmp_path/'allocation.yaml'),
        run_ledger=str(tmp_path/'ledger'))
    config.update(change)
    yaml_io.write_yaml(tmp_path/'native-worker.yaml', config)
    with pytest.raises(ValueError):
        service._worker_environment()


@pytest.mark.parametrize('lose_lease', [False, True])
def test_long_owned_worker_renews_lease_and_rejects_late_terminal_output(tmp_path,monkeypatch,lose_lease):
    """Simulated process/clock only; no transistor/native acceptance claim."""
    clock=[1000.]
    monkeypatch.setattr(service_module.time,'time',lambda:clock[0])
    monkeypatch.setattr(service_module.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(service_module.time,'sleep',lambda _:None)
    service=RficAmplifierService(tmp_path)
    run_id='001122334455'; owner='owner'
    directory=tmp_path/run_id;directory.mkdir()
    service.store.create(dict(id=run_id,input_id='aabbccddeeff',project_revision=1,status='queued'),owner)
    service.store.allocate_queue_sequence(run_id,owner,max_pending=1)
    service.active.add(run_id)
    admitted=[]
    monkeypatch.setattr(service,'_read_result',lambda *args:admitted.append(args))
    class Process:
        count=0
        def poll(self):
            self.count+=1;clock[0]+=61 if lose_lease else 10
            service.list(owner)
            return 0 if lose_lease or self.count>12 else None
        def wait(self,timeout): return 0
        def terminate(self): pass
    @contextmanager
    def popen(*args,**kwargs): yield Process()
    monkeypatch.setattr(service_module.owned_process,'popen',popen)
    service._run(run_id,owner)
    assert service.status(run_id,owner)['status']==('interrupted' if lose_lease else 'succeeded')
    assert bool(admitted) is (not lose_lease)
    assert not service.active


def _reference(layout_revision='ihp-academy-core-20260921', *, routed=False):
    """A worker description as the contract sees it; no solver, layout or field data."""
    settings = {
        'parameters.collector_supply_V': dict(min=1.2, max=1.5, unit='V', label='Collector supply'),
        'parameters.base_bias_supply_V': dict(min=1.05, max=1.15, unit='V', label='Base bias supply'),
        'analysis.frequency_Hz': dict(min=45e9, max=55e9, unit='Hz', label='Analysis frequency'),
        'source.available_power_dBm': dict(min=-50, max=-20, unit='dBm', label='Available RF power'),
        'source.enabled': dict(type='boolean', label='RF excitation'),
    }
    if not routed:
        settings['physical_parameters.access_widening_um'] = dict(min=0.0, max=1.0, unit='um', label='Widening')
    project = dict(schema='metahz.rfic-amplifier-project/v1', project_id='ihp_sg13g2_50ghz_mpa_reference', revision=1,
        model_revision='ihp-vbic-academy-part2-20260921-v1', layout_revision=layout_revision,
        technology_revision='ihp-sg13g2-20260921-v1',
        parameters=dict(collector_supply_V=1.5, base_bias_supply_V=1.1), physical_parameters=dict(access_widening_um=0.0),
        analysis=dict(kind='dc_ac', frequency_Hz=50e9, temperature_C=27.0),
        source=dict(available_power_dBm=-30.0, enabled=True, reference_resistance_ohm=50.0))
    return dict(schema=RficAmplifierService.DESCRIPTION_SCHEMA, project=project, admitted_settings=settings,
        capabilities={kind: dict(ready=kind == 'dc_ac', reason='') for kind in ('dc_ac', 'nonlinear', 'passive_em', 'fields')})


ROUTED = 'ihp-sg13g2-routed-candidate-20260921'


def _described(service, monkeypatch, default):
    """Stand in for the worker: echo the requested project on the die it names, marking the coupled point."""
    calls = []
    def describe(project=None, *, candidate=False):
        calls.append(project)
        if project is None:
            return default
        routed = project['layout_revision'] == ROUTED
        if project['layout_revision'] not in (ROUTED, 'ihp-academy-core-20260921'):
            raise RuntimeError('Amplifier source/model unavailable: unknown die')
        model = _reference(project['layout_revision'], routed=routed)
        model['project'] = project
        if routed and project['parameters']['collector_supply_V'] == 1.3 and project['source']['available_power_dBm'] == -20.0:
            model['capabilities']['fields'] = dict(ready=True, reason='')
            model['field_overlay'] = {'schema': 'metahz.rfic-amplifier-field-overlay/v1', 'sample_count': 2668}
        return model
    monkeypatch.setattr(service, '_describe_worker', describe)
    return calls


def _with_field_evidence(tmp_path):
    root = tmp_path/'qualification'
    (root/'field-overlay').mkdir(parents=True)
    (root/'field-overlay'/'manifest.yaml').write_text('schema: metahz.rfic-amplifier-field-evidence/v1\n', encoding='utf-8')
    yaml_io.write_yaml(tmp_path/'native-worker.yaml', dict(schema='metaclaw.rfic-native-worker/1',
        qualification_root=str(root), run_plan=str(tmp_path/'allocation.yaml'), run_ledger=str(tmp_path/'ledger')))


def test_changed_circuit_settings_are_redescribed_only_with_field_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv('METACLAW_RFIC_QUALIFICATION_ROOT', raising=False)
    service = RficAmplifierService(tmp_path)
    default = _reference(ROUTED, routed=True)
    calls = _described(service, monkeypatch, default)
    coupled = {**default['project'], 'revision': 4, 'parameters': dict(collector_supply_V=1.3, base_bias_supply_V=1.1),
               'source': dict(available_power_dBm=-20.0, enabled=True, reference_resistance_ohm=50.0)}
    # Without a field record the cached description answers, as before.
    model = service.model(coupled)
    assert calls == [None]
    assert model['project'] == coupled and model['capabilities']['fields']['ready'] is False and 'field_overlay' not in model
    _with_field_evidence(tmp_path)
    model = service.model(coupled)
    assert calls == [None, coupled]
    assert model['project'] == coupled and model['capabilities']['fields']['ready'] is True
    assert model['field_overlay']['sample_count'] == 2668
    # Any other bias is asked of the worker too, and carries no artifact.
    other = {**coupled, 'parameters': dict(collector_supply_V=1.4, base_bias_supply_V=1.1)}
    model = service.model(other)
    assert calls[-1] == other and model['capabilities']['fields']['ready'] is False and 'field_overlay' not in model
    # The preset's own settings (another revision or analysis kind) stay on the cached description.
    count = len(calls)
    same = {**default['project'], 'revision': 9, 'analysis': {**default['project']['analysis'], 'kind': 'nonlinear'}}
    assert service.model(same)['project'] == same and len(calls) == count
    # An out-of-range edit is still refused by the contract before any worker call.
    with pytest.raises(ValueError):
        service.model({**coupled, 'parameters': dict(collector_supply_V=1.9, base_bias_supply_V=1.1)})
    assert len(calls) == count


def test_saved_source_core_draft_resolves_while_routed_die_is_default(tmp_path, monkeypatch):
    monkeypatch.delenv('METACLAW_RFIC_QUALIFICATION_ROOT', raising=False)
    service = RficAmplifierService(tmp_path)
    _with_field_evidence(tmp_path)
    calls = _described(service, monkeypatch, _reference(ROUTED, routed=True))
    saved = {**_reference()['project'], 'revision': 3, 'physical_parameters': dict(access_widening_um=0.5)}
    model = service.model(saved)
    assert calls == [None, saved]
    assert model['project'] == saved and model['project']['layout_revision'] == 'ihp-academy-core-20260921'
    assert model['capabilities']['fields']['ready'] is False and 'field_overlay' not in model
    assert 'physical_parameters.access_widening_um' in model['admitted_settings']
    with pytest.raises(RuntimeError, match='unknown die'):
        service.model({**saved, 'layout_revision': 'some-other-die'})
    # Submission validates the draft against its own die, then meets the normal readiness gate.
    monkeypatch.setattr(service, '_run', lambda *args: None)
    job = service.submit(saved, 'owner')
    assert job['status'] == 'queued' and job['project_revision'] == 3
    assert yaml_io.read_yaml(tmp_path/job['run_id']/'input.yaml') == saved
    with pytest.raises(ValueError):
        service.submit({**saved, 'physical_parameters': dict(access_widening_um=5.0)}, 'owner')
