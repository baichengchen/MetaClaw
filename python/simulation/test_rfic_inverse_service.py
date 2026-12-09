"""Transport/ownership failure tests; no synthetic solver success claims."""
import pytest
import threading
import time
from flask import Flask
from metaclaw_core import yaml_io
from simulation.rfic_inverse_service import RficInverseService
from simulation.rfic_routes import register_rfic_routes
from simulation import rfic_service as service_module


def queued(service):
    job=dict(id='001122334455',campaign_id='rfic_inverse_test',status='queued',
        phase='queued',created_at='2026-09-21T00:00:00.000+00:00',updated_at='2026-09-21T00:00:00.000+00:00')
    service.store.create(job,'owner');service.store.allocate_queue_sequence(job['id'],'owner',max_pending=1)
    (service.root/job['id']).mkdir()
    return job


def test_slow_campaign_description_does_not_block_job_catalog(tmp_path,monkeypatch):
    service=RficInverseService(tmp_path)
    entered,release=threading.Event(),threading.Event()
    def slow_description(*args,**kwargs):
        entered.set()
        assert release.wait(5)
        return {'readiness':{'ready':False}}
    monkeypatch.setattr(service,'_describe_worker',slow_description)
    failures=[]
    def describe():
        try:service.campaign()
        except Exception as exc:failures.append(exc)
    worker=threading.Thread(target=describe)
    worker.start()
    try:
        assert entered.wait(2)
        start=time.monotonic()
        assert service.list('owner')=={'jobs':[]}
        assert time.monotonic()-start<1
    finally:
        release.set();worker.join(timeout=3)
    assert not worker.is_alive() and not failures


def test_owner_and_restart_never_admit_uncertain_native_work(tmp_path):
    service=RficInverseService(tmp_path);job=queued(service)
    reopened=RficInverseService(tmp_path)
    assert reopened.status(job['id'],'owner')['status']=='interrupted'
    assert reopened.list('foreign')=={'jobs':[]}
    for fn in (reopened.status,reopened.cancel,reopened.result):
        with pytest.raises(KeyError):fn(job['id'],'foreign')
    with pytest.raises(RuntimeError):reopened.result(job['id'],'owner')


def test_cancel_and_artifacts_preserve_owner_boundary(tmp_path):
    service=RficInverseService(tmp_path);job=queued(service)
    assert service.cancel(job['id'],'owner')['status']=='cancelled'
    assert (tmp_path/job['id']/'cancel.requested').exists()
    for name in ('../request.yaml','request.yaml','native-passwords.txt','result.yaml'):
        with pytest.raises((KeyError,RuntimeError)):service.artifact(job['id'],name,'owner')


def test_failed_run_cannot_download_a_leftover_result_file(tmp_path):
    service=RficInverseService(tmp_path);job=queued(service)
    service.cancel(job['id'],'owner')
    (tmp_path/job['id']/'result.yaml').write_text('schema: stale-result\n',encoding='utf-8')
    with pytest.raises(RuntimeError,match='no admitted result artifact'):
        service.artifact(job['id'],'result.yaml','owner')


def test_browser_cannot_inject_paths_or_enable_unqualified_campaign(tmp_path,monkeypatch):
    service=RficInverseService(tmp_path)
    with pytest.raises(ValueError):service.campaign(dict(schema='metahz.rfic-inverse-resolve/1',specification={},catalog_root='C:/'))
    with pytest.raises(ValueError):service.submit(dict(schema='metahz.rfic-inverse-submit/1',campaign_id='../outside'),'owner')
    monkeypatch.setattr(service,'campaign',lambda **kwargs:dict(readiness=dict(ready=False,blockers=['Actual RFIC ports not qualified'])))
    with pytest.raises(RuntimeError,match='ports not qualified'):
        service.submit(dict(schema='metahz.rfic-inverse-submit/1',campaign_id='rfic_inverse_test'),'owner')
    assert service.list('owner')=={'jobs':[]}


@pytest.mark.parametrize('missing_parent', [False, True])
def test_unshipped_worker_reports_unavailable_without_spawning(tmp_path, monkeypatch, missing_parent):
    service = RficInverseService(tmp_path)

    def missing(name):
        assert name == service.WORKER_MODULE
        if missing_parent:
            raise ModuleNotFoundError('Worker package is not installed')
        return None

    def unexpected_process(*args, **kwargs):
        pytest.fail('Missing RFIC worker must be rejected before launching a process')

    monkeypatch.setattr(service_module.importlib.util, 'find_spec', missing)
    monkeypatch.setattr(service_module.owned_process, 'popen', unexpected_process)
    result = service.readiness()
    assert result['ready'] is False
    assert result['campaign_id'] is None
    assert all(not capability['ready'] for capability in result['capabilities'].values())
    assert 'does not include the physical RFIC campaign worker' in result['blockers'][0]
    assert 'Traceback' not in result['blockers'][0]
    with pytest.raises(RuntimeError, match='native amplifier worker is separate'):
        service.campaign()
    assert list(service.catalog.iterdir()) == []


def test_real_routes_preserve_typed_error_and_media_contract(tmp_path,monkeypatch):
    app=Flask(__name__);register_rfic_routes(app,runtime_dir=tmp_path,principal_getter=lambda:'owner')
    monkeypatch.setattr(RficInverseService,'readiness',lambda self:dict(ready=False,blockers=['Missing actual port basis']))
    client=app.test_client()
    response=client.get('/api/rfic/inverse/readiness',headers={'Accept':'application/yaml'})
    assert response.status_code==200 and yaml_io.loads(response.data)['ready'] is False
    response=client.get('/api/rfic/inverse/readiness?unsafe=1',headers={'Accept':'application/yaml'})
    assert response.status_code==400 and 'query' in yaml_io.loads(response.data)['error']
    response=client.get('/api/rfic/inverse/jobs/001122334455',headers={'Accept':'application/yaml'})
    assert response.status_code==404


def test_internal_key_error_is_not_reported_as_missing_rfic_job(tmp_path,monkeypatch):
    app=Flask(__name__)
    register_rfic_routes(app,runtime_dir=tmp_path,principal_getter=lambda:'owner')
    monkeypatch.setattr(RficInverseService,'readiness',lambda self: (_ for _ in ()).throw(KeyError('internal dictionary key')))
    response=app.test_client().get('/api/rfic/inverse/readiness',headers={'Accept':'application/yaml'})
    assert response.status_code==500


def test_inverse_retained_configuration_is_separate_from_amplifier(tmp_path):
    root=tmp_path/'retained';root.mkdir()
    service=RficInverseService(tmp_path/'runtime')
    yaml_io.write_yaml(service.root/'native-worker.yaml',dict(schema='metaclaw.rfic-inverse-worker/1',
        mode='retained_read_only',campaign_root=str(root)))
    env=service._worker_environment()
    assert env['METACLAW_RFIC_INVERSE_CAMPAIGN_ROOT']==str(root.resolve())
    assert not list(root.iterdir())


@pytest.mark.parametrize('change',[{'mode':'native'}, {'campaign_root':'../elsewhere'},
    {'PYTHONPATH':'untrusted'}, {'schema':'metaclaw.rfic-native-worker/1'}])
def test_inverse_configuration_rejects_unsafe_or_wrong_worker_config(tmp_path,change):
    root=tmp_path/'retained';root.mkdir()
    service=RficInverseService(tmp_path/'runtime')
    config=dict(schema='metaclaw.rfic-inverse-worker/1',mode='retained_read_only',campaign_root=str(root))
    config.update(change)
    yaml_io.write_yaml(service.root/'native-worker.yaml',config)
    with pytest.raises(ValueError):service._worker_environment()


def test_retained_mode_job_reads_and_resume_do_not_create_history_database(tmp_path,monkeypatch):
    from simulation import rfic_inverse_service as inverse_module
    root=tmp_path/'retained';root.mkdir()
    service=RficInverseService(tmp_path/'runtime')
    yaml_io.write_yaml(service.root/'native-worker.yaml',dict(schema='metaclaw.rfic-inverse-worker/1',
        mode='retained_read_only',campaign_root=str(root)))
    job=queued(service)
    def forbidden(*args,**kwargs):pytest.fail('Retained view must not initialize campaign history')
    monkeypatch.setattr(inverse_module,'ArtifactStore',forbidden)
    monkeypatch.setattr(inverse_module,'CampaignLedger',forbidden)
    assert service.status(job['id'],'owner')['status']=='queued'
    with pytest.raises(RuntimeError,match='campaign view'):service.result(job['id'],'owner')
    service.cancel(job['id'],'owner')
    with pytest.raises(RuntimeError,match='read-only'):service.resume(job['id'],'owner')
    assert list(root.iterdir())==[]


def test_moved_campaign_keeps_unverifiable_history_visible_without_blocking_startup(tmp_path,monkeypatch):
    service=RficInverseService(tmp_path/'runtime')
    retained=tmp_path/'retained';retained.mkdir()
    yaml_io.write_yaml(service.root/'native-worker.yaml',dict(schema='metaclaw.rfic-inverse-worker/1',
        mode='retained_read_only',campaign_root=str(retained)))
    job=dict(id='001122334455',campaign_id='rfic_inverse_test',status='success',
        phase='completed',created_at='2026-09-21T00:00:00.000+00:00',updated_at='2026-09-21T00:00:00.000+00:00')
    service.store.create({**job,'status':'queued'},'owner')
    service.store.save(job,'owner')
    (service.root/job['id']).mkdir()
    retained.rename(tmp_path/'moved-retained')
    def changed_root(self,run_id,campaign_id):
        self._worker_environment()
        pytest.fail('Moved campaign must not be accepted as a retained result')
    monkeypatch.setattr(RficInverseService,'_read_result',changed_root)
    reopened=RficInverseService(service.root)
    status=reopened.status(job['id'],'owner')
    assert status['status']=='unverifiable'
    assert 'Restore the original retained campaign' in status['error']
    assert reopened.list('owner')['jobs'][0]['status']=='unverifiable'
    assert yaml_io.read_yaml(reopened.root/job['id']/'run.yaml')['admission']=='No completed result admitted'
    with pytest.raises(RuntimeError,match='cannot be verified'):
        reopened.result(job['id'],'owner')
    assert reopened.list('foreign')=={'jobs':[]}
