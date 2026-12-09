"""Actual child, revision/history, cancellation and existing RFIC transport."""
import time
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path
import pytest
from metaclaw_core import rfdesign, yaml_io
from simulation.rfic_array_service import RficArrayService
from simulation.rfic_service import RficNotFoundError

OWNER = 'array-integration-test'
DESIGN = 'design_monolithic_on_die'


def test_technology_readiness_transaction_and_restart(tmp_path):
    service = RficArrayService(tmp_path)
    ready = service.readiness(OWNER)
    assert {'create_development_material', 'update_development_material', 'assign_layer_material',
            'set_layer_thickness'} <= set(ready['edit_operations'])
    before = service.design(DESIGN, OWNER)
    request = dict(expected_revision_id='rev_0001', idempotency_key='layer-update',
                   operations=[dict(op='set_layer_thickness', layer_id='die_ild', thickness_m=12e-6)])
    answer = service.transact(DESIGN, request, OWNER)
    assert answer['status'] == 'applied', answer
    assert answer['physical_model'] != before['physical_model']
    reopened = RficArrayService(tmp_path)
    assert reopened.design(DESIGN, OWNER)['project'] == answer['project']
    historical = reopened.design(DESIGN, OWNER, 'rev_0001')
    assert historical['project'] == before['project']
    assert historical['physical_model'] == before['physical_model']
    assert reopened.transact(DESIGN, request, OWNER)['status'] == 'replayed'
    assert not reopened.list(OWNER)['jobs']


def request(key='beam-1'):
    return {'revision_id': 'rev_0001', 'phase_bits': [0] * 16, 'word': 0,
            'mode': 'evaluate_word', 'operating_model': 'analytical_array_factor',
            'request': {'theta_rad': 0., 'phi_rad': 0., 'frequency_hz': 60e9},
            'locked_bits': {}, 'idempotency_key': key}


def finish(service, job):
    deadline = time.monotonic() + 50
    while time.monotonic() < deadline:
        status = service.status(job['job_id'], OWNER)
        if status['state'] in {'succeeded', 'failed', 'cancelled'} and not service.active:
            return status
        time.sleep(.025)
    pytest.fail('Owned analytical child did not close')


def test_actual_job_immutable_edit_reopen_and_export(tmp_path):
    service = RficArrayService(tmp_path)
    readiness = service.readiness(OWNER)
    assert len(readiness['designs']) == 2
    old = service.design(DESIGN, OWNER)
    assert len(old['physical_model']['channel_map']) == 16
    job = service.submit_beam(DESIGN, request(), OWNER)
    edited = service.transact(DESIGN, {'expected_revision_id': 'rev_0001', 'idempotency_key': 'edit-1',
        'operations': [{'op': 'set_parameter', 'scope': 'instance', 'entity_id': 'ant_ch_05',
                        'parameter': 'patch_length', 'value': {'value': .0011, 'unit': 'm'}}]}, OWNER)
    assert edited['status'] == 'applied', edited
    status = finish(service, job)
    assert status['state'] == 'succeeded', (status, (tmp_path / job['job_id'] / 'worker.log').read_text())
    assert status['execution']['elapsed_seconds'] > 0 and status['execution']['exit_code'] == 0
    assert status['execution']['result_admitted'] is True
    result = service.result(job['job_id'], OWNER)
    assert result['evidence_domain'] == 'analytical' and result['physical_rf_evidence'] is False
    assert service.status(job['job_id'], OWNER)['design_revision_id'] == 'rev_0001'
    assert service.design(DESIGN, OWNER, 'rev_0001')['project'] == old['project']
    assert service.submit_beam(DESIGN, request(), OWNER)['job_id'] == job['job_id']
    assert len(service.list(OWNER)['jobs']) == 1
    replayed = RficArrayService(tmp_path)
    assert replayed.result(job['job_id'], OWNER) == result
    assert replayed.design(DESIGN, OWNER)['project']['revision']['design_revision_id'] == 'rev_0002'
    assert replayed.list('other-owner')['jobs'] == []
    with pytest.raises(RficNotFoundError):
        replayed.result(job['job_id'], 'other-owner')
    export_request = {'revision_id': 'rev_0001', 'recipe': 'results_and_physical_design',
                      'result_ids': [result['result_id']], 'idempotency_key': 'export-1'}
    exported = replayed.export(DESIGN, export_request, OWNER)
    assert replayed.export(DESIGN, export_request, OWNER) == exported
    relocated = tmp_path / 'reopened project with spaces.yaml'
    yaml_io.write_yaml(relocated, exported['bundle'], max_bytes=16*1024*1024)
    bundle = rfdesign.reopen_bundle(yaml_io.read_yaml(relocated, max_bytes=16*1024*1024))
    assert not bundle['issues'], bundle['issues']
    assert bundle['project']['architecture'] == 'monolithic_on_die'


def test_cancel_acknowledged_only_after_owned_worker_cleanup(tmp_path):
    service = RficArrayService(tmp_path)
    job = service.submit_beam(DESIGN, request(), OWNER)
    cancel = service.cancel(job['job_id'], OWNER)
    assert cancel['state'] == 'cancelling'
    assert finish(service, job)['state'] == 'cancelled'
    assert not service.active
    with pytest.raises(RuntimeError):
        service.result(job['job_id'], OWNER)


def test_request_rejections_do_not_start_job(tmp_path):
    service = RficArrayService(tmp_path)
    for change in ({'word': 2}, {'phase_bits': [False]*16}, {'operating_model': 'integrated_cosim'},
                   {'locked_bits': {'ch_05': 1}}):
        with pytest.raises(ValueError):
            service.submit_beam(DESIGN, dict(request(), **change), OWNER)
    assert service.list(OWNER)['jobs'] == []


def test_retained_native_campaign_adoption_is_scoped_and_revision_guarded(tmp_path, monkeypatch):
    # Reuse recorded native evidence; this integration test launches no solver.
    import shutil
    retained = Path(__file__).resolve().parents[2] / 'research/artifacts/rfic-array4x4-component-campaigns-20261002/amplifier'
    # The job's request.yaml is untracked native output (archived off this
    # workstation). The tracked campaign directory holds the same frozen
    # inputs: the service itself requires base-project.yaml to equal the
    # captured project and campaign.yaml's request to equal the submission.
    report = yaml_io.read_yaml(retained / 'campaign' / 'campaign.yaml', max_bytes=16*1024**2)
    captured = {'project': yaml_io.read_yaml(retained / 'campaign' / 'base-project.yaml', max_bytes=16*1024**2),
                'campaign': report['request']}
    service = RficArrayService(tmp_path)
    service.readiness(OWNER)
    service.transact(DESIGN, {'expected_revision_id':'rev_0001','idempotency_key':'bind_native_components',
        'operations':[{'op':'bind_component_model','entity_id':master,'model_variant':'ihp_sg13g2_compact_fixture'}
                      for master in ('master_amplifier_placeholder','master_phase_cell_placeholder')]}, OWNER)
    # This test's live canonical project is exactly the pilot's frozen input.
    assert service.design(DESIGN, OWNER)['project'] == captured['project']
    monkeypatch.setattr('threading.Thread.start', lambda self: None)
    # Synthetic authorization exercises admission only; no worker is launched.
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    yaml_io.write_yaml(tmp_path/'native-ticket.yaml', {
        'schema':'metahz.rfic-native-ticket/1', 'ticket_id':'retained-adoption-test',
        'state':'active', 'allocation_reference':'unit test, thread start disabled',
        'issued_by':'test fixture', 'starts_at':(now-timedelta(seconds=1)).isoformat(),
        'deadline':(now+timedelta(hours=1)).isoformat(), 'total_seconds':1000,
        'reserve_seconds':100, 'max_native_attempts':16, 'design_ids':[DESIGN]})
    submission = {'revision_id':'rev_0002','idempotency_key':'retained-test','campaign':captured['campaign']}
    job = service.submit_component_campaign(DESIGN, submission, OWNER)
    run_id = job['job_id']
    shutil.copytree(retained / 'campaign', tmp_path / run_id / 'campaign')
    record = service._owned(run_id, OWNER)
    service.store.save(dict(record.job,status='success'), OWNER)
    service.active.clear()
    args = {'expected_revision_id':'rev_0002','candidate_id':'candidate_0003','idempotency_key':'adopt-best'}
    applied = service.adopt_component_candidate(run_id,args,OWNER)
    assert applied['status']=='applied' and applied['affected_channel_ids']==['ch_05']
    instances = {x['id']:x for x in applied['project']['design']['instances']}
    assert instances['pa_ch_05']['overrides']['cq']['value'] == 43e-15
    assert instances['pa_ch_06']['overrides']=={}
    replay = service.adopt_component_candidate(run_id,args,OWNER)
    assert replay['status']=='replayed'
    stale = service.adopt_component_candidate(run_id,dict(args,idempotency_key='stale-adopt'),OWNER)
    assert stale['status']=='conflict'
    with pytest.raises(RficNotFoundError):
        service.adopt_component_candidate(run_id,args,'other-owner')
    with pytest.raises(RuntimeError,match='allocation'):
        service.resume_component_campaign(run_id,{'idempotency_key':'resume-spent'},OWNER)


def test_replayed_old_edit_cannot_rollback_and_state_cannot_rewrite_snapshot(tmp_path):
    service = RficArrayService(tmp_path)
    first = {'expected_revision_id': 'rev_0001', 'idempotency_key': 'rename-first',
             'operations': [{'op': 'rename_entity', 'entity_id': 'ant_ch_05', 'name': 'First'}]}
    second = {'expected_revision_id': 'rev_0002', 'idempotency_key': 'rename-second',
              'operations': [{'op': 'rename_entity', 'entity_id': 'ant_ch_05', 'name': 'Second'}]}
    service.transact(DESIGN, first, OWNER)
    latest = service.transact(DESIGN, second, OWNER)
    replay = service.transact(DESIGN, first, OWNER)
    assert replay['status'] == 'replayed' and replay['new_revision_id'] == 'rev_0002'
    assert replay['current_revision_id'] == 'rev_0003' and replay['project'] == latest['project']
    captured = service.design(DESIGN, OWNER, 'rev_0003')['project']
    state = service.transact(DESIGN, {'expected_revision_id':'rev_0003','expected_state_revision':0,
        'idempotency_key':'word-change','operations':[{'op':'set_phase_word','word':0x8001}]}, OWNER)
    assert state['status'] == 'applied'
    assert service.design(DESIGN, OWNER, 'rev_0003')['project'] == captured
    assert service.design(DESIGN, OWNER)['project']['operating_state']['register_word'] == 0x8001


def test_concurrent_runtime_transactions_preserve_one_canonical_winner(tmp_path, monkeypatch):
    first, second = RficArrayService(tmp_path), RficArrayService(tmp_path)
    first.design(DESIGN, OWNER)
    original = rfdesign.apply_transaction
    def delayed(project, request):
        time.sleep(.15)  # Both old implementations load the same parent before either save.
        return original(project, request)
    monkeypatch.setattr(rfdesign, 'apply_transaction', delayed)
    barrier = threading.Barrier(2)
    def edit(pair):
        service, name = pair
        request = {'expected_revision_id':'rev_0001','idempotency_key':'concurrent-'+name,
            'operations':[{'op':'rename_entity','entity_id':'ant_ch_05','name':name}]}
        barrier.wait(timeout=5)
        try: return service.transact(DESIGN, request, OWNER)
        except RuntimeError as error: return error
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(edit, [(first,'first'),(second,'second')]))
    applied = [outcome for outcome in outcomes if isinstance(outcome,dict) and outcome['status']=='applied']
    assert len(applied)==1, 'Two writers must not commit the same expected parent revision'
    assert first.design(DESIGN, OWNER)['project'] == applied[0]['project']
    assert first.design(DESIGN, OWNER, 'rev_0001')['project']['revision']['number'] == 1


def test_search_result_and_inner_provenance_binding(tmp_path):
    service = RficArrayService(tmp_path)
    job = service.submit_beam(DESIGN, dict(request(), mode='find_word'), OWNER)
    assert finish(service, job)['state'] == 'succeeded'
    result = service.result(job['job_id'], OWNER)
    assert result['candidates_evaluated'] == 65536
    path = tmp_path / job['job_id'] / 'result.yaml'
    saved = yaml_io.read_yaml(path, max_bytes=16*1024*1024)
    for field, value in [('project_id', 'other_project'), ('product_inputs', {})]:
        tampered = deepcopy(saved)
        tampered['result']['evaluation']['provenance'][field] = value
        yaml_io.write_yaml(path, tampered, overwrite=True, max_bytes=16*1024*1024)
        with pytest.raises(ValueError, match='provenance'):
            service.result(job['job_id'], OWNER)
    for scope in ('outer', 'evaluation'):
        tampered = deepcopy(saved)
        record = tampered['result'] if scope == 'outer' else tampered['result']['evaluation']
        record['schema'] = 'metahz.unsupported-analytical-fixture/v99'
        yaml_io.write_yaml(path, tampered, overwrite=True, max_bytes=16*1024*1024)
        with pytest.raises(ValueError, match='schema'):
            service.result(job['job_id'], OWNER)


def test_rfic_routes_use_yaml_and_revision_conflicts(tmp_path):
    from flask import Flask
    from simulation.rfic_routes import register_rfic_routes
    app = Flask(__name__)
    register_rfic_routes(app, runtime_dir=tmp_path, principal_getter=lambda: OWNER)
    client = app.test_client()
    headers = {'Accept': 'application/yaml', 'Content-Type': 'application/yaml'}
    response = client.get('/api/rfic/array4x4/readiness', headers=headers)
    assert response.status_code == 200
    transaction = {'expected_revision_id': 'rev_0099', 'idempotency_key': 'conflict-1',
                   'operations': [{'op': 'rename_entity', 'entity_id': 'ant_ch_05', 'name': 'Candidate'}]}
    response = client.post(f'/api/rfic/array4x4/designs/{DESIGN}/transactions',
                           data=yaml_io.dumps(transaction), headers=headers)
    assert response.status_code == 409
    assert yaml_io.loads(response.text)['status'] == 'conflict'


@pytest.mark.parametrize('retained_name',['worker-01','worker-03-routing'])
def test_actual_process_polygons_bind_export_reopen_and_reject_forged_input(tmp_path, monkeypatch,retained_name):
    """Retained real PCells test transport/history without re-running the generator."""
    import json
    from copy import deepcopy
    from metaclaw_core.rfdesign import process_geometry
    # Owner decision A8: bounded stand-in of the archived (git-ignored) worker
    # inputs; see fixtures/rfic_process_geometry_standin/README.md.
    retained=Path(__file__).resolve().parent/'fixtures/rfic_process_geometry_standin'/retained_name
    captured=yaml_io.read_yaml(retained/'request.yaml',max_bytes=16*1024**2)
    project=captured['project']
    service=RficArrayService(tmp_path)
    service.readiness(OWNER)
    for key,entry in sorted(project['idempotency'].items(),key=lambda pair:pair[1]['result_revision_id']):
        current=service.design(DESIGN,OWNER)['project']['revision']['design_revision_id']
        result=service.transact(DESIGN,{'expected_revision_id':current,'idempotency_key':key,'operations':entry['operations']},OWNER)
        assert result['status']=='applied'
    assert service.design(DESIGN,OWNER)['project']==project
    yaml_io.write_yaml(tmp_path/'geometry-worker.yaml',captured['geometry_engine'])
    monkeypatch.setattr('threading.Thread.start',lambda self:None)
    revision=project['revision']['design_revision_id']
    request={'revision_id':revision,'idempotency_key':'geometry-test',
        'component_ids':[i['id'] for i in project['design']['instances'] if i['id'].startswith(('pa_','pc_'))],
        'z_translation_m':captured['geometry']['z_translation_m']}
    job=service.submit_process_geometry(DESIGN,request,OWNER);run_id=job['job_id']
    target=tmp_path/run_id/'geometry';target.mkdir()
    (target/'project.json').write_text(json.dumps(project),encoding='utf-8')
    projection=json.loads((retained/'geometry/geometry-projection.json').read_text())
    projection['artifact_id']='process_'+run_id
    (target/'geometry-projection.json').write_text(json.dumps(projection),encoding='utf-8')
    output=yaml_io.read_yaml(retained/'result.yaml');output['job_id']=run_id
    output['result']['artifact_id']='process_'+run_id
    if output['result'].get('routing_audit'):
        audit=json.loads((retained/'geometry/routing-audit.json').read_text())
        audit['artifact_id']='process_'+run_id
        (target/'routing-audit.json').write_text(json.dumps(audit),encoding='utf-8')
    yaml_io.write_yaml(tmp_path/run_id/'result.yaml',output)
    row=service._owned(run_id,OWNER);service.store.save(dict(row.job,status='success'),OWNER);service.active.clear()
    assert len(service.process_geometry(run_id,OWNER)['instances'])==32
    # Native geometry still uses its established JSON artifact syntax. Parse it
    # through strict bounded IO: duplicate identity keys cannot be last-wins.
    (target/'geometry-projection.json').write_text('{"schema":"forged",'+json.dumps(projection)[1:],encoding='utf-8')
    with pytest.raises(yaml_io.YamlError):
        service.process_geometry(run_id,OWNER)
    (target/'geometry-projection.json').write_text(json.dumps(projection),encoding='utf-8')
    if output['result'].get('routing_audit'):
        audited=service.process_routing_audit(run_id,OWNER)
        assert audited['summary']['blocked_component_count']==32
        with pytest.raises(RficNotFoundError):service.process_routing_audit(run_id,'another-owner')
        corrupted=deepcopy(audited);corrupted['design_revision_id']='rev_9999'
        (target/'routing-audit.json').write_text(json.dumps(corrupted),encoding='utf-8')
        with pytest.raises(ValueError,match='owned job'):service.process_routing_audit(run_id,OWNER)
        (target/'routing-audit.json').write_text(json.dumps(audited),encoding='utf-8')
    else:
        with pytest.raises(RficNotFoundError,match='historical'):service.process_routing_audit(run_id,OWNER)
    with pytest.raises(RficNotFoundError):service.process_geometry(run_id,'another-owner')
    forged=process_geometry.make_binding(project,'process_'+run_id,request['component_ids'])
    forged['source_input']['masters']={}
    with pytest.raises(ValueError,match='owned geometry job'):
        service.transact(DESIGN,{'expected_revision_id':revision,'idempotency_key':'forged',
            'operations':[{'op':'bind_process_geometry','binding':forged}]},OWNER)
    bound=service.bind_process_geometry(run_id,{'expected_revision_id':revision,'idempotency_key':'bind-process'},OWNER)
    assert bound['status']=='applied' and bound['physical_model']['process_geometry_current']
    exported=service.export(DESIGN,{'revision_id':bound['new_revision_id'],'recipe':'reproduction_bundle',
        'result_ids':[],'idempotency_key':'export-process'},OWNER)
    reopened=rfdesign.reopen_bundle(exported['bundle'])
    assert not reopened['issues'] and reopened['verification']['native_geometry_embedded']
    assert reopened['process_geometry_artifacts']['process_'+run_id]==projection
    invalid=deepcopy(exported['bundle'])
    invalid['process_geometry_artifacts']['process_'+run_id]['instances'][0]['scale']=2
    assert any(i['code']=='PROCESS_PROJECTION_INVALID' for i in rfdesign.reopen_bundle(invalid)['issues'])
