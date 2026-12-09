"""Existing runtime producer/pointer boundaries; synthetic artifacts, no jobs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import zipfile
import pytest
from metaclaw_core import rfdesign,yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from simulation.rfic_array_service import RficArrayService


@pytest.mark.parametrize('operation',['return_join','input_bus','output_bus','selector_input_pair','selector_output_pair','selector_stem','selector_complement'])
def test_existing_producer_accepts_only_registered_current_selector(tmp_path,monkeypatch,operation):
    service=RficArrayService(tmp_path)
    monkeypatch.setattr(service,'_geometry_engine',lambda:{})
    seen=[];monkeypatch.setattr(service,'_submit_job',lambda *args:(seen.append(args),{'accepted':True})[1])
    sources={'sources':[{'source_id':'source11','current':True,'next_operation':operation}]}
    monkeypatch.setattr(service,'_repair_sources',lambda *a:sources)
    request=dict(revision_id='rev_0001',component_ids=['pc_ch_00'],z_translation_m=0.,idempotency_key='synthetic',
        repair={'source_id':'source11','operation':operation})
    assert service.submit_process_geometry('design_monolithic_on_die',request,'owner')=={'accepted':True}
    assert seen[-1][-1]=='process_geometry' and seen[-1][1]['repair']==request['repair']
    for selector in [{'source_id':'unknown','operation':'return_join'},
                     {'source_id':'source11','operation':'output_bus' if operation!='output_bus' else 'input_bus'},
                     {'source_id':'source11','operation':'return_join','path':'C:/unowned'}]:
        changed=deepcopy(request);changed['repair']=selector
        with pytest.raises(ValueError):service.submit_process_geometry('design_monolithic_on_die',changed,'owner')
    changed=deepcopy(request);changed['repair']['diagnostic_control']={'kind':'via1','index':0}
    with pytest.raises(ValueError):service.submit_process_geometry('design_monolithic_on_die',changed,'owner')
    sources['sources'][0]['current']=False
    with pytest.raises(ValueError):service.submit_process_geometry('design_monolithic_on_die',request,'owner')
    assert len(seen)==1


@pytest.mark.parametrize('stage,next_operation',[('selector_output_pair','selector_stem'),('selector_stem','selector_complement'),('selector_complement',None)])
def test_catalogue_exposes_only_registered_next_reference_not_native_readiness(tmp_path,monkeypatch,stage,next_operation):
    from metaclaw_core.rfdesign.process_geometry import source_input
    service=RficArrayService(tmp_path);project=rfdesign.create_project()
    yaml_io.write_yaml(tmp_path/'learning-evaluation-worker.yaml',{'synthetic':True})
    monkeypatch.setattr(service,'design',lambda *a:{'project':project})
    monkeypatch.setattr(service,'_learning_evaluation_engine',lambda:{'campaign_ledger':'SYNTHETIC','authority_ref':'authority'})
    row=dict(id='synthetic_registered',schema='metahz.phase-repair-source/1',revision=1,authority_ref='authority',
        geometry_artifact_id='synthetic_geometry',stage=stage,source_input=source_input(project),source_binding=dict(
            project_id=project['project_id'],design_id=project['design_id'],design_revision_id='rev_0001',architecture=project['architecture']))
    ledger=SimpleNamespace(store=SimpleNamespace(list=lambda kind:[row],events=lambda key:[{'operation':'register_phase_repair_source','state':row}]))
    monkeypatch.setattr('metaclaw_core.ado.campaign.CampaignLedger',lambda path:ledger)
    source=service._repair_sources(project['design_id'],'owner')['sources'][0]
    assert source['next_operation']==next_operation and source['readiness']=='requires_native_source_revalidation'
    assert source['physical_qualified'] is False


@pytest.fixture
def pointer(tmp_path,monkeypatch):
    service=RficArrayService(tmp_path/'runtime');run='synthetic_job';root=service.root/run;root.mkdir()
    original=tmp_path/'campaign';attempt=original/'runtime-geometry'/run;geometry=attempt/'repair/geometry';geometry.mkdir(parents=True)
    project=rfdesign.create_project();request={'job_id':run,'project':project,'geometry':{'repair':{'source_id':'source11','operation':'return_join'}}}
    yaml_io.write_yaml(root/'request.yaml',request);yaml_io.write_yaml(attempt/'source-request.yaml',request)
    authority={'execution_root':str(original)};amendment={'id':'received_codesign_authority'}
    config={'campaign_ledger':str(tmp_path/'ledger'),'authority_ref':'received_campaign_authority'}
    yaml_io.write_yaml(root/'geometry-execution.yaml',config)
    yaml_io.write_yaml(root/'geometry-authority.yaml',{'authority':authority,'scope_amendment':amendment,'authority_events':[],'scope_events':[]})
    row={'id':'synthetic_execution','status':'process_completed','worker_completion_status':'stopped','resources':{'job_dir':str(attempt),'command':['SYNTHETIC']}}
    tree={'scope':'windows_job_including_descendants','active_processes':0,'root_exit_code':0,'terminated_by_limit':0}
    stop={'execution_id':row['id'],'job_dir':str(attempt),'command':['SYNTHETIC'],'process_tree':tree,'root_pid':12345,'root_exit_code':0}
    yaml_io.write_yaml(attempt/'owned-process-stop.yaml',stop)
    receipt={'ledger_receipt':row,'process_tree':tree,'exit_code':0,'stop_observation':stop}
    yaml_io.write_yaml(root/'geometry-campaign-execution.yaml',receipt)
    yaml_io.write_yaml(root/'geometry-pointer.yaml',dict(schema='metahz.runtime-campaign-geometry-pointer/1',
        geometry_root=str(geometry),campaign_attempt=str(attempt),job_id=run,artifact_id='process_'+run,source_id='source11'))
    (geometry/'project.json').write_bytes(b'EXPLICIT_SYNTHETIC_WITNESS')
    with zipfile.ZipFile(root/'geometry-witness.zip','x') as archive:archive.writestr('project.json',b'EXPLICIT_SYNTHETIC_WITNESS')
    fake=SimpleNamespace(store=SimpleNamespace(get=lambda key:authority if key==config['authority_ref'] else amendment,events=lambda key:[]),snapshot=lambda:{'executions':[row]})
    monkeypatch.setattr('metaclaw_core.ado.campaign.CampaignLedger',lambda *a:fake)
    monkeypatch.setattr(service,'_process_extraction_engine',lambda:config)
    return service,run,root,geometry,receipt,config


def test_pointer_reopen_verifies_exact_owned_source_bytes(pointer):
    service,run,root,geometry,_,_=pointer
    assert service._process_geometry_root(run)==geometry
    assert service._process_geometry_root(run)==geometry
    (geometry/'project.json').write_bytes(b'CHANGED_SAME_LENGTH______')
    with pytest.raises(ValueError,match='bytes changed'):service._process_geometry_root(run)


def test_repair_prepared_extraction_namespace_keeps_geometry_readable(pointer,monkeypatch):
    service,run,root,geometry,_,_=pointer
    project=yaml_io.read_yaml(root/'request.yaml')['project']
    job={'job_kind':'process_geometry','status':'success','design_id':project['design_id']}
    monkeypatch.setattr(service,'_owned',lambda *a:SimpleNamespace(job=job))
    monkeypatch.setattr(service,'result',lambda *a:{'artifact_id':'process_'+run,'component_ids':['pc_ch_00']})
    monkeypatch.setattr(service,'design',lambda *a:{'project':project})
    assert service.process_extraction_evidence(run,'owner')['availability']=='unavailable'
    evidence_root=service._process_extraction_root(run)
    assert evidence_root==root/'extractions' and not evidence_root.is_relative_to(geometry)
    attempt=evidence_root/'prepared_only';attempt.mkdir(parents=True)
    yaml_io.write_yaml(attempt/'request.yaml',{'scope':'SYNTHETIC_PREPARATION_NO_NATIVE_RESULT'})
    assert service._process_geometry_root(run)==geometry
    evidence=service.process_extraction_evidence(run,'owner')
    assert evidence['availability']=='invalid'
    assert evidence['attempts'][0]['reason_code']=='EXTRACTION_EVIDENCE_INVALID'
    assert evidence['physical_qualified'] is False
    assert service._process_geometry_root(run)==geometry


def test_ordinary_extraction_namespace_remains_compatible(tmp_path):
    service=RficArrayService(tmp_path);root=service.root/'ordinary';root.mkdir()
    yaml_io.write_yaml(root/'request.yaml',{'geometry':{}})
    assert service._process_extraction_root('ordinary')==root/'geometry/extractions'


@pytest.mark.parametrize('mutation',['missing_pointer','wrong_root','wrong_source','unknown_stop','missing_source','extra_file','changed_request'])
def test_pointer_missing_stale_or_unresolved_source_never_falls_back(pointer,mutation):
    service,run,root,geometry,receipt,config=pointer
    if mutation=='missing_pointer':(root/'geometry-pointer.yaml').unlink()
    elif mutation in ('wrong_root','wrong_source'):
        value=yaml_io.read_yaml(root/'geometry-pointer.yaml');value['geometry_root' if mutation=='wrong_root' else 'source_id']='different'
        yaml_io.write_yaml(root/'geometry-pointer.yaml',value,overwrite=True)
    elif mutation=='unknown_stop':
        changed=deepcopy(receipt);changed['ledger_receipt']['worker_completion_status']='unknown'
        yaml_io.write_yaml(root/'geometry-campaign-execution.yaml',changed,overwrite=True)
    elif mutation=='missing_source':(geometry/'project.json').unlink()
    elif mutation=='extra_file':(geometry/'extra').write_bytes(b'x')
    else:yaml_io.write_yaml(geometry.parent.parent/'source-request.yaml',{'changed':True},overwrite=True)
    with pytest.raises((ValueError,FileNotFoundError)):service._process_geometry_root(run)
