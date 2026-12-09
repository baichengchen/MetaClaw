"""Synthetic orchestration boundaries; no native authority or physics claim."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import learning_evaluation as evaluation


def fixture(tmp_path,monkeypatch,kind='device_circuit'):
    binding=dict(project_id='p',design_id='d',design_revision_id='rev_0001',architecture='monolithic_on_die',
        job_id='abcdef123456',artifact_id='learning_abcdef123456',component_id='C1')
    component={'design_binding':binding,'artifact_id':binding['artifact_id'],'component_id':'C1',
        'seed':{'method_id':'synthetic','method_version':'1','invocation':{}},'physical_qualified':False}
    source=tmp_path/'source';source.mkdir()
    monkeypatch.setattr(evaluation.learning_circuit,'_component',lambda path:deepcopy(component))
    request={'job_id':'123456abcdef','project':{'project_id':'p','design_id':'d','architecture':'monolithic_on_die',
        'revision':{'design_revision_id':'rev_0001'}},'evaluation':{'evaluation_kind':kind,
        'source_geometry_job_id':binding['job_id'],'source_artifact_id':binding['artifact_id'],
        'component_id':'C1','source_component_root':str(source),'source_result':deepcopy(component)},
        'evaluation_engine':{'campaign_ledger':str(tmp_path/'ledger'),'authority_ref':'recorded',
        'extraction_profile_job':str(tmp_path/'profile'),'geometry_engine':{},
        'circuit_model_root':str(tmp_path/'models'),'ngspice_executable':str(tmp_path/'ngspice.exe')}}
    return request,component


@pytest.mark.parametrize('field',['component_id','source_artifact_id','source_geometry_job_id'])
def test_source_mixing_rejected(tmp_path,monkeypatch,field):
    request,component=fixture(tmp_path,monkeypatch)
    assert evaluation.validate_request(request)==component
    request['evaluation'][field]='foreign'
    with pytest.raises(ValueError,match='immutable runtime source'):evaluation.validate_request(request)


def test_source_content_edit_rejected(tmp_path,monkeypatch):
    request,_=fixture(tmp_path,monkeypatch)
    request['evaluation']['source_result']['seed']['method_version']='changed'
    with pytest.raises(ValueError):evaluation.validate_request(request)


@pytest.mark.parametrize('kind',['native_extraction','device_circuit'])
def test_envelope_diagnostic_binding_and_rejection(tmp_path,monkeypatch,kind):
    request,component=fixture(tmp_path,monkeypatch,kind)
    if kind=='native_extraction':
        payload={'schema':evaluation.learning_native.SCHEMA,'physical_qualified':False,
            'expectation':{'design_binding':deepcopy(component['design_binding'])},
            'request_binding':{'geometry_artifact_id':component['artifact_id']}}
    else:
        payload={'schema':'metahz.learning-cmim-circuit-result/1','physical_qualified':False,
            'design_binding':deepcopy(component['design_binding']),'artifact_id':component['artifact_id']}
    result=evaluation.envelope(request,component,payload,tmp_path)
    assert result['source_geometry_unchanged'] and result['physical_qualified'] is False
    assert result['rawrefs'][1]['role']=='owned_native_execution'
    payload['physical_qualified']=True
    with pytest.raises(ValueError):evaluation.envelope(request,component,payload,tmp_path)


def test_missing_campaign_cannot_create_authority(tmp_path,monkeypatch):
    request,_=fixture(tmp_path,monkeypatch);(tmp_path/'ledger').mkdir()
    path=tmp_path/'request.yaml';yaml_io.write_yaml(path,request)
    monkeypatch.setattr(evaluation,'CampaignLedger',lambda *a:pytest.fail('No new ledger'))
    with pytest.raises(FileNotFoundError,match='Existing campaign'):evaluation.execute(path)


def test_finite_policy_cannot_be_disabled_by_runtime_request(tmp_path,monkeypatch):
    request,_=fixture(tmp_path,monkeypatch);ledger=tmp_path/'ledger';ledger.mkdir();(ledger/'ado.sqlite3').touch()
    path=tmp_path/'request.yaml';yaml_io.write_yaml(path,request)
    monkeypatch.setattr(evaluation,'CampaignLedger',lambda *a:object())
    monkeypatch.setattr(evaluation.engineering_campaign,'effective_authority',lambda *a:{})
    monkeypatch.setattr(evaluation.engineering_campaign,'resolve_execution',lambda *a:{'deadline':{'mode':'finite','seconds':1}})
    with pytest.raises(ValueError,match='Persisted completion'):evaluation.execute(path)
    assert not (tmp_path/'runtime-learning').exists()
