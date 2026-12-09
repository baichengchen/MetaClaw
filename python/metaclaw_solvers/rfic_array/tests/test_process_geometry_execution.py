"""Synthetic campaign boundary tests; no PCell or engine execution."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import process_geometry_execution as module


def setup(tmp_path,monkeypatch):
    runtime=tmp_path/'runtime';runtime.mkdir();ledger=tmp_path/'ledger';ledger.mkdir()
    (ledger/'ado.sqlite3').touch()
    request={'job_id':'123456abcdef','project':{'project_id':'p','design_id':'d',
        'revision':{'design_revision_id':'rev_0001'}},'geometry':{},'geometry_engine':{}}
    yaml_io.write_yaml(runtime/'request.yaml',request)
    yaml_io.write_yaml(runtime/'geometry-execution.yaml',{'campaign_ledger':str(ledger),'authority_ref':'saved'})
    monkeypatch.setattr(module,'validate_request',lambda value:value)
    monkeypatch.setattr(module,'CampaignLedger',lambda path:object())
    monkeypatch.setattr(module.campaign,'effective_authority',lambda *a:{'scope':module.campaign.CO_DESIGN_SCOPE})
    monkeypatch.setattr(module.campaign,'resolve_execution',lambda *a:{'deadline':{'mode':'unbounded'}})
    monkeypatch.setattr(module.campaign,'_check_limits',lambda *a:None)
    monkeypatch.setattr(module.campaign,'authority_record',lambda *a:{'execution_root':str(tmp_path)})
    return runtime,request


def test_same_generator_under_existing_campaign_receipt(tmp_path,monkeypatch):
    runtime,request=setup(tmp_path,monkeypatch);seen=[]
    def run(ledger,**kwargs):
        seen.append(kwargs);return {'status':'PROCESS_COMPLETED','physical_qualified':False}
    monkeypatch.setattr(module.campaign,'run_command',run)
    module.execute(runtime)
    assert seen[0]['timeout_seconds'] is None and seen[0]['family']=='software'
    assert seen[0]['operation']=='preparation' and seen[0]['subject']=='rfic_component'
    assert seen[0]['command'][-2:]==['--run-dir',str(runtime)]
    assert yaml_io.read_yaml(runtime/'request.yaml')==request
    assert (runtime/'geometry-campaign-execution.yaml').is_file()
    with pytest.raises(FileExistsError):module.execute(runtime)


@pytest.mark.parametrize('failure',['scope','finite','cancelled','missing_ledger'])
def test_no_scope_or_policy_bypass(tmp_path,monkeypatch,failure):
    runtime,_=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(module.campaign,'run_command',lambda *a,**k:pytest.fail('Unexpected dispatch'))
    if failure=='scope':monkeypatch.setattr(module.campaign,'effective_authority',lambda *a:{'scope':'old'})
    if failure=='finite':monkeypatch.setattr(module.campaign,'resolve_execution',lambda *a:{'deadline':{'mode':'finite','seconds':180}})
    if failure=='cancelled':(runtime/'cancel.requested').touch()
    if failure=='missing_ledger':(tmp_path/'ledger/ado.sqlite3').unlink()
    with pytest.raises((ValueError,InterruptedError,FileNotFoundError)):module.execute(runtime)


def test_changed_request_after_launch_cannot_be_attached(tmp_path,monkeypatch):
    runtime,request=setup(tmp_path,monkeypatch)
    def run(*a,**k):
        request['project']['revision']['design_revision_id']='changed'
        yaml_io.write_yaml(runtime/'request.yaml',request,overwrite=True)
        return {'status':'PROCESS_COMPLETED'}
    monkeypatch.setattr(module.campaign,'run_command',run)
    with pytest.raises(ValueError,match='changed'):module.execute(runtime)
    assert not (runtime/'geometry-campaign-execution.yaml').exists()
