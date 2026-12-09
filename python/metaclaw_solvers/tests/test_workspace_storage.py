"""Storage and worker ingress only, with all actual solvers absent."""
import json  # Original file fixture only.

import pytest

from metaclaw_solvers import workspace_records as records
from metaclaw_solvers.workspace_service import WorkspaceService


def test_interrupted_original_job_gets_new_overlay_without_mutating_original(tmp_path):
    folder=tmp_path/('a'*32);folder.mkdir()
    original=folder/'job.json'
    raw=json.dumps({'id':'a'*32,'status':'queued','result':None}).encode()
    original.write_bytes(raw)
    subject=WorkspaceService(tmp_path,'pngf')
    assert subject.get('a'*32)['status']=='failed'
    assert records.read(folder/'job.yaml')['error']=='worker owner interrupted'
    assert original.read_bytes()==raw
    (folder/'job.yaml').write_text('storage_schema: wrong\n',encoding='utf-8')
    with pytest.raises(ValueError,match='envelope'):subject.get('a'*32)


def test_worker_rejects_unversioned_request_before_importing_evaluator(tmp_path):
    from metaclaw_solvers.workspace_worker import main
    path=tmp_path/'request.yaml';path.write_text('solver: pngf\n',encoding='utf-8')
    with pytest.raises(ValueError,match='envelope'):main(['--request',str(path)])
    assert not (tmp_path/'worker-result.yaml').exists()


def test_bank_inventory_prefers_current_without_duplicate_identity(tmp_path):
    folder=tmp_path/'bank';folder.mkdir()
    (folder/'bank.json').write_text('{"contract":{}}',encoding='utf-8')
    records.write(folder/'bank.yaml',{'contract':{'format':'current'}})
    assert records.inventory(tmp_path,'bank')==[folder/'bank.yaml']
    assert records.read(folder/'bank.yaml',original=True)=={'contract':{'format':'current'}}
