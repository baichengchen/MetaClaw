"""Actual filesystem/thread protocol tests; no native numerical execution."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import uuid

import pytest

from metaclaw_core import antenna_iteration_channel as C


def spec(root):
    return dict(schema=C.SCHEMA,directory=str(root/'iteration-channel'),token=str(uuid.uuid4()),
                scenario='resident_fresh',timeout_seconds=1)


def test_dispatch_delivery_ack_are_distinct_durable_create_only_events(tmp_path):
    contract=spec(tmp_path)
    def worker():
        owner=C.Worker(contract,export_root=tmp_path,prepared_parent={'id':'synthetic'},actual_owner={'pid':123})
        owner.dispatch()
        path=tmp_path/'result.json';C.write_once(path,{'status':'completed','fresh_counter':2})
        owner.finish({'status':'completed'},path,[path]);return owner.files
    with ThreadPoolExecutor() as pool:
        future=pool.submit(worker)
        ready=C.wait(Path(contract['directory'])/'ready.json',contract)
        assert ready['prepared_parent']=={'id':'synthetic'}
        C.write_once(Path(contract['directory'])/'dispatch.json',dict(C.identity(contract),operation='evaluate'))
        complete=C.wait(Path(contract['directory'])/'complete.json',contract)
        assert json.loads(Path(complete['result_path']).read_text())['fresh_counter']==2
        assert not future.done()
        C.write_once(Path(contract['directory'])/'ack.json',dict(C.identity(contract),operation='delivered'))
        assert len(future.result(timeout=2))==4
    with pytest.raises(FileExistsError):C.write_once(Path(contract['directory'])/'ack.json',{})


@pytest.mark.parametrize('extra',[{'geometry':{}},{'index':2},{'token':str(uuid.uuid4())},{'operation':'load_saved'}])
def test_dispatch_cannot_override_declared_model_or_replay_other_query(tmp_path,extra):
    contract=spec(tmp_path);owner=C.Worker(contract,export_root=tmp_path,prepared_parent={},actual_owner={'pid':123})
    C.write_once(owner.root/'dispatch.json',dict(C.identity(contract),operation='evaluate',**extra) if 'operation' not in extra else {**C.identity(contract),**extra})
    with pytest.raises(ValueError):owner.dispatch()


def test_cancel_and_worker_exit_do_not_wait_until_timeout(tmp_path):
    contract=spec(tmp_path);C.cancel(contract)
    with pytest.raises(InterruptedError):C.wait(Path(contract['directory'])/'ready.json',contract)
    other=spec(tmp_path/'other')
    with pytest.raises(RuntimeError,match='exited'):C.wait(Path(other['directory'])/'ready.json',other,alive=lambda:False)


def test_foreign_missing_and_nonterminal_outputs_cannot_publish_completion(tmp_path):
    contract=spec(tmp_path);owner=C.Worker(contract,export_root=tmp_path,prepared_parent={},actual_owner={'pid':123})
    path=tmp_path/'result.json';C.write_once(path,{'status':'running'})
    with pytest.raises(ValueError,match='terminal'):owner.finish({'status':'running'},path,[path])
    with pytest.raises(ValueError,match='missing'):owner.finish({'status':'completed'},tmp_path/'missing.json',[])
    assert not (owner.root/'complete.json').exists()


def test_failed_result_is_published_without_waiting_for_ack(tmp_path):
    contract=spec(tmp_path);owner=C.Worker(contract,export_root=tmp_path,prepared_parent={},actual_owner={'pid':123})
    path=tmp_path/'result.json';C.write_once(path,{'status':'failed','error':'synthetic'})
    owner.finish({'status':'failed'},path,[path])
    assert C.read(owner.root/'complete.json')['status']=='failed'


def test_malformed_repeated_or_nonfinite_message_is_rejected(tmp_path):
    for text in ('{"x":1,"x":2}','{"x":NaN}','[]'):
        path=tmp_path/'bad.json';path.write_text(text)
        with pytest.raises(ValueError):C.read(path)
