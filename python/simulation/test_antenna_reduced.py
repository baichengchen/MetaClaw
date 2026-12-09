"""Paired reduced-job orchestration; synthetic fixtures establish software only."""
from copy import deepcopy
import threading
import time

import pytest

from metaclaw_core.whole_device_contract import QUERY_SCHEMA,RESULT_SCHEMA
from simulation.antenna_reduced import ReducedWorkspace,allowed_path
from simulation.antenna_local import _configuration,LocalAdapter


def query():return dict(schema=QUERY_SCHEMA,family_id='test',width_mm=10.,frequencies_hz=[4e9,8e9],accuracy_policy='diagnostic')


class Adapter:
    def __init__(self):self.wait=False;self.calls=0
    def reduced_families(self):return {'schema':'metaclaw.harp-whole-device-families/1','families':[]}
    def reduced_evaluate(self,value,settings,output,emit,cancel):
        self.calls+=1;emit({'stage':'reduced_solve'})
        while self.wait:
            if cancel.wait(.01):raise InterruptedError('cancelled test worker')
        return dict(schema=RESULT_SCHEMA,query=deepcopy(value),actual_mode='whole_device_rom',
            frequencies_hz=value['frequencies_hz'],s11=[[0.,0.],[0.,0.]],impedance_ohm=[[50.,0.],[50.,0.]],
            impedance_pole=[False,False],evidence=dict(fresh_solve_count=self.calls,full_grid_update_calls=0,
                full_grid_field_allocations=0,operational_reference_solves=0,basis_reconstructions=0))


def wait(owner,ident):
    for _ in range(200):
        row=owner.dispatch(['jobs',ident],'GET')
        if row['status'] in ('succeeded','failed','cancelled'):return row
        time.sleep(.01)
    raise AssertionError('test job did not finish')


def test_durable_results_reopen_and_new_solve(tmp_path):
    adapter=Adapter();owner=ReducedWorkspace(tmp_path,adapter)
    first=owner.start({'query':query(),'settings':{}});saved=wait(owner,first['id'])
    assert saved['status']=='succeeded';owner.close()
    reopened=ReducedWorkspace(tmp_path,adapter)
    assert reopened.dispatch(['jobs',first['id']],'GET')['result']==saved['result']
    second=reopened.start({'query':dict(query(),width_mm=12.),'settings':{}})
    assert wait(reopened,second['id'])['result']['evidence']['fresh_solve_count']==2
    reopened.close()


def test_cancel_is_not_replayed_result_and_active_blocks_shutdown(tmp_path):
    adapter=Adapter();adapter.wait=True;owner=ReducedWorkspace(tmp_path,adapter)
    first=owner.start({'query':query(),'settings':{}})
    with pytest.raises(RuntimeError):owner.close()
    with pytest.raises(ValueError):owner.start({'query':query(),'settings':{}})
    owner.dispatch(['jobs',first['id'],'cancel'],'POST',{})
    assert wait(owner,first['id'])['status']=='cancelled';owner.close()


def test_paths_settings_and_policy_are_closed(tmp_path):
    owner=ReducedWorkspace(tmp_path,Adapter())
    for body in ({'query':dict(query(),artifact_path='bad'),'settings':{}},
                 {'query':query(),'settings':{'device':'cuda'}},
                 {'query':query(),'settings':{},'callback':'bad'}):
        with pytest.raises(ValueError):owner.start(body)
    assert allowed_path(['families'],'GET')
    assert not allowed_path(['families'],'POST')
    assert not allowed_path(['jobs','../private'],'GET')


def test_trusted_config_keeps_native_mode_and_separate_reduced_route(tmp_path):
    import sys
    config=_configuration('harp_v1',dict(python_executable=sys.executable,
        whole_device_models={'cavity':str(tmp_path/'small.npz')}),tmp_path)
    adapter=LocalAdapter('harp_v1',config,tmp_path)
    reduced=adapter.reduced_adapter()
    assert config['mode']=='direct' and reduced.config['mode']=='whole_device_rom'
    assert reduced.config['precision']=='float64'
    assert reduced.config['whole_device_models']==config['whole_device_models']
    with pytest.raises(ValueError):_configuration('harp_v1',dict(python_executable=sys.executable,whole_device_models={'bad':'relative.npz'}),tmp_path)


def window_query():
    from metaclaw_core.finite_window_contract import QUERY_SCHEMA as WINDOW_SCHEMA
    return dict(schema=WINDOW_SCHEMA,family_id='test-window',width_mm=10.,frequencies_hz=[4e9,8e9],
        accuracy_policy='validated_points',expected_evaluations=5)


def test_finite_window_job_retains_requested_mode_and_reopens(tmp_path):
    from metaclaw_core.finite_window_contract import RESULT_SCHEMA as WINDOW_RESULT
    class WindowAdapter(Adapter):
        def reduced_evaluate(self,value,settings,output,emit,cancel):
            self.calls+=1
            assert settings['harp_mode']=='adaptive'
            assert settings['reduction_implementation']=='whole_device_window'
            return dict(schema=WINDOW_RESULT,query=deepcopy(value),actual_mode='adaptive',
                implementation_mode='whole_device_window',actual_device='cpu',precision='float64/complex128',
                frequencies_hz=value['frequencies_hz'],s11=[[0.,0.],[0.,0.]],impedance_ohm=[[50.,0.],[50.,0.]],
                impedance_pole=[False,False],evidence=dict(fresh_solve_count=self.calls),
                artifacts={'spectra':'C:/private-runtime/spectra.npz'},
                resources={'worker_log':'C:/private-runtime/worker.log','cpu_seconds':1.,
                    'runtime':{'python':'C:/private-runtime/python.exe','python_version':'3.11.7'}},
                planning={'native_lifecycles':[{'directory':'C:/private-runtime/trial','exit_code':0}]})
    adapter=WindowAdapter();owner=ReducedWorkspace(tmp_path,adapter)
    first=owner.start({'query':window_query(),'settings':{'harp_mode':'adaptive','reduction_implementation':'whole_device_window'}})
    saved=wait(owner,first['id'])
    assert saved['status']=='succeeded'
    assert saved['settings']['harp_mode']=='adaptive'
    assert 'artifacts' not in saved['result'] and 'worker_log' not in saved['result']['resources']
    assert saved['result']['resources']['cpu_seconds']==1.
    assert saved['result']['planning']['native_lifecycles']==[{'exit_code':0}]
    assert owner.rows[first['id']]['result']['artifacts']['spectra']=='C:/private-runtime/spectra.npz'
    assert owner.dispatch(['jobs'],'GET')['jobs'][0]['settings']['reduction_implementation']=='whole_device_window'
    owner.close();reopened=ReducedWorkspace(tmp_path,adapter)
    assert reopened.dispatch(['jobs',first['id']],'GET')['settings']['harp_mode']=='adaptive'
    assert reopened.dispatch(['jobs',first['id']],'GET')['settings']['reduction_implementation']=='whole_device_window'
    with pytest.raises(ValueError):reopened.start({'query':window_query(),'settings':{'harp_mode':'whole_device_rom'}})


def test_trusted_window_route_keeps_native_device_separate(tmp_path):
    import sys
    config=_configuration('harp_v1',dict(python_executable=sys.executable,device='cuda:0',
        finite_window_models={'test-window':{'model_path':str(tmp_path/'small.npz'),'bundle_path':str(tmp_path/'bundle.json')}}),tmp_path)
    adapter=LocalAdapter('harp_v1',config,tmp_path)
    reduced=adapter.finite_window_adapter('reduced');adaptive=adapter.finite_window_adapter('adaptive')
    assert reduced.config['mode']=='reduced' and reduced.config['device']=='cpu'
    assert adaptive.config['mode']=='adaptive' and adaptive.config['device']=='cuda:0'
    assert reduced.config['precision']==adaptive.config['precision']=='float64'
    local=adapter.finite_window_adapter('reduced','local_response')
    assert local is not reduced and local.config['device']=='cuda:0'
    assert adapter.finite_window_adapter('reduced','local_response') is local
    assert local.config['cache_root']!=reduced.config['cache_root']
    with pytest.raises(ValueError):adapter.finite_window_adapter('whole_device_rom')
    with pytest.raises(ValueError):adapter.finite_window_adapter('reduced','custom.py')
    adapter.close_reduced_adapters()


def test_finite_window_filesystem_error_is_private_in_job_and_list(tmp_path):
    class FailedAdapter(Adapter):
        def reduced_evaluate(self,*args):
            raise FileNotFoundError(2,'No such file or directory',r'C:\private-runtime\events\event.partial')
    owner=ReducedWorkspace(tmp_path,FailedAdapter())
    started=owner.start({'query':window_query(),'settings':{}})
    public=wait(owner,started['id'])
    assert public['status']=='failed' and 'No such file' in public['error']
    assert 'C:' not in public['error'] and 'private-runtime' not in public['error']
    listed=owner.dispatch(['jobs'],'GET')['jobs'][0]
    assert listed['error']==public['error']
    assert 'private-runtime' in owner.rows[started['id']]['error']
    from simulation.antenna_reduced import _public_finite
    assert '/srv/private' not in _public_finite("[Errno 2] No such file: '/srv/private/request.yaml'")
    assert _public_finite('See https://metahz.ai/docs/api')=='See https://metahz.ai/docs/api'


def test_local_bridge_preserves_only_compact_settings(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    from simulation import antenna_local
    from metaclaw_core import yaml_io
    config=_configuration('harp_v1',dict(python_executable=sys.executable,mode='reduced',precision='float64'),tmp_path)
    adapter=LocalAdapter('harp_v1',config,tmp_path)
    adapter.directory=tmp_path/'bridge';(adapter.directory/'requests').mkdir(parents=True)
    adapter.process=SimpleNamespace(poll=lambda:None)
    monkeypatch.setattr(adapter,'_start',lambda:None)
    def respond(_):
        path=next((adapter.directory/'requests').glob('*/request.yaml'))
        request=yaml_io.read_yaml(path)
        assert set(request['settings'])=={'seconds','host_memory_bytes','device_memory_bytes','storage_bytes','harp_mode','reduction_implementation'}
        assert request['settings']['harp_mode']=='reduced'
        assert request['settings']['reduction_implementation']=='local_response'
        yaml_io.write_yaml(path.parent/'response.yaml',dict(id=request['id'],status='completed',result={'software_fixture':True}))
    monkeypatch.setattr(antenna_local.time,'sleep',respond)
    result=adapter._request('evaluate',window_query(),None,{'harp_mode':'reduced','reduction_implementation':'local_response'},tmp_path/'out')
    assert result['software_fixture']


def test_existing_workspace_dispatch_shares_active_and_shutdown_guard(tmp_path):
    from simulation.antenna_workspace import AntennaWorkspace,allowed_path as workspace_path
    adapter=Adapter();adapter.wait=True
    owner=AntennaWorkspace(tmp_path,adapters={'harp_v1':adapter})
    assert workspace_path(['reduced','families'],'GET')
    assert owner.dispatch(['reduced','families'],'GET')['families']==[]
    row=owner.dispatch(['reduced','evaluations'],'POST',{'query':query(),'settings':{}})
    assert owner.begin_shutdown_if_idle() is False
    owner.dispatch(['reduced','jobs',row['id'],'cancel'],'POST',{})
    assert wait(owner._reduced_workspace,row['id'])['status']=='cancelled'
    assert owner.begin_shutdown_if_idle() is True
    owner.close()
