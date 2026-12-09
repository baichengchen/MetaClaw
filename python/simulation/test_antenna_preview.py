"""Private profile admission and existing workspace ownership, without a solve."""
from copy import deepcopy
from pathlib import Path
import threading
import pytest
from simulation.antenna_preview import PROFILE,PreviewAdapter,check,frozen_scene,settings
from simulation.antenna_workspace import _settings,allowed_path

@pytest.fixture
def scene():return frozen_scene('C12')

def test_all_six_absolute_scenes():
    for design in ('D0','C01','C07','C03','C12','C18'):
        scene=frozen_scene(design)
        assert check(scene,{'id':'current-design','conductor_ids':scene['initial_conductor_ids']},settings())==design

@pytest.mark.parametrize('change',[
    lambda s:s['frequencies_hz'].__setitem__(0,61e9),
    lambda s:s['materials'][0].__setitem__('epsilon_r',2.65),
    lambda s:s['conductors'][0].__setitem__('model','pec'),
    lambda s:s['ports'][0].__setitem__('reference_ohm',75),
    lambda s:s.__setitem__('revision',s['revision']+1),
    lambda s:s['mesh']['axes_m']['x'].__setitem__(2,s['mesh']['axes_m']['x'][2]+1e-6),
])
def test_changed_physics_refused_before_worker(scene,change):
    change(scene)
    with pytest.raises(ValueError):check(scene,None,settings())

@pytest.mark.parametrize('key,value',[
    ('output_roles',['s11','zin']),('duration_ns',.2),('time_steps',1000),('dt_scale',.5),
    ('harp_mode','hybrid'),('fresh_solve',False),('numerical_profile_id','old-bank'),
    ('source_contract_id','changed'),('sampling_contract_id','missing-H'),
    ('host_memory_bytes',1024**3),('device_memory_bytes',1024**3),('profile_session_id','../escape'),
])
def test_changed_scope_refused(scene,key,value):
    cfg=settings();cfg[key]=value
    with pytest.raises(ValueError):check(scene,None,cfg)

def test_field_and_candidate_changes_refused(scene):
    cfg=settings();cfg['field_observer']={}
    with pytest.raises(ValueError):check(scene,None,cfg)
    with pytest.raises(ValueError):check(scene,{'id':'edit','conductor_ids':['unknown']},settings())

def test_public_grammar_accepts_no_paths():
    cfg=settings();cfg['profile_session_id']='a'*32
    assert _settings(cfg,'harp_v1')['numerical_profile_id']==PROFILE
    with pytest.raises(ValueError):_settings({**cfg,'python_executable':'anything'},'harp_v1')
    with pytest.raises(ValueError):_settings({'fresh_solve':True},'harp_v1')
    with pytest.raises(ValueError):_settings({'numerical_profile_id':PROFILE},'harp_v1')

def test_exact_routes():
    assert allowed_path(['profiles',PROFILE,'close'],'POST')
    assert not allowed_path(['profiles','another','close'],'POST')
    assert allowed_path(['jobs','a'*32,'artifacts','payload'],'GET')
    assert not allowed_path(['jobs','a'*32,'artifacts','../../private'],'GET')
    assert not allowed_path(['jobs','a'*32,'artifacts','payload'],'POST')

class Default:
    def __init__(self):self.closed=0
    def capabilities(self,*args):return {'solver':'harp_v1','ready':True,'default':True}
    def close(self):self.closed+=1

def adapter(tmp_path,**changes):
    cfg=dict(enabled=False,validation_mode=False,package_identity='test-private',remote_preset_id='a'*32,
        preset_store=str(tmp_path/'secrets.yaml'),remote_python='/home/owner/private/bin/python',
        remote_package_root='/home/owner/private/lib/python3.11/site-packages',remote_sessions_root='/home/owner/private/outputs')
    cfg.update(changes)
    return PreviewAdapter(Default(),cfg,tmp_path/'preview')

def test_disabled_preserves_default_and_refuses_preview(tmp_path,scene):
    owner=adapter(tmp_path)
    assert owner.capabilities(scene,{})['default']
    assert not owner.capabilities(scene,settings())['ready']
    assert owner.dispatch_counter==0

def test_persistent_attempt_counter_and_close(tmp_path):
    owner=adapter(tmp_path)
    from metaclaw_core import yaml_io
    yaml_io.write_yaml(owner.counter_path,{'attempts':9})
    assert adapter(tmp_path).profiles()[0]['native_dispatch_counter']==9
    assert owner.close_preview()['no_session']

def test_start_failure_closes_client_and_clears_emit(tmp_path,scene,monkeypatch):
    owner=adapter(tmp_path,validation_mode=True)
    # Inert post-admission transport lifecycle fixture; production retirement
    # is exercised separately without this explicit override.
    monkeypatch.setattr(owner,'_enabled',lambda:None)
    closed=[]
    class Client:
        def close(self):closed.append(True)
    def fail(*args):owner.client=Client();raise RuntimeError('startup fails')
    monkeypatch.setattr(owner,'_start',fail)
    with pytest.raises(RuntimeError):owner.evaluate(scene,{'id':'current-design','conductor_ids':scene['initial_conductor_ids']},settings(),tmp_path,lambda e:None,threading.Event())
    assert closed and owner.client is None and owner.emit is None and owner.dispatch_counter==0

def test_expired_deployment_never_connects(tmp_path,scene,monkeypatch):
    owner=adapter(tmp_path,validation_mode=True,dispatch_deadline=1)
    # Preserve the independent post-admission expiry guard without pretending
    # that the retired public admission path is enabled.
    monkeypatch.setattr(owner,'_enabled',lambda:None)
    with pytest.raises(TimeoutError):owner.evaluate(scene,None,settings(),tmp_path,None,threading.Event())
    assert owner.client is None and owner.dispatch_counter==0

def test_explicit_resident_release_only(tmp_path):
    owner=adapter(tmp_path)
    owner.release_job({},True)
    assert owner.default.closed==1
    owner.release_job({'numerical_profile_id':PROFILE,'profile_session_id':'a'*32},True)
    assert owner.default.closed==1
