"""Unmodified production admission refuses retired preview before transport."""
import builtins
from copy import deepcopy
import subprocess
import threading
import pytest
from metaclaw_core import yaml_io
from simulation import antenna_local as local, antenna_preview as preview


def configuration(tmp_path, enabled=False, validation_mode=False):
    return dict(enabled=enabled, validation_mode=validation_mode, package_identity='retained-test-profile',
        remote_preset_id='a'*32, preset_store=str(tmp_path/'never-read-presets.yaml'),
        remote_python='/retained/python', remote_package_root='/retained/package', remote_sessions_root='/retained/sessions')


class Default:
    def __init__(self):self.closed=0
    def capabilities(self,*a):return {'default':True}
    def close(self):self.closed+=1


@pytest.fixture
def no_transport(monkeypatch):
    original=builtins.__import__
    def guarded(name,*a,**k):
        assert not name.startswith(('metaclaw_solvers.harp','metaclaw_solvers.antenna_evaluation','simulation.remote_llm'))
        return original(name,*a,**k)
    monkeypatch.setattr(builtins,'__import__',guarded)
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('Retired preview may not launch a process'))


@pytest.mark.parametrize('enabled,validation_mode',[(False,False),(True,False),(False,True),(True,True)])
def test_actual_local_factory_never_constructs_the_retired_transport(tmp_path, monkeypatch, no_transport, enabled, validation_mode):
    config=configuration(tmp_path,enabled,validation_mode)
    path=tmp_path/'deployment.yaml';yaml_io.write_yaml(path,dict(schema=local.SCHEMA,solvers={},private_preview=config))
    monkeypatch.setattr(preview,'PreviewAdapter',lambda *a,**k:pytest.fail('Local factory must use RustRuntimeRequired'))
    owner=local.load_local_adapters(path,tmp_path/'owners')['harp_v1']
    assert type(owner)is local.RustRuntimeRequired
    value=owner.capabilities(preview.frozen_scene('D0'),preview.settings())
    assert value['ready']is False and value['requirements'][0]['code']=='RUST_RUNTIME_REQUIRED'
    assert 'retired'in value['requirements'][0]['message']
    assert not(tmp_path/'owners/harp-preview').exists()


@pytest.mark.parametrize('enabled,validation_mode',[(False,False),(True,False),(False,True),(True,True)])
def test_actual_direct_preview_all_start_routes_refuse_without_admission_override(tmp_path, no_transport, enabled, validation_mode):
    owner=preview.PreviewAdapter(Default(),configuration(tmp_path,enabled,validation_mode),tmp_path/'preview')
    scene=preview.frozen_scene('D0');settings=preview.settings()
    result=owner.capabilities(scene,settings)
    assert result['ready']is False and 'retired'in result['requirements'][0]['message']
    row=owner.profiles()[0]
    assert row['enabled']is False and row['validation_mode']is False and row['retired']is True and row['ready']is False
    assert row['id']==preview.PROFILE and row['independent_reference_qualified']is False
    for call in (
        lambda:owner.prepare(scene,settings,tmp_path,lambda e:None,threading.Event()),
        lambda:owner.evaluate(scene,None,settings,tmp_path,lambda e:None,threading.Event()),
        lambda:owner._start('a'*32,lambda e:None,1e20),
    ):
        with pytest.raises(ValueError,match='Python HARP preview is retired'):call()
    assert owner.client is None and owner.session is None and owner.dispatch_counter==0
    assert owner.capabilities(scene,{})=={'default':True}


def test_new_start_refusal_preserves_existing_owned_cleanup_until_explicit_close(tmp_path,no_transport):
    owner=preview.PreviewAdapter(Default(),configuration(tmp_path,True,True),tmp_path/'preview')
    closed=[]
    class Session:
        def close(self):closed.append('session');return {'cleanup_verified':True}
    class Client:
        def close(self):closed.append('client')
    session,client=Session(),Client();owner.session=session;owner.client=client;owner.session_id='a'*32
    with pytest.raises(ValueError,match='retired'):owner._start('b'*32,None,1e20)
    assert owner.session is session and owner.client is client and closed==[]
    assert owner.close_preview()['cleanup_verified']is True
    assert closed==['session','client']and owner.session is None and owner.client is None
    owner.close();assert owner.default.closed==1


def test_pure_historical_scene_and_scope_helpers_remain_available(no_transport):
    for name in preview.DESIGNS:
        scene=preview.frozen_scene(name)
        assert preview.check(scene,None,preview.settings())==name
        changed=deepcopy(scene);changed['frequencies_hz'][0]=61e9
        with pytest.raises(ValueError):preview.check(changed,None,preview.settings())
