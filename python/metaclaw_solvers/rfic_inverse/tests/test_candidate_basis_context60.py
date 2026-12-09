"""Process-local reuse controls using a real freshly solved 26-cap slab basis."""
from copy import deepcopy
import pickle
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_basis_context60 as c
from metaclaw_solvers.rfic_inverse import candidate_native60 as native
from metaclaw_solvers.rfic_inverse.tests.test_candidate_static_basis60 import replay_fixture


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    root,_,initial,seen=replay_fixture(tmp_path,monkeypatch)
    original_replay=initial();s=original_replay['bound']['system']
    descriptor,scene=seen[0][0][3:5];completion=tmp_path/'completion.json'
    raw={'nodes':s.nodes_m.copy(),'cells':s.tetrahedra.copy()}
    cad={'original':'new'};contract={'original':'caps'}
    options=dict(completion_path=completion,memory_budget_bytes=2**30,checkpoint=lambda:None,pdk_root=tmp_path)
    args=(raw,cad,contract,descriptor,scene,root)
    original=c.basis.read_candidate_basis;calls=[]
    def read(*a,**k):calls.append(1);return original(*a,**k)
    monkeypatch.setattr(c.basis,'read_candidate_basis',read)
    context=c.prepare_context(*args,**options)
    return context,args,options,calls


def test_full_replay_once_and_immutable_numeric_views(prepared):
    context,args,options,calls=prepared
    a=c.replay_context(context,*args,**options)
    with pytest.raises(ValueError):a['high'][0,0]=42
    with pytest.raises(ValueError):a['high'].setflags(write=True)
    with pytest.raises(ValueError):a['bound']['system'].operator.data.setflags(write=True)
    expected=a['numerical_reduction']['G_S'].copy()
    # Returned metadata, ndarray shape and CSR attributes are isolated, too.
    a['candidate_binding']['candidate_id']='changed'
    a['high'].shape=(a['high'].size,)
    a['bound']['system'].operator.data=np.zeros_like(a['bound']['system'].operator.data)
    for _ in range(3):
        b=c.replay_context(context,*args,**options)
        assert b['high'].ndim==2 and np.any(b['bound']['system'].operator.data)
        np.testing.assert_array_equal(b['numerical_reduction']['G_S'],expected)
        assert b['candidate_binding']['candidate_id']==args[4]['candidate_id']
    assert calls==[1]
    assert c.context_observation(context)['full_original_basis_replays']==1


@pytest.mark.parametrize('part',['scene','descriptor','cad','contract','raw'])
def test_changed_candidate_caps_material_or_raw_input_refused(prepared,part):
    context,args,options,_=prepared;changed=list(deepcopy(args))
    if part=='raw':changed[0]['nodes'][0,0]+=1e-9
    else:changed[{'scene':4,'descriptor':3,'cad':1,'contract':2}[part]]['foreign']='other_candidate'
    with pytest.raises(ValueError,match='changed'):c.replay_context(context,*changed,**options)


def test_context_cannot_be_serialized_constructed_or_transferred(prepared,monkeypatch):
    context,args,options,_=prepared
    with pytest.raises(TypeError):c.BasisContext()
    with pytest.raises(TypeError):pickle.dumps(context)
    with pytest.raises(ValueError):c.replay_context({'ready':True},*args,**options)
    with pytest.raises(ValueError):c.replay_context(object.__new__(c.BasisContext),*args,**options)
    monkeypatch.setattr(c.os,'getpid',lambda:-1)
    with pytest.raises(ValueError):c.replay_context(context,*args,**options)


def test_context_paths_and_memory_remain_bound(prepared,tmp_path):
    context,args,options,_=prepared
    for key,value in [('completion_path',tmp_path/'other'),('pdk_root',tmp_path/'foreign'),('memory_budget_bytes',1)]:
        with pytest.raises(ValueError):c.replay_context(context,*args,**dict(options,**{key:value}))


def test_immutable_copy_reservation_precedes_any_copy(prepared,monkeypatch):
    context,args,options,_=prepared
    replay=c.replay_context(context,*args,**options)
    monkeypatch.setattr(c.basis,'read_candidate_basis',lambda *a,**k:replay)
    monkeypatch.setattr(c,'_freeze',lambda *a,**k:pytest.fail('Unadmitted immutable copy'))
    with pytest.raises(MemoryError,match='copy/metadata'):
        c.prepare_context(*args,**dict(options,memory_budget_bytes=replay['bound']['estimated_combined_workspace_bytes']))


def test_many_bias_trials_rebind_same_actual_G_without_another_full_replay(prepared,monkeypatch):
    context,args,options,calls=prepared;raw,cad,contract,descriptor,scene,root=args
    # Canonical source construction has separate full-layout controls. Here the
    # actual independently replayed 26-cap numbers test same-operation reuse.
    scene.update(routing_protocol={'frozen':True},**{k:[] for k in ('layout','partition','numerical_geometry','domain','technology')})
    for k in ('ports','external_conductors','numerical_electrodes','source_incidence'):descriptor.setdefault(k,[])
    context=c.prepare_context(raw,cad,contract,descriptor,scene,root,**options)
    monkeypatch.setattr(native.routing60,'validate_routing_source',lambda *a,**k:None)
    monkeypatch.setattr(native.routing60,'validate_routing_bias_source',lambda *a,**k:None)
    monkeypatch.setattr(native,'compile_routing_interface',lambda *a,**k:deepcopy(descriptor))
    def bind(trial,desc,contacts,G,J,**kw):
        assert len(contacts)==26
        return dict(trial_id=trial['candidate_id'],G=G.copy(),J=J.copy())
    monkeypatch.setattr(native.native_dc,'bind_reduction',bind)
    results=[]
    for i,v in enumerate((.70,.74,.78)):
        trial=deepcopy(scene);trial.update(candidate_id=f'trial_{i}',bias={'base_bias_supply_V':v},
            bias_trial={'geometry_candidate_id':scene['candidate_id']})
        results.append(native.prepare_trial_reduction(scene,descriptor,trial,raw,cad,contract,root,
            **options,basis_context=context)['reduction'])
    assert len(calls)==2 # One separate fixture replay, one fresh campaign context.
    assert len({r['trial_id'] for r in results})==3
    for r in results[1:]:
        np.testing.assert_array_equal(r['G'],results[0]['G']);np.testing.assert_array_equal(r['J'],results[0]['J'])
