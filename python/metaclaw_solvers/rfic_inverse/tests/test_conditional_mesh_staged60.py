"""Pure mocked lifecycle/transport controls; no Gmsh import or meshing."""
from types import SimpleNamespace
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import conditional_mesh60 as m


def phase_model(dimension=1):
    width=dimension+1
    ids=np.array([31],dtype=np.uint64);flat=np.arange(1,width+1,dtype=np.uint64)
    mesh=SimpleNamespace(getElements=lambda d,*args:([dimension],[ids],[flat]),
        getNodes=lambda:(np.arange(1,width+1,dtype=np.uint64),np.arange(width*3,dtype=np.float64),[]))
    raw={'surfaces':[{'tag':11,'boundary_curves':[{'tag':7}]}]}
    return SimpleNamespace(mesh=mesh,getEntities=lambda d:[(d,7 if d==1 else 11)]),raw


@pytest.mark.parametrize('dimension',[1,2])
def test_complete_original_phase_transport(dimension):
    model,raw=phase_model(dimension);a=m.read_native_phase_arrays(model,raw,dimension)
    assert a['elements'].tolist()==[list(range(dimension+1))]
    assert a['element_tags'].tolist()==[31]
    assert a['cad_entity_tags'].tolist()==[7 if dimension==1 else 11]
    assert a['nodes_um'].dtype==np.float64


def test_over_cap_refuses_before_nodes():
    model,raw=phase_model();p=dict(m.DEFAULT_POLICY);p['max_edges']=1
    model.mesh.getElements=lambda *a:([1],[np.array([1,2])],[np.array([1,2,1,2])])
    model.mesh.getNodes=lambda:pytest.fail('Coordinate extraction occurred before count admission')
    with pytest.raises(MemoryError):m.read_native_phase_arrays(model,raw,1,policy=p)


@pytest.mark.parametrize('problem',['entity','nan','duplicate_nodes','element_type'])
def test_changed_original_transport_refuses(problem):
    model,raw=phase_model()
    if problem=='entity':model.getEntities=lambda d:[(d,8)]
    elif problem=='nan':model.mesh.getNodes=lambda:(np.array([1,2]),np.full(6,np.nan),[])
    elif problem=='duplicate_nodes':model.mesh.getNodes=lambda:(np.array([1,1]),np.arange(6,dtype=np.float64),[])
    else:model.mesh.getElements=lambda *a:([8],[np.array([1])],[np.array([1,2])])
    with pytest.raises(ValueError):m.read_native_phase_arrays(model,raw,1)


def prepare_stages(monkeypatch):
    log=[];inputs={'source_candidate_id':'test','conditional_member':'conditional'};validation={'okay':True}
    cad=dict(inputs=inputs,raw={},validation=validation)
    monkeypatch.setattr(m,'compile_fragment_inputs',lambda *a,**k:inputs)
    monkeypatch.setattr(m,'_validate_maps',lambda *a,**k:validation)
    monkeypatch.setattr(m,'apply_sizing',lambda *a:log.append('same_math_eval') or {'unchanged':True})
    monkeypatch.setattr(m,'read_native_phase_arrays',lambda *a,**k:dict(node_tags=np.arange(2),element_tags=np.arange(1)))
    monkeypatch.setattr(m,'_native_count',lambda *a:1)
    monkeypatch.setattr(m,'read_native_arrays',lambda *a,**k:{'raw':True})
    monkeypatch.setattr(m,'_validate_arrays',lambda *a,**k:log.append('validate_full') or {'counts':{}})
    gmsh=SimpleNamespace(model=SimpleNamespace(mesh=SimpleNamespace(generate=lambda d:log.append(('generate',d)))))
    return log,cad,gmsh


def test_staged_order_retains_before_next_native_call(monkeypatch):
    log,cad,gmsh=prepare_stages(monkeypatch)
    result=m.generate_mesh_staged(gmsh,cad,{}, {},{},retain_phase=lambda d,a:log.append(('retain',d)),retain_raw=lambda a:log.append('retain_full'))
    assert log==['same_math_eval',('generate',1),('retain',1),('generate',2),('retain',2),('generate',3),'retain_full','validate_full']
    assert result['original_lower_dimension_checkpoints_retained']==[1,2]


def test_partial_write_failure_stops_before_next_native_call(monkeypatch):
    log,cad,gmsh=prepare_stages(monkeypatch)
    def refuse(d,a):raise MemoryError('prewrite budget')
    with pytest.raises(MemoryError):m.generate_mesh_staged(gmsh,cad,{}, {},{},retain_phase=refuse,retain_raw=lambda a:None)
    assert log==['same_math_eval',('generate',1)]


def test_original_binding_refused_before_mesh(monkeypatch):
    log,cad,gmsh=prepare_stages(monkeypatch);cad['inputs']={'forged':True}
    with pytest.raises(ValueError):m.generate_mesh_staged(gmsh,cad,{}, {},{},retain_phase=lambda *a:None,retain_raw=lambda *a:None)
    assert not log


def test_mandatory_original_capture_callback():
    with pytest.raises(ValueError):m.generate_mesh_staged(None,{}, {},{}, {})
