"""Small original-material/interface controls; no native or full-size census."""
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import candidate_refinement_census60 as c
from metaclaw_solvers.rfic_inverse import candidate_refinement_census_stage60 as s


def example():
    nodes=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],np.float64)
    tets=np.array([[0,1,2,3],[0,2,1,4]],np.int64)
    faces,owners,counts=c.mesh._face_arrays(tets);outer=faces[counts==1]
    capids=tuple('cap'+str(i) for i in range(26));sourceids=c.apf.S1_SOURCE_IDS
    finite={name:dict(triangles=np.array([[0,1,2]],np.int64),owner_cells=np.array([[0,1]],np.int64))
        for name in ['cap:'+x for x in capids]+['source:'+x for x in sourceids]}
    materials=dict(metal=dict(role='conductor',sigma_S_m=2e7,mu_H_m=4e-7*math.pi,epsilon_F_m=8.854e-12),
        silicon=dict(role='semiconductor',sigma_S_m=1.,mu_H_m=4e-7*math.pi,epsilon_F_m=1e-10))
    bound=dict(candidate_id='manufactured',conditional_member=c.interface.MEMBER_V2,
        arrays=dict(nodes_m=nodes,tetrahedra=tets,cell_region_codes=np.array([0,1],np.int32),
            outer_radiation_triangles=outer,outer_radiation_owner_cells=owners[counts==1,0]),
        region_ids=('metal','silicon'),region_catalog=materials,
        coefficients={k:np.array([materials['metal'][k],materials['silicon'][k]],np.float64)
            for k in ('sigma_S_m','mu_H_m','epsilon_F_m')},contact_ids=capids,source_ids=sourceids,finite_face_arrays=finite)
    raw=dict(nodes_um=nodes*1e6,tetrahedra=tets,surface_triangles=faces,cell_cad_volume_tags=np.array([1,2],np.int32))
    cad=dict(validation=dict(fragments=[dict(tag=1,material=materials['metal'],original_conductor_ids=['p']),
        dict(tag=2,material=materials['silicon'],original_conductor_ids=[])]))
    contract=dict(primitive_provenance=[dict(id='p',original=dict(layer_id='M1'),bounds_m=[0,0,0,1,1,1])])
    return bound,raw,cad,contract


def run(data):return c._analyze_bound(*data,checkpoint=lambda:None,memory_budget_bytes=c.MAX_MEMORY)


def test_complete_geometry_counts_skin_depth_and_no_material_role_alias():
    data=example();before=deepcopy(data);result,sets=run(data)
    assert result['counts']==dict(nodes=5,cells=2,edges=9,faces=7,exterior_faces=6,conductor_interface_faces=1)
    assert sets['conductor'].tolist()==[0] and sets['conductor_interface'].tolist()==[0]
    assert sets['source_cap'].tolist()==[0,1] and result['selection_intersections']['source__conductor']==1
    q=result['stellar_counterfactuals']['source_cap']
    assert (q['prospective_nodes'],q['prospective_cells'],q['prospective_edges'],q['prospective_faces'])==(7,8,17,19)
    layer=result['layer_resolution'][0];assert layer['cell_count']==1 and layer['layer_id']=='M1'
    expected=math.sqrt(1/(math.pi*58e9*(4e-7*math.pi)*2e7))
    assert layer['frequencies'][0]['skin_depth_m_quantiles']==[expected]*5
    assert len(layer['frequencies'])==5 and not result['physical_qualification']
    assert np.array_equal(data[0]['arrays']['nodes_m'],before[0]['arrays']['nodes_m'])
    assert np.array_equal(data[0]['arrays']['tetrahedra'],before[0]['arrays']['tetrahedra'])


@pytest.mark.parametrize('mutation',['missing_source','wrong_owner','missing_exterior','wrong_exterior_owner','zero_sigma','missing_fragment'])
def test_original_binding_corruptions_refuse(mutation):
    d=example();b,raw,cad,_=d
    if mutation=='missing_source':b['finite_face_arrays'].pop('source:RF_IN')
    elif mutation=='wrong_owner':b['finite_face_arrays']['source:RF_IN']['owner_cells'][0]=[0,0]
    elif mutation=='missing_exterior':b['arrays']['outer_radiation_triangles']=b['arrays']['outer_radiation_triangles'][:-1]
    elif mutation=='wrong_exterior_owner':b['arrays']['outer_radiation_owner_cells']=np.array([0],np.int64)
    elif mutation=='zero_sigma':b['coefficients']['sigma_S_m'][0]=0
    else:cad['validation']['fragments'].pop()
    with pytest.raises(ValueError):run(d)


def test_budget_refuses_before_topology(monkeypatch):
    data=example()
    monkeypatch.setattr(c.mesh,'_face_arrays',lambda *_:pytest.fail('Unadmitted topology allocation'))
    with pytest.raises(MemoryError):c._analyze_bound(*data,checkpoint=lambda:None,memory_budget_bytes=1024)
    with pytest.raises(MemoryError):c.forecast(nodes=600001,cells=1,surface_triangles=1,raw_bytes=100)


def test_canonical_public_entry_authenticates_original_explicit_pdk(monkeypatch):
    b,raw,cad,contract=example();calls=[]
    def bind(*args,**kwargs):calls.append((args,kwargs));return b
    monkeypatch.setattr(c.binding,'bind_candidate_mesh',bind)
    result,_=c.census_candidate(raw,cad,contract,dict(member=c.interface.MEMBER_V2),{},
        pdk_root='D:/original/pdk',memory_budget_bytes=c.MAX_MEMORY,checkpoint=lambda:None)
    assert result['candidate_id']=='manufactured'
    assert calls[0][1]['pdk_root']=='D:/original/pdk' and calls[0][1]['memory_budget_bytes']==16*2**30
    with pytest.raises(ValueError):c.census_candidate(raw,cad,contract,dict(member=c.interface.MEMBER),{},
        pdk_root='D:/original/pdk',memory_budget_bytes=c.MAX_MEMORY,checkpoint=lambda:None)
    assert len(calls)==1


def test_exact_selection_transport_and_create_only(tmp_path):
    result,sets=run(example());calls=[];path=tmp_path/'output'
    retained=s.retain_result(path,result,sets,checkpoint=lambda:None,admit=calls.append)
    assert retained['selection_arrays_reread_exactly'] and calls
    with np.load(path/'original-selection-cells.npz',allow_pickle=False) as bank:
        assert set(bank.files)==set(sets)
        for k,v in sets.items():assert np.array_equal(bank[k],v)
    with pytest.raises(FileExistsError):s.retain_result(path,result,sets,checkpoint=lambda:None,admit=calls.append)


def test_output_budget_precedes_create(tmp_path):
    result,sets=run(example());path=tmp_path/'refused'
    def refuse(n):raise MemoryError('No admitted output')
    with pytest.raises(MemoryError):s.retain_result(path,result,sets,checkpoint=lambda:None,admit=refuse)
    assert not path.exists()


def test_default_is_proposal_only(capsys):
    assert s.main([])==0
    text=capsys.readouterr().out
    assert 'proposal_only' in text and '"dispatched": false' in text


def test_checkpoint_cancels_before_geometry_scan(monkeypatch):
    data=example()
    monkeypatch.setattr(c.mesh,'_face_arrays',lambda *_:pytest.fail('Cancelled scan executed'))
    def stop():raise TimeoutError('Original wall cap')
    with pytest.raises(TimeoutError):c._analyze_bound(*data,checkpoint=stop,memory_budget_bytes=c.MAX_MEMORY)


def test_complete_prospective_profile_bound_and_no_full_array_allocation():
    result=c.forecast(nodes=600000,cells=3000000,surface_triangles=1000000,raw_bytes=512*2**20)
    assert result['estimated_peak_bytes']<=32*2**30
    assert result['result_upper_bytes']<=256*2**20
    assert result['original_binding_bytes']<=16*2**30
    assert result['new_geometry_created'] is False


@pytest.mark.parametrize('bad',['duplicate','outside','wrong_dtype','omitted'])
def test_selection_transport_rejects_broken_original_roster(tmp_path,bad):
    result,sets=run(example())
    if bad=='duplicate':sets['source']=np.array([0,0],np.int64)
    elif bad=='outside':sets['source']=np.array([0,2],np.int64)
    elif bad=='wrong_dtype':sets['source']=sets['source'].astype(np.int32)
    else:sets.pop('cap')
    with pytest.raises(ValueError):s.retain_result(tmp_path/'out',result,sets,checkpoint=lambda:None,admit=lambda n:None)


@pytest.mark.parametrize('lease_failure',[False,True])
def test_owned_wrapper_keeps_closure_when_final_lease_verification_fails(tmp_path,monkeypatch,lease_failure):
    """No process is launched: a small API double exercises actual finally flow."""
    import psutil
    from metaclaw_core import owned_process
    request=dict(candidate_id='manufactured',inputs=[],input_bytes=0)
    monkeypatch.setattr(s,'prepare_request',lambda **kwargs:request)
    monkeypatch.setattr(psutil,'virtual_memory',lambda:SimpleNamespace(available=64*2**30))
    monkeypatch.setattr(s.shutil,'disk_usage',lambda path:SimpleNamespace(free=64*2**30))
    monkeypatch.setattr(psutil,'Process',lambda pid:SimpleNamespace(create_time=lambda:123.))
    closed=[]
    class Lease:
        count=0
        def __init__(self,*args,**kwargs):pass
        def __enter__(self):return self
        def verify(self):
            self.count+=1
            if lease_failure and self.count==2:raise ValueError('Original input identity changed')
            return dict(files=[])
        def close(self):closed.append('lease')
    monkeypatch.setattr(s,'ReadOnlyInputs',Lease)
    def capture(root,target,checkpoint):target.mkdir(parents=True);return []
    monkeypatch.setattr(s.owner,'_capture_source',capture)
    out=tmp_path/'owned'
    class Child:
        pid=12345
        def poll(self):return 0
        def resource_usage(self):return dict(peak_job_committed_bytes=1)
        def close(self):closed.append('child')
    def popen(*args,**kwargs):
        assert kwargs['max_memory_bytes']==32*2**30
        assert 'candidate_refinement_census_stage60' in args[0][3]
        (out/'stage-result.json').write_text(json.dumps(dict(status='census_completed',mode='census',
            candidate_id='manufactured',native_calls=0,gpu_calls=0)))
        return Child()
    monkeypatch.setattr(owned_process,'popen',popen);monkeypatch.setattr(s.owner,'_job_ids',lambda child:[])
    result=s.run_stage(out=out,mesh_directory=tmp_path/'unread',source_root=tmp_path,python_executable=Path(s.sys.executable))
    assert closed==['child','lease']
    assert result['cleanup']['all_owned_processes_gone'] and result['cleanup']['input_leases_closed']
    assert result['status']==('stage_failed_clean' if lease_failure else 'census_completed_clean')
    assert bool(result['failure'])==lease_failure
