from copy import deepcopy
import io
import zipfile
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import conditional_dc60 as dc,conditional_dc_io60 as subject
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc60 import slab


def fixture(groups=1):
    nodes=[];cells=[];sigmas=[];caps={}
    for i in range(groups):
        n,t,s,c=slab();offset=len(nodes)*len(n)
        nodes.append(n+np.array([3*i,0,0]));cells.append(t+offset);sigmas.append(s)
        for name,a in c.items():caps[str(i)+name]=a+offset
    system=dc.assemble(np.vstack(nodes),np.vstack(cells),np.concatenate(sigmas),caps,memory_budget_bytes=2**30,profile=dc.FULL_S1_PROFILE)
    arrays={name:getattr(system,name).copy() for name in subject._DENSE}
    for name in ('operator','interior_operator'):
        K=getattr(system,name)
        for part in ('data','indices','indptr'):arrays[name+'_'+part]=getattr(K,part).copy()
        arrays[name+'_shape']=np.array(K.shape,np.int64)
    for i,a in enumerate(system.contact_triangles):arrays[f'contact_{i:03d}_triangles']=a.copy()
    incidence=np.zeros((2*groups,groups),np.int64)
    for i in range(groups):incidence[2*i,i]=1;incidence[2*i+1,i]=-1
    arrays['source_incidence']=incidence
    manifest=dict(schema=subject.SCHEMA,resource_profile=dc.FULL_S1_PROFILE,contact_ids=list(system.contact_ids),
        source_ids=['source'+str(i) for i in range(groups)],original_mesh_counts={'nodes':len(system.nodes_m),'tetrahedra':len(system.tetrahedra)},
        active_conducting_nodes=len(system.active_node_ids),interior_count=system.interior_count,
        cap_triangle_counts=[len(a) for a in system.contact_triangles],
        graph=dict(full_shape=list(system.operator.shape),full_nnz=system.operator.nnz,
            interior_shape=list(system.interior_operator.shape),interior_nnz=system.interior_operator.nnz),
        array_roster={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()},
        estimated_static_workspace_bytes=system.estimated_workspace_bytes)
    return system,arrays,manifest


def load(tmp_path,arrays,manifest,**kwargs):
    path=tmp_path/'system.npz';np.savez_compressed(path,**arrays)
    return subject.load_static_system(path,manifest,profile=dc.FULL_S1_PROFILE,memory_budget_bytes=kwargs.pop('memory_budget_bytes',2**30),**kwargs)


def test_routing_retained_cap_header_uses_named_per_cap_and_aggregate_limits():
    _,_,m=fixture()
    m['cap_triangle_counts'][0]=30582
    m['array_roster']['contact_000_triangles']['shape']=[30582,3]
    with pytest.raises(ValueError,match='cap count'):subject._layout(m,dc.FULL_S1_PROFILE)
    m['resource_profile']=dc.ROUTING_PROFILE
    expected,*_=subject._layout(m,dc.ROUTING_PROFILE)
    assert expected['contact_000_triangles']==((30582,3),'int64')
    m['cap_triangle_counts'][0]=1000001
    m['array_roster']['contact_000_triangles']['shape']=[1000001,3]
    with pytest.raises(ValueError,match='cap count'):subject._layout(m,dc.ROUTING_PROFILE)
    m['cap_triangle_counts']=[600000,600000]
    for i in range(2):m['array_roster'][f'contact_{i:03d}_triangles']['shape']=[600000,3]
    with pytest.raises(ValueError,match='aggregate cap'):subject._layout(m,dc.ROUTING_PROFILE)


@pytest.mark.parametrize('groups',[1,13])
def test_exact_complete26column_roundtrip_without_solve(tmp_path,groups,monkeypatch):
    system,arrays,manifest=fixture(groups)
    monkeypatch.setattr(dc,'assemble',lambda *a,**k:pytest.fail('Loader reassembled'))
    restored=load(tmp_path,arrays,manifest);actual=restored['system']
    for name in subject._DENSE:np.testing.assert_array_equal(getattr(actual,name),getattr(system,name))
    for name in ('operator','interior_operator'):
        for part in ('data','indices','indptr'):np.testing.assert_array_equal(getattr(getattr(actual,name),part),getattr(getattr(system,name),part))
    assert actual.contact_ids==system.contact_ids and actual.terminal_rhs.shape[1]==2*groups
    assert not restored['physical_qualification'] and not restored['original_assembly_independently_recomputed']


@pytest.mark.parametrize('defect',['nan','rhs_last','csr_offset','csr_column','csr_duplicate','csr_wrong_value','source_sign',
    'source_intmin','cap_order','active_map','missing_member','unsigned_index','extra_member','bad_volume'])
def test_corrupt_retained_arrays_refused(tmp_path,defect):
    _,a,m=fixture(13)
    if defect=='nan':a['gradients_per_m'][0,0,0]=np.nan
    elif defect=='rhs_last':a['terminal_rhs'][-1,-1]+=.5
    elif defect=='csr_offset':a['operator_indptr'][0]=1
    elif defect=='csr_column':a['operator_indices'][0]=99999
    elif defect=='csr_duplicate':a['operator_indices'][1]=a['operator_indices'][0]
    elif defect=='csr_wrong_value':a['interior_operator_data'][0]+=.5
    elif defect=='source_sign':a['source_incidence'][-1,-1]=1
    elif defect=='source_intmin':a['source_incidence'][2,0]=np.iinfo(np.int64).min
    elif defect=='cap_order':a['contact_025_triangles']=a['contact_024_triangles'].copy()
    elif defect=='active_map':a['node_to_reduced'][0]=-1
    elif defect=='missing_member':del a['contact_025_triangles']
    elif defect=='unsigned_index':a['operator_indices']=a['operator_indices'].astype(np.uint32)
    elif defect=='extra_member':a['fake']=np.ones(1)
    else:a['cell_volumes_m3'][0]=0
    with pytest.raises((ValueError,MemoryError)):load(tmp_path,a,m)


@pytest.mark.parametrize('defect',['profile','contacts','last_rhs_shape','float_count','workspace','oversized_roster'])
def test_metadata_parameter_corruption_before_payload(tmp_path,defect):
    _,a,m=fixture()
    if defect=='profile':m['resource_profile']='default_static_300k_v1'
    elif defect=='contacts':m['contact_ids'][1]=m['contact_ids'][0]
    elif defect=='last_rhs_shape':m['array_roster']['terminal_rhs']['shape'][-1]=1
    elif defect=='float_count':m['original_mesh_counts']['nodes']=12.0
    elif defect=='workspace':m['estimated_static_workspace_bytes']+=1
    else:m['array_roster'].update({str(i):{} for i in range(70)})
    with pytest.raises((ValueError,MemoryError)):load(tmp_path,a,m)


def test_no_input_scan_or_load_before_byte_admission(tmp_path,monkeypatch):
    _,a,m=fixture()
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('Payload loaded before byte admission'))
    with pytest.raises(MemoryError):load(tmp_path,a,m,memory_budget_bytes=1024)


def test_huge_declared_header_refused_before_payload_load(tmp_path,monkeypatch):
    _,a,m=fixture();path=tmp_path/'bad.npz'
    with zipfile.ZipFile(path,'w') as z:
        for name,value in a.items():
            f=io.BytesIO()
            if name=='terminal_rhs':np.lib.format.write_array_header_1_0(f,dict(descr='<f8',fortran_order=False,shape=(10**12,26)))
            else:np.lib.format.write_array(f,value,allow_pickle=False)
            z.writestr(name+'.npy',f.getvalue())
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('Bad declared header reached payload load'))
    with pytest.raises(ValueError):subject.load_static_system(path,m,profile=dc.FULL_S1_PROFILE,memory_budget_bytes=2**30)


def test_cancellation_before_payload(tmp_path):
    _,a,m=fixture()
    def stop():raise TimeoutError('cancelled')
    with pytest.raises(TimeoutError):load(tmp_path,a,m,checkpoint=stop)
