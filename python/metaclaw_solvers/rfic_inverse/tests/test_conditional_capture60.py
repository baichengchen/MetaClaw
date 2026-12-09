"""Tiny independent containment and exact retained-text controls."""
from types import SimpleNamespace
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.conditional_capture60 import InventoryCheckpoint,capture_native_msh,read_msh41,bind_exact_nodes


def test_deadline_always_and_inventory_throttled_with_forced_prewrite():
    now=[0.];calls=[];size=[1]
    def inventory():calls.append(now[0]);return size[0]
    c=InventoryCheckpoint(inventory,deadline=1.,max_bytes=100,reserve_bytes=10,clock=lambda:now[0])
    for _ in range(100):c()
    assert len(calls)==1
    now[0]=.2;c.admit(80);assert len(calls)==2
    now[0]=.451;c();assert len(calls)==3
    now[0]=1.
    with pytest.raises(TimeoutError):c()


def test_forced_prewrite_cannot_hide_growth_or_reserve():
    size=[1];c=InventoryCheckpoint(lambda:size[0],deadline=100,max_bytes=100,reserve_bytes=10,clock=lambda:0.)
    c();size[0]=80
    with pytest.raises(MemoryError):c.admit(11)
    size[0]=91
    with pytest.raises(MemoryError):c(force=True)


def native_mock():
    calls=[];options={}
    def elements(d):return ([1],[np.array([8])],[np.array([3,9])]) if d==1 else ([],[],[])
    model=SimpleNamespace(getEntities=lambda:[(1,7)],mesh=SimpleNamespace(getNodes=lambda:(np.array([3,9]),np.arange(6,dtype=float),[]),getElements=elements))
    def write(p):calls.append('write');open(p,'w').write('manufactured mock original bytes')
    return SimpleNamespace(model=model,write=write,option=SimpleNamespace(setNumber=lambda k,v:options.__setitem__(k,v),getNumber=lambda k:options[k])),calls,options


def test_native_capture_options_and_immutable_refusal(tmp_path):
    g,calls,options=native_mock();path=tmp_path/'phase.msh';events=[]
    r=capture_native_msh(g,path,1,max_nodes=10,max_elements=10,max_bytes=2**21,admit=lambda n:calls.append('admit'),checkpoint=lambda:None,event=lambda n,d:events.append(n))
    assert calls==['admit','write'];assert options=={'Mesh.MshFileVersion':4.1,'Mesh.Binary':0,'Mesh.SaveAll':1,'Mesh.SaveParametric':0,'Mesh.ScalingFactor':1}
    assert r['mesh_calls']==0 and r['native_write_calls']==1 and r['element_counts']=={'0':0,'1':1,'2':0,'3':0}
    with pytest.raises(ValueError):capture_native_msh(g,path,1,max_nodes=10,max_elements=10,max_bytes=2**21,admit=lambda n:None,checkpoint=lambda:None)
    assert calls==['admit','write']


def test_count_or_storage_refusal_prevents_native_write(tmp_path):
    g,calls,_=native_mock()
    with pytest.raises(MemoryError):capture_native_msh(g,tmp_path/'x.msh',1,max_nodes=1,max_elements=10,max_bytes=2**21,admit=lambda n:None,checkpoint=lambda:None)
    assert not calls
    with pytest.raises(MemoryError):capture_native_msh(g,tmp_path/'y.msh',1,max_nodes=10,max_elements=10,max_bytes=100,admit=lambda n:None,checkpoint=lambda:None)
    assert not calls


MSH='''$MeshFormat
4.1 0 8
$EndMeshFormat
$Entities
0 1 0 0
7 0 0 0 1 0 0 0 0
$EndEntities
$Nodes
1 2 3 9
1 7 0 2
3
9
0 0 0
1 0 0
$EndNodes
$Elements
1 1 8 8
1 7 1 1
8 3 9
$EndElements
'''


def test_independent_msh_tag_entity_and_coordinate_readback(tmp_path):
    path=tmp_path/'a.msh';path.write_text(MSH)
    r=read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10)
    assert r['node_tags'].tolist()==[3,9] and r['elements'].tolist()==[[8,1,7,1,3,9,0,0]]
    np.testing.assert_array_equal(r['nodes_um'],[[0,0,0],[1,0,0]])
    assert not r['structural_mesh_admitted']


@pytest.mark.parametrize('old,new',[('4.1 0 8','4.1 1 8'),('1 7 0 2','1 8 0 2'),('8 3 9','8 3 99'),('1 0 0\n$EndNodes','nan 0 0\n$EndNodes'),('1 7 1 1','1 7 8 1')])
def test_corrupted_original_profile_refuses(tmp_path,old,new):
    path=tmp_path/'a.msh';path.write_text(MSH.replace(old,new))
    with pytest.raises((ValueError,MemoryError)):read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10)


def test_declared_node_header_refused_before_allocation(tmp_path,monkeypatch):
    path=tmp_path/'a.msh';path.write_text(MSH.replace('1 2 3 9','1 99999 3 9'))
    monkeypatch.setattr(np,'empty',lambda *a,**k:pytest.fail('allocated before count admission'))
    with pytest.raises(MemoryError):read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10)


def test_long_cad_boundary_roster_has_separate_explicit_text_allowance(tmp_path):
    tags=list(range(7,1207))
    entities='0 1200 1 0\n'+'\n'.join(f'{tag} 0 0 0 1 0 0 0 0' for tag in tags)
    entity='1 0 0 0 1 1 0 0 1200 '+' '.join(map(str,tags))
    assert len(entity)>4096
    text=MSH.replace('0 1 0 0\n7 0 0 0 1 0 0 0 0',entities+'\n'+entity)
    path=tmp_path/'long-entity.msh';path.write_text(text)
    with pytest.raises(ValueError,match='oversized'):
        read_msh41(path,max_bytes=65536,max_nodes=10,max_elements=10)
    result=read_msh41(path,max_bytes=65536,max_nodes=10,max_elements=10,max_entity_line_bytes=32768)
    assert len(result['entities'])==1201
    assert result['elements'].tolist()==[[8,1,7,1,3,9,0,0]]
    # Extending entity text does not extend coordinate/connectivity line caps.
    path.write_text(text.replace('8 3 9\n','8 3 9'+' '*4096+'\n'))
    with pytest.raises(ValueError,match='oversized'):
        read_msh41(path,max_bytes=65536,max_nodes=10,max_elements=10,max_entity_line_bytes=32768)


@pytest.mark.parametrize('limit',[True,4095,512*1024+1,8192.])
def test_entity_row_allowance_remains_bounded_before_reading(tmp_path,limit):
    with pytest.raises(ValueError,match='entity-row'):
        read_msh41(tmp_path/'absent.msh',max_bytes=4096,max_nodes=10,max_elements=10,max_entity_line_bytes=limit)


def test_empty_native_node_block_preserves_positive_total_and_exact_entity(tmp_path):
    text=MSH.replace('0 1 0 0\n7 0 0 0 1 0 0 0 0',
        '0 2 0 0\n7 0 0 0 1 0 0 0 0\n8 0 0 0 1 0 0 0 0')
    text=text.replace('1 2 3 9\n1 7 0 2','2 2 3 9\n1 8 0 0\n1 7 0 2')
    path=tmp_path/'empty-block.msh';path.write_text(text)
    result=read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10)
    assert result['node_tags'].tolist()==[3,9]
    assert result['node_entity'].tolist()==[[1,7],[1,7]]
    for bad in ('1 8 0 -1','1 99 0 0','1 8 1 0'):
        path.write_text(text.replace('1 8 0 0',bad))
        with pytest.raises(ValueError):read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10)


def test_sidecar_preserves_seventeenth_digit_and_rejects_wrong_tag(tmp_path):
    value=.12345678901234567
    parsed=dict(node_tags=np.array([9,3]),nodes_um=np.array([[float(format(value,'.16g')),0,0],[0,0,0]]),elements=np.empty((0,8),dtype=np.int64))
    p=tmp_path/'exact.npz';np.savez_compressed(p,node_tags=np.array([3,9]),nodes_um=np.array([[0.,0,0],[value,0,0]]))
    r=bind_exact_nodes(parsed,p,max_bytes=4096)
    assert r['nodes_um'][0,0]==value and r['ascii_nodes_um'][0,0]!=value
    parsed['node_tags']=np.array([10,3])
    with pytest.raises(ValueError):bind_exact_nodes(parsed,p,max_bytes=4096)


@pytest.mark.parametrize('ceiling',[True,False,0,-1,80001,20000.,None])
def test_explicit_cumulative_entity_limit_refuses_before_native_or_file(tmp_path,ceiling):
    g=SimpleNamespace()
    with pytest.raises(ValueError,match='entity ceiling'):
        capture_native_msh(g,tmp_path/'absent.msh',1,max_nodes=10,max_elements=10,max_bytes=2**21,
            admit=lambda n:pytest.fail('prewrite admission reached'),checkpoint=lambda:pytest.fail('native reached'),max_entities=ceiling)
    with pytest.raises(ValueError,match='entity ceiling'):
        read_msh41(tmp_path/'absent.msh',max_bytes=4096,max_nodes=10,max_elements=10,max_entities=ceiling)


def test_original_default_and_explicit_larger_cumulative_native_roster(tmp_path):
    g,calls,_=native_mock();g.model.getEntities=lambda:[(0,i) for i in range(1,10002)]+[(1,i) for i in range(1,10001)]
    with pytest.raises(MemoryError,match='entity capture'):
        capture_native_msh(g,tmp_path/'default.msh',1,max_nodes=10,max_elements=10,max_bytes=32*2**20,admit=lambda n:None,checkpoint=lambda:None)
    assert not calls
    record=capture_native_msh(g,tmp_path/'explicit.msh',1,max_nodes=10,max_elements=10,max_bytes=32*2**20,
        admit=lambda n:None,checkpoint=lambda:None,max_entities=50000)
    assert record['entity_count']==20001 and record['maximum_entities']==50000
    assert calls==['write']


def test_retained_entity_count_is_cumulative_not_each_dimension(tmp_path):
    path=tmp_path/'a.msh';path.write_text(MSH.replace('0 1 0 0','10001 10000 0 0'))
    with pytest.raises(ValueError,match='Bounded entity roster'):read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10)
    path.write_text(MSH)
    result=read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10,max_entities=50000)
    assert result['entity_count']==1 and result['node_blocks']==1 and result['element_blocks']==1


@pytest.mark.parametrize('original,changed',[('1 2 3 9','50001 2 3 9'),('1 1 8 8','50001 1 8 8')])
def test_cumulative_block_limit_refuses_before_allocating_block_bank(tmp_path,original,changed):
    path=tmp_path/'a.msh';path.write_text(MSH.replace(original,changed))
    with pytest.raises(MemoryError):read_msh41(path,max_bytes=4096,max_nodes=10,max_elements=10,max_entities=50000)


def test_explicit_80k_native_capture_preserves_old50k_refusal(tmp_path):
    g,calls,_=native_mock();g.model.getEntities=lambda:[(0,i) for i in range(1,73245)]
    with pytest.raises(MemoryError,match='entity capture'):
        capture_native_msh(g,tmp_path/'old50k.msh',1,max_nodes=10,max_elements=10,max_bytes=90*2**20,
            admit=lambda n:None,checkpoint=lambda:None,max_entities=50000)
    assert not calls
    r=capture_native_msh(g,tmp_path/'new80k.msh',1,max_nodes=10,max_elements=10,max_bytes=90*2**20,
        admit=lambda n:None,checkpoint=lambda:None,max_entities=80000)
    assert r['entity_count']==73244 and r['maximum_entities']==80000
    # The native mock intentionally writes a sentinel, not a real native mesh.
    # Reader admission is checked against a separate explicit ASCII fixture.
    reader=tmp_path/'reader.msh';reader.write_text(MSH)
    result=read_msh41(reader,max_bytes=4096,max_nodes=10,max_elements=10,max_entities=80000)
    assert result['maximum_entities']==80000


def test_explicit80k_cumulative_entity_and_block_headers_remain_bounded(tmp_path):
    p=tmp_path/'a.msh';p.write_text(MSH.replace('0 1 0 0','40001 40000 0 0'))
    with pytest.raises(ValueError,match='Bounded entity roster'):
        read_msh41(p,max_bytes=4096,max_nodes=10,max_elements=10,max_entities=80000)
    p.write_text(MSH.replace('1 2 3 9','80001 2 3 9'))
    with pytest.raises(MemoryError):read_msh41(p,max_bytes=4096,max_nodes=10,max_elements=10,max_entities=80000)
