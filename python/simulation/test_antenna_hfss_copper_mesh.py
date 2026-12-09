"""Host replay controls; synthetic tetrahedra do not prove HFSS accuracy."""
from copy import deepcopy
import numpy as np
import pytest
from simulation.adapters.hfss_construction.antenna_copper_mesh import inspect_copper_mesh,decode_mesh,validate_face_topology,bind_mesh_statistics


def fixture(tmp_path):
    vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,0,1],[0,1,1],[1,1,1]],float)
    nodes=vertices.tolist();records=[]
    for tet in ([0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]):
        a,b,c,d=tet
        idx={0:a,2:b,5:c,9:d}
        for m,i,j in [(1,a,b),(3,a,c),(4,b,c),(6,a,d),(7,b,d),(8,c,d)]:
            idx[m]=len(nodes);nodes.append(((vertices[i]+vertices[j])/2).tolist())
        records.extend([4,3,3,3,10,*[idx[k]+1 for k in range(10)]])
    elements=[len(nodes),6,*records]
    text='$begin Drawing_1\nElements('+', '.join(map(str,elements))+')\nNodes('+', '.join(map(str,np.array(nodes).ravel()))+')\n$end Drawing_1\n'
    path=tmp_path/'actual.aedtplt';path.write_text(text)
    solids=[dict(id='cu',kind='solid',constitutive_model='finite_conductivity',bounds_m=[0,.001,0,.001,0,.001])]
    return path,solids


def inspect(path,solids,**kwargs):
    return inspect_copper_mesh(path,solids=solids,model_units=kwargs.get('model_units','mm'),frequency_hz=60e9,conductivity_s_m=58e6)


def test_actual_geometry_and_large_skin_heights_are_reported_without_accuracy_gate(tmp_path):
    path,solids=fixture(tmp_path);r,arrays=inspect(path,solids)
    assert r['tetrahedra']==6 and len(r['faces'])==6
    assert r['tet_volume_sum_mm3']==pytest.approx(1.)
    assert r['skin_depth_um']==pytest.approx(.2697928958286531)
    assert r['qualified'] is False and arrays
    assert r['solids']==[{'solid_id':'cu','tetrahedra':6,'tet_volume_sum_mm3':pytest.approx(1.),'declared_volume_mm3':1.}]
    for face in r['faces']:
        assert face['actual_area_mm2']==pytest.approx(1.)
        assert face['first_tetrahedron_normal_height_um']['quantiles']['max']==pytest.approx(1000.)
        assert face['area_fraction_height_above_delta']==1.
        assert face['connected_boundary_patches_height_over_delta']
        assert face['topology']=={'unique_boundary_triangles':2,'interior_edges_shared_twice':1,'perimeter_edges_shared_once':4}


def test_wrong_native_units_or_physical_geometry_fail_closed(tmp_path):
    path,solids=fixture(tmp_path)
    with pytest.raises(ValueError,match='volume or model units'):inspect(path,solids,model_units='m')
    with pytest.raises(ValueError,match='units'):inspect(path,solids,model_units='guess')
    moved=deepcopy(solids);moved[0]['bounds_m']=[.002,.003,0,.001,0,.001]
    with pytest.raises(ValueError,match='face area|exactly one|solid has no'):inspect(path,moved)
    pec=deepcopy(solids);pec[0].pop('constitutive_model')
    with pytest.raises(ValueError,match='finite-conductivity'):inspect(path,pec)


@pytest.mark.parametrize('mutation,pattern',[
    (lambda s:s.replace('4, 3, 3, 3, 10','4, 3, 3, 3, 9',1),'header'),
    (lambda s:s.replace('Elements(44, 6','Elements(45, 6',1),'count'),
    (lambda s:s.replace('4, 3, 3, 3, 10, 1','4, 3, 3, 3, 10, 0',1),'index'),
    (lambda s:s.replace('Nodes(0.0','Nodes(nan',1),'Malformed'),
])
def test_malformed_native_export_rejected(tmp_path,mutation,pattern):
    path,solids=fixture(tmp_path);old=path.read_text();new=mutation(old);assert new!=old;path.write_text(new)
    with pytest.raises(ValueError,match=pattern):inspect(path,solids)


def test_multiple_native_drawings_keep_connectivity_offsets(tmp_path):
    path,solids=fixture(tmp_path);text=path.read_text()
    nodes,ids,_=decode_mesh(path);nodes[:,0]+=2
    import re
    second=re.sub(r'Nodes\(.*\)','Nodes('+', '.join(map(str,nodes.ravel()))+')',text).replace('Drawing_1','Drawing_2')
    path.write_text(text+second)
    solids.append(dict(id='cu2',kind='solid',constitutive_model='finite_conductivity',bounds_m=[.002,.003,0,.001,0,.001]))
    r,_=inspect(path,solids)
    assert r['drawing_count']==2 and r['tetrahedra']==12 and len(r['faces'])==12


def test_curved_or_incorrect_midpoint_rejected(tmp_path):
    path,solids=fixture(tmp_path);s=path.read_text()
    # The first midside node is (0.5,0,0); perturb it without changing corners.
    s=s.replace('0.5, 0.0, 0.0','0.6, 0.0, 0.0',1);path.write_text(s)
    with pytest.raises(ValueError,match='Curved'):inspect(path,solids)


def test_duplicate_plus_equal_area_hole_rejected_before_area_can_cancel():
    nodes=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)
    bounds=np.array([[0,1],[0,1],[0,1]],float)
    # Two identical half-square triangles have the expected total face area.
    triangles=np.array([[0,1,2],[2,0,1]])
    xyz=nodes[triangles]
    assert np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1).sum()/2==1.
    with pytest.raises(ValueError,match='Duplicated'):
        validate_face_topology(triangles,nodes,bounds,2,1e-10)


def test_missing_triangle_leaves_interior_edge_and_is_rejected():
    nodes=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)
    bounds=np.array([[0,1],[0,1],[0,1]],float)
    with pytest.raises(ValueError,match='Uncovered interior'):
        validate_face_topology(np.array([[0,1,2]]),nodes,bounds,2,1e-10)


def test_three_triangles_sharing_an_edge_are_rejected():
    nodes=np.array([[0,0,0],[1,1,0],[1,0,0],[0,1,0],[.5,.25,0]],float)
    with pytest.raises(ValueError,match='Nonmanifold'):
        validate_face_topology(np.array([[0,1,2],[0,1,3],[0,1,4]]),nodes,np.array([[0,1],[0,1],[0,1]],float),2,1e-10)


def test_same_state_statistics_requires_identity_mapping_and_per_object_counts(tmp_path):
    mesh,solids=fixture(tmp_path);inventory,_=inspect(mesh,solids)
    path=tmp_path/'mesh.ms'
    source='HFSS Mesh Statistics\n Project: P\n Design: D\n Solution setup: S\nTotal number of mesh elements: 16\n | Num Tets | Min edge length |\n conductor_0 | 6 | .1 |\n Region | 10 | .1 |\n'
    path.write_text(source)
    kwargs=dict(project='P',design='D',setup='S',object_names={'cu':'conductor_0'},mesh_state='generated_initial_without_fields')
    result=bind_mesh_statistics(inventory,path,**kwargs)
    assert result['copper_object_counts'][0]['statistics_tetrahedra']==6
    with pytest.raises(ValueError,match='identity'):
        bind_mesh_statistics(inventory,path,**{**kwargs,'design':'Other'})
    with pytest.raises(ValueError,match='mapping'):
        bind_mesh_statistics(inventory,path,**{**kwargs,'object_names':{}})
    path.write_text(source.replace('16','17').replace(' | 6 |',' | 7 |'))
    with pytest.raises(ValueError,match='count differs'):
        bind_mesh_statistics(inventory,path,**kwargs)
    path.write_text(source.replace(' | 6 |',' | 7 |'))
    with pytest.raises(ValueError,match='total mismatch'):
        bind_mesh_statistics(inventory,path,**kwargs)
