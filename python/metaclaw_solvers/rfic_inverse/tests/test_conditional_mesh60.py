"""Independent tiny topology and native mesh transport; never Maxwell evidence."""
from copy import deepcopy
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import conditional_mesh60 as subject
from metaclaw_solvers.rfic_inverse import conditional_cad60 as cad_module


def material(role):
    return dict(role=role,epsilon_F_m=8.8541878188e-12,mu_H_m=1.25663706127e-6,
                sigma_S_m=5.8e7 if role=='conductor' else 0.)


def fixture(embedded=False):
    nodes=np.array(list(itertools.product(range(4),range(2),range(2))),dtype=np.float64)
    lookup={tuple(p):i for i,p in enumerate(nodes)};tets=[];cells=[]
    for slab in range(3):
        for order in itertools.permutations(range(3)):
            p=np.array([slab,0,0]);local=[lookup[tuple(p)]]
            for axis in order:p=p.copy();p[axis]+=1;local.append(lookup[tuple(p)])
            xyz=nodes[local]
            if np.linalg.det(xyz[1:]-xyz[0])<0:local[1],local[2]=local[2],local[1]
            tets.append(local);cells.append(1 if slab==0 else 2 if embedded else slab+1)
    tets=np.array(tets,dtype=np.int64);cells=np.array(cells,dtype=np.int32)
    owner_map={}
    for cell,tet in enumerate(tets):
        for face in itertools.combinations(tet,3):owner_map.setdefault(tuple(sorted(face)),[]).append(cell)
    surfaces={};triangle_rows=[];surface_tags=[]
    for tri,owners in owner_map.items():
        xyz=nodes[list(tri)];center=xyz.mean(axis=0);surface=None
        if np.all(xyz[:,0]==1):surface=101
        elif np.all(xyz[:,0]==2):surface=102
        elif len(owners)==1:
            slab=min(2,int(center[0]));axis=next(k for k in range(3) if np.all(xyz[:,k]==xyz[0,k]))
            surface=200+slab*10+axis*2+int(xyz[0,axis] in (1,3))
        if surface is not None:
            triangle_rows.append(tri);surface_tags.append(surface)
            surfaces.setdefault(surface,[]).append(tri)
    volume_rows=[]
    for tag in sorted(set(cells.tolist())):
        selected=np.flatnonzero(cells==tag);points=nodes[np.unique(tets[selected])]
        boundary=[];emb=[]
        for s,triangles in surfaces.items():
            owners=owner_map[triangles[0]];tags=[int(cells[c]) for c in owners]
            if tag not in tags:continue
            if len(tags)==2 and tags[0]==tags[1]:emb.append(s)
            else:boundary.append(s)
        volume_rows.append(dict(tag=tag,mass=float(len(selected)/6),bounds_um=points.min(axis=0).tolist()+points.max(axis=0).tolist(),
            boundary_surfaces=boundary,embedded_surfaces=emb))
    surface_rows=[]
    for s,triangles in surfaces.items():
        area=0.
        for tri in triangles:
            xyz=nodes[list(tri)];area+=np.linalg.norm(np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]))/2
        surface_rows.append(dict(tag=s,mass=area))
    domain=[0.,0.,0.,3.,1.,1.];metal=[0.,0.,0.,1.,1.,1.]
    entries=[dict(kind='domain',id='domain',dimension=3,bounds_um=domain),dict(kind='conductor',id='Cu',dimension=3,bounds_um=metal),
        dict(kind='cap',id='C',dimension=2,corners_um=[[1.,0.,0.],[1.,1.,0.],[1.,1.,1.],[1.,0.,1.]],original_primitive_id='Cu'),
        dict(kind='source',id='P',dimension=2,corners_um=[[2.,0.,0.],[2.,1.,0.],[2.,1.,1.],[2.,0.,1.]])]
    inputs=dict(ordered_inputs=entries,boundary=dict(bounds_um=domain,boundary='radiation'))
    raw=dict(volumes=volume_rows,surfaces=surface_rows,input_maps=[[[3,t] for t in sorted(set(cells.tolist()))],[[3,1]],[[2,101]],[[2,102]]])
    validation=dict(fragments=[dict(tag=t,region_id='Cu' if t==1 else 'air',material=material('conductor' if t==1 else 'vacuum'),original_conductor_ids=['Cu'] if t==1 else []) for t in sorted(set(cells.tolist()))],
        finite_faces=[dict(kind='cap',id='C',surface_tags=[101]),dict(kind='source',id='P',surface_tags=[102])])
    arrays=dict(nodes_um=nodes,node_tags=np.arange(1,len(nodes)+1,dtype=np.int64),tetrahedra=tets,
        tetrahedron_tags=np.arange(1,len(tets)+1,dtype=np.int64),cell_cad_volume_tags=cells,
        surface_triangles=np.array(triangle_rows,dtype=np.int64),surface_triangle_tags=np.arange(1,len(triangle_rows)+1,dtype=np.int64),
        surface_cad_tags=np.array(surface_tags,dtype=np.int32))
    return arrays,inputs,raw,validation


@pytest.mark.parametrize('embedded',[False,True])
def test_complete_material_radiation_and_two_sided_source_schema(embedded):
    arrays,inputs,raw,validation=fixture(embedded);before={k:v.copy() for k,v in arrays.items()}
    result=subject._validate_arrays(arrays,inputs,raw,validation)
    assert result['counts']==dict(nodes=16,tetrahedra=18,electric_edges=47,surface_triangles=32,regions=2)
    assert result['structural_mesh_checks_passed'] and not result['physical_qualification'] and not result['maxwell_execution']
    assert result['positive_original_orientations']
    assert 'outer_PEC_edges' not in result['arrays']
    np.testing.assert_array_equal(result['arrays']['nodes_m'],arrays['nodes_um']*1e-6)
    for k,v in before.items():np.testing.assert_array_equal(v,arrays[k])
    port=result['finite_face_arrays']['source:P'];owners=port['owner_cells']
    assert owners.shape==(2,2) and np.all(owners>=0)
    tags=arrays['cell_cad_volume_tags'][owners]
    assert np.all(tags[:,0]==tags[:,1]) if embedded else np.all(tags[:,0]!=tags[:,1])
    assert set(result['finite_face_arrays']['cap:C']['nodes'])==set(np.flatnonzero(arrays['nodes_um'][:,0]==1))
    normals=result['arrays']['outer_radiation_outward_normals'];centers=arrays['nodes_um'][result['arrays']['outer_radiation_triangles']].mean(axis=1)
    assert np.all(np.einsum('ij,ij->i',normals,centers-np.array([1.5,.5,.5]))>0)


@pytest.mark.parametrize('defect',['negative_tet','duplicate_tet','nan','float32','missing_tet_region','material_volume','missing_face',
    'duplicate_triangle','wrong_surface','wrong_embedding','wrong_cap_primitive','source_in_conductor','outside_sheet','pec','bad_node_tag','unused_node'])
def test_geometry_topology_ownership_corruption_refused(defect):
    arrays,inputs,raw,validation=fixture(True)
    if defect=='negative_tet':arrays['tetrahedra'][0,[0,1]]=arrays['tetrahedra'][0,[1,0]]
    elif defect=='duplicate_tet':arrays['tetrahedra'][1]=arrays['tetrahedra'][0]
    elif defect=='nan':arrays['nodes_um'][0,0]=float('nan')
    elif defect=='float32':arrays['nodes_um']=arrays['nodes_um'].astype(np.float32)
    elif defect=='missing_tet_region':arrays['cell_cad_volume_tags'][:]=2
    elif defect=='material_volume':raw['volumes'][0]['mass']*=2
    elif defect=='missing_face':
        for k in ('surface_triangles','surface_triangle_tags','surface_cad_tags'):arrays[k]=arrays[k][:-1]
    elif defect=='duplicate_triangle':arrays['surface_triangles'][1]=arrays['surface_triangles'][0]
    elif defect=='wrong_surface':arrays['surface_cad_tags'][0]=9999
    elif defect=='wrong_embedding':raw['volumes'][1]['embedded_surfaces']=[];raw['volumes'][0]['embedded_surfaces']=[102]
    elif defect=='wrong_cap_primitive':inputs['ordered_inputs'][2]['original_primitive_id']='other'
    elif defect=='source_in_conductor':validation['fragments'][1]['material']=material('conductor')
    elif defect=='outside_sheet':inputs['ordered_inputs'][3]['corners_um'][0][0]+=.01
    elif defect=='pec':inputs['boundary']['boundary']='pec'
    elif defect=='bad_node_tag':arrays['node_tags'][1]=arrays['node_tags'][0]
    elif defect=='unused_node':arrays['nodes_um']=np.vstack((arrays['nodes_um'],[4.,4.,4.]));arrays['node_tags']=np.arange(1,18,dtype=np.int64)
    with pytest.raises((ValueError,MemoryError)):subject._validate_arrays(arrays,inputs,raw,validation)


def test_budget_before_scan_or_topology(monkeypatch):
    arrays,inputs,raw,validation=fixture();p=dict(subject.DEFAULT_POLICY,memory_budget_bytes=1)
    def forbidden(*a,**k):raise AssertionError('Input not admitted for scan')
    monkeypatch.setattr(np,'isfinite',forbidden)
    with pytest.raises(MemoryError):subject._validate_arrays(arrays,inputs,raw,validation,policy=p)


@pytest.mark.parametrize('key,value',[('max_tetrahedra',17),('max_edges',46),('max_surface_triangles',31),('max_nodes',15)])
def test_count_ceiling(key,value):
    arrays,inputs,raw,validation=fixture();p=dict(subject.DEFAULT_POLICY);p[key]=value
    with pytest.raises(MemoryError):subject._validate_arrays(arrays,inputs,raw,validation,policy=p)


def test_checkpoint_cancellation():
    def stop():raise TimeoutError('owned deadline')
    with pytest.raises(TimeoutError):subject._validate_arrays(*fixture(),checkpoint=stop)


def test_distinct_cap_ids_cannot_create_a_hidden_electrical_short():
    arrays,inputs,raw,validation=fixture()
    duplicate=deepcopy(inputs['ordered_inputs'][2]);duplicate['id']='D';inputs['ordered_inputs'].append(duplicate)
    raw['input_maps'].append([[2,101]])
    validation['finite_faces'].append(dict(kind='cap',id='D',surface_tags=[101]))
    with pytest.raises(ValueError,match='Distinct floating cap'):subject._validate_arrays(arrays,inputs,raw,validation)


def test_native_coordinate_transport_cannot_silently_upcast_float32():
    class Mesh:
        def getElements(self,dimension):
            width=3 if dimension==2 else 4
            return [2 if dimension==2 else 4],[np.array([1],dtype=np.uint64)],[np.arange(1,width+1,dtype=np.uint64)]
        def getNodes(self):return np.arange(1,5,dtype=np.uint64),np.zeros(12,dtype=np.float32),[]
    class Model:mesh=Mesh()
    with pytest.raises(ValueError,match='binary64'):subject.read_native_arrays(Model(),{})


def test_native_surface_count_refuses_volume_meshing_early():
    class Mesh:
        def getElements(self,d):return [2],[np.arange(9)],[np.zeros(27,dtype=np.int64)]
    class Model:mesh=Mesh()
    p=dict(subject.DEFAULT_POLICY,max_tetrahedra=2)
    with pytest.raises(MemoryError):subject._native_count(Model(),2,p)


def test_fixed_sizing_uses_original_rotated_rectangles_not_bounds():
    inputs=dict(ordered_inputs=[dict(kind='domain'),dict(kind='conductor',id='Cu',bounds_um=[0.,0.,0.,1.,2.,3.]),
        dict(kind='source',id='P',corners_um=[[0.,0.,0.],[1.,1.,0.],[1.,1.,2.],[0.,0.,2.]]),
        dict(kind='cap',id='C',corners_um=[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])])
    result=subject.compile_sizing(inputs)
    assert len(result['supports'])==3 and result['grading_slope']==.5 and result['remote_vacuum_um']==250.
    assert result['supports'][1]['requested_size_um']==.1
    assert '0.707106781186547' in result['expression']
    assert not result['geometry_changed'] and not result['physical_qualification']


def test_stable_grouping_preserves_native_cell_order_without_repeated_scans():
    values=np.array([7,3,7,2,3,7,2],dtype=np.int32)
    groups=subject._group_indices(values)
    assert list(groups)==[2,3,7]
    for tag in groups:np.testing.assert_array_equal(groups[tag],np.flatnonzero(values==tag))


def test_retained_tiny_native_arrays_replay_without_mesher():
    path=os.environ.get('CONDITIONAL_MESH_RETAINED_TINY')
    if not path:pytest.skip('Retained tiny input only exists after the one authorized native control')
    path=Path(path);cad=json.loads((path/'tiny-cad.json').read_text());previous=json.loads((path/'tiny-mesh-readback.json').read_text())
    with np.load(path/'tiny-original-mesh.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    result=subject._validate_arrays(arrays,cad['inputs'],cad['raw'],cad['validation'],policy=previous['policy'])
    for key in ('counts','volume_checks','original_contributor_checks','surface_checks','finite_faces','exterior_checks'):
        assert result[key]==previous[key]


def test_one_predeclared_tiny_gmsh_mesh_without_field_solve():
    isolated=os.environ.get('CONDITIONAL_MESH_GMSH_PATH')
    if not isolated:pytest.skip('Only the explicitly contained tiny native control may import Gmsh')
    import gmsh
    expected=Path(isolated).resolve()
    assert Path(gmsh.__file__).resolve()==expected/'gmsh.py' and gmsh.__version__=='4.15.2'
    assert Path(gmsh.libpath).resolve()==expected/'lib/gmsh-4.15.dll'
    domain=[0.,0.,0.,3.,1.,1.];box=[.1,.2,.2,.7,.8,.8]
    cap=[[.7,.3,.3],[.7,.7,.3],[.7,.7,.7],[.7,.3,.7]]
    source=[[1.5,.3,.3],[1.5,.7,.3],[1.5,.7,.7],[1.5,.3,.7]]
    inputs=dict(ordered_inputs=[dict(kind='domain',id='domain',dimension=3,bounds_um=domain),
        dict(kind='conductor',id='Cu',dimension=3,bounds_um=box,union_component_id='union',material=material('conductor')),
        dict(kind='background',id='air',dimension=3,bounds_um=domain,material=material('vacuum')),
        dict(kind='cap',id='C',dimension=2,corners_um=cap,original_primitive_id='Cu',union_component_id='union'),
        dict(kind='source',id='P',dimension=2,corners_um=source)],
        boundary=dict(bounds_um=domain,boundary='radiation'),conductor_unions=[dict(id='union',primitive_ids=['Cu'],disjoint_boxes_um=[box])],
        vacuum_material=material('vacuum'),limits=deepcopy(cad_module.DEFAULT_LIMITS))
    gmsh.initialize([],readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',2)
        gmsh.model.add('tiny_conditional_mesh_control')
        cad=cad_module._build_inputs(gmsh.model,inputs)
        output=os.environ.get('CONDITIONAL_MESH_OUTPUT')
        if output:(Path(output)/'tiny-cad.json').write_text(json.dumps(cad,indent=2))
        gmsh.option.setNumber('Mesh.MeshSizeFromPoints',0);gmsh.option.setNumber('Mesh.MeshSizeFromCurvature',0)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary',0);gmsh.option.setNumber('Mesh.MeshSizeMin',.5);gmsh.option.setNumber('Mesh.MeshSizeMax',.5)
        gmsh.option.setNumber('Mesh.ElementOrder',1);gmsh.option.setNumber('Mesh.Algorithm3D',1)
        policy=dict(subject.DEFAULT_POLICY,max_nodes=10000,max_tetrahedra=2000,max_edges=10000,max_surface_triangles=8000,memory_budget_bytes=2**30)
        gmsh.model.mesh.generate(2);subject._native_count(gmsh.model,2,policy)
        gmsh.model.mesh.generate(3)
        arrays=subject.read_native_arrays(gmsh.model,cad['raw'],policy=policy)
        if output:np.savez_compressed(Path(output)/'tiny-original-mesh.npz',**arrays)
        result=subject._validate_arrays(arrays,inputs,cad['raw'],cad['validation'],policy=policy)
        assert result['counts']['tetrahedra']<=2000 and result['structural_mesh_checks_passed']
        ids=result['finite_face_arrays']['source:P']['owner_cells']
        assert np.all(arrays['cell_cad_volume_tags'][ids[:,0]]==arrays['cell_cad_volume_tags'][ids[:,1]])
        assert all(p['two_sided_tetrahedron_ownership_verified'] for p in result['finite_faces'])
        if output:
            path=Path(output)
            report={k:v for k,v in result.items() if k not in ('arrays','finite_face_arrays')}
            (path/'tiny-mesh-readback.json').write_text(json.dumps(report,indent=2))
    finally:gmsh.finalize()
