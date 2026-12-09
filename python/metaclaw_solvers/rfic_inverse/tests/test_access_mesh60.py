"""Manufactured source/ownership controls; no native CAD or meshing calls."""
from copy import deepcopy
from itertools import permutations,product
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import access_mesh60 as m

P=m.AccessMeshPolicy()
COEFF=dict(Permittivity=4.1,Conductivity=0.,DielectricLossTangent=0.)


def box(identifier,kind,bounds,**extra):
    x,y,z,X,Y,Z=bounds
    return dict(id=identifier,kind=kind,ring_um=[[x,y],[X,y],[X,Y],[x,Y]],zmin_um=z,zmax_um=Z,
        volume_um3=(X-x)*(Y-y)*(Z-z),material='SiO2',coefficients=deepcopy(COEFF),**extra)


def fixture():
    """Twelve conforming unit cubes, four source cuts, two finite Cu layers."""
    entries=[box('background','background',[0,0,0,2,2,3])]
    for i,z in enumerate((0,2)):
        e=box('metal'+str(i),'conductor',[0,0,z,2,2,z+1],primitive_index=i)
        e['material']='Cu';e['coefficients']['Conductivity']=5.8e7;entries.append(e)
    ports=[]
    for number,(x,y) in enumerate(product(range(2),repeat=2),1):
        entries.append(box('source'+str(number),'source',[x,y,1,x+1,y+1,2],portnumber=number))
        ports.append(dict(portnumber=number,bounds_um=[x,y,1,x+1,y+1,2],direction_vector=[0,0,1],transverse_area_um2=1.,
            endpoint_geometry=[dict(physical_patch_id=f'P{number}:zmin',primitive_indices=[0]),
                               dict(physical_patch_id=f'P{number}:zmax',primitive_indices=[1])]))
    inputs=dict(ordered_inputs=entries,domain_bounds_um=[0,0,0,2,2,3],ports=ports,original_boundary_labels=['PEC']*6)
    xyz=list(product(range(3),range(3),range(4)));nodes=np.array(xyz,dtype=np.float64);node={p:i for i,p in enumerate(xyz)}
    pointrows=[dict(tag=i+1,xyz_um=list(p)) for i,p in enumerate(xyz)]
    curves=[];surfaces=[];volumes=[];curve_tags={};surface_tags={};surface_node_sets={};maps=[[] for _ in entries];tets=[];owners=[]
    for region,(x,y,z) in enumerate(product(range(2),range(2),range(3)),1):
        local=[]
        for axis in range(3):
            other=[i for i in range(3) if i!=axis]
            for side in (0,1):
                corners=[]
                for a,b in ((0,0),(1,0),(1,1),(0,1)):
                    p=[x,y,z];p[axis]+=side;p[other[0]]+=a;p[other[1]]+=b;corners.append(node[tuple(p)]+1)
                key=tuple(sorted(corners))
                if key not in surface_tags:
                    links=[]
                    for a,b in zip(corners,corners[1:]+corners[:1]):
                        edge=tuple(sorted((a,b)))
                        if edge not in curve_tags:
                            curve_tags[edge]=len(curves)+1;curves.append(dict(tag=len(curves)+1,type='Line',points=list(edge)))
                        links.append(curve_tags[edge])
                    tag=len(surfaces)+1;surface_tags[key]=tag;surface_node_sets[tag]=set(key)
                    surfaces.append(dict(tag=tag,type='Plane',curves=links,area_um2=1.))
                local.append(surface_tags[key])
        volumes.append(dict(tag=region,surfaces=local,mass_um3=1.))
        maps[0].append([3,region]);index=1 if z==0 else 2 if z==2 else 3+x*2+y;maps[index].append([3,region])
        for axes in permutations(range(3)):
            p=np.array([x,y,z]);q=p.copy();vs=[node[tuple(q)]]
            for axis in axes:q=q.copy();q[axis]+=1;vs.append(node[tuple(q)])
            if np.linalg.det(nodes[vs[1:]]-nodes[vs[0]])<0:vs[1],vs[2]=vs[2],vs[1]
            tets.append(vs);owners.append(region)
    tets=np.array(tets,np.int64);triangles={}
    for tet,owner in zip(tets,owners):
        for ijk in ((0,1,2),(0,1,3),(0,2,3),(1,2,3)):
            face=tuple(sorted(tet[list(ijk)]));triangles.setdefault(face,[]).append(owner)
    tri=[];tags=[]
    for face,faceowners in triangles.items():
        if len(faceowners)==2 and faceowners[0]==faceowners[1]:continue
        wanted=set(i+1 for i in face);surftag=[tag for tag,verts in surface_node_sets.items() if wanted<=verts]
        assert len(surftag)==1;tri.append(face);tags.append(surftag[0])
    raw=dict(points=pointrows,curves=curves,surfaces=surfaces,volumes=volumes,input_maps=maps,
        entity_count=len(pointrows)+len(curves)+len(surfaces)+len(volumes),
        boundary_reference_count=sum(len(v['points']) for v in curves)+sum(len(v['curves']) for v in surfaces)+sum(len(v['surfaces']) for v in volumes))
    arrays=dict(nodes_um=nodes,node_tags=np.arange(1,len(nodes)+1,dtype=np.int64),tetrahedra=tets,
        tetrahedron_tags=np.arange(1,len(tets)+1,dtype=np.int64),cell_cad_volume_tags=np.array(owners,np.int64),
        surface_triangles=np.array(tri,np.int64),surface_triangle_tags=np.arange(1,len(tri)+1,dtype=np.int64),surface_cad_tags=np.array(tags,np.int64))
    return inputs,raw,arrays


def test_complete_material_source_endpoints_and_all_face_ownership():
    inputs,raw,arrays=fixture();before={k:v.copy() for k,v in arrays.items()}
    cad=m.validate_cad(inputs,raw,policy=P);derived,report=m.validate_mesh(arrays,inputs,raw,cad,policy=P)
    assert len(cad['endpoint_patches'])==8 and len(report['region_catalog'])==12
    assert report['counts']==dict(nodes=36,tetrahedra=72,surface_triangles=104,regions=12)
    assert report['source_cell_counts']==dict.fromkeys(('1','2','3','4'),6)
    assert all(len(derived[f'P{i}_positive_triangles'])==2 for i in range(1,5))
    assert not report['physical_qualification'] and not report['maxwell_execution']
    assert np.count_nonzero(derived['conductivity_S_m'])==48
    assert np.all(derived['epsilon_F_m']==4.1*m.EPSILON_0)
    for k,v in before.items():np.testing.assert_array_equal(arrays[k],v)


@pytest.mark.parametrize('change',('moved','missing_map','wrong_material','penetration','endpoint_owner','missing_ref','nonplanar','bool_map'))
def test_cad_rejects_wrong_physical_binding(change):
    inputs,raw,_=fixture()
    if change=='moved':raw['points'][0]['xyz_um'][0]-=.001
    if change=='missing_map':raw['input_maps'][1].pop()
    if change=='wrong_material':inputs['ordered_inputs'][0]['material']='AIR'
    if change=='penetration':raw['input_maps'][1].append(raw['input_maps'][3][0])
    if change=='endpoint_owner':inputs['ports'][0]['endpoint_geometry'][0]['primitive_indices']=[999]
    if change=='missing_ref':raw['boundary_reference_count']-=1
    if change=='nonplanar':raw['surfaces'][0]['type']='BSpline surface'
    if change=='bool_map':raw['input_maps'][0][0][1]=True
    with pytest.raises(ValueError):m.validate_cad(inputs,raw,policy=P)


@pytest.mark.parametrize('change',('negative_cell','missing_face','wrong_region','wrong_dtype','nan','material_coefficient'))
def test_mesh_refuses_before_any_operator(change):
    inputs,raw,arrays=fixture();cad=m.validate_cad(inputs,raw,policy=P)
    if change=='negative_cell':arrays['tetrahedra'][0,[0,1]]=arrays['tetrahedra'][0,[1,0]]
    if change=='missing_face':
        for k in ('surface_triangles','surface_triangle_tags','surface_cad_tags'):arrays[k]=arrays[k][1:]
    if change=='wrong_region':arrays['cell_cad_volume_tags'][0]=9999
    if change=='wrong_dtype':arrays['nodes_um']=arrays['nodes_um'].astype(np.float32)
    if change=='nan':arrays['nodes_um'][0,0]=np.nan
    if change=='material_coefficient':cad['regions'][0]['coefficients']['DielectricLossTangent']=.01
    with pytest.raises(ValueError):m.validate_mesh(arrays,inputs,raw,cad,policy=P)


def test_cancel_between_complete_blocks():
    inputs,raw,arrays=fixture();cad=m.validate_cad(inputs,raw,policy=P)
    def cancel():raise TimeoutError('owned checkpoint')
    with pytest.raises(TimeoutError):m.validate_mesh(arrays,inputs,raw,cad,policy=P,checkpoint=cancel)


def test_equal_shared_node_set_is_not_sufficient_for_unfolded_positive_tets():
    # Both tets can have positive determinants but occupy the same side of
    # their common face. Their outward traces then add instead of cancelling.
    nodes=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,2]],float)
    folded=np.array([[0,1,2,3],[0,1,2,4]],np.int64)
    assert all(np.linalg.det(nodes[t[1:]]-nodes[t[0]])>0 for t in folded)
    with pytest.raises(ValueError,match='Folded shared face'):m._oriented_face_bank(folded)
    nodes[4,2]=-1;proper=np.array([[0,1,2,3],[0,2,1,4]],np.int64)
    assert all(np.linalg.det(nodes[t[1:]]-nodes[t[0]])>0 for t in proper)
    assert list(m._oriented_face_bank(proper)[3]).count(2)==1


def test_storage_covers_every_phase_without_borrowing_and_closed_policy():
    r=m.capture_reservations(policy=P)
    assert r['cumulative_reserved_bytes']==1022576768<2**30
    assert sum(v['max_bytes']+v['node_sidecar_bytes'] for v in r['phases'].values())+r['final_arrays_reservation_bytes']+r['source_metadata_reserve_bytes']==r['cumulative_reserved_bytes']
    for value in (True,49999,50001,50000.):
        with pytest.raises(ValueError):m.AccessMeshPolicy(max_entities=value)


def test_separate_measured80k_profile_keeps_original_policy_and_physics():
    from dataclasses import asdict
    old=m.policy_for_profile('access_structural_50k_v1');new=m.policy_for_profile('access_structural_80k_v1')
    assert type(old) is m.AccessMeshPolicy and type(new) is m.AccessMesh80kPolicy
    a,b=asdict(old),asdict(new)
    assert {k for k in a if a[k]!=b[k]}=={'max_entities','output_budget_bytes'}
    assert b['max_entities']==80000 and b['output_budget_bytes']==5*2**28
    r=m.capture_reservations(policy=new)
    assert r['cumulative_reserved_bytes']==1157714048<5*2**28
    assert r['source_metadata_reserve_bytes']==130*2**20
    assert sum(v['max_bytes']+v['node_sidecar_bytes'] for v in r['phases'].values())+r['final_arrays_reservation_bytes']+r['source_metadata_reserve_bytes']==r['cumulative_reserved_bytes']
    inputs,raw,arrays=fixture()
    v=m.validate_cad(inputs,raw,policy=new);_,report=m.validate_mesh(arrays,inputs,raw,v,policy=new)
    assert report['physical_qualification'] is False
    for name in (None,True,'access_structural_80001_v1'):
        with pytest.raises(ValueError):m.policy_for_profile(name)
    for kwargs in ({'max_entities':80001},{'max_nodes':260001},{'max_tetrahedra':1300001},{'output_budget_bytes':2**30}):
        with pytest.raises(ValueError):m.AccessMesh80kPolicy(**kwargs)


def test_native_count_failure_retains_measured_cumulative_roster_first():
    events=[]
    occ=SimpleNamespace(addPoint=lambda *x:1,addLine=lambda *x:1,addCurveLoop=lambda *x:1,
        addPlaneSurface=lambda *x:1,extrude=lambda *a,**k:[(3,1)],fragment=lambda *a,**k:([(3,1)],[[(3,1)]]),synchronize=lambda:None)
    g=SimpleNamespace(model=SimpleNamespace(occ=occ,getEntities=lambda:[(0,i+1) for i in range(50001)]))
    with pytest.raises(MemoryError,match='50001 entities'):
        m.build_cad(g,dict(ordered_inputs=[box('b','background',[0,0,0,1,1,1])]),policy=P,checkpoint=lambda:None,
            event=lambda n,d:events.append((n,d)),retain_raw=lambda r:pytest.fail('Oversized raw serialization'))
    assert events[-1][0]=='fragment_synchronized_counts'
    assert events[-1][1]['cumulative_entity_count']==50001 and events[-1][1]['entities_by_dimension']['0']==50001


def test_sizing_original_metal_not_lossy_background_and_exact_four_boxes():
    inputs,raw,_=fixture();cad=m.validate_cad(inputs,raw,policy=P)
    # Remove source status on this isolated sizing copy; conductivity alone
    # must not convert finite EPI/background geometry to metal point sizing.
    for region in cad['regions']:
        if region['source_ports']:
            region['source_ports']=[];region['coefficients']=dict(COEFF,Conductivity=5.)
    options={};sizes={};fields={};background=[]
    def add(kind):i=len(fields)+1;fields[i]={'kind':kind};return i
    field=SimpleNamespace(add=add,setNumber=lambda i,k,v:fields[i].__setitem__(k,v),setNumbers=lambda i,k,v:fields[i].__setitem__(k,v),setAsBackgroundMesh=background.append)
    g=SimpleNamespace(option=SimpleNamespace(setNumber=lambda k,v:options.__setitem__(k,v),getNumber=lambda k:options[k]),
        model=SimpleNamespace(mesh=SimpleNamespace(field=field,setSize=lambda tags,h:sizes.update({t:h for d,t in tags}))))
    result=m.apply_sizing(g,inputs,raw,cad,policy=P)
    assert len(fields)==5 and len(background)==1 and result['source_box_count']==4
    assert options['Mesh.MeshSizeFactor']==1 and all(f['VIn']==.25 for f in fields.values() if f['kind']=='Box')
    # An independent background-only point keeps8um despite sigma5.
    metalindices={i for i,e in enumerate(inputs['ordered_inputs']) if e['kind']=='conductor'}
    for r in cad['regions']:r['original_input_indices']=[i for i in r['original_input_indices'] if i not in metalindices]
    m.apply_sizing(g,inputs,raw,cad,policy=P)
    assert set(sizes.values())=={8.}


def test_exact_original_descriptor_compiles_without_geometry_simplification():
    import os
    if 'ACCESS_CONTROL_INPUTS' not in os.environ:pytest.skip('Frozen eight-original control packet not supplied')
    root=Path(os.environ['ACCESS_CONTROL_INPUTS'])
    descriptor=json.loads((root/'original-descriptor.json').read_text())
    inputs=json.loads((root/'inputs.json').read_text())
    result=m.compile_inputs(descriptor,inputs,policy=P)
    entries=result['ordered_inputs'];physical=[e for e in entries if e['kind']=='conductor']
    assert len(entries)==2727 and len(physical)==2718
    assert sum(len(e['ring_um'])==3 for e in physical)==4
    assert result['ports']==descriptor['ports'] and result['source_mode']=='unloaded_real_uniform_volume_current'
    assert not result['physical_qualification'] and not result['BN_reference_identified']
    descriptor['ports'][0]['port_Z0']=49
    with pytest.raises(ValueError):m.compile_inputs(descriptor,inputs,policy=P)
