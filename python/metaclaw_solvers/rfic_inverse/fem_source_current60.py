"""Exact mesh-face current diagnostic for the fixed floating-contact fixture.

This integrates retained piecewise-constant tetrahedral H on both original
source faces. It neither equilibrates nor renormalizes H and cannot qualify the
continuum source, mesh or native solver. Original SI residuals remain separate.
"""
import numpy as np
from .contact_fixture60 import validate_fixture


def plan_source_faces(mesh, material_ids, triangles, port_id, scene, *, memory_budget_bytes, checkpoint=None):
    scene=validate_fixture(scene)
    ports={p['id']:p for p in scene['ports']}
    if port_id not in ports:raise ValueError('Original named current sheet required')
    nodes,tets=mesh.nodes_m,mesh.tetrahedra
    if (not isinstance(nodes,np.ndarray) or nodes.dtype!=np.float64 or nodes.ndim!=2 or nodes.shape[1]!=3
            or not isinstance(tets,np.ndarray) or tets.dtype.kind not in 'iu' or tets.ndim!=2 or tets.shape[1]!=4
            or not 1<=len(tets)<=300000 or not 4<=len(nodes)<=500000
            or not isinstance(triangles,np.ndarray) or triangles.dtype.kind not in 'iu'
            or triangles.ndim!=2 or triangles.shape[1]!=3 or not 1<=len(triangles)<=10000
            or not isinstance(material_ids,np.ndarray) or material_ids.shape!=(len(tets),) or material_ids.dtype.kind not in 'iu'):
        raise ValueError('Bounded original real nodes, integer topology and material buffers required')
    estimated=nodes.nbytes+tets.nbytes+triangles.nbytes+material_ids.nbytes+len(tets)*160+len(triangles)*512+2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimated:
        raise MemoryError('Source-face planning exceeds its explicit memory allocation')
    if checkpoint is not None:checkpoint()
    if not np.isfinite(nodes).all() or np.min(tets)<0 or np.max(tets)>=len(nodes) or np.min(triangles)<0 or np.max(triangles)>=len(nodes):
        raise ValueError('Finite nodes and in-range original topology required')
    n=len(nodes)
    def codes(a):
        a=np.sort(a.astype(np.int64,copy=False),axis=1)
        return (a[:,0]*n+a[:,1])*n+a[:,2]
    keys=codes(triangles);order=np.argsort(keys);sorted_keys=keys[order]
    if not np.all(np.diff(sorted_keys)>0):raise ValueError('Duplicate source triangle')
    corners=np.asarray(ports[port_id]['corners_um'])*1e-6;lo=corners.min(axis=0);hi=corners.max(axis=0)
    if lo[0]!=hi[0]:raise ValueError('Fixed source plane must have normal+x')
    neighbors=np.full((len(triangles),2),-1,np.int64)
    for omit in range(4):
        if checkpoint is not None:checkpoint()
        local=[i for i in range(4) if i!=omit]
        key=codes(tets[:,local]);where=np.searchsorted(sorted_keys,key)
        ids=np.flatnonzero(where<len(sorted_keys));ids=ids[sorted_keys[where[ids]]==key[ids]]
        row=order[where[ids]];distance=nodes[tets[ids,omit],0]-lo[0]
        if np.any(abs(distance)<=2e-18):raise ValueError('Degenerate source-adjacent tetrahedron')
        side=(distance>0).astype(np.int64)
        if len(np.unique(row*2+side))!=len(row) or np.any(neighbors[row,side]!=-1):
            raise ValueError('Overlapping tetrahedra on one source side')
        neighbors[row,side]=ids
    if np.any(neighbors<0):raise ValueError('Both original physical-side tetrahedra required for every source triangle')
    if np.any(material_ids[neighbors]!=0):raise ValueError('Current sheet must have vacuum on both sides')
    xyz=nodes[triangles]
    if np.any(abs(xyz[:,:,0]-lo[0])>2e-18) or np.any(xyz<lo-2e-18) or np.any(xyz>hi+2e-18):
        raise ValueError('Source triangle leaves the exact original sheet')
    cross=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]);area=np.linalg.norm(cross,axis=1)/2
    expected=(hi[1]-lo[1])*(hi[2]-lo[2])
    if (not np.isfinite(area).all() or np.any(area<=0) or np.max(abs(cross[:,1:]))>np.max(area)*1e-12
            or abs(area.sum()-expected)>expected*2e-12):
        raise ValueError('Complete nondegenerate planar source area required')
    return dict(schema='metahz.fem-source-face-current-plan/1',port_id=port_id,candidate_id=scene['study_id'],
        adjacent_elements_minus_plus=neighbors,area_m2=area,length_m=float(hi[2]-lo[2]),
        required_element_ids=np.unique(neighbors),expected_area_m2=float(expected),normal=[1,0,0],
        field_convention='RMS exp(+j omega t)',material_ids_both_sides=[0],
        estimated_workspace_bytes=estimated,physical_qualification=False)


def observe_source_current(plan, element_ids, H_RMS_A_m):
    """Integrate both physical-side H traces without choosing fitted currents."""
    required=plan['required_element_ids'];h=H_RMS_A_m
    if (not isinstance(element_ids,np.ndarray) or element_ids.dtype.kind not in 'iu'
            or not np.array_equal(element_ids,required) or not isinstance(h,np.ndarray)
            or h.dtype!=np.complex128 or h.ndim!=3 or h.shape[:2]!=(len(required),3)
            or not 1<=h.shape[2]<=8 or not np.isfinite(h).all()):
        raise ValueError('Exact ordered source-adjacent complex RMS H observations required')
    locations=np.searchsorted(required,plan['adjacent_elements_minus_plus'])
    delta=h[locations[:,1],1,:]-h[locations[:,0],1,:]
    value=np.sum(plan['area_m2'][:,None]*delta,axis=0)/plan['length_m']
    return dict(current_RMS_A=value,H_jump_y_RMS_A_m=delta,port_id=plan['port_id'],
        source_triangles=len(delta),source_area_m2=float(np.sum(plan['area_m2'])),
        normal=[1,0,0],current_direction=[0,0,1],
        no_renormalization_or_fit=True,mesh_convergence=False,physical_qualification=False)
