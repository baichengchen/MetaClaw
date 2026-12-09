"""Host-side replay of native HFSS quadratic copper-volume mesh exports.

No HFSS process is created. This reports geometric resolution indicators;
full skin-layer coverage is not an electromagnetic accuracy requirement.
The caller must bind the explicit model-unit readback and physical solids to
its retained native export. NumPy is a host replay dependency, not a managed
native-helper import. Only the verified ten-node straight tetrahedron format
is accepted; unknown/mixed formats fail closed.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json
import math
import re
import numpy as np


def decode_mesh(path):
    text=Path(path).read_text()
    drawings=re.findall(r'\$begin (Drawing_\d+)\s*(.*?)\$end \1',text,re.S)
    if not drawings:raise ValueError('No native AEDT drawing found')
    all_nodes=[];all_ids=[];offset=0
    for name,drawing in drawings:
        records={}
        for match in re.finditer(r'^\s*(\w+)\((.*)\)\s*$',drawing,re.M):
            key=match.group(1)
            if key in records:raise ValueError('Repeated native mesh record: '+key)
            records[key]=match.group(2)
        if not {'Nodes','Elements'}<=set(records):raise ValueError('Native mesh lacks nodes/elements')
        if re.search(r'[^0-9,+\s-]',records['Elements']):raise ValueError('Noninteger native element record')
        elements=np.fromstring(records['Elements'],sep=',',dtype=np.int64)
        xyz=np.fromstring(records['Nodes'],sep=',')
        if len(elements)!=records['Elements'].count(',')+1 or len(xyz)!=records['Nodes'].count(',')+1:
            raise ValueError('Incomplete native numerical record')
        if len(elements)<2 or len(xyz)%3 or not np.isfinite(xyz).all():raise ValueError('Malformed native nodes')
        nnode,ntet=map(int,elements[:2])
        if nnode<=0 or ntet<=0 or xyz.size!=3*nnode or len(elements)!=2+15*ntet:
            raise ValueError('Native node/tetrahedron count mismatch')
        records_array=elements[2:].reshape(ntet,15)
        if not np.all(records_array[:,:5]==[4,3,3,3,10]):raise ValueError('Unsupported native element header')
        ids=records_array[:,5:]-1
        if ids.min()<0 or ids.max()>=nnode:raise ValueError('Native connectivity index outside node roster')
        all_nodes.append(xyz.reshape(-1,3));all_ids.append(ids+offset);offset+=nnode
    return np.concatenate(all_nodes),np.concatenate(all_ids),len(drawings)


def stats(x):
    x=np.asarray(x)
    return {'count':int(x.size),'quantiles':dict(zip(['min','p01','p05','p50','p95','p99','max'],map(float,np.quantile(x,[0,.01,.05,.5,.95,.99,1]))))} if x.size else {'count':0}

def weighted_quantiles(x,w):
    order=np.argsort(x); x=x[order]; w=w[order]
    return dict(zip(['p01','p05','p50','p95','p99'],map(float,np.interp([.01,.05,.5,.95,.99],(np.cumsum(w)-.5*w)/w.sum(),x))))


def validate_face_topology(tri_indices, nodes, bounds, axis, tolerance_mm):
    """Check a conforming rectangular face without inferring RF accuracy."""
    triples=np.sort(np.asarray(tri_indices,dtype=np.int64),axis=1)
    if len(np.unique(triples,axis=0))!=len(triples):
        raise ValueError('Duplicated copper boundary triangle')
    edges=np.sort(np.concatenate((triples[:,[0,1]],triples[:,[0,2]],triples[:,[1,2]])),axis=1)
    unique,counts=np.unique(edges,axis=0,return_counts=True)
    if np.any((counts<1)|(counts>2)):
        raise ValueError('Nonmanifold copper face edge incidence')
    coordinates=nodes[unique]
    perimeter=np.zeros(len(unique),dtype=bool)
    for tangential in range(3):
        if tangential==axis:continue
        for side in range(2):
            perimeter|=np.all(np.abs(coordinates[:,:,tangential]-bounds[tangential,side])<=tolerance_mm,axis=1)
    if np.any((counts==1)&~perimeter):
        raise ValueError('Uncovered interior copper face edge')
    if np.any((counts==2)&perimeter):
        raise ValueError('Overlapping copper face perimeter edge')
    return {'unique_boundary_triangles':int(len(triples)),
            'interior_edges_shared_twice':int(np.count_nonzero(counts==2)),
            'perimeter_edges_shared_once':int(np.count_nonzero(counts==1))}


def bind_mesh_statistics(inventory, path, *, project, design, setup, object_names, mesh_state):
    """Corroborate counts against a caller-bound same-state ExportMeshStats.

    Matching counts alone cannot prove two exports came from the same state.
    The native owner must retain the export order and the declared mesh state.
    """
    path=Path(path).resolve();text=path.read_text()
    for label,expected in [('Project',project),('Design',design),('Solution setup',setup)]:
        matches=re.findall(r'^\s*'+re.escape(label)+r':\s*(.*?)\s*$',text,re.M)
        if not isinstance(expected,str) or not expected or matches!=[expected]:
            raise ValueError('Mesh statistics identity mismatch: '+label)
    if mesh_state not in {'adapted_last_adaptive','generated_initial_without_fields'}:
        raise ValueError('Explicit native mesh state required')
    totals=re.findall(r'^Total number of mesh elements:\s*(\d+)\s*$',text,re.M)
    if len(totals)!=1 or not re.search(r'^\s*\|\s*Num Tets\s*\|',text,re.M):
        raise ValueError('Unsupported native mesh statistics format')
    rows={}
    for line in text.splitlines():
        fields=[s.strip() for s in line.split('|')]
        if len(fields)<3 or not fields[0] or not fields[1].isdigit():continue
        if fields[0] in rows:raise ValueError('Repeated mesh statistics object')
        rows[fields[0]]=int(fields[1])
    if sum(rows.values())!=int(totals[0]):
        raise ValueError('Mesh statistics object total mismatch')
    solids=inventory['solids']
    if set(object_names)!={s['solid_id'] for s in solids} or len(set(object_names.values()))!=len(solids):
        raise ValueError('Exact independent copper object mapping required')
    comparisons=[]
    for solid in solids:
        native=object_names[solid['solid_id']]
        if native not in rows or rows[native]!=solid['tetrahedra']:
            raise ValueError('Decoded copper tetrahedron count differs from native statistics: '+native)
        comparisons.append({'solid_id':solid['solid_id'],'native_object':native,
                            'decoded_tetrahedra':solid['tetrahedra'],'statistics_tetrahedra':rows[native]})
    return {'mesh_statistics':str(path),'project':project,'design':design,'setup':setup,
            'declared_native_mesh_state':mesh_state,'all_object_tetrahedra':int(totals[0]),
            'copper_object_counts':comparisons,
            'limitation':'Counts and identities corroborate the caller-bound export state; they do not independently prove export timing or RF convergence.'}


def inspect_copper_mesh(path, *, solids, model_units, frequency_hz, conductivity_s_m):
    """Return (JSON-compatible inventory, raw derived NumPy arrays).

    solids is the actual canonical physical conductor roster, each with id and
    bounds_m. Frequency and conductivity must come from the same native case.
    Geometric checks corroborate units, total volume, solid assignment and all
    face areas; they do not establish constitutive or numerical convergence.
    """
    scales={'m':1.,'mm':1e-3,'um':1e-6}
    if model_units not in scales:raise ValueError('Explicit supported native model units required')
    if not math.isfinite(frequency_hz) or frequency_hz<=0 or not math.isfinite(conductivity_s_m) or conductivity_s_m<=0:
        raise ValueError('Positive finite frequency and conductor conductivity required')
    if not solids:raise ValueError('Declared physical copper solids required')
    raw=Path(path).resolve();nodes,ids,drawing_count=decode_mesh(raw)
    nodes=nodes*(scales[model_units]*1000.)
    nnode=len(nodes);ntet=len(ids);corner_columns=np.array([0,2,5,9]);corner_ids=ids[:,corner_columns];corners=nodes[corner_ids]
    pairs=[(0,2,1),(0,5,3),(2,5,4),(0,9,6),(2,9,7),(5,9,8)]
    midpoint_errors={f'{a}-{b}:{m}':float(np.max(np.linalg.norm(nodes[ids[:,m]]-(nodes[ids[:,a]]+nodes[ids[:,b]])/2,axis=1))) for a,b,m in pairs}
    extent=float(np.max(np.ptp(nodes,axis=0)));tol_mm=max(1e-10,extent*1e-10)
    if max(midpoint_errors.values())>tol_mm:raise ValueError('Curved or inconsistent quadratic tetrahedron nodes')
    volumes=np.abs(np.linalg.det(corners[:,1:]-corners[:,:1]))/6
    if np.any(volumes<=0):raise ValueError('Degenerate native tetrahedron')
    delta_um=math.sqrt(2/(2*math.pi*frequency_hz*4*math.pi*1e-7*conductivity_s_m))*1e6
    arms={}
    for solid in solids:
        if solid.get('kind')!='solid' or solid.get('constitutive_model')!='finite_conductivity':
            raise ValueError('Mesh replay requires explicitly finite-conductivity physical solids')
        name=solid.get('id');b=np.asarray(solid.get('bounds_m'),dtype=float)
        if not isinstance(name,str) or not name or name in arms or b.shape!=(6,) or not np.isfinite(b).all():raise ValueError('Unique explicit solid id and six finite bounds required')
        b=b.reshape(3,2)*1000.
        if np.any(b[:,1]<=b[:,0]):raise ValueError('Positive solid extents required')
        arms[name]=b
    expected_volume=sum(float(np.prod(b[:,1]-b[:,0])) for b in arms.values())
    if not math.isclose(float(volumes.sum()),expected_volume,rel_tol=1e-8,abs_tol=0):raise ValueError('Native copper volume or model units disagree with declared geometry')
    face_rows=[];solid_rows=[]
    retained_arrays={}
    assigned=np.zeros(ntet,dtype=int)
    for arm,bounds in arms.items():
        inarm=np.all((corners >= bounds[:,0]-tol_mm)&(corners <= bounds[:,1]+tol_mm),axis=(1,2))
        if not np.any(inarm):raise ValueError('Declared solid has no actual tetrahedra: '+arm)
        assigned+=inarm
        armids=np.flatnonzero(inarm)
        solid_rows.append({'solid_id':arm,'tetrahedra':int(len(armids)),
                           'tet_volume_sum_mm3':float(volumes[inarm].sum()),
                           'declared_volume_mm3':float(np.prod(bounds[:,1]-bounds[:,0]))})
        cn=corners[inarm]
        all_corner_ids=np.unique(corner_ids[inarm])
        all_node_ids=np.unique(ids[inarm])
        for axis in range(3):
            for side in range(2):
                plane=bounds[axis,side]; sign=1 if side==0 else -1
                d=(cn[:,:,axis]-plane)*sign
                on=np.abs(d)<=tol_mm
                hit=on.sum(axis=1)==3
                tetids=armids[hit]
                if not len(tetids):raise ValueError('Actual copper face area is absent: '+arm)
                h=np.max(d[hit],axis=1)*1000
                tri_indices=corner_ids[tetids][on[hit]].reshape(-1,3)
                tri=nodes[tri_indices]
                topology=validate_face_topology(tri_indices,nodes,bounds,axis,tol_mm)
                area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
                tang=[i for i in range(3) if i!=axis]
                expected_area=float(np.prod(bounds[tang,1]-bounds[tang,0]))
                corner_dist=(nodes[all_corner_ids,axis]-plane)*sign*1000
                p2_dist=(nodes[all_node_ids,axis]-plane)*sign*1000
                near_corner=corner_dist[(corner_dist>tol_mm*1000)&(corner_dist<=4*delta_um)]
                rounded,count=np.unique(np.round(near_corner,9),return_counts=True)
                common=np.argsort(count)[-20:][::-1]
                face=f'{arm}:{"xyz"[axis]}{"-" if side==0 else "+"}'
                centroid=tri.mean(axis=1)
                edge_distance=np.minimum(centroid[:,tang]-bounds[tang,0],bounds[tang,1]-centroid[:,tang]).min(axis=1)*1000
                worst=np.argsort(h)[-12:][::-1]
                bad=np.flatnonzero(h>delta_um*(1+1e-6))
                parents={int(i):int(i) for i in bad};vertex_owner={}
                def find(i):
                    while parents[i]!=i:
                        parents[i]=parents[parents[i]];i=parents[i]
                    return i
                for i in bad:
                    for vertex in tri_indices[i]:
                        if int(vertex) in vertex_owner:
                            parents[find(int(i))]=find(vertex_owner[int(vertex)])
                        else:vertex_owner[int(vertex)]=int(i)
                groups={}
                for i in bad:groups.setdefault(find(int(i)),[]).append(int(i))
                patches=[]
                for group in groups.values():
                    xyz=tri[group].reshape(-1,3)
                    patches.append({'boundary_tet_ids_zero_based':tetids[group].tolist(),
                        'boundary_triangle_count':len(group),'bounds_mm':np.array([xyz.min(axis=0),xyz.max(axis=0)]).T.tolist(),
                        'area_mm2':float(area[group].sum()),'maximum_normal_height_um':float(h[group].max()),
                        'maximum_normal_height_over_delta':float(h[group].max()/delta_um)})
                patches.sort(key=lambda r:r['area_mm2'],reverse=True)
                row={'face':face,'plane_mm':float(plane),'boundary_triangle_count':len(tetids),
                     'topology':topology,
                     'expected_area_mm2':expected_area,'actual_area_mm2':float(area.sum()),
                     'area_relative_error':float(abs(area.sum()-expected_area)/expected_area),
                     'first_tetrahedron_normal_height_um':stats(h),
                     'first_tetrahedron_normal_height_over_skin_depth':stats(h/delta_um),
                     'area_weighted_height_over_skin_depth_quantiles':weighted_quantiles(h/delta_um,area),
                     'area_fraction_height_above_half_delta':float(area[h>.5*delta_um*(1+1e-6)].sum()/area.sum()),
                     'area_fraction_height_above_delta':float(area[h>delta_um*(1+1e-6)].sum()/area.sum()),
                     'area_fraction_height_above_five_delta':float(area[h>5*delta_um].sum()/area.sum()),
                     'deepest_boundary_tetrahedra':[{'tet_id_zero_based':int(tetids[i]),'height_um':float(h[i]),'height_over_delta':float(h[i]/delta_um),'triangle_area_mm2':float(area[i]),'face_centroid_mm':centroid[i].tolist(),'nearest_inplane_arm_edge_um':float(edge_distance[i])} for i in worst],
                     'connected_boundary_patches_height_over_delta':patches,
                     'positive_corner_distances_within_four_delta_um':stats(near_corner),
                     'most_common_corner_depths_um':[{'depth_um':float(rounded[i]),'node_count':int(count[i])} for i in common],
                     'corner_nodes_in_depth_bands':{str(limit):int(np.count_nonzero((corner_dist>tol_mm*1000)&(corner_dist<=limit*delta_um))) for limit in [.25,.5,1,2,3.5,4]},
                     'quadratic_nodes_in_depth_bands':{str(limit):int(np.count_nonzero((p2_dist>tol_mm*1000)&(p2_dist<=limit*delta_um))) for limit in [.25,.5,1,2,3.5,4]}}
            
                if not len(tetids) or row['area_relative_error']>=1e-8:
                    raise ValueError('Actual copper face area does not cover declared bounds: '+face)
                face_rows.append(row)
                key=face.replace(':','_').replace('-','minus').replace('+','plus')
                retained_arrays[key+'_tet_ids_zero_based']=tetids
                retained_arrays[key+'_normal_heights_um']=h
                retained_arrays[key+'_triangle_area_mm2']=area
                retained_arrays[key+'_corner_depths_um']=near_corner
    if not np.all(assigned==1):
        raise ValueError('Actual tetrahedra do not belong to exactly one declared copper solid')
    result={'schema':'metaclaw.hfss-copper-volume-mesh-inventory/3',
        'created_at':datetime.now().astimezone().isoformat(timespec='milliseconds'),
        'raw_mesh':str(raw),'raw_bytes':raw.stat().st_size,'model_units_readback':model_units,
        'scale_to_m':scales[model_units],'reported_coordinate_unit':'mm',
        'unit_evidence':'Explicit caller-bound native unit readback, corroborated against every solid assignment, volume and face area; the export itself has no unit token.',
        'nodes':nnode,'tetrahedra':ntet,'drawing_count':drawing_count,'solids':solid_rows,
        'element_header':[4,3,3,3,10],'corner_indices_zero_based':corner_columns.tolist(),
        'parser_evidence':'Official installed PyAEDT _parse_aedtplt/_triangle_vertex corner mapping, independently checked by all six midpoint equalities and geometry coverage.',
        'midpoint_max_errors_mm':midpoint_errors,'actual_bounds_mm':np.array([nodes.min(axis=0),nodes.max(axis=0)]).T.tolist(),
        'tet_volume_sum_mm3':float(volumes.sum()),'declared_copper_volume_mm3':expected_volume,
        'all_tetrahedra_assigned_exactly_one_solid':True,'frequency_hz':frequency_hz,'conductivity_s_m':conductivity_s_m,
        'skin_depth_um':delta_um,'coordinate_plane_tolerance_mm':tol_mm,'faces':face_rows,
        'qualified':False,
        'limits':['Layer-height distributions are geometric observations, not electromagnetic error bounds.',
                  'No required fraction of half-skin-depth coverage is imposed as an accuracy tolerance.',
                  'Quadratic midside interpolation nodes are distinguished from tetrahedron corner layers.',
                  'Tangential edge resolution, constitutive error and output convergence require independent evidence.']}
    return result,retained_arrays


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh',required=True,type=Path)
    parser.add_argument('--scene',required=True,type=Path)
    parser.add_argument('--model-units',required=True,choices=['m','mm','um'])
    parser.add_argument('--frequency-hz',required=True,type=float)
    parser.add_argument('--conductivity-s-m',required=True,type=float)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();scene=json.loads(args.scene.read_text())
    result,arrays=inspect_copper_mesh(args.mesh,solids=scene['conductors'],model_units=args.model_units,
        frequency_hz=args.frequency_hz,conductivity_s_m=args.conductivity_s_m)
    array_path=args.output.with_suffix('.npz')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists() or array_path.exists():raise FileExistsError('Retained mesh replay output already exists')
    with array_path.open('xb') as stream:np.savez_compressed(stream,**arrays)
    result['raw_derived_arrays']=str(array_path.resolve())
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({'output':str(args.output),'tetrahedra':result['tetrahedra'],'faces':len(result['faces']),'qualified':False}))


if __name__=='__main__':main()
