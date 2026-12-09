"""Source-bound Academy access CAD/mesh preparation, not a Maxwell solver.

Original polygon prisms, all background strata and four same-material source
cuts are preserved. Finite-volume loads are unloaded, and are not declared
equivalent to the original openEMS lumped-port mode. No BN plane is inferred.
All blocking Gmsh calls require the caller's owned external watchdog.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from copy import deepcopy
import math
import numpy as np
from . import access_reference60 as reference

EPSILON_0=8.8541878188e-12
MU_0=1.25663706127e-6
COORDINATE_TOLERANCE_UM=1e-7
RELATIVE_GEOMETRY_TOLERANCE=1e-10


@dataclass(frozen=True)
class AccessMeshPolicy:
    max_inputs:int=4000
    max_entities:int=50000
    max_volumes:int=16000
    max_map_entries:int=250000
    max_boundary_references:int=1000000
    max_nodes:int=260000
    max_tetrahedra:int=1300000
    max_surface_triangles:int=600000
    max_lines:int=150000
    memory_budget_bytes:int=8*2**30
    output_budget_bytes:int=2**30

    def __post_init__(self):
        if type(self) is AccessMeshPolicy:
            expected=(4000,50000,16000,250000,1000000,260000,1300000,600000,150000,8*2**30,2**30)
        elif type(self) is AccessMesh80kPolicy:
            expected=(4000,80000,16000,250000,1000000,260000,1300000,600000,150000,8*2**30,5*2**28)
        else:raise ValueError('Only named closed access policies are admitted')
        if any(type(v) is not int or v!=e for v,e in zip(asdict(self).values(),expected)):
            raise ValueError('Only the fixed complete-access structural policy is admitted')


@dataclass(frozen=True)
class AccessMesh80kPolicy(AccessMeshPolicy):
    """Separate measured-CAD profile; the original50k policy is unchanged."""
    max_entities:int=80000
    output_budget_bytes:int=5*2**28


def policy_for_profile(name):
    if type(name) is not str:raise ValueError('Explicit closed access profile name required')
    if name=='access_structural_50k_v1':return AccessMeshPolicy()
    if name=='access_structural_80k_v1':return AccessMesh80kPolicy()
    raise ValueError('Unknown access structural profile')


def _policy(policy):
    if type(policy) not in (AccessMeshPolicy,AccessMesh80kPolicy):raise ValueError('Explicit complete-access policy required')
    policy.__post_init__();return policy


def _area(ring):
    return abs(math.fsum(a[0]*b[1]-a[1]*b[0] for a,b in zip(ring,ring[1:]+ring[:1])))/2


def _convex_ring(ring):
    if len(ring) not in (3,4) or any(len(v)!=2 or not all(math.isfinite(x) for x in v) for v in ring):
        raise ValueError('Original finite triangular/quadrilateral footprint required')
    if len({tuple(v) for v in ring})!=len(ring):raise ValueError('Repeated footprint vertex')
    signs=[]
    for i in range(len(ring)):
        a,b,c=(ring[(i+j)%len(ring)] for j in range(3))
        signs.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
    if all(v>0 for v in signs):return ring
    if all(v<0 for v in signs):return list(reversed(ring))
    raise ValueError('Nonconvex source footprint requires a separately implemented exact path')


def compile_inputs(descriptor, originals, *, policy, checkpoint=None):
    """Recompile every original input and preserve all2727 volume contributors."""
    p=_policy(policy)
    reference.validate_access_reference(descriptor,originals,memory_budget_bytes=2**30,checkpoint=checkpoint)
    stack=descriptor['stack'];roster=descriptor['passive_polygon_roster'];xy=[v for item in roster for v in item['vertices_nm']]
    x0=min(v[0] for v in xy)/1000-20;y0=min(v[1] for v in xy)/1000-20
    x1=max(v[0] for v in xy)/1000+20;y1=max(v[1] for v in xy)/1000+20
    entries=[];z=-stack['native_z_offset_um']
    for d in reversed(stack['dielectrics']):
        end=z+d['thickness_um'];entries.append(dict(id='background:'+d['name'],kind='background',
            ring_um=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],zmin_um=z,zmax_um=end,
            material=d['material'],coefficients=deepcopy(stack['materials'][d['material']])))
        z=end
    domain=[x0,y0,-stack['native_z_offset_um'],x1,y1,z]
    for index,item in enumerate(roster):
        if checkpoint:checkpoint()
        if item['layer'] in (201,202,203,204):continue
        layers=[v for v in stack['layers'].values() if v['Layer']==item['layer']]
        if item['datatype']!=0 or len(layers)!=1:raise ValueError('Every original physical polygon needs its unique source material extrusion')
        layer=layers[0];ring=_convex_ring([[x/1000,y/1000] for x,y in item['vertices_nm']])
        entries.append(dict(id='primitive:'+str(index),kind='conductor',primitive_index=index,layer=layer['Name'],
            ring_um=ring,zmin_um=layer['Zmin'],zmax_um=layer['Zmax'],material=layer['Material'],
            coefficients=deepcopy(stack['materials'][layer['Material']])))
    for port in descriptor['ports']:
        x,y,z,X,Y,Z=port['bounds_um'];entries.append(dict(id='source:P'+str(port['portnumber']),kind='source',
            portnumber=port['portnumber'],ring_um=[[x,y],[X,y],[X,Y],[x,Y]],zmin_um=z,zmax_um=Z,
            material='SiO2',coefficients=deepcopy(stack['materials']['SiO2'])))
    if len(entries)!=2727 or len(entries)>p.max_inputs:raise ValueError('All2718physical+5background+4source volume inputs required')
    for entry in entries:
        entry['volume_um3']=_area(entry['ring_um'])*(entry['zmax_um']-entry['zmin_um'])
        if not math.isfinite(entry['volume_um3']) or entry['volume_um3']<=0:raise ValueError('Original finite positive prism required')
    return dict(schema='rfic60.academy-access-mesh-inputs.v1',units='um',policy=asdict(p),domain_bounds_um=domain,
        ordered_inputs=entries,ports=deepcopy(descriptor['ports']),original_boundary_labels=descriptor['original_source_settings']['Boundaries'],
        source_mode='unloaded_real_uniform_volume_current',physical_qualification=False,BN_reference_identified=False)


def _close(actual,expected,name):
    if not math.isfinite(actual) or not math.isfinite(expected) or expected<=0:raise ValueError('Finite positive '+name)
    error=abs(actual-expected)/expected
    if error>RELATIVE_GEOMETRY_TOLERANCE:raise ValueError(name+' original relative geometry gate failed: '+str(error))
    return error


def _inside(points,entry):
    xyz=np.asarray(points,dtype=np.float64)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise ValueError('Finite boundary/cell coordinates required')
    tol=COORDINATE_TOLERANCE_UM
    inside=(xyz[:,2]>=entry['zmin_um']-tol)&(xyz[:,2]<=entry['zmax_um']+tol)
    ring=entry['ring_um']
    for a,b in zip(ring,ring[1:]+ring[:1]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        inside&=(dx*(xyz[:,1]-a[1])-dy*(xyz[:,0]-a[0])>=-tol*math.hypot(dx,dy))
    return inside


def validate_cad(inputs,raw,*,policy,checkpoint=None):
    """Independent native contributor/position/material and finite-endpoint checks."""
    p=_policy(policy);entries=inputs['ordered_inputs']
    if len(entries)>p.max_inputs or len(raw['input_maps'])!=len(entries) or raw['entity_count']>p.max_entities:
        raise ValueError('Complete prospectively bounded original CAD map required')
    if sum(len(raw[k]) for k in ('points','curves','surfaces','volumes'))!=raw['entity_count']:
        raise ValueError('Complete cumulative native entity roster required')
    if any(type(r['tag']) is not int or r['tag']<=0 for key in ('points','curves','surfaces','volumes') for r in raw[key]):
        raise ValueError('Positive native integer entity identities required')
    volumes={int(v['tag']):v for v in raw['volumes']};surfaces={int(s['tag']):s for s in raw['surfaces']}
    points={int(v['tag']):v['xyz_um'] for v in raw['points']};curves={int(v['tag']):v for v in raw['curves']}
    if (len(volumes)!=len(raw['volumes']) or len(surfaces)!=len(raw['surfaces']) or len(points)!=len(raw['points'])
            or len(curves)!=len(raw['curves']) or len(volumes)>p.max_volumes):raise ValueError('Unique complete native geometry required')
    if sum(len(m) for m in raw['input_maps'])>p.max_map_entries:raise MemoryError('Native input map cap')
    references=sum(len(c['points']) for c in curves.values())+sum(len(s['curves']) for s in surfaces.values())+sum(len(v['surfaces']) for v in volumes.values())
    if references>p.max_boundary_references or raw.get('boundary_reference_count')!=references:
        raise ValueError('Exact bounded native boundary-reference roster required')
    owners={tag:[] for tag in volumes};surface_points={};surface_owners={tag:[] for tag in surfaces}
    for c in curves.values():
        if c['type']!='Line' or len(c['points'])!=2 or any(tag not in points for tag in c['points']):
            raise ValueError('Complete native straight boundary curve required')
    for tag,s in surfaces.items():
        if checkpoint:checkpoint()
        if s['type']!='Plane' or not s['curves'] or any(c not in curves for c in s['curves']):raise ValueError('Complete planar native boundary required')
        surface_points[tag]=sorted({v for c in s['curves'] for v in curves[c]['points']})
        if not math.isfinite(s['area_um2']) or s['area_um2']<=0:raise ValueError('Positive native surface area required')
    checks=[]
    for index,(entry,mapping) in enumerate(zip(entries,raw['input_maps'])):
        if checkpoint:checkpoint()
        tags=[]
        for dim,tag in mapping:
            if type(dim) is not int or type(tag) is not int or dim!=3 or tag not in volumes or tag in tags:raise ValueError('Unique existing volume per original contributor map required')
            tags.append(tag);owners[tag].append(index)
        if not tags:raise ValueError('Original finite input has no native fragment')
        checks.append(dict(id=entry['id'],relative_volume_error=_close(math.fsum(volumes[t]['mass_um3'] for t in tags),entry['volume_um3'],entry['id'])))
    regions=[]
    for tag,v in volumes.items():
        if checkpoint:checkpoint()
        if not v['surfaces'] or any(s not in surfaces for s in v['surfaces']):raise ValueError('Complete native volume boundary required')
        if not math.isfinite(v['mass_um3']) or v['mass_um3']<=0:raise ValueError('Positive native fragment volume required')
        for s in v['surfaces']:surface_owners[s].append(tag)
        selected=[entries[i] for i in owners[tag]];background=[e for e in selected if e['kind']=='background']
        physical=[e for e in selected if e['kind']=='conductor'];sources=[e for e in selected if e['kind']=='source']
        if len(background)!=1:raise ValueError('Every native fragment must have one original background owner')
        material_names={e['material'] for e in physical}
        if len(material_names)>1:raise ValueError('Distinct conductor materials overlap; no priority invention')
        if sources and physical:raise ValueError('Source volume penetrates original conductor')
        if len(sources)>1:raise ValueError('Distinct original source-prism interiors overlap')
        material=(physical or background)[0]
        if sources and material['material']!='SiO2':raise ValueError('Original source volume changed from SiO2')
        vertices=[points[t] for t in sorted({v for s in v['surfaces'] for v in surface_points[s]})]
        for entry in selected:
            if not _inside(vertices,entry).all():raise ValueError('Native fragment boundary moved outside original contributor '+entry['id'])
        regions.append(dict(tag=tag,material=material['material'],coefficients=material['coefficients'],
            original_input_indices=owners[tag],source_ports=[e['portnumber'] for e in sources],
            native_volume_um3=v['mass_um3']))
    if any(not 1<=len(v)<=2 for v in surface_owners.values()):raise ValueError('Native surface has missing or nonmanifold volume ownership')
    domain=inputs['domain_bounds_um'];domain_volume=math.prod(domain[i+3]-domain[i] for i in range(3))
    for tag,owners_of_surface in surface_owners.items():
        if len(owners_of_surface)==1:
            xyz=np.asarray([points[v] for v in surface_points[tag]])
            if not any(np.all(abs(xyz[:,axis]-domain[axis+3*side])<=COORDINATE_TOLERANCE_UM)
                       for axis in range(3) for side in (0,1)):
                raise ValueError('One-sided native surface inside complete original domain')
    total_error=_close(math.fsum(v['mass_um3'] for v in volumes.values()),domain_volume,'Complete original domain')
    region={r['tag']:r for r in regions};endpoints=[]
    for port in inputs['ports']:
        direction=port['direction_vector'];axis=next(i for i,x in enumerate(direction) if x);b=port['bounds_um']
        for side in (0,1):
            coordinate=b[axis+3*side];selected=[];contact_primitives=set()
            for tag,s in surfaces.items():
                if not any(port['portnumber'] in region[v]['source_ports'] for v in surface_owners[tag]):continue
                xyz=np.asarray([points[v] for v in surface_points[tag]])
                if np.max(abs(xyz[:,axis]-coordinate))>COORDINATE_TOLERANCE_UM:continue
                if len(surface_owners[tag])!=2:raise ValueError('Finite source endpoint must retain both volume sides')
                if not any(region[v]['coefficients']['Conductivity']>0 for v in surface_owners[tag]):
                    raise ValueError('Finite source endpoint lost its original conducting contact')
                selected.append(tag)
                contact_primitives.update(entries[i]['primitive_index'] for v in surface_owners[tag]
                    for i in region[v]['original_input_indices'] if entries[i]['kind']=='conductor')
            error=_close(math.fsum(surfaces[t]['area_um2'] for t in selected),port['transverse_area_um2'],'Finite port endpoint')
            suffix='xyz'[axis]+('min' if side==0 else 'max')
            original=next(e for e in port['endpoint_geometry'] if e['physical_patch_id'].endswith(':'+suffix))
            if contact_primitives!=set(original['primitive_indices']):raise ValueError('Original finite endpoint primitive ownership changed')
            endpoints.append(dict(portnumber=port['portnumber'],axis=axis,side=side,
                role='positive' if (side==1)==(direction[axis]>0) else 'negative',
                surface_tags=selected,relative_area_error=error,original_primitive_indices=sorted(contact_primitives)))
    return dict(regions=regions,original_input_checks=checks,endpoint_patches=endpoints,
        complete_domain_relative_volume_error=total_error,entity_count=raw['entity_count'],
        source_volume_count=4,physical_qualification=False,native_maxwell_executed=False)


def build_cad(gmsh,inputs,*,policy,checkpoint,event,retain_raw):
    p=_policy(policy);occ=gmsh.model.occ;entities=[]
    for e in inputs['ordered_inputs']:
        checkpoint();ring=e['ring_um'];height=e['zmax_um']-e['zmin_um']
        vertices=[occ.addPoint(x,y,e['zmin_um']) for x,y in ring]
        lines=[occ.addLine(vertices[i],vertices[(i+1)%len(vertices)]) for i in range(len(vertices))]
        face=occ.addPlaneSurface([occ.addCurveLoop(lines)])
        result=occ.extrude([(2,face)],0,0,height);tags=[int(t) for d,t in result if d==3]
        if len(tags)!=1:raise ValueError('Original polygon extrusion must yield one volume')
        entities.append((3,tags[0]))
    event('fragment_enter',dict(input_volumes=len(entities)))
    output,maps=occ.fragment(entities[:5],entities[5:],removeObject=True,removeTool=True)
    event('fragment_return',dict(output_count=len(output),map_count=len(maps)))
    checkpoint();occ.synchronize();all_entities=gmsh.model.getEntities()
    map_entries=sum(len(m) for m in maps)
    event('fragment_synchronized_counts',dict(cumulative_entity_count=len(all_entities),
        entities_by_dimension={str(d):sum(dim==d for dim,tag in all_entities) for d in range(4)},
        input_map_entries=map_entries,maximum_entities=p.max_entities,maximum_map_entries=p.max_map_entries))
    if len(all_entities)>p.max_entities or map_entries>p.max_map_entries:
        raise MemoryError('Prospective CAD entity/map ceiling: '+str(len(all_entities))+' entities, '+str(map_entries)+' map entries')
    raw=dict(entity_count=len(all_entities),input_maps=[[[int(d),int(t)] for d,t in m] for m in maps],
        fragment_output=[[int(d),int(t)] for d,t in output],points=[],curves=[],surfaces=[],volumes=[])
    event('native_boundary_readback_enter',dict(entities=len(all_entities)))
    references=0
    for index,(dim,tag) in enumerate(all_entities):
        if index and (index==1024 or index%8192==0):
            event('native_boundary_readback_progress',dict(completed_entities=index,total_entities=len(all_entities)))
        checkpoint();tag=int(tag)
        if dim==0:raw['points'].append(dict(tag=tag,xyz_um=[float(x) for x in gmsh.model.getValue(0,tag,[])]));continue
        boundary=gmsh.model.getBoundary([(dim,tag)],combined=False,oriented=False,recursive=False)
        if any(d!=dim-1 for d,t in boundary):raise ValueError('Native boundary dimension changed')
        references+=len(boundary)
        if references>p.max_boundary_references:raise MemoryError('Complete CAD boundary-reference cap')
        tags=[int(t) for d,t in boundary]
        if dim==1:raw['curves'].append(dict(tag=tag,type=gmsh.model.getType(dim,tag),points=tags))
        elif dim==2:raw['surfaces'].append(dict(tag=tag,type=gmsh.model.getType(dim,tag),curves=tags,area_um2=float(occ.getMass(dim,tag))))
        elif dim==3:raw['volumes'].append(dict(tag=tag,surfaces=tags,mass_um3=float(occ.getMass(dim,tag)),padded_bounds_um=list(map(float,gmsh.model.getBoundingBox(dim,tag)))))
        else:raise ValueError('Unexpected CAD dimension')
    raw['boundary_reference_count']=references;retain_raw(raw)
    event('native_boundary_readback_retained',dict(entities=len(all_entities),boundary_references=references))
    event('cad_validation_enter',{})
    validation=validate_cad(inputs,raw,policy=p,checkpoint=checkpoint)
    event('cad_validation_passed',dict(entities=len(all_entities),volumes=len(raw['volumes']),surfaces=len(raw['surfaces'])))
    return raw,validation


def apply_sizing(gmsh,inputs,raw,validation,*,policy):
    _policy(policy)
    options={'Mesh.ElementOrder':1,'Mesh.Algorithm3D':1,'Mesh.MeshSizeFromPoints':1,
        'Mesh.MeshSizeFromCurvature':0,'Mesh.MeshSizeExtendFromBoundary':1,
        'Mesh.MeshSizeMin':.25,'Mesh.MeshSizeMax':8.,'Mesh.MeshSizeFactor':1.}
    for name,value in options.items():
        gmsh.option.setNumber(name,value)
        if gmsh.option.getNumber(name)!=value:raise ValueError('Native sizing option readback changed')
    # Classify original fragment boundary points; min precedence retains the
    # same point when it belongs to multiple finite materials/source volumes.
    curves={c['tag']:c['points'] for c in raw['curves']};surfaces={s['tag']:s['curves'] for s in raw['surfaces']}
    volumes={v['tag']:v['surfaces'] for v in raw['volumes']};sizes={v['tag']:8. for v in raw['points']}
    for r in validation['regions']:
        metal=any(inputs['ordered_inputs'][i]['kind']=='conductor' for i in r['original_input_indices'])
        h=.25 if r['source_ports'] else (.8 if metal else 8.)
        for v in {v for s in volumes[r['tag']] for c in surfaces[s] for v in curves[c]}:sizes[v]=min(sizes[v],h)
    for h in (.25,.8,8.):gmsh.model.mesh.setSize([(0,v) for v,s in sizes.items() if s==h],h)
    fields=[]
    for port in inputs['ports']:
        f=gmsh.model.mesh.field.add('Box');b=port['bounds_um']
        for name,value in dict(VIn=.25,VOut=8.,XMin=b[0],XMax=b[3],YMin=b[1],YMax=b[4],ZMin=b[2],ZMax=b[5],Thickness=0.).items():
            gmsh.model.mesh.field.setNumber(f,name,value)
        fields.append(f)
    field=gmsh.model.mesh.field.add('Min');gmsh.model.mesh.field.setNumbers(field,'FieldsList',fields);gmsh.model.mesh.field.setAsBackgroundMesh(field)
    return dict(options=options,point_count_by_size={str(h):sum(v==h for v in sizes.values()) for h in (.25,.8,8.)},
        source_box_count=4,geometry_changed=False,RF_resolution_qualified=False)


def capture_reservations(*,policy):
    """Explicit storage upper bounds, not estimates of actual mesh counts.

    The original count caps bound each early native file independently. The
    cumulative reservation includes all3 files, exact node sidecars, final raw
    and derived arrays and100MiB source/CAD/log/receipt reserve. The latter
    reserves50MiB for50000 bounded metadata entities,12MiB for1000000 integer
    boundary references,6MiB for250000 map entries,16MiB for native logs and
    16MiB for original inputs, source, reports and receipts. Actual serialized
    metadata is admitted before writing; exceeding a subreserve refuses. The
    separately named80k policy increases only entity metadata to80MiB and the
    cumulative retained cap to1.25GiB. Mesh geometry/count defaults stay fixed.
    """
    p=_policy(policy);result={};total=0
    # Preserve the old exact100MiB reserve. The separately named80k profile
    # reserves80MiB entity metadata plus the same50MiB other metadata.
    metadata=(100 if type(p) is AccessMeshPolicy else 130)*2**20
    for dim,nodes in ((1,150000),(2,p.max_nodes),(3,p.max_nodes)):
        elements=p.max_entities+p.max_lines+(p.max_surface_triangles if dim>=2 else 0)+(p.max_tetrahedra if dim==3 else 0)
        ascii_bytes=128*nodes+128*elements+1024*p.max_entities+2**20
        sidecar=32*nodes+8192;result[dim]=dict(max_nodes=nodes,max_elements=elements,max_entities=p.max_entities,
            max_bytes=ascii_bytes,node_sidecar_bytes=sidecar)
        total+=ascii_bytes+sidecar
    arrays=64*p.max_nodes+100*p.max_tetrahedra+72*p.max_surface_triangles+64*2**20
    total+=arrays+metadata
    if total>p.output_budget_bytes:raise MemoryError('All-stage capture reservation exceeds fixed retained budget')
    return dict(phases=result,final_arrays_reservation_bytes=arrays,source_metadata_reserve_bytes=metadata,
        cumulative_reserved_bytes=total,retained_cap_bytes=p.output_budget_bytes,
        interpretation='Worst permitted bytes, not a forecast of actual mesh size')


def arrays_from_capture(parsed,*,policy):
    p=_policy(policy);tags=parsed['node_tags'];nodes=parsed['nodes_um'];elements=parsed['elements']
    if len(tags)>p.max_nodes:raise MemoryError('Original native node count cap')
    rows3=elements[elements[:,1]==3];rows2=elements[elements[:,1]==2]
    if len(rows3)>p.max_tetrahedra or len(rows2)>p.max_surface_triangles:raise MemoryError('Original mesh count cap')
    order=np.argsort(tags);sorted_tags=tags[order]
    def lookup(values):
        at=np.searchsorted(sorted_tags,values)
        if np.any(at>=len(tags)) or not np.array_equal(sorted_tags[at],values):raise ValueError('Original element/node identity mismatch')
        return order[at].astype(np.int64)
    return dict(nodes_um=nodes.copy(),node_tags=tags.copy(),tetrahedra=lookup(rows3[:,4:8]),
        tetrahedron_tags=rows3[:,0].copy(),cell_cad_volume_tags=rows3[:,2].copy(),
        surface_triangles=lookup(rows2[:,4:7]),surface_triangle_tags=rows2[:,0].copy(),surface_cad_tags=rows2[:,2].copy())


def _face_keys(a):
    return np.ascontiguousarray(a,dtype=np.int64).view(np.dtype([('a','<i8'),('b','<i8'),('c','<i8')])).ravel()


def _oriented_face_bank(tets):
    """Positive-tet traces must cancel, not merely share three node labels."""
    original=tets[:,((0,1,2),(0,1,3),(0,2,3),(1,2,3))].reshape(-1,3)
    odd=(original[:,0]>original[:,1]).astype(np.int8)
    odd+=(original[:,0]>original[:,2]);odd+=(original[:,1]>original[:,2])
    signs=(1-2*(odd%2))*np.tile(np.array([-1,1,-1,1],np.int8),len(tets))
    rawfaces=np.sort(original,axis=1);keys=_face_keys(rawfaces);order=np.argsort(keys);ordered=keys[order]
    starts=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1];counts=np.diff(np.r_[starts,len(order)])
    if np.any(counts>2):raise ValueError('Nonmanifold original tetrahedron faces')
    paired=counts==2
    if np.any(signs[order[starts[paired]]]+signs[order[starts[paired]+1]]!=0):
        raise ValueError('Folded shared face: positive cells have the same oriented trace')
    return rawfaces,order,starts,counts


def validate_mesh(arrays,inputs,raw,validation,*,policy,checkpoint=None):
    """Original all-region, all-face, positive-cell and finite-prism readback.

    No RF resolution or unrestricted geometric intersection proof follows from
    these structural/ownership checks. Full source-cell maps are retained for
    separately admitted enriched assembly; the tiny64-cell API is not widened.
    """
    p=_policy(policy);nodes=arrays['nodes_um'];tets=arrays['tetrahedra'];tri=arrays['surface_triangles']
    nn,nt,ns=len(nodes),len(tets),len(tri)
    if not 4<=nn<=p.max_nodes or not 1<=nt<=p.max_tetrahedra or not 1<=ns<=p.max_surface_triangles:
        raise MemoryError('Complete mesh count outside fixed access policy')
    estimate=512*2**20+nn*512+nt*2400+ns*512
    if estimate>p.memory_budget_bytes:raise MemoryError('Prospective complete mesh readback workspace exceeds cap')
    expected={'nodes_um':(np.float64,(nn,3)),'node_tags':(np.int64,(nn,)),
        'tetrahedra':(np.int64,(nt,4)),'tetrahedron_tags':(np.int64,(nt,)),
        'cell_cad_volume_tags':(np.int64,(nt,)),'surface_triangles':(np.int64,(ns,3)),
        'surface_triangle_tags':(np.int64,(ns,)),'surface_cad_tags':(np.int64,(ns,))}
    if set(arrays)!=set(expected):raise ValueError('Complete original array roster required')
    for key,(dtype,shape) in expected.items():
        value=arrays[key]
        if not isinstance(value,np.ndarray) or value.dtype!=dtype or value.shape!=shape or not np.isfinite(value).all():
            raise ValueError('Original finite array representation required: '+key)
    if np.any(tets<0) or np.any(tets>=nn) or np.any(tri<0) or np.any(tri>=nn):raise ValueError('Native connectivity out of range')
    if len(np.unique(nodes,axis=0))!=nn or len(np.unique(arrays['node_tags']))!=nn:raise ValueError('Duplicate native geometry nodes/tags')
    for key in ('node_tags','tetrahedron_tags','surface_triangle_tags'):
        if np.any(arrays[key]<=0) or len(np.unique(arrays[key]))!=len(arrays[key]):raise ValueError('Unique positive original mesh identities required')
    if checkpoint:checkpoint()
    volumes=np.empty(nt);quality=math.inf
    for begin in range(0,nt,8192):
        if checkpoint:checkpoint()
        points=nodes[tets[begin:begin+8192]];J=points[:,1:]-points[:,:1]
        determinant=np.einsum('ij,ij->i',J[:,0],np.cross(J[:,1],J[:,2]))
        diameter=np.sqrt(np.max(np.sum((points[:,:,None]-points[:,None,:])**2,axis=3),axis=(1,2)))
        q=determinant/diameter**3
        if not np.isfinite(q).all() or np.any(q<=1e-14):raise ValueError('Original positive determinant/quality gate failed')
        volumes[begin:begin+8192]=determinant/6;quality=min(quality,float(np.min(q)))
    region={r['tag']:r for r in validation['regions']};tags=arrays['cell_cad_volume_tags']
    if set(np.unique(tags))!=set(region):raise ValueError('Complete material-region tetrahedron roster required')
    ordered=np.argsort(tags,kind='stable');sorted_tags=tags[ordered];cuts=np.r_[0,np.flatnonzero(np.diff(sorted_tags))+1,nt]
    epsilon=np.empty(nt);mu=np.full(nt,MU_0);sigma=np.empty(nt);codes=np.empty(nt,np.int32);checks=[];source_cells={i:[] for i in (1,2,3,4)}
    for code,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        if checkpoint:checkpoint()
        ids=ordered[lo:hi];r=region[int(sorted_tags[lo])];error=_close(math.fsum(volumes[ids].tolist()),r['native_volume_um3'],'Original native volume mesh')
        for begin in range(0,len(ids),8192):
            if checkpoint:checkpoint()
            points=nodes[tets[ids[begin:begin+8192]]].reshape(-1,3)
            for index in r['original_input_indices']:
                if not _inside(points,inputs['ordered_inputs'][index]).all():raise ValueError('Mesh cell left its original material contributor')
        coefficients=r['coefficients']
        if (any(type(coefficients[k]) not in (int,float) or not math.isfinite(coefficients[k]) for k in ('Permittivity','Conductivity','DielectricLossTangent'))
                or coefficients['Permittivity']<=0 or coefficients['Conductivity']<0):raise ValueError('Finite physical material coefficients required')
        epsilon[ids]=EPSILON_0*coefficients['Permittivity'];sigma[ids]=coefficients['Conductivity'];codes[ids]=code
        if coefficients['DielectricLossTangent']!=0:raise ValueError('Nonzero loss tangent needs explicit frequency-dependent coefficient path')
        for port in r['source_ports']:source_cells[port].extend(ids.tolist())
        checks.append(dict(tag=r['tag'],cell_count=len(ids),relative_volume_error=error,material=r['material']))
    # All tetrahedral faces: adjacent owner consistency is checked against the
    # original CAD surface inventory, not inferred from a region label alone.
    rawfaces,order,starts,counts=_oriented_face_bank(tets)
    unique=rawfaces[order[starts]];owner0=(order[starts]//4).astype(np.int64);owner1=np.full(len(starts),-1,np.int64)
    paired=counts==2;owner1[paired]=order[starts[paired]+1]//4;uk=_face_keys(unique)
    st=np.sort(tri,axis=1);sk=_face_keys(st);at=np.searchsorted(uk,sk)
    if np.any(at>=len(uk)) or not np.array_equal(uk[at],sk) or len(np.unique(sk))!=ns:
        raise ValueError('CAD mesh surface is missing, duplicated or not a complete tetrahedral face')
    if checkpoint:checkpoint()
    native_surface={s['tag']:s for s in raw['surfaces']};native_owners={tag:set() for tag in native_surface}
    for v in raw['volumes']:
        for tag in v['surfaces']:native_owners[tag].add(v['tag'])
    tri_tags=arrays['surface_cad_tags']
    if set(np.unique(tri_tags))!=set(native_surface):raise ValueError('Every native CAD surface must survive meshing')
    xyz=nodes[tri];areas=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
    if np.any(areas<=0) or not np.isfinite(areas).all():raise ValueError('Positive original surface triangles required')
    surface_checks=[];groups=np.argsort(tri_tags,kind='stable');cuts=np.r_[0,np.flatnonzero(np.diff(tri_tags[groups]))+1,ns]
    for lo,hi in zip(cuts,cuts[1:]):
        if checkpoint:checkpoint()
        ids=groups[lo:hi];tag=int(tri_tags[ids[0]]);wanted=sorted(native_owners[tag]);positions=at[ids]
        first=tags[owner0[positions]];second=np.where(owner1[positions]>=0,tags[np.maximum(owner1[positions],0)],-1)
        if len(wanted)==1:
            if np.any(first!=wanted[0]) or np.any(second!=-1):raise ValueError('Original exterior triangle owner changed')
        elif not np.all((np.minimum(first,second)==wanted[0])&(np.maximum(first,second)==wanted[1])):
            raise ValueError('Original two-sided material/source interface changed')
        surface_checks.append(dict(tag=tag,triangles=len(ids),relative_area_error=_close(math.fsum(areas[ids].tolist()),native_surface[tag]['area_um2'],'Native surface mesh')))
    # Every material-volume interface and exterior face must be an original
    # native surface; no unpaired internal gap or hidden region jump is allowed.
    is_cad=np.zeros(len(unique),bool);is_cad[at]=True
    changed=~paired
    changed[paired]=tags[owner0[paired]]!=tags[owner1[paired]]
    if np.any(changed & ~is_cad):raise ValueError('Unbound exterior or material discontinuity')
    box=inputs['domain_bounds_um'];outside=unique[~paired];exterior_checks=[]
    classification=np.zeros(len(outside),np.int8)
    for axis in range(3):
        for side in (0,1):
            mask=np.all(abs(nodes[outside][:,:,axis]-box[axis+3*side])<=COORDINATE_TOLERANCE_UM,axis=1)
            classification+=mask;points=nodes[outside[mask]]
            actual=math.fsum((np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)/2).tolist())
            expected_area=math.prod(box[j+3]-box[j] for j in range(3) if j!=axis)
            exterior_checks.append(dict(axis=axis,side=side,relative_area_error=_close(actual,expected_area,'Original exterior face')))
    if np.any(classification!=1):raise ValueError('Unpaired face is not on the complete original exterior')
    outputs=dict(nodes_m=nodes*1e-6,epsilon_F_m=epsilon,mu_H_m=mu,conductivity_S_m=sigma,cell_region_codes=codes,
        outer_triangles=outside,outer_owner_cells=owner0[~paired])
    for port,ids in source_cells.items():
        if not ids:raise ValueError('Complete source-prism cells missing')
        outputs['P'+str(port)+'_cells']=np.asarray(sorted(ids),np.int64)
    endpoints=[]
    for patch in validation['endpoint_patches']:
        mask=np.isin(tri_tags,patch['surface_tags']);name='P'+str(patch['portnumber'])+'_'+patch['role']
        outputs[name+'_triangles']=tri[mask];outputs[name+'_owners']=np.column_stack((owner0[at[mask]],owner1[at[mask]]))
        endpoints.append(dict(port=patch['portnumber'],role=patch['role'],triangle_count=int(np.sum(mask))))
    report=dict(counts=dict(nodes=nn,tetrahedra=nt,surface_triangles=ns,regions=len(region)),estimated_peak_bytes=estimate,
        minimum_determinant_over_diameter_cubed=quality,volume_checks=checks,surface_checks=surface_checks,
        exterior_checks=exterior_checks,endpoints=endpoints,source_cell_counts={str(k):len(v) for k,v in source_cells.items()},
        region_catalog=[dict(code=i,**region[int(tag)]) for i,tag in enumerate(sorted(region))],
        EPSILON_0_F_m=EPSILON_0,MU_0_H_m=MU_0,original_boundary_labels=inputs['original_boundary_labels'],
        structural_ownership_checks_passed=True,nonlocal_arbitrary_tet_intersection_proof=False,
        oriented_internal_face_cancellation_verified=True,
        maxwell_execution=False,BN_reference_identified=False,physical_qualification=False)
    return outputs,report
