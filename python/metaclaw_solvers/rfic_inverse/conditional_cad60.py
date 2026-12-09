"""Bounded, source-bound S1 CAD fragmentation; no mesh, field or solver API.

The caller owns Gmsh initialization and an external process watchdog. OCC calls
are blocking; Python checkpoints do not replace that containment. Coordinates
are micrometres, including the unchanged radiation domain. Contributor maps
retain all original primitives even when a primitive is fully contained.
"""
from __future__ import annotations

from copy import deepcopy
import math

from .conditional_interface60 import _admit_tree, _exact, _real, _volume
from .conditional_material_contacts60 import ROUTING_MEMBERS, validate_contact_contract

SCHEMA = 'metahz.rfic60-conditional-cad-fragments/1'
DEFAULT_LIMITS = dict(max_entities=12000, max_volumes=2048, max_surfaces=8192,
                      max_map_entries=32768, max_vertices_per_surface=256,
                      relative_geometry_tolerance=1e-10, coordinate_tolerance_um=1e-7,
                      memory_budget_bytes=256*2**20)
ROUTING_PROFILE = 'routing_distributed_access_cad_v1'
_ROUTING_LIMITS = dict(DEFAULT_LIMITS, max_entities=60000, max_volumes=8192,
    max_surfaces=40000, max_map_entries=131072, max_vertices_per_surface=60000,
    memory_budget_bytes=2**30,
    profile=ROUTING_PROFILE)


def limits_for_member(member):
    """Named native ceilings, not a prediction of post-fragment counts."""
    from .conditional_interface60 import MEMBER
    from .family60 import FAMILY_MEMBER
    if member in ROUTING_MEMBERS:
        return dict(_ROUTING_LIMITS)
    if member in (MEMBER, FAMILY_MEMBER):
        return dict(DEFAULT_LIMITS)
    raise ValueError('Unknown conditional CAD family')


def _limits(given):
    ceiling=DEFAULT_LIMITS
    if type(given) is dict and 'profile' in given:
        if given['profile']!=ROUTING_PROFILE:
            raise ValueError('Unknown explicit CAD profile')
        ceiling=_ROUTING_LIMITS
    result=dict(ceiling)
    if given is not None:
        if type(given) is not dict or set(given)!=set(result):
            raise ValueError('Complete explicit CAD limits required')
        result.update(given)
    for key in ('max_entities','max_volumes','max_surfaces','max_map_entries','max_vertices_per_surface','memory_budget_bytes'):
        if type(result[key]) is not int or not 0<result[key]<=ceiling[key]:
            raise ValueError('Positive CAD limit within source ceiling required')
    tol=_real(result['relative_geometry_tolerance'])
    if not 0<tol<=DEFAULT_LIMITS['relative_geometry_tolerance']:
        raise ValueError('CAD geometry tolerance cannot be loosened')
    coordinate=_real(result['coordinate_tolerance_um'])
    if not 0<coordinate<=DEFAULT_LIMITS['coordinate_tolerance_um']:
        raise ValueError('OCC coordinate tolerance cannot be loosened')
    return result


def _rectangle_area(points):
    if type(points) is not list or len(points)!=4 or any(type(p) is not list or len(p)!=3 for p in points):
        raise ValueError('Four exact finite 3D corners required')
    p=[[_real(x) for x in v] for v in points]
    a=[p[1][i]-p[0][i] for i in range(3)];b=[p[3][i]-p[0][i] for i in range(3)]
    cross=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    area=math.hypot(*cross)
    if not math.isfinite(area) or area<=0:raise ValueError('Positive finite rectangle area required')
    scale=max(math.hypot(*a),math.hypot(*b))
    if abs(math.fsum(x*y for x,y in zip(a,b)))>1e-12*area or any(
        abs(p[2][i]-(p[0][i]+a[i]+b[i]))>1e-12*scale for i in range(3)):
        raise ValueError('Rectangle perimeter and perpendicular sides required')
    return area


def routing_arrangement_admission(entries,limit):
    """Finite plane-arrangement bound coupled to the complete entity ceiling.

    A box contributes its six axis planes. Each finite rectangle contributes
    its face plane plus at most four planes supporting its perimeter edges.
    On one support plane, vertices lie at intersections of two other support
    planes. Duplicate/parallel planes only reduce this conservative bound.
    Every admitted native boundary edge/vertex also belongs to the global
    distinct entity bank. This is a resource bound, not a topology prediction.
    """
    coordinates=[set() for _ in range(3)];sheets=0
    for entry in entries:
        if entry['dimension']==3:
            for axis in range(3):
                coordinates[axis].update((_real(entry['bounds_um'][axis]),_real(entry['bounds_um'][axis+3])))
        elif entry['dimension']==2:
            _rectangle_area(entry['corners_um']);sheets+=1
        else:raise ValueError('Only original boxes and finite rectangles admitted')
    counts=[len(values) for values in coordinates]
    planes=sum(counts)+5*sheets
    vertices=(planes-1)*(planes-2)//2
    cap=min(vertices,limit['max_entities'])
    if limit['max_vertices_per_surface']>cap:
        raise MemoryError('Routing polygon allocation exceeds arrangement/global-entity bound')
    return dict(axis_coordinate_counts=counts,finite_rectangles=sheets,
        finite_rectangle_support_planes_upper_bound=5*sheets,total_support_planes_upper_bound=planes,
        single_plane_arrangement_vertices_upper_bound=vertices,
        global_native_entity_ceiling=limit['max_entities'],polygon_edge_vertex_ceiling=cap,
        actual_native_topology_predicted=False)


def compile_fragment_inputs(contract, descriptor, original_scene, *, limits=None, checkpoint=None, pdk_root=None):
    """Recompute every original input within its explicit family admission."""
    family_limits=limits_for_member(descriptor['member'])
    limit=_limits(family_limits if limits is None else limits)
    if limit.get('profile')!=family_limits.get('profile'):
        raise ValueError('CAD profile must match the reconstructed candidate family')
    validate_contact_contract(contract,descriptor,original_scene,
        memory_budget_bytes=limit['memory_budget_bytes'],checkpoint=checkpoint,pdk_root=pdk_root)
    entries=[dict(kind='domain',id='domain',dimension=3,bounds_um=deepcopy(contract['domain']['bounds_um']))]
    for p in contract['primitive_provenance']:
        entries.append(dict(kind='conductor',id=p['id'],dimension=3,bounds_um=deepcopy(p['bounds_um']),
            union_component_id=p['union_component_id'],material=deepcopy(p['material'])))
    for p in contract['background_primitives']:
        entries.append(dict(kind='background',id=p['id'],dimension=3,bounds_um=deepcopy(p['bounds_um']),material=deepcopy(p['material'])))
    for p in contract['cap_primitive_bindings']:
        entries.append(dict(kind='cap',id=p['cap_id'],dimension=2,corners_um=deepcopy(p['original_corners_um']),
            original_primitive_id=p['original_primitive_id'],union_component_id=p['union_component_id']))
    for p,s in zip(contract['source_bindings'],contract['sources']):
        entries.append(dict(kind='source',id=p['source_id'],dimension=2,
            corners_um=deepcopy(p['original_aperture_um']),negative_contact=s['negative_contact'],positive_contact=s['positive_contact'],
            integration_line_um=deepcopy(p['original_integration_line_um'])))
    expected=(938,896) if descriptor['member'] in ROUTING_MEMBERS else (301,259)
    if (len(entries),sum(p['dimension']==3 for p in entries))!=expected:
        raise ValueError('Complete original input roster for the named CAD family required')
    result=dict(schema='metahz.rfic60-conditional-cad-inputs/1',source_candidate_id=contract['source_candidate_id'],
        conditional_member=contract['conditional_member'],units='um',boundary=deepcopy(contract['domain']),
        ordered_inputs=entries,conductor_unions=deepcopy(contract['conductor_unions']),
        vacuum_material=deepcopy(contract['domain_vacuum_remainder']),limits=limit,
        physical_qualification=False,native_execution=False,meshing_executed=False)
    if descriptor['member'] in ROUTING_MEMBERS:
        result['polygon_admission']=routing_arrangement_admission(entries,limit)
    return result


def _tags(value, *, dim, ceiling):
    if type(value) is not list or len(value)>ceiling:
        raise ValueError('Bounded native entity map required')
    out=[]
    for pair in value:
        if (type(pair) is not list or len(pair)!=2 or type(pair[0]) is not int
                or type(pair[1]) is not int or pair[0]!=dim or pair[1]<=0):
            raise ValueError('Exact positive native entity dimension/tag required')
        out.append(pair[1])
    if len(set(out))!=len(out):raise ValueError('Repeated native entity in one map')
    return set(out)


def _close(actual,expected,tolerance,label):
    a=_real(actual);e=_real(expected)
    if a<=0 or e<=0 or abs(a-e)>tolerance*e:
        raise ValueError(f'{label} mass/area readback mismatch: {a!r} vs {e!r}')
    return abs(a-e)/e


def _coordinate_slack(values,limit):
    # OCC Precision::Confusion() is 1e-7 model units, here micrometres.
    # BRepBndLib can enlarge bounds by shape tolerances. Larger native tolerance
    # growth is a failure, not permission to tune this to returned geometry.
    return limit['coordinate_tolerance_um']+32*math.ulp(max(1.,*(abs(x) for x in values)))


def _inside_box(actual,expected,limit,label):
    slack=_coordinate_slack(actual+expected,limit)
    if any(actual[i]<expected[i]-slack or actual[i+3]>expected[i+3]+slack for i in range(3)):
        raise ValueError(f'Native fragment is outside original {label} geometry')


def _polygon_vertices(row,limit):
    if row['surface_type']!='Plane':raise ValueError('Native polyhedral faces must be planes')
    vertices=row['boundary_vertices'];curves=row['boundary_curves']
    if type(vertices) is not list or not 3<=len(vertices)<=limit['max_vertices_per_surface']:
        raise ValueError('Bounded complete planar boundary vertices required')
    by_tag={}
    for v in vertices:
        if type(v['tag']) is not int or v['tag']<=0 or v['tag'] in by_tag:raise ValueError('Unique boundary vertex tags required')
        xyz=v['xyz_um']
        if type(xyz) is not list or len(xyz)!=3:raise ValueError('Exact native 3D vertices required')
        by_tag[v['tag']]=[_real(x) for x in xyz]
    if type(curves) is not list or not 3<=len(curves)<=limit['max_vertices_per_surface']:
        raise ValueError('Bounded complete polygon boundary required')
    seen=set();degree={t:0 for t in by_tag}
    for curve in curves:
        if curve['type']!='Line' or type(curve['tag']) is not int or curve['tag']<=0 or curve['tag'] in seen:
            raise ValueError('Distinct native straight boundary curves required')
        seen.add(curve['tag']);ends=curve['vertex_tags']
        if type(ends) is not list or len(ends)!=2 or ends[0]==ends[1] or any(type(t) is not int or t not in by_tag for t in ends):
            raise ValueError('Line endpoints must bind complete retained native vertices')
        for t in ends:degree[t]+=1
    if any(d!=2 for d in degree.values()):raise ValueError('Closed planar polygon boundary required')
    return by_tag


def _surface_in_rectangle(row,points,limit):
    _rectangle_area(points)
    by_tag=_polygon_vertices(row,limit)
    a=[points[1][i]-points[0][i] for i in range(3)];b=[points[3][i]-points[0][i] for i in range(3)]
    la=math.hypot(*a);lb=math.hypot(*b);a=[x/la for x in a];b=[x/lb for x in b]
    n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    for xyz in by_tag.values():
        delta=[xyz[i]-points[0][i] for i in range(3)]
        u=math.fsum(x*y for x,y in zip(delta,a));v=math.fsum(x*y for x,y in zip(delta,b));normal=math.fsum(x*y for x,y in zip(delta,n))
        slack=_coordinate_slack(xyz+points[0],limit)
        if abs(normal)>slack or not -slack<=u<=la+slack or not -slack<=v<=lb+slack:
            raise ValueError('Native planar piece lies outside original signed rectangle/plane')


def _validate_maps(inputs, raw, *, checkpoint=None):
    """Pure native-map checks. Public entrypoints additionally bind source inputs."""
    limit=_limits(inputs['limits']);_admit_tree(raw,limit['memory_budget_bytes'])
    entries=inputs['ordered_inputs'];maps=raw['input_maps']
    if type(maps) is not list or len(maps)!=len(entries):raise ValueError('Complete ordered input maps required')
    if sum(len(m) for m in maps)>limit['max_map_entries']:raise MemoryError('Native map-entry cap')
    volume_rows=raw['volumes'];surface_rows=raw['surfaces']
    if len(volume_rows)>limit['max_volumes'] or len(surface_rows)>limit['max_surfaces']:
        raise MemoryError('Native volume/surface cap')
    if type(raw['entity_count']) is not int or not 0<raw['entity_count']<=limit['max_entities']:
        raise MemoryError('Native total entity cap')
    if raw['entity_count']<len(volume_rows)+len(surface_rows):raise ValueError('Entity count omits declared entities')
    volumes={};surfaces={}
    for rows,target in ((volume_rows,volumes),(surface_rows,surfaces)):
        if type(rows) is not list:raise ValueError('Native entity rows required')
        for row in rows:
            if checkpoint:checkpoint()
            tag=row['tag']
            if type(tag) is not int or tag<=0 or tag in target:raise ValueError('Unique native entity tags required')
            mass=_real(row['mass'])
            if mass<=0:raise ValueError('Positive native measure required')
            bounds=row['bounds_um']
            if type(bounds) is not list or len(bounds)!=6 or any(not math.isfinite(_real(x)) for x in bounds):
                raise ValueError('Finite native bounding box required')
            if any(bounds[i]>bounds[i+3] for i in range(3)):raise ValueError('Ordered bounding box required')
            target[tag]=row
    if not volumes or not surfaces:raise ValueError('Complete nonempty native topology required')
    mapped=[]
    for p,m in zip(entries,maps):
        tags=_tags(m,dim=p['dimension'],ceiling=limit['max_map_entries'])
        if not tags:raise ValueError(f"Missing native pieces for {p['id']}")
        if not tags.issubset(volumes if p['dimension']==3 else surfaces):raise ValueError('Map references absent native entity')
        mapped.append(tags)
    if entries[0]['kind']!='domain' or mapped[0]!=set(volumes):raise ValueError('Domain map must equal every native volume')
    adjacent={tag:[] for tag in surfaces};embedded={tag:[] for tag in surfaces};vertex_bounds={}
    for tag,row in volumes.items():
        boundary=row['boundary_surfaces']
        tags=_tags([[2,t] for t in boundary],dim=2,ceiling=limit['max_surfaces'])
        if not tags or not tags.issubset(surfaces):raise ValueError('Complete native volume boundary required')
        points=[]
        for s in tags:
            adjacent[s].append(tag);points.extend(_polygon_vertices(surfaces[s],limit).values())
        vertex_bounds[tag]=[min(p[i] for p in points) for i in range(3)]+[max(p[i] for p in points) for i in range(3)]
        _inside_box(vertex_bounds[tag],row['bounds_um'],limit,'native padded bounds')
        embedded_tags=_tags([[2,t] for t in row['embedded_surfaces']],dim=2,ceiling=limit['max_surfaces'])
        if not embedded_tags.issubset(surfaces) or embedded_tags.intersection(tags):
            raise ValueError('Native embedding must name non-boundary retained surfaces')
        for s in embedded_tags:embedded[s].append(tag)
    for p,tags in zip(entries,mapped):
        if p['dimension']==3:
            for tag in tags:_inside_box(vertex_bounds[tag],p['bounds_um'],limit,p['id'])
    if any((len(adjacent[t]) not in (1,2) or embedded[t]) if adjacent[t] else len(embedded[t])!=1 for t in surfaces):
        raise ValueError('Each native surface needs boundary owners or exactly one explicit embedding volume')
    primitive_maps={p['id']:tags for p,tags in zip(entries,mapped) if p['kind']=='conductor'}
    groups={g['id']:g for g in inputs['conductor_unions']}
    conductor_contrib={tag:[] for tag in volumes};background_contrib={tag:[] for tag in volumes}
    for p,tags in zip(entries,mapped):
        target=conductor_contrib if p['kind']=='conductor' else background_contrib if p['kind']=='background' else None
        if target is not None:
            for tag in tags:target[tag].append(p)
    assigned={};fragments=[]
    for tag in sorted(volumes):
        if checkpoint:checkpoint()
        conductors=conductor_contrib[tag];backgrounds=background_contrib[tag]
        if len(backgrounds)>1:raise ValueError('Overlapping source background contributors')
        if conductors:
            first=conductors[0];gid=first['union_component_id']
            if gid not in groups or any(p['union_component_id']!=gid or not _exact(p['material'],first['material']) for p in conductors):
                raise ValueError('Conflicting conductor contributor union/material')
            if any(p['id'] not in groups[gid]['primitive_ids'] for p in conductors):raise ValueError('Contributor not in original union roster')
            role='conductor';region=gid;material=first['material']
        elif backgrounds:
            role=backgrounds[0]['material']['role'];region=backgrounds[0]['id'];material=backgrounds[0]['material']
        else:role='vacuum';region='domain_vacuum';material=inputs['vacuum_material']
        assigned[tag]=(role,region)
        fragments.append(dict(tag=tag,region_id=region,material=deepcopy(material),
            original_conductor_ids=[p['id'] for p in conductors],background_contributor_ids=[p['id'] for p in backgrounds],
            background_replaced_once=bool(conductors and backgrounds),mass_um3=volumes[tag]['mass']))
    tol=limit['relative_geometry_tolerance'];checks=[]
    for p,tags in zip(entries,mapped):
        if p['dimension']!=3:continue
        actual=math.fsum(volumes[t]['mass'] for t in sorted(tags));expected=float(_volume(p['bounds_um']))
        checks.append(dict(kind=p['kind'],id=p['id'],actual_um3=actual,expected_um3=expected,
            relative_error=_close(actual,expected,tol,p['id'])))
    union_checks=[]
    for gid,g in groups.items():
        tags={t for i in g['primitive_ids'] for t in primitive_maps[i]}
        expected=math.fsum(float(_volume(b)) for b in g['disjoint_boxes_um'])
        actual=math.fsum(volumes[t]['mass'] for t in sorted(tags))
        union_checks.append(dict(id=gid,fragment_tags=sorted(tags),expected_um3=expected,actual_um3=actual,
            independent_disjoint_boxes=len(g['disjoint_boxes_um']),relative_error=_close(actual,expected,tol,gid)))
    faces=[]
    for p,tags in zip(entries,mapped):
        if p['dimension']!=2:continue
        area=math.fsum(surfaces[t]['mass'] for t in sorted(tags));expected=_rectangle_area(p['corners_um'])
        error=_close(area,expected,tol,p['id'])
        pieces=[]
        for tag in sorted(tags):
            _surface_in_rectangle(surfaces[tag],p['corners_um'],limit)
            owners=adjacent[tag];embedding=embedded[tag]
            if not owners and p['kind']=='source' and len(embedding)==1:
                owners=embedding
                if assigned[owners[0]][0]=='conductor':raise ValueError('Embedded source penetrates finite conductor')
                points=list(_polygon_vertices(surfaces[tag],limit).values())
                bounds=[min(v[i] for v in points) for i in range(3)]+[max(v[i] for v in points) for i in range(3)]
                _inside_box(bounds,vertex_bounds[owners[0]],limit,'explicit native embedding volume')
                # The source remains one sheet in one CAD volume; two-sided
                # tetrahedron owners must still be proved after actual meshing.
                pieces.append(dict(surface_tag=tag,volume_tags=list(owners),region_ids=[assigned[owners[0]][1]],
                    ownership_kind='single_native_embedding_volume',two_sided_mesh_owners_verified=False))
                continue
            if len(owners)!=2:raise ValueError('Every finite cap/source boundary piece must have two domain volume owners')
            metal=[t for t in owners if assigned[t][0]=='conductor']
            if p['kind']=='cap':
                if len(metal)!=1 or metal[0] not in primitive_maps[p['original_primitive_id']] or assigned[metal[0]][1]!=p['union_component_id']:
                    raise ValueError('Cap is internal, misplaced, or not on its named original primitive')
            elif metal:raise ValueError('Source sheet penetrates a finite conductor fragment')
            pieces.append(dict(surface_tag=tag,volume_tags=sorted(owners),region_ids=[assigned[t][1] for t in sorted(owners)],
                ownership_kind='two_native_boundary_volumes',two_sided_mesh_owners_verified=False))
        faces.append(dict(kind=p['kind'],id=p['id'],surface_tags=sorted(tags),pieces=pieces,
            actual_um2=area,expected_um2=expected,relative_error=error))
    return dict(fragments=fragments,original_volume_checks=checks,independent_union_checks=union_checks,finite_faces=faces,
        native_vertex_bounds=[dict(tag=t,bounds_um=vertex_bounds[t],padded_bbox_um=volumes[t]['bounds_um']) for t in sorted(volumes)],
        physical_containment_basis='Complete native planar/straight boundary vertices; native padded AABB diagnostic only',
        all_original_primitive_maps_retained=True,material_volume_counted_once=True,
        cad_map_checks_passed=True,mesh_geometry_verified=False,native_execution=False,
        physical_qualification=False,production_admission=False,continuum_source_lifting_verified=False)


def validate_fragment_readback(raw, contract, descriptor, original_scene, *, limits=None, checkpoint=None,pdk_root=None):
    inputs=compile_fragment_inputs(contract,descriptor,original_scene,limits=limits,checkpoint=checkpoint,pdk_root=pdk_root)
    return _validate_maps(inputs,raw,checkpoint=checkpoint)


def build_fragments(model, contract, descriptor, original_scene, *, limits=None, checkpoint=None,
                    event=None, retain_raw=None,pdk_root=None):
    """Create exact OCC inputs and one fragment operation, then validate readback.

    ``model`` is an already initialized, empty Gmsh model. No global options,
    mesh calls, files, imports or process ownership are managed here. The caller
    must externally limit the entire operation including this blocking call.
    """
    inputs=compile_fragment_inputs(contract,descriptor,original_scene,limits=limits,checkpoint=checkpoint,pdk_root=pdk_root)
    return _build_inputs(model,inputs,checkpoint=checkpoint,event=event,retain_raw=retain_raw)


def _routing_boundary_census(model,all_entities,maps,limit,*,checkpoint=None,event=None):
    # Retain all boundary counts before a per-face failure or detailed Python
    # allocation. The kernel arrays are bounded by the complete entity census.
    dimension_counts={str(d):sum(dim==d for dim,tag in all_entities) for d in range(4)}
    vtags=[int(t) for d,t in all_entities if d==3];stags=[int(t) for d,t in all_entities if d==2]
    edge_counts=[];edge_tag_bank={int(tag) for dim,tag in all_entities if dim==1}
    invalid_boundary_rosters=0
    for tag in sorted(stags):
        if checkpoint:checkpoint()
        curves=model.getBoundary([(2,tag)],combined=False,oriented=False,recursive=False)
        distinct={int(t) for dim,t in curves}
        invalid=any(dim!=1 or type(t) not in (int,) or t<=0 or t not in edge_tag_bank for dim,t in curves)
        invalid_boundary_rosters+=int(invalid or len(distinct)!=len(curves))
        edge_counts.append([tag,len(curves),len(distinct)])
    incidences=sum(count for tag,count,distinct in edge_counts)
    workspace=16*2**20+4096*incidences+4096*len(stags)+2048*len(vtags)+256*sum(len(m) for m in maps)
    census=dict(dimension_counts=dimension_counts,surface_boundary_edge_counts=edge_counts,
        surface_boundary_count_columns=['surface_tag','total_boundary_incidences','distinct_edge_tags'],
        maximum_surface_boundary_edges=max((count for tag,count,distinct in edge_counts),default=0),
        maximum_distinct_edges_per_surface=max((distinct for tag,count,distinct in edge_counts),default=0),
        invalid_repeated_or_oriented_boundary_rosters=invalid_boundary_rosters,
        surface_boundary_edge_incidences=incidences,estimated_detailed_readback_workspace_bytes=workspace,
        memory_budget_bytes=limit['memory_budget_bytes'],polygon_limit=limit['max_vertices_per_surface'])
    if event:event('native_boundary_census',census)
    if invalid_boundary_rosters:
        raise ValueError('Complete distinct positive native boundary edges required')
    if census['maximum_surface_boundary_edges']>limit['max_vertices_per_surface']:
        raise MemoryError('Native polygon edge cap after retained boundary census')
    if workspace>limit['memory_budget_bytes']:
        raise MemoryError('Aggregate native polygon readback workspace admission')
    return census


def _build_inputs(model,inputs,*,checkpoint=None,event=None,retain_raw=None):
    """Internal construction kernel, also exercised by bounded tiny controls.

    The public S1 entrypoint always recompiles all 301 inputs first. A tiny
    manufactured input to this private kernel is never S1 evidence.
    """
    if model.getEntities():raise ValueError('A new empty owned CAD model is required')
    occ=model.occ;entities=[]
    if hasattr(occ,'getEntities') and occ.getEntities():raise ValueError('A new empty owned OCC model is required')
    for p in inputs['ordered_inputs']:
        if checkpoint:checkpoint()
        if p['dimension']==3:
            b=p['bounds_um'];tag=occ.addBox(*b[:3],*[b[i+3]-b[i] for i in range(3)])
        else:
            vertices=[occ.addPoint(*v) for v in p['corners_um']]
            edges=[occ.addLine(vertices[i],vertices[(i+1)%4]) for i in range(4)]
            tag=occ.addPlaneSurface([occ.addCurveLoop(edges)])
        entities.append((p['dimension'],int(tag)))
    if checkpoint:checkpoint()
    if event:event('fragment_enter',dict(input_count=len(entities),volume_inputs=sum(d==3 for d,t in entities),surface_inputs=sum(d==2 for d,t in entities)))
    output,maps=occ.fragment(entities[:1],entities[1:],removeObject=True,removeTool=True)
    if event:event('fragment_return',dict(output_count=len(output),map_count=len(maps)))
    if checkpoint:checkpoint()
    occ.synchronize()
    all_entities=model.getEntities();limit=inputs['limits']
    dimension_counts={str(d):sum(dim==d for dim,tag in all_entities) for d in range(4)}
    if event and limit.get('profile')==ROUTING_PROFILE:
        event('native_entity_census',dict(entity_count=len(all_entities),dimension_counts=dimension_counts,
            map_entries=sum(len(m) for m in maps)))
    if len(all_entities)>limit['max_entities']:raise MemoryError('Native total entity cap before readback allocation')
    vtags=[int(t) for d,t in all_entities if d==3];stags=[int(t) for d,t in all_entities if d==2]
    if len(vtags)>limit['max_volumes'] or len(stags)>limit['max_surfaces'] or sum(len(m) for m in maps)>limit['max_map_entries']:
        raise MemoryError('Native volume/surface/map cap before readback allocation')
    if limit.get('profile')==ROUTING_PROFILE:
        _routing_boundary_census(model,all_entities,maps,limit,checkpoint=checkpoint,event=event)
    rows={2:[],3:[]}
    for dim,tags in ((3,vtags),(2,stags)):
        for tag in sorted(tags):
            if checkpoint:checkpoint()
            row=dict(tag=tag,mass=float(occ.getMass(dim,tag)),bounds_um=[float(x) for x in model.getBoundingBox(dim,tag)])
            if dim==3:
                boundary=model.getBoundary([(3,tag)],combined=False,oriented=False,recursive=False)
                row['boundary_surfaces']=[int(t) for d,t in boundary if d==2]
                embedded=model.mesh.getEmbedded(3,tag)
                if any(d not in (0,1,2) for d,t in embedded):raise ValueError('Invalid native embedded dimension')
                row['embedded_entities']=[[int(d),int(t)] for d,t in embedded]
                row['embedded_surfaces']=[int(t) for d,t in embedded if d==2]
            else:
                row['surface_type']=model.getType(2,tag)
                curves=model.getBoundary([(2,tag)],combined=False,oriented=False,recursive=False)
                if len(curves)>limit['max_vertices_per_surface']:raise MemoryError('Native polygon edge cap')
                vertex_tags=set();curve_rows=[]
                for d,c in curves:
                    if d!=1:raise ValueError('Native surface boundary must contain curves')
                    ends=model.getBoundary([(1,int(c))],combined=False,oriented=False,recursive=False)
                    if len(ends)!=2 or any(d!=0 for d,t in ends):raise ValueError('Native straight edge endpoints required')
                    tags=[int(t) for d,t in ends];vertex_tags.update(tags)
                    curve_rows.append(dict(tag=int(c),type=model.getType(1,int(c)),vertex_tags=tags))
                if len(vertex_tags)>limit['max_vertices_per_surface']:raise MemoryError('Native polygon vertex cap')
                row['boundary_curves']=curve_rows
                row['boundary_vertices']=[dict(tag=v,xyz_um=[float(x) for x in model.getValue(0,v,[])]) for v in sorted(vertex_tags)]
            rows[dim].append(row)
    raw=dict(input_entities=[[int(d),int(t)] for d,t in entities],
        fragment_output=[[int(d),int(t)] for d,t in output],
        input_maps=[[[int(d),int(t)] for d,t in m] for m in maps],entity_count=len(all_entities),
        volumes=rows[3],surfaces=rows[2])
    # Preserve scientific failures too. The caller's bounded create-only writer
    # runs before geometric/material admission; a failed admission is not a
    # reason to discard the returned original native contributor arrays.
    if retain_raw:retain_raw(raw)
    if event:event('readback_retained',dict(volume_count=len(vtags),surface_count=len(stags)))
    validation=_validate_maps(inputs,raw,checkpoint=checkpoint)
    if event:event('validation_passed',dict(physical_qualification=False))
    return dict(schema=SCHEMA,inputs=inputs,raw=raw,validation=validation,
        meshing_executed=False,physical_qualification=False,native_execution=False)
