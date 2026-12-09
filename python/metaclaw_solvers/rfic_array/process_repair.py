"""Source-level physical repairs with exact endpoint and before/after checks.

The first supported repair connects the real HBT base pin to its locally
generated R1 bias terminal on Metal1. It never shorts a resistor or transistor,
creates a substrate tie, or claims RF/DRC/LVS qualification.
"""
from copy import deepcopy
from pathlib import Path
from . import process_routing,process_routing_egress

VERSION='ihp-pa-base-bias-route-20261002-v1'
GATE_VERSION='ihp-phase-gate-bias-route-20261003-v1'
ESCAPE_VERSION='ihp-phase-gate-via1-escape-20261004-v1'
GATE_M2_VERSION='ihp-phase-gate-metal2-bias-20261004-v3'
GATE_M3_VERSION='ihp-phase-gate-metal3-bridge-20261004-v1'
BODY_NOTCH_VERSION='ihp-phase-body-metal2-same-island-notch-20261004-v1'


def plan_body_metal2_notches(shape_regions,audit,*,rules,dbu):
    """Only rectangular gaps within an already continuous source M2 island.

    Source trunk ownership restricts eligible edges. Connectivity comes from
    the exact BEOL island graph, never a net annotation or a shared pwell.
    """
    import itertools,math,pya
    threshold=round(rules['raw_values']['Mn_b']/dbu)
    if threshold<=0 or abs(threshold*dbu-rules['raw_values']['Mn_b'])>1e-9:
        raise ValueError('Exact source Mn.b notch rule required')
    by_id={s['id']:(s,r) for s,r in shape_regions}
    if len(by_id)!=len(shape_regions):raise ValueError('Duplicate source shape identity')
    records=[]
    island_groups={row['id']:row['conductive_group_id'] for row in audit['conductive_islands']}
    for island in audit['conductive_islands']:
        ids=set(island['source_shape_ids'])
        if not ids or not ids<=set(by_id):raise ValueError('Audit island source shapes are missing')
        rows=[by_id[sid] for sid in sorted(ids)]
        if any(s['layer_id']!=rules['source_masks']['metal2_drw'] for s,r in rows):continue
        base=pya.Region()
        for s,r in rows:base+=r
        base=base.merged()
        added=pya.Region()
        if base.count()!=1:raise ValueError('Declared same island is not one actual M2 polygon')
        eligible=[]
        for s,r in rows:
            polygons=list(r.each())
            if (s.get('mapping')=='source_substrate_metal2_trunk_pending_extraction'
                    and s.get('ownership')=='passive_em_pending' and s.get('external_em_included') is False
                    and len(polygons)==1 and polygons[0].holes()==0
                    and polygons[0].area()==polygons[0].bbox().area()):
                eligible.append((s['id'],polygons[0].bbox()))
        if len(eligible)>1000:raise ValueError('Notch candidate requires a bounded source trunk inventory')
        allowed_vias={v['id'] for v in audit['via_continuity'] if v['conductive_union_admitted'] and v['contacts']
            and any(c['island_id']==island['id'] for c in v['contacts'])
            and all(island_groups.get(c['island_id'])==island['conductive_group_id'] for c in v['contacts'])}
        forbidden=metal2_route_obstacles(shape_regions,allowed_shape_ids=ids,
            allowed_via_ids=allowed_vias,rules=rules,dbu=dbu)
        for (aid,a),(bid,b) in itertools.combinations(eligible,2):
            gaps=[]
            left,right=(a,b) if a.left<=b.left else (b,a)
            if 0<right.left-left.right<threshold and max(a.bottom,b.bottom)<min(a.top,b.top):
                gaps.append(pya.Box(left.right,max(a.bottom,b.bottom),right.left,min(a.top,b.top)))
            lower,upper=(a,b) if a.bottom<=b.bottom else (b,a)
            if 0<upper.bottom-lower.top<threshold and max(a.left,b.left)<min(a.right,b.right):
                gaps.append(pya.Box(max(a.left,b.left),lower.top,min(a.right,b.right),upper.bottom))
            for gap in gaps:
                missing=(pya.Region(gap)-base-added).merged()
                if missing.is_empty():continue
                record={'source_shape_ids':[aid,bid],'source_island_id':island['id'],
                    'conductive_group_id':island['conductive_group_id'],'status':'blocked',
                    'polygons_um':[{'outer_um':[[round(p.x*dbu,9),round(p.y*dbu,9)] for p in poly.each_point_hull()],
                        'holes_um':[[[round(p.x*dbu,9),round(p.y*dbu,9)] for p in poly.each_point_hole(i)]
                                    for i in range(poly.holes())]} for poly in missing.each()]}
                if not (missing&forbidden).is_empty():
                    record['reason']='FOREIGN_METAL_FILLER_OR_CUT_CLEARANCE';records.append(record);continue
                current=(base+added).merged();after=(current+missing).merged()
                before_count=current.notch_check(threshold).size();after_count=after.notch_check(threshold).size()
                if after.count()!=current.count() or after_count>=before_count:
                    record['reason']='SAME_ISLAND_NOTCH_NOT_REDUCED';records.append(record);continue
                if not after.width_check(math.ceil(rules['width_um']/dbu-1e-8)).is_empty():
                    record['reason']='REPAIRED_ISLAND_WIDTH';records.append(record);continue
                record.update(status='proposed_same_island_notch_fill',notch_count_before=before_count,
                    notch_count_after=after_count,added_area_um2=missing.area()*dbu**2)
                added+=missing;records.append(record)
    return records


def validate_unchanged_terminal_partition(before,after):
    """Compare equivalence classes independently of recomputed island names."""
    def groups(report):
        if report['unexpected_multinet_groups']:raise ValueError('Unexpected multinet join')
        rows=report['terminal_contacts'];ids=[r['id'] for r in rows]
        if len(set(ids))!=len(ids):raise ValueError('Duplicate terminal identity')
        partitions={};unresolved=[]
        for row in rows:
            group=row.get('conductive_group_id')
            if group is None:unresolved.append((row['id'],row.get('contact_status')))
            else:partitions.setdefault(group,[]).append((row['id'],row.get('contact_status')))
        return (sorted(tuple(sorted(v)) for v in partitions.values()),sorted(unresolved))
    if groups(before)!=groups(after):raise ValueError('Notch repair changed a source terminal partition')
    return True


def repair_phase_body_metal2_notches(scene,manifest,gds_path,*,pdk_source):
    """Explicit copy-on-write repair of generated body-trunk same-island notches."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,physical_components,technology
    source=Path(pdk_source).resolve();stack=process_stack.manifest(source);rules=gate_metal2_rules(source)
    if manifest.get('body_contract')!=physical_components.common_body_contract(source):
        raise ValueError('Exact current common-body source contract required')
    if manifest.get('body_metal2_notch_repair') is not None:raise ValueError('Notch candidate is immutable')
    if not manifest.get('body_metal3_bridge',{}).get('all_body_accesses_beol_connected'):
        raise ValueError('Existing completed body BEOL trunk required')
    cid=manifest['component_id'];target=Path(gds_path);current=deepcopy(scene);out=deepcopy(manifest)
    dbu=scene['source']['precision_m']*1e6
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    def candidate(value):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':normalized}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],
                'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current),cid)
    if before['unexpected_multinet_groups']:raise ValueError('Existing multinet join blocks notch repair')
    shapes=list(physical_design.component_shapes(candidate(current),cid))
    regions=[(s,pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))) for s in shapes]
    records=plan_body_metal2_notches(regions,before,rules=rules,dbu=dbu)
    accepted=[r for r in records if r['status']=='proposed_same_island_notch_fill']
    report={'generator_version':BODY_NOTCH_VERSION,'rules':rules,'records':records,'source_geometry_modified':False,
        'status':'blocked_or_no_eligible_notches','physical_qualified':False,'body_access_verified':False,
        'hard_ground_return_verified':False,'native_extraction':'not_run','full_drc':'not_run',
        'ownership':'external_access_partition_pending','repaired_notch_count':0,
        'limitations':['Local same-island screen only; official process rules require a fresh run',
            'No substrate-domain, RF, current-capacity or fabrication qualification']}
    if not accepted:out['body_metal2_notch_repair']=report;return current,out
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if abs(kl.dbu-dbu)>1e-12:raise ValueError('Actual source DBU differs from exact scene')
    name='body_m2_notch_repair_v1'
    if kl.cell(name) is not None:raise ValueError('Notch repair cell already exists')
    cell=kl.create_cell(name);mask=rules['source_masks']['metal2_drw'].split(':')
    for record in accepted:
        for polygon in record['polygons_um']:
            cell.shapes(kl.layer(int(mask[1]),int(mask[2]))).insert(
                process_routing._polygon(polygon['outer_um'],polygon['holes_um'],dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    path=target.with_name(name+'.gds');baseline=target.with_name('phase-cell-before-body-notch-repair.gds')
    if path.exists() or baseline.exists():raise FileExistsError('Retained notch candidate must not be overwritten')
    baseline.write_bytes(target.read_bytes());kl.write(str(path))
    updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=BODY_NOTCH_VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='same_island_substrate_trunk_notch_fill_pending_extraction'
    after=process_routing.audit_component(candidate(updated),cid)
    validate_unchanged_terminal_partition(before,after)
    target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    report.update(status='generated_same_island_notch_repair',source_geometry_modified=True,
        repaired_notch_count=len(accepted),baseline_gds=str(baseline),candidate_gds=str(path),
        original_polygons_preserved=True,reopened_terminal_partition_preserved=True)
    out['body_metal2_notch_repair']=report
    return updated,out


def gate_metal3_rules(pdk_source):
    """Actual local Via2/M3 subset; no automatic compact-model ownership."""
    import json,math,re
    from .physical_parallel_access import _rules
    shared,authority=_rules(pdk_source)
    wire=gate_metal2_rules(pdk_source);path=Path(wire['source_path'])
    values=json.loads(path.read_text())['drc_rules']
    source=(path.parent/'layers_def.drc').read_text();masks={}
    for symbol in ('metal2_drw','metal2_filler','metal3_drw','metal3_filler','via2_drw','via3_drw'):
        matches=re.findall(r'^'+symbol+r'\s*=\s*get_polygons\((\d+),\s*(\d+)\)',source,re.M)
        if len(matches)!=1:raise ValueError('Unique source bridge mask required: '+symbol)
        masks[symbol]='gds:'+':'.join(matches[0])
    maximal=path.parent/'sg13g2_maximal.drc'
    rows=[(i,line) for i,line in enumerate(maximal.read_text().splitlines(),1) if '.output("M3.c1",' in line]
    if len(rows)!=1:raise ValueError('Unique Metal3 Via2 endcap source required')
    match=re.search(r'= ([0-9.]+)"\)',rows[0][1])
    if match is None:raise ValueError('Cannot interpret Metal3 endcap source')
    endcap=float(match.group(1));grid=wire['grid_um']
    if not math.isfinite(endcap) or endcap<=0:raise ValueError('Invalid Metal3 endcap')
    enclosure=max(float(shared['Vn_c1']),float(shared['Vn_c']),float(shared['Mn_c']),endcap)
    cut=float(shared['Vn_a']);pad=math.ceil((cut+2*enclosure)/(2*grid)-1e-9)*2*grid
    spacing=max(float(values['Vn_b']),float(values['Vn_b1']))
    if not math.isfinite(spacing) or spacing<=0:raise ValueError('Invalid Via2 spacing')
    return {'authority':authority,'source_masks':masks,'grid_um':grid,'via_width_um':cut,
        'via_clearance_um':spacing,'enclosure_um':enclosure,'pad_width_um':pad,
        'wire_width_um':wire['width_um'],'metal_clearance_um':wire['wide_clearance_um'],
        'metal_minimum_area_um2':wire['minimum_area_um2'],
        'upper_endcap_source':{'path':str(maximal),'line':rows[0][0],'text':rows[0][1]},
        'scope':'Two Via2 cuts and Manhattan M3 wire; conservative Mn.f spacing everywhere; full DRC/PEX pending'}


def screen_metal3_bridge(*,metal_polygons,via_polygons,lower_regions,shape_regions,rules,dbu,bounds):
    """Exact polygons, both via faces, foreign drawing/filler/cuts and footprint."""
    import math,pya
    def region(points):return pya.Region(process_routing._polygon(points,[],dbu))
    errors=[]
    def error(code,objects=()):errors.append({'code':code,'object_ids':list(objects)})
    if len(via_polygons)!=2 or len(lower_regions)!=2:raise ValueError('Exactly two source-bound Via2 endpoints required')
    if any(abs(v/dbu-round(v/dbu))>1e-6 for polygon in metal_polygons+via_polygons for point in polygon for v in point):
        raise ValueError('Bridge polygons must be on the exact source grid')
    metal=pya.Region()
    for polygon in metal_polygons:metal+=region(polygon)
    metal=metal.merged();cuts=[region(p) for p in via_polygons]
    if metal.count()!=1:error('METAL3_BRIDGE_NOT_CONTINUOUS')
    limit=region([[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]]])
    if not (metal-limit).is_empty():error('BRIDGE_OUTSIDE_SOURCE_FOOTPRINT')
    if metal.area()*dbu**2<rules['metal_minimum_area_um2']:error('METAL3_MINIMUM_AREA')
    if not metal.width_check(round(rules['wire_width_um']/dbu)).is_empty():error('METAL3_MINIMUM_WIDTH')
    enclosure=math.ceil(rules['enclosure_um']/dbu-1e-8)
    spacing=math.ceil(rules['via_clearance_um']/dbu-1e-8)
    for index,(cut,lower) in enumerate(zip(cuts,lower_regions)):
        box=cut.bbox();size=rules['via_width_um']/dbu
        if abs(box.width()-size)>1e-6 or abs(box.height()-size)>1e-6 or cut.area()!=box.area():error('VIA2_EXACT_SIZE_REQUIRED')
        if not (cut.sized(enclosure)-lower).is_empty():error('VIA2_LOWER_ENCLOSURE_MISSING',[str(index)])
        if not (cut.sized(enclosure)-metal).is_empty():error('VIA2_UPPER_ENCLOSURE_MISSING',[str(index)])
    if not (cuts[0].sized(spacing)&cuts[1]).is_empty():error('PROPOSED_VIA2_SPACING')
    masks=rules['source_masks'];clearance=math.ceil(rules['metal_clearance_um']/dbu-1e-8)
    for shape,r in shape_regions:
        lid=shape['layer_id']
        if lid in (masks['metal3_drw'],masks['metal3_filler']) and not (metal.sized(clearance)&r).is_empty():
            error('FOREIGN_METAL3_CONTACT_OR_CLEARANCE',[shape['id']])
        if lid==masks['via2_drw']:
            if any(not (cut.sized(spacing)&r).is_empty() for cut in cuts):error('FOREIGN_VIA2_SPACING',[shape['id']])
            if not (metal&r).is_empty():error('FOREIGN_VIA2_UPPER_CONTACT',[shape['id']])
        if lid==masks['via3_drw'] and not (metal&r).is_empty():error('FOREIGN_VIA3_LOWER_CONTACT',[shape['id']])
    return errors


def gate_metal2_rules(pdk_source):
    """Source-bound rules for Manhattan M2 bias wires, distinct from escapes."""
    import json,math,re
    escape=gate_escape_rules(pdk_source);path=Path(escape['source_path'])
    values=json.loads(path.read_text())['drc_rules']
    keys=('Mn_a','Mn_b','Mn_d','Mn_e','Mn_e_w','Mn_e_cr','Mn_f','Mn_f_w','Mn_f_cr')
    values={k:float(values[k]) for k in keys}
    if any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError('Invalid Metal2 route rule')
    declarations=path.parent/'layers_def.drc';text=declarations.read_text()
    masks={}
    for symbol in ('metal2_drw','metal2_filler','via1_drw','via2_drw'):
        matches=re.findall(r'^'+symbol+r'\s*=\s*get_polygons\((\d+),\s*(\d+)\)',text,re.M)
        if len(matches)!=1:raise ValueError('Unique local routing mask declaration required: '+symbol)
        masks[symbol]='gds:'+':'.join(matches[0])
    grid=escape['grid_um'];width=math.ceil(values['Mn_a']/(2*grid)-1e-9)*2*grid
    if width>values['Mn_e_w']:raise ValueError('Reviewed Manhattan wire width domain exceeded')
    return {'source_path':str(path),'declarations_path':str(declarations),'source_masks':masks,
        'grid_um':grid,'width_um':width,'minimum_area_um2':values['Mn_d'],
        'clearance_um':max(values['Mn_b'],values['Mn_e']),
        'wide_clearance_um':max(values['Mn_b'],values['Mn_e'],values['Mn_f']),
        'wide_threshold_um':values['Mn_f_w'],'raw_values':values,
        'scope':'Manhattan wires; Mn.e spacing applied everywhere; Mn.f spacing applied to every wide foreign island irrespective of run length; full DRC pending'}


def metal2_route_obstacles(shape_regions,*,allowed_shape_ids,allowed_via_ids,rules,dbu):
    """Include drawing/filler and orphan cuts; never exclude by intended net."""
    import math,pya
    masks=rules['source_masks'];metal=pya.Region();cuts=pya.Region()
    for shape,region in shape_regions:
        if shape['layer_id'] in (masks['metal2_drw'],masks['metal2_filler']) and shape['id'] not in allowed_shape_ids:
            metal+=region
        if shape['layer_id'] in (masks['via1_drw'],masks['via2_drw']) and shape['id'] not in allowed_via_ids:
            cuts+=region
    # A bounding box wider than the threshold is deliberately conservative:
    # it may overclassify a long thin wire but cannot miss a wide island.
    forbidden=pya.Region()
    for polygon in metal.merged().each():
        box=polygon.bbox()
        wide=max(box.width(),box.height())*dbu>rules['wide_threshold_um']
        space=rules['wide_clearance_um'] if wide else rules['clearance_um']
        forbidden+=pya.Region(polygon).sized(math.ceil(space/dbu-1e-8))
    return (forbidden+cuts.sized(1)).merged()


def reserved_landing_obstacles(reservations,*,current_terminal_id,rules,dbu):
    """Reservations only REMOVE free space; never enter a connectivity audit."""
    import math,pya
    blocked=pya.Region()
    for terminal_id,record in reservations.items():
        if terminal_id==current_terminal_id or record.get('proposal') is None:continue
        polygon=process_routing._polygon(record['proposal']['metal2'],[],dbu)
        blocked+=pya.Region(polygon).sized(math.ceil(rules['wide_clearance_um']/dbu-1e-8))
    return blocked.merged()


def plan_metal2_path(start,end,*,forbidden,bounds,width_um,dbu,maximum_nodes=200000,grid_um=None):
    """Coordinate-compressed Manhattan visibility search; exact polygon checks.

    Outer and hole vertices supply candidate coordinates. Edge admission uses
    full polygons; no nearest-point or bounding-box acceptance is allowed.
    Optional grid_um constrains the SEARCH lattice, not an already accepted
    path. None preserves historical native-DBU candidates/results exactly.
    """
    import bisect,heapq,math,pya
    if start==end:raise ValueError('Distinct exact route anchors required')
    if any(not math.isfinite(v) or abs(v/dbu-round(v/dbu))>1e-6 for p in (start,end) for v in p):
        raise ValueError('Exact on-grid routing anchors required')
    half=round(width_um/(2*dbu))
    if half<1 or abs(2*half*dbu-width_um)>1e-8:raise ValueError('Even-grid positive routing width required')
    endpoints=[tuple(round(v/dbu) for v in p) for p in (start,end)]
    step=1
    if grid_um is not None:
        from fractions import Fraction
        if type(grid_um) not in (int,float) or not math.isfinite(grid_um) or grid_um<=0:
            raise ValueError('Positive finite source routing grid required')
        ratio=Fraction(str(grid_um))/Fraction(str(dbu))
        if ratio.denominator!=1 or ratio<1:raise ValueError('Source grid must be an integer multiple of native DBU')
        step=int(ratio)
        if half%step:raise ValueError('Wire half-width must be on the source drawing grid')
        if any(v%step for p in endpoints for v in p):raise ValueError('Exact source-grid routing anchors required')
    lower=lambda v:(v//step)*step
    upper=lambda v:-((-v)//step)*step
    box=[math.ceil(bounds[0]/dbu)+half,math.ceil(bounds[1]/dbu)+half,
         math.floor(bounds[2]/dbu)-half,math.floor(bounds[3]/dbu)-half]
    if grid_um is not None:box=[upper(box[0]),upper(box[1]),lower(box[2]),lower(box[3])]
    if any(not box[0]<=p[0]<=box[2] or not box[1]<=p[1]<=box[3] for p in endpoints):
        return {'status':'blocked','reason':'ANCHOR_OUTSIDE_ROUTE_FOOTPRINT','visited_nodes':0}
    axes=[{box[0],box[2],endpoints[0][0],endpoints[1][0]},
          {box[1],box[3],endpoints[0][1],endpoints[1][1]}]
    for polygon in forbidden.each():
        # Merging several accepted L-shaped wires creates concave obstacles.
        # Bounding boxes lose the inner corners that expose routing corridors.
        points=list(polygon.each_point_hull())
        for hole in range(polygon.holes()):points.extend(polygon.each_point_hole(hole))
        for point in points:
            # Outward alignment preserves the complete forbidden region. Inward
            # rounding or rounding a final path could cross a cut/keepout.
            axes[0].update(v for v in (lower(point.x-half-1),upper(point.x+half+1)) if box[0]<=v<=box[2])
            axes[1].update(v for v in (lower(point.y-half-1),upper(point.y+half+1)) if box[1]<=v<=box[3])
    xs,ys=[sorted(a) for a in axes]
    if len(xs)*len(ys)>maximum_nodes:return {'status':'blocked','reason':'ROUTE_GRAPH_BOUND','visited_nodes':0}
    begin=(bisect.bisect_left(xs,endpoints[0][0]),bisect.bisect_left(ys,endpoints[0][1]))
    finish=(bisect.bisect_left(xs,endpoints[1][0]),bisect.bisect_left(ys,endpoints[1][1]))
    def xy(node):return xs[node[0]],ys[node[1]]
    def clear(a,b):
        return (pya.Region(pya.Box(min(a[0],b[0])-half,min(a[1],b[1])-half,
                                  max(a[0],b[0])+half,max(a[1],b[1])+half))&forbidden).is_empty()
    if not all(clear(p,p) for p in endpoints):return {'status':'blocked','reason':'ANCHOR_CLEARANCE_BLOCKED','visited_nodes':0}
    def heuristic(node):
        x,y=xy(node);return abs(x-endpoints[1][0])+abs(y-endpoints[1][1])
    queue=[(heuristic(begin),0,begin)];cost={begin:0};parent={};visited=0
    while queue:
        _,distance,node=heapq.heappop(queue)
        if distance!=cost[node]:continue
        visited+=1
        if node==finish:
            nodes=[node]
            while node in parent:node=parent[node];nodes.append(node)
            path=[xy(n) for n in reversed(nodes)];compact=[]
            for point in path:
                if len(compact)>=2 and ((compact[-2][0]==compact[-1][0]==point[0]) or (compact[-2][1]==compact[-1][1]==point[1])):compact.pop()
                compact.append(point)
            return {'status':'proposed','centerline_um':[[round(v*dbu,9) for v in p] for p in compact],
                    'visited_nodes':visited,'length_um':distance*dbu}
        for nxt in ((node[0]-1,node[1]),(node[0]+1,node[1]),(node[0],node[1]-1),(node[0],node[1]+1)):
            if not 0<=nxt[0]<len(xs) or not 0<=nxt[1]<len(ys):continue
            a,b=xy(node),xy(nxt);new=distance+abs(a[0]-b[0])+abs(a[1]-b[1])
            if new>=cost.get(nxt,math.inf) or not clear(a,b):continue
            cost[nxt]=new;parent[nxt]=node;heapq.heappush(queue,(new+heuristic(nxt),new,nxt))
    return {'status':'blocked','reason':'NO_CLEAR_METAL2_PATH','visited_nodes':visited}


def validate_gate_route_partition(before,after,endpoint_ids):
    """Only the two selected preexisting terminal groups may become one."""
    old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']}
    new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
    if set(old)!=set(new) or any(not old.get(i) or not new.get(i) for i in endpoint_ids):
        raise ValueError('Route terminal inventory/contact changed')
    permitted={old[i] for i in endpoint_ids}
    if len({new[i] for i in endpoint_ids})!=1:raise ValueError('Resistor output and gate remain separate')
    groups={};reverse={}
    for identity,group in old.items():
        if bool(group)!=bool(new[identity]):raise ValueError('Route changed another terminal contact')
        if group:
            groups.setdefault(new[identity],set()).add(group)
            reverse.setdefault(group,set()).add(new[identity])
    if any(len(values)>1 and not values<=permitted for values in groups.values()):
        raise ValueError('Route merged an unrelated preexisting conductive group')
    if any(len(values)>1 for values in reverse.values()):raise ValueError('Route split a preexisting conductive group')
    if after['unexpected_multinet_groups']:raise ValueError('Route joined different intended nets')
    return True


def gate_escape_rules(pdk_source):
    """Exact local deck values; short rectangular landings, not a general router."""
    import json,math,re
    root=Path(pdk_source).resolve().parents[4]/process_routing_egress.RULE_PATH.parent
    path=root/'sg13g2_tech_default.json';data=json.loads(path.read_text())['drc_rules']
    keys=('grid','M1_a','M1_b','M1_d','M1_e','M1_e_cr','M1_f','M1_f_cr',
          'V1_a','V1_b','V1_b1','V1_c','V1_c1','Mn_a','Mn_b','Mn_c','Mn_d','Mn_e','Mn_e_cr','Mn_f','Mn_f_cr')
    values={k:float(data[k]) for k in keys}
    if any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError('Invalid local gate escape rule')
    maximal=root/'sg13g2_maximal.drc';lines=maximal.read_text().splitlines()
    evidence=[(n,line) for n,line in enumerate(lines,1) if '.output("M2.c1",' in line]
    if len(evidence)!=1:raise ValueError('Unique local Metal2 Via1 endcap rule required')
    match=re.search(r'= ([0-9.]+)"\)',evidence[0][1])
    if match is None:raise ValueError('Local Metal2 endcap rule cannot be interpreted')
    values['M2_c1']=float(match.group(1));grid=values['grid']
    if not math.isfinite(values['M2_c1']) or values['M2_c1']<=0:raise ValueError('Invalid Metal2 endcap rule')
    snap_even=lambda value:math.ceil(value/(2*grid)-1e-9)*2*grid
    pad=snap_even(max(values['V1_a']+2*max(values['V1_c'],values['V1_c1'],values['Mn_c'],values['M2_c1']),values['M1_a'],values['Mn_a']))
    length=snap_even(max(pad,values['Mn_d']/pad))
    # For these small landings the >10um parallel-run condition cannot occur.
    # Conservatively retain the shorter wide-line spacing even when its >1um
    # condition cannot occur. Do not use this screen for a long M2 route.
    if max(pad,length)>=min(values['M1_e_cr'],values['M1_f_cr'],values['Mn_e_cr'],values['Mn_f_cr']):
        raise ValueError('Landing exceeds reviewed short-run rule scope')
    return {'source_path':str(path),'raw_values_um':values,
        'endcap_source':{'path':str(maximal),'line':evidence[0][0],'text':evidence[0][1]},
        'grid_um':grid,'cut_width_um':values['V1_a'],'pad_width_um':pad,'metal2_length_um':length,
        'metal1_clearance_um':max(values['M1_b'],values['M1_e']),
        'metal2_clearance_um':max(values['Mn_b'],values['Mn_e']),
        'via1_clearance_um':max(values['V1_b'],values['V1_b1']),
        'scope':'Short rectangular external landings only; >1um/>10um run rules bounded by landing dimensions; no full DRC'}


def gate_escape_candidates(pin,rules):
    """Derive offset search from each rectangular source pin's actual support."""
    import math
    poly=pin['polygon_um'];xs=[p[0] for p in poly];ys=[p[1] for p in poly]
    box=[min(xs),min(ys),max(xs),max(ys)]
    if set(map(tuple,poly))!={(box[0],box[1]),(box[0],box[3]),(box[2],box[1]),(box[2],box[3])}:
        raise ValueError('Reviewed gate escape requires actual rectangular pin support')
    transverse=0 if box[2]-box[0]<=box[3]-box[1] else 1
    span=box[transverse+2]-box[transverse];pad=rules['pad_width_um'];grid=rules['grid_um']
    maximum=(span+pad)/2-rules['raw_values_um']['M1_a']
    if maximum<0:raise ValueError('Gate landing cannot retain minimum-width source overlap')
    steps=math.floor(maximum/grid+1e-8)
    if steps>256:raise ValueError('Gate landing offset search exceeds reviewed local bound')
    anchor=[round(v*1e6,9) for v in pin['position_m'][:2]]
    if any(abs(v/grid-round(v/grid))>1e-6 for v in anchor):raise ValueError('Source gate anchor is off fabrication grid')
    if any(abs(anchor[i]-(box[i]+box[i+2])/2)>1e-8 for i in (0,1)):
        raise ValueError('Reviewed escape requires the exact rectangular pin center')
    candidates=[]
    for offset in [0]+[sign*n*grid for n in range(1,steps+1) for sign in (-1,1)]:
        center=list(anchor);center[transverse]=round(center[transverse]+offset,9)
        def rectangle(width,height):
            x,y=center
            return [[round(x-width/2,9),round(y-height/2,9)],[round(x+width/2,9),round(y-height/2,9)],
                    [round(x+width/2,9),round(y+height/2,9)],[round(x-width/2,9),round(y+height/2,9)]]
        dims=[pad,pad];dims[1-transverse]=rules['metal2_length_um']
        cut=rules['cut_width_um']
        candidates.append({'center_um':center,'offset_um':round(offset,9),'transverse_axis':transverse,
            'metal1':rectangle(pad,pad),'via1':rectangle(cut,cut),'metal2':rectangle(*dims)})
    return candidates


def resistor_escape_candidates(pin,rules,*,metal2_obstacles=(),clearance_um):
    """Search actual rectangular MINUS0 support along both of its axes.

    The terminal anchor/identity never moves. A via may land elsewhere on the
    same source conductor if its exact pad overlap and all source rules pass.
    The existing MOS escape search intentionally remains unchanged.
    """
    import math
    transverse_candidates=gate_escape_candidates(pin,rules)
    transverse=transverse_candidates[0]['transverse_axis'];axis=1-transverse
    values=[p[axis] for p in pin['polygon_um']];center=round(pin['position_m'][axis]*1e6,9)
    grid=rules['grid_um'];pad=rules['pad_width_um']
    reach=(max(values)-min(values)+pad)/2-rules['raw_values_um']['M1_a']
    steps=math.floor(reach/grid+1e-8)
    if steps<0:raise ValueError('Resistor support cannot retain minimum-width overlap')
    offsets={0.,round(-steps*grid,9),round(steps*grid,9)}
    half=rules['metal2_length_um']/2
    for polygon in metal2_obstacles:
        points=[p[axis] for p in polygon]
        # Candidate coordinates are source obstacle boundaries, not fixed
        # offsets learned from one device. Exact screening still decides.
        left=math.floor((min(points)-half-clearance_um-grid-center)/grid)*grid
        right=math.ceil((max(points)+half+clearance_um+grid-center)/grid)*grid
        offsets.update(round(v,9) for v in (left,right) if abs(v)<=steps*grid+1e-8)
    if len(offsets)*len(transverse_candidates)>10000:raise ValueError('Resistor landing search exceeds local geometry bound')
    result=[]
    for offset in sorted(offsets,key=lambda v:(abs(v),v)):
        for source in transverse_candidates:
            proposal=deepcopy(source);proposal['longitudinal_offset_um']=offset
            proposal['center_um'][axis]=round(proposal['center_um'][axis]+offset,9)
            for key in ('metal1','metal2','via1'):
                for point in proposal[key]:point[axis]=round(point[axis]+offset,9)
            result.append(proposal)
    return result


def screen_gate_escape(proposal,*,shape_regions,source_m1,allowed,dbu,bounds,layer_ids,via2_id,cont_id,rules):
    """Exact local polygon screen; prepared regions are reused across proposals.

    This is deliberately independent of GDS mutation, native extraction and
    net-name inference. Every foreign drawing object remains an obstacle.
    """
    import math,pya
    def region(points):return pya.Region(process_routing._polygon(points,[],dbu))
    metal1=region(proposal['metal1']);metal2=region(proposal['metal2']);cut=region(proposal['via1'])
    added_m1=metal1-source_m1;errors=[]
    def error(code,ids=()):errors.append({'code':code,'object_ids':list(ids)})
    limit=region([[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]]])
    if not ((metal1+metal2)-limit).is_empty():error('ESCAPE_OUTSIDE_SOURCE_FOOTPRINT')
    if (metal1&source_m1).area()<=0:error('SOURCE_GATE_CONTACT_MISSING')
    if (metal1+source_m1).merged().area()*dbu**2+1e-10<rules['raw_values_um']['M1_d']:error('METAL1_MINIMUM_AREA')
    if metal2.area()*dbu**2+1e-10<rules['raw_values_um']['Mn_d']:error('METAL2_MINIMUM_AREA')
    enclosure=math.ceil(max(rules['raw_values_um']['V1_c1'],rules['raw_values_um']['M2_c1'])/dbu-1e-8)
    if not (cut.sized(enclosure)-(metal1+source_m1)).is_empty() or not (cut.sized(enclosure)-metal2).is_empty():error('VIA1_ENCLOSURE_MISSING')
    for shape,r in shape_regions:
        lid=shape['layer_id']
        if lid in (layer_ids['metal1'],layer_ids['metal2']) and shape['id'] not in allowed:
            new,space=(added_m1,rules['metal1_clearance_um']) if lid==layer_ids['metal1'] else (metal2,rules['metal2_clearance_um'])
            if not (new&r).is_empty():error('FOREIGN_METAL_CONTACT',[shape['id']])
            elif not (new.sized(math.ceil(space/dbu-1e-8))&r).is_empty():error('FOREIGN_METAL_CLEARANCE',[shape['id']])
        elif lid==layer_ids['via1']:
            if not (cut.sized(math.ceil(rules['via1_clearance_um']/dbu-1e-8))&r).is_empty():error('EXISTING_VIA1_CLEARANCE',[shape['id']])
            if not (metal2&r).is_empty():error('FOREIGN_VIA1_UPPER_CONTACT',[shape['id']])
        elif lid==via2_id and not (metal2&r).is_empty():error('EXISTING_VIA2_CONTACT',[shape['id']])
        elif lid==cont_id and not (added_m1&r).is_empty():error('NEW_FOREIGN_OR_UNASSIGNED_CONT_CONTACT',[shape['id']])
    return errors


def route_phase_gate_escapes(scene,manifest,gds_path,*,pdk_source):
    """Add only locally screened G→Via1→M2 landings, never long gate routes."""
    return _route_phase_terminal_escapes(scene,manifest,gds_path,pdk_source=pdk_source,body=False)


BODY_ESCAPE_VERSION='ihp-phase-body-via1-access-20261004-v1'
BODY_M2_VERSION='ihp-phase-body-metal2-trunk-20261004-v1'
BODY_M3_VERSION='ihp-phase-body-metal3-trunk-bridge-20261004-v1'


def route_phase_source_stack(scene,manifest,gds_path,*,pdk_source,omit_via4=False):
    """Explicit one-source RF access candidate/control; no native dispatch."""
    from .physical_rf_access import apply
    return apply(scene,manifest,gds_path,pdk_source=pdk_source,omit_via4=omit_via4)


def validate_body_trunk_partition(before,after,body_terminal_ids,*,joined_endpoints):
    """Admit body-metal merges only; a shared semiconductor net is irrelevant."""
    def contacts(value):
        rows=value['terminal_contacts'];result={p['id']:p.get('conductive_group_id') for p in rows}
        if len(rows)!=len(result):raise ValueError('Duplicate source terminal in trunk audit')
        return result
    old=contacts(before);new=contacts(after)
    if (len(body_terminal_ids)!=8 or len(set(body_terminal_ids))!=8 or len(joined_endpoints)!=2 or len(set(joined_endpoints))!=2
            or not set(joined_endpoints)<=set(body_terminal_ids) or set(old)!=set(new)
            or any(not old.get(t) or not new.get(t) for t in body_terminal_ids)):
        raise ValueError('Exact eight body source contacts and two route endpoints required')
    if before['unexpected_multinet_groups'] or after['unexpected_multinet_groups']:
        raise ValueError('Different intended nets cannot enter a body trunk')
    if len({new[t] for t in joined_endpoints})!=1:raise ValueError('Body trunk route endpoints remain disconnected in BEOL')
    allowed={old[t] for t in body_terminal_ids};merged={};split={}
    for identity,group in old.items():
        if bool(group)!=bool(new[identity]):raise ValueError('Body trunk changed another terminal contact')
        if group:
            merged.setdefault(new[identity],set()).add(group)
            split.setdefault(group,set()).add(new[identity])
    if any(len(groups)>1 and not groups<=allowed for groups in merged.values()):
        raise ValueError('Body trunk merged non-body conductive groups')
    if any(len(groups)>1 for groups in split.values()):raise ValueError('Body trunk split a previous conductive group')
    return True


def route_phase_body_metal2(scene,manifest,gds_path,*,pdk_source):
    """Copy-on-write M2 trunk between real body landings; never a GND route.

    Native body-net equality cannot prove this conductor. Each installed route
    must reduce the BEOL-only partition while preserving every unrelated group.
    """
    import itertools,pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,physical_components,technology
    from .extraction_reconciliation import escape_landing_terminals
    source=Path(pdk_source).resolve();stack=process_stack.manifest(source);rules=gate_metal2_rules(source)
    if manifest.get('body_contract')!=physical_components.common_body_contract(source):
        raise ValueError('Explicit current common-body contract required for substrate trunk')
    if manifest.get('body_metal2_trunk') is not None:raise ValueError('A trunk candidate is immutable; start from original access geometry')
    cid=manifest['component_id'];target=Path(gds_path);current=deepcopy(scene);out=deepcopy(manifest)
    dbu=scene['source']['precision_m']*1e6
    if abs(dbu-rules['grid_um'])>1e-9:raise ValueError('Exact process source DBU required')
    landings=escape_landing_terminals(manifest,scene,dbu_um=dbu,kind='body')
    if len(landings)!=8 or any(t['intended_net']!='SUBSTRATE' for t in landings):
        raise ValueError('Eight exact existing source body access landings required')
    landing_by_tie={t['original_body_terminal_id']:t for t in landings};body_ids=sorted(landing_by_tie)
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pins={t['id']:t for t in normalized['terminals']}
    if any(pins[t]['circuit_binding'].get('pin')!='b' or pins[t]['circuit_binding'].get('net')!='SUBSTRATE' for t in body_ids):
        raise ValueError('Body trunk cannot use a signal/source/hard-ground pin')
    def candidate(value):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':normalized}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],
                'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    def region(points,holes=()):return pya.Region(process_routing._polygon(points,list(holes),dbu))
    def audit(value):return process_routing.audit_component(candidate(value),cid)
    def groups(value):
        contacts={t['id']:t for t in value['terminal_contacts']}
        if any(contacts[t]['contact_status']!='resolved' for t in body_ids):raise ValueError('Actual body metal contact unresolved')
        return {t:contacts[t]['conductive_group_id'] for t in body_ids}
    initial=audit(current);initial_groups=groups(initial)
    if initial['unexpected_multinet_groups']:raise ValueError('Existing multinet join blocks body trunk')
    baseline=target.with_name('phase-cell-before-body-metal2-trunk.gds')
    if baseline.exists():raise FileExistsError('Body trunk baseline already retained')
    baseline.write_bytes(target.read_bytes());records=[]
    pairs=list(itertools.combinations(body_ids,2))
    pairs.sort(key=lambda pair:(sum(abs(a-b) for a,b in zip(landing_by_tie[pair[0]]['anchor_um'],
        landing_by_tie[pair[1]]['anchor_um'])),pair))
    for left,right in pairs:
        before=audit(current);old_groups=groups(before)
        if old_groups[left]==old_groups[right]:continue
        name='body_m2_'+str(len(records)).zfill(2)
        record={'terminal_ids':[left,right],'intended_net':'SUBSTRATE','status':'blocked',
            'source_geometry_modified':False,'physical_qualified':False,'body_access_verified':False}
        shapes=list(physical_design.component_shapes(candidate(current),cid))
        shape_regions=[(s,region(s['outer_um'],s['holes_um'])) for s in shapes]
        islands=before['conductive_islands'];island_groups={i['id']:i['conductive_group_id'] for i in islands}
        body_groups=set(old_groups.values())
        allowed={sid for island in islands if island['conductive_group_id'] in body_groups for sid in island['source_shape_ids']}
        allowed_vias={v['id'] for v in before['via_continuity'] if v['conductive_union_admitted'] and v['contacts']
            and all(island_groups.get(c['island_id']) in body_groups for c in v['contacts'])}
        # Admit each endpoint against its original body group, not net text.
        for tid in (left,right):
            supported=pya.Region()
            endpoint_shapes={sid for island in islands if island['conductive_group_id']==old_groups[tid] for sid in island['source_shape_ids']}
            for shape,r in shape_regions:
                if shape['id'] in endpoint_shapes and shape['layer_id']==rules['source_masks']['metal2_drw']:supported+=r
            claimed=region(landing_by_tie[tid]['polygon_um'])
            if claimed.is_empty() or not (claimed-supported).is_empty():raise ValueError('Exact body landing lost full M2 support')
        forbidden=metal2_route_obstacles(shape_regions,allowed_shape_ids=allowed,allowed_via_ids=allowed_vias,rules=rules,dbu=dbu)
        route=plan_metal2_path(landing_by_tie[left]['anchor_um'],landing_by_tie[right]['anchor_um'],
            forbidden=forbidden,bounds=current['bounds_um'],width_um=rules['width_um'],dbu=dbu)
        record['route']=route
        if route['status']!='proposed':record['reason']=route['reason'];records.append(record);continue
        polygons=[];wire=pya.Region();half=rules['width_um']/2
        for a,b in zip(route['centerline_um'],route['centerline_um'][1:]):
            x0,y0=min(a[0],b[0])-half,min(a[1],b[1])-half;x1,y1=max(a[0],b[0])+half,max(a[1],b[1])+half
            polygon=[[round(x0,9),round(y0,9)],[round(x1,9),round(y0,9)],
                [round(x1,9),round(y1,9)],[round(x0,9),round(y1,9)]]
            polygons.append(polygon);wire+=region(polygon)
        if not (wire&forbidden).is_empty() or wire.merged().area()*dbu**2<rules['minimum_area_um2']:
            record['reason']='FINAL_ROUTE_CLEARANCE_OR_AREA';records.append(record);continue
        kl=pya.Layout();kl.read(str(target));top=kl.cell(current['source']['top_cell'])
        if kl.cell(name) is not None:raise ValueError('Body trunk route identity exists')
        cell=kl.create_cell(name);mask=rules['source_masks']['metal2_drw'].split(':')
        for polygon in polygons:cell.shapes(kl.layer(int(mask[1]),int(mask[2]))).insert(process_routing._polygon(polygon,[],kl.dbu))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
        if path.exists():raise FileExistsError('Body trunk candidate exists')
        kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=BODY_M2_VERSION)
        for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
            if field in current:updated[field]=deepcopy(current[field])
        preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
        for shape in updated['flattened_shapes']:
            if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='source_substrate_metal2_trunk_pending_extraction'
        after=audit(updated)
        try:validate_body_trunk_partition(before,after,body_ids,joined_endpoints=[left,right])
        except ValueError as error:
            record.update(reason='REOPENED_BODY_PARTITION_REJECTED',detail=str(error),rejected_candidate_gds=str(path));records.append(record);continue
        record.update(status='generated_body_metal2_trunk_segment',source_geometry_modified=True,candidate_gds=str(path),
            reopened_beol_partition_verified=True,body_group_count_before=len(set(old_groups.values())),
            body_group_count_after=len(set(groups(after).values())))
        target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve());current=updated;records.append(record)
        if len(set(groups(after).values()))==1:break
    final=audit(current);final_groups=groups(final)
    out['body_metal2_trunk']={'generator_version':BODY_M2_VERSION,'rules':rules,'records':records,'baseline_gds':str(baseline),
        'body_terminal_ids':body_ids,'initial_beol_group_count':len(set(initial_groups.values())),
        'final_beol_group_count':len(set(final_groups.values())),
        'generated_segment_count':sum(r['status']=='generated_body_metal2_trunk_segment' for r in records),
        'all_body_accesses_beol_connected':len(set(final_groups.values()))==1,
        'component_substrate_access_terminal':deepcopy(landing_by_tie[body_ids[0]]) if len(set(final_groups.values()))==1 else None,
        'native_extraction':'not_run','body_access_verified':False,'hard_ground_return_verified':False,'physical_qualified':False,
        'scope':'M2 conductor between existing source body access pads; not an external ground pad or finite substrate model',
        'limitations':['Full process DRC/LVS pending','Current capacity and reliability not qualified',
            'Finite substrate/access parasitics and compact ownership unpartitioned','No PA parent body route or signal-ground substitution']}
    return current,out


def body_bridge_pairs(audit,body_terminal_ids,landings):
    """Pairs across exactly two observed BEOL groups; never native pwell nets."""
    contacts={row['id']:row for row in audit['terminal_contacts']}
    if (len(contacts)!=len(audit['terminal_contacts']) or len(body_terminal_ids)!=8
            or len(set(body_terminal_ids))!=8 or set(landings)!=set(body_terminal_ids)
            or audit['unexpected_multinet_groups']):
        raise ValueError('Eight unique body landings and unshorted source partition required')
    groups={}
    for identity in body_terminal_ids:
        contact=contacts.get(identity,{})
        if contact.get('contact_status')!='resolved' or not contact.get('conductive_group_id'):
            raise ValueError('Body bridge requires resolved actual BEOL contacts')
        if landings[identity].get('intended_net')!='SUBSTRATE':raise ValueError('Body bridge cannot use hard ground')
        groups[identity]=contact['conductive_group_id']
    if len(set(groups.values()))!=2:raise ValueError('Only the residual two-group body trunk is supported')
    import itertools
    pairs=[pair for pair in itertools.combinations(sorted(body_terminal_ids),2) if groups[pair[0]]!=groups[pair[1]]]
    return sorted(pairs,key=lambda pair:(sum(abs(a-b) for a,b in zip(landings[pair[0]]['anchor_um'],
        landings[pair[1]]['anchor_um'])),pair))


def route_phase_body_metal3(scene,manifest,gds_path,*,pdk_source):
    """Join two residual body-metal groups using two actual Via2 cuts and M3.

    Existing M2 trunk, source masks and all gate routes are immutable inputs.
    No semiconductor shortcut, new body tie, hard-ground route or RF claim.
    """
    import math,pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,physical_components,technology
    from .extraction_reconciliation import escape_landing_terminals
    source=Path(pdk_source).resolve();stack=process_stack.manifest(source);rules=gate_metal3_rules(source)
    if manifest.get('body_contract')!=physical_components.common_body_contract(source):
        raise ValueError('Explicit current common-body contract required for substrate bridge')
    trunk=manifest.get('body_metal2_trunk',{})
    if trunk.get('final_beol_group_count')!=2 or not trunk.get('generated_segment_count'):
        raise ValueError('Retained partial Metal2 trunk required before the residual bridge')
    if manifest.get('body_metal3_bridge') is not None:raise ValueError('Body bridge candidate is immutable')
    target=Path(gds_path);current=deepcopy(scene);out=deepcopy(manifest);cid=manifest['component_id']
    dbu=scene['source']['precision_m']*1e6
    if abs(dbu-rules['grid_um'])>1e-9:raise ValueError('Exact source fabrication grid required')
    layers={layer['name']:layer for layer in stack['layers']}
    for name,symbol in [('Metal2','metal2_drw'),('Metal3','metal3_drw'),('Via2','via2_drw'),('Via3','via3_drw')]:
        if f'gds:{layers[name]["gds_layer"]}:0'!=rules['source_masks'][symbol]:raise ValueError('Body bridge stack/deck mask mismatch')
    landings=escape_landing_terminals(manifest,scene,dbu_um=dbu,kind='body')
    by_tie={row['original_body_terminal_id']:row for row in landings};body_ids=trunk['body_terminal_ids']
    if len(landings)!=8 or len(by_tie)!=8:raise ValueError('Eight source-verified body M2 landings required')
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pins={p['id']:p for p in normalized['terminals']}
    if any(pins[t]['circuit_binding'].get('pin')!='b' or pins[t]['circuit_binding'].get('net')!='SUBSTRATE' for t in body_ids):
        raise ValueError('Bridge endpoint is not an explicit body terminal')
    def candidate(value):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':normalized}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],
                'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    def region(points,holes=()):return pya.Region(process_routing._polygon(points,list(holes),dbu))
    before=process_routing.audit_component(candidate(current),cid)
    pairs=body_bridge_pairs(before,body_ids,by_tie)
    contacts={p['id']:p for p in before['terminal_contacts']}
    shapes=list(physical_design.component_shapes(candidate(current),cid))
    shape_regions=[(s,region(s['outer_um'],s['holes_um'])) for s in shapes]
    lower={}
    for tid in body_ids:
        group=contacts[tid]['conductive_group_id'];support=pya.Region()
        allowed={sid for i in before['conductive_islands'] if i['conductive_group_id']==group for sid in i['source_shape_ids']}
        for shape,r in shape_regions:
            if shape['id'] in allowed and shape['layer_id']==rules['source_masks']['metal2_drw']:support+=r
        claimed=region(by_tie[tid]['polygon_um'])
        if claimed.is_empty() or not (claimed-support).is_empty():raise ValueError('Body bridge landing lacks exact source-group support')
        lower[tid]=support
    forbidden=pya.Region();masks=rules['source_masks']
    for shape,r in shape_regions:
        if shape['layer_id'] in (masks['metal3_drw'],masks['metal3_filler']):
            forbidden+=r.sized(math.ceil(rules['metal_clearance_um']/dbu-1e-8))
        elif shape['layer_id'] in (masks['via2_drw'],masks['via3_drw']):forbidden+=r.sized(1)
    report={'generator_version':BODY_M3_VERSION,'rules':rules,'records':[],
        'body_terminal_ids':deepcopy(body_ids),'initial_beol_group_count':2,'final_beol_group_count':2,
        'status':'blocked','source_geometry_modified':False,'physical_qualified':False,
        'body_access_verified':False,'hard_ground_return_verified':False,'native_extraction':'not_run',
        'ownership':'external_access_partition_pending','all_body_accesses_beol_connected':False,
        'component_substrate_access_terminal':None,
        'limitations':['Full DRC/LVS/PEX pending','Finite access parasitics and compact ownership unpartitioned',
            'Current capacity/reliability unqualified','No parent PA body route or hard-ground substitution']}
    out['body_metal3_bridge']=report
    baseline=target.with_name('phase-cell-before-body-metal3-bridge.gds')
    if baseline.exists():raise FileExistsError('Body bridge baseline already exists')
    baseline.write_bytes(target.read_bytes());report['baseline_gds']=str(baseline)
    def square(center,width):
        x,y=center;h=width/2
        return [[round(x-h,9),round(y-h,9)],[round(x+h,9),round(y-h,9)],
            [round(x+h,9),round(y+h,9)],[round(x-h,9),round(y+h,9)]]
    for index,(left,right) in enumerate(pairs):
        start,end=by_tie[left]['anchor_um'],by_tie[right]['anchor_um']
        record={'terminal_ids':[left,right],'status':'blocked','intended_net':'SUBSTRATE'}
        report['records'].append(record)
        route=plan_metal2_path(start,end,forbidden=forbidden.merged(),bounds=current['bounds_um'],
            width_um=rules['wire_width_um'],dbu=dbu)
        record['route']=route
        if route['status']!='proposed':record['reason']=route['reason'];continue
        metal=[square(p,rules['pad_width_um']) for p in (start,end)]
        vias=[square(p,rules['via_width_um']) for p in (start,end)];h=rules['wire_width_um']/2
        for a,b in zip(route['centerline_um'],route['centerline_um'][1:]):
            x0,y0=min(a[0],b[0])-h,min(a[1],b[1])-h;x1,y1=max(a[0],b[0])+h,max(a[1],b[1])+h
            metal.append([[round(x0,9),round(y0,9)],[round(x1,9),round(y0,9)],
                [round(x1,9),round(y1,9)],[round(x0,9),round(y1,9)]])
        errors=screen_metal3_bridge(metal_polygons=metal,via_polygons=vias,lower_regions=[lower[left],lower[right]],
            shape_regions=shape_regions,rules=rules,dbu=dbu,bounds=current['bounds_um'])
        record.update(metal3_polygons_um=metal,via2_polygons_um=vias,bridge_diagnostics=errors)
        if errors:record['reason']='EXACT_BRIDGE_SCREEN_REJECTED';continue
        name='body_m3_bridge_'+str(index).zfill(2)
        kl=pya.Layout();kl.read(str(target));top=kl.cell(current['source']['top_cell'])
        if kl.cell(name) is not None:raise ValueError('Body bridge cell already exists')
        cell=kl.create_cell(name)
        for polygon in metal:cell.shapes(kl.layer(layers['Metal3']['gds_layer'],0)).insert(process_routing._polygon(polygon,[],kl.dbu))
        for polygon in vias:cell.shapes(kl.layer(layers['Via2']['gds_layer'],0)).insert(process_routing._polygon(polygon,[],kl.dbu))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
        if path.exists():raise FileExistsError('Body bridge candidate already exists')
        kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=BODY_M3_VERSION)
        for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
            if field in current:updated[field]=deepcopy(current[field])
        preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
        for shape in updated['flattened_shapes']:
            if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='source_substrate_metal3_bridge_pending_extraction'
        after=process_routing.audit_component(candidate(updated),cid)
        try:validate_body_trunk_partition(before,after,body_ids,joined_endpoints=[left,right])
        except ValueError as error:
            record.update(reason='REOPENED_BODY_PARTITION_REJECTED',detail=str(error),rejected_candidate_gds=str(path));continue
        new_vias=[v for v in after['via_continuity'] if name in v['id']]
        final={p['conductive_group_id'] for p in after['terminal_contacts'] if p['id'] in body_ids}
        if len(new_vias)!=2 or not all(v['conductive_union_admitted'] for v in new_vias) or len(final)!=1:
            record.update(reason='REOPENED_VIA_OR_BODY_GROUP_REJECTED',rejected_candidate_gds=str(path));continue
        target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
        record.update(status='generated_body_metal3_bridge',candidate_gds=str(path),via_continuity=new_vias,
            reopened_beol_partition_verified=True)
        report.update(status='generated_body_metal3_bridge',source_geometry_modified=True,final_beol_group_count=1,
            all_body_accesses_beol_connected=True,component_substrate_access_terminal=deepcopy(by_tie[left]))
        return updated,out
    return current,out


def route_phase_body_escapes(scene,manifest,gds_path,*,pdk_source):
    """Expose actual TIE metal on M2; never replace the substrate by a short.

    Requires the explicit common-domain intent and the complete eight-gate
    geometry. Native fixture admission is checked by the calling campaign;
    this generator retains local screens and independent reopened partitions.
    """
    from .physical_components import common_body_contract
    if manifest.get('body_contract')!=common_body_contract(pdk_source):
        raise ValueError('Exact explicit common substrate body contract required')
    bridge=manifest.get('gate_metal3_bridge',{})
    if bridge.get('geometrically_connected_gate_pairs')!=8 or bridge.get('previously_connected_pairs_preserved')!=7:
        raise ValueError('Complete retained eight-gate geometry required before body access')
    return _route_phase_terminal_escapes(scene,manifest,gds_path,pdk_source=pdk_source,body=True)


def _route_phase_terminal_escapes(scene,manifest,gds_path,*,pdk_source,body):
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,technology
    source=Path(pdk_source).resolve();stack=process_stack.manifest(source);rules=gate_escape_rules(source)
    cid=manifest['component_id'];target=Path(gds_path);current=deepcopy(scene);out=deepcopy(manifest)
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pairs=gate_pairs(normalized);pins={p['id']:p for p in normalized['terminals']}
    if body:
        for pair in pairs:
            identity=cid+'.'+pair['device']+'.TIE'
            pin=pins.get(identity)
            if (pin is None or pin['layer']!='Metal1' or pin['circuit_binding'].get('pin')!='b'
                    or pin['circuit_binding'].get('net')!='SUBSTRATE'):
                raise ValueError('Exact source MOS TIE body interface required')
            pair['escape_terminal_id']=identity;pair['net']='SUBSTRATE'
    kind='body' if body else 'gate';version=BODY_ESCAPE_VERSION if body else ESCAPE_VERSION
    def candidate(value):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':normalized}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],
                'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    layers={p['name']:p for p in stack['layers']};m1=layers['Metal1'];m2=layers['Metal2'];via=layers['Via1']
    layer_ids={name:f'gds:{row["gds_layer"]}:0' for name,row in [('metal1',m1),('metal2',m2),('via1',via)]}
    dbu=current['source']['precision_m']*1e6
    if abs(dbu-rules['grid_um'])>1e-9:raise ValueError('Exact source fabrication grid required')
    def region(outer,holes=()):return pya.Region(process_routing._polygon(outer,list(holes),dbu))
    baseline=target.with_name('phase-cell-before-'+kind+'-escapes.gds')
    if baseline.exists():raise FileExistsError('Gate escape baseline already retained')
    baseline.write_bytes(target.read_bytes());records=[]
    for pair in pairs:
        pin=pins[pair.get('escape_terminal_id',pair['terminal_ids'][1])]
        name='escape_'+pair['device']+('_TIE' if body else '_G')
        original=candidate(current);audit=process_routing.audit_component(original,cid)
        if audit['unexpected_multinet_groups']:raise ValueError('Existing geometric net join blocks gate escape')
        contacts={p['id']:p for p in audit['terminal_contacts']};contact=contacts[pin['id']]
        if contact['contact_status']!='resolved':raise ValueError('Actual source gate metal contact unresolved')
        shapes=list(physical_design.component_shapes(original,cid))
        screened_layers=set(layer_ids.values())|{f'gds:{layers[name]["gds_layer"]}:0' for name in ('Cont','Via2')}
        shape_regions=[(s,region(s['outer_um'],s['holes_um'])) for s in shapes if s['layer_id'] in screened_layers]
        allowed={sid for island in audit['conductive_islands'] if island['conductive_group_id']==contact['conductive_group_id'] for sid in island['source_shape_ids']}
        source_m1=pya.Region()
        for shape in shapes:
            if shape['id'] in allowed and shape['layer_id']==layer_ids['metal1']:
                source_m1+=region(shape['outer_um'],shape['holes_um'])
        record={'terminal_id':pin['id'],'intended_net':pair['net'],'status':'blocked','attempts':[],
                'body_access_verified':False,'physical_qualified':False,'source_geometry_modified':False}
        for proposal in gate_escape_candidates(pin,rules):
            errors=screen_gate_escape(proposal,shape_regions=shape_regions,source_m1=source_m1,allowed=allowed,
                dbu=dbu,bounds=current['bounds_um'],layer_ids=layer_ids,
                via2_id=f'gds:{layers["Via2"]["gds_layer"]}:0',cont_id=f'gds:{layers["Cont"]["gds_layer"]}:0',rules=rules)
            record['attempts'].append({'proposal':proposal,'diagnostics':errors,'geometric_screen_passed':not errors})
            if errors:continue
            kl=pya.Layout();kl.read(str(target));top=kl.cell(current['source']['top_cell']);cell=kl.create_cell(name)
            for mask_kind,layer in [('metal1',m1),('via1',via),('metal2',m2)]:
                cell.shapes(kl.layer(layer['gds_layer'],0)).insert(process_routing._polygon(proposal[mask_kind],[],kl.dbu))
            top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
            path=target.with_name(name+'.gds')
            if path.exists():raise FileExistsError('Gate escape candidate exists')
            kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=version)
            for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
                if field in current:updated[field]=deepcopy(current[field])
            preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
            added=[s for s in updated['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==name]
            for shape in added:shape['mapping']='source_'+kind+'_via1_escape_pending_extraction'
            after=process_routing.audit_component(candidate(updated),cid)
            validate_gate_route_partition(audit,after,[pin['id']])
            gate=next(p for p in after['terminal_contacts'] if p['id']==pin['id'])
            via_ids={cid+'.process.'+s['id'] for s in added if s['layer_id']==layer_ids['via1']}
            m2_ids={cid+'.process.'+s['id'] for s in added if s['layer_id']==layer_ids['metal2']}
            witnessed=[v for v in after['via_continuity'] if v['id'] in via_ids]
            landings=[i for i in after['conductive_islands'] if set(i['source_shape_ids'])&m2_ids]
            if (after['unexpected_multinet_groups'] or len(witnessed)!=1 or not witnessed[0]['conductive_union_admitted']
                    or len(landings)!=1 or landings[0]['conductive_group_id']!=gate['conductive_group_id']):
                raise ValueError('Reopened gate escape failed exact via/gate/landing connectivity checks')
            record.update(status='generated_'+kind+'_to_metal2_escape',source_geometry_modified=True,
                candidate_gds=str(path),via_continuity=witnessed[0],source_gate_contact=gate,
                landing={'id':cid+'.'+name+'.M2','physical_layer_id':m2['id'],'polygon_um':proposal['metal2'],
                    'anchor_um':proposal['center_um'],'intended_net':pair['net'],'is_wave_port':False,
                    'ownership':'external_access_partition_pending','physical_qualified':False})
            if body:record['source_body_metal_contact']=record.pop('source_gate_contact')
            target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve());current=updated
            break
        records.append(record)
    out[kind+'_escapes']={'generator_version':version,'rules':rules,'records':records,'baseline_gds':str(baseline),
        'generated_count':sum(r['status']=='generated_'+kind+'_to_metal2_escape' for r in records),
        'native_extraction':'not_run','body_access_verified':False,'physical_qualified':False,
        'limitations':['No resistor-to-gate M2 route','No body/return change','Added pad/via/stub parasitics and compact boundary unpartitioned','Full process DRC/LVS pending']}
    if body:
        out['body_escapes']['limitations']=['Source TIE to external Metal2 access only; parent substrate trunk absent',
            'Semiconductor body domain and finite substrate network not qualified',
            'GND signal returns remain separate; no ideal body short',
            'External pad/via parasitics and compact boundary unpartitioned; full DRC/LVS pending']
    return current,out


def route_phase_gate_metal2(scene,manifest,gds_path,*,pdk_source):
    """Opt-in resistor-output→Via1→Metal2→existing G landing connection.

    Operates on a new candidate's GDS only. Every accepted route is reopened;
    all original geometry/ownership and unrelated terminal partitions survive.
    Blocked proposals never modify the candidate's geometry.
    """
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,technology
    source=Path(pdk_source).resolve();stack=process_stack.manifest(source)
    rules=gate_metal2_rules(source);escape_rules=gate_escape_rules(source)
    target=Path(gds_path);current=deepcopy(scene);out=deepcopy(manifest);cid=manifest['component_id']
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pairs=gate_pairs(normalized);pins={p['id']:p for p in normalized['terminals']}
    escapes=manifest.get('gate_escapes',{}).get('records',[])
    if len(escapes)!=8 or {r['terminal_id'] for r in escapes}!={p['terminal_ids'][1] for p in pairs}:
        raise ValueError('Exact eight existing gate escape records required')
    if any(r['status']!='generated_gate_to_metal2_escape' for r in escapes):raise ValueError('All source gate escapes must exist')
    escapes={r['terminal_id']:r for r in escapes}
    dbu=current['source']['precision_m']*1e6
    if abs(dbu-rules['grid_um'])>1e-9:raise ValueError('Exact source fabrication grid required')
    layers={p['name']:p for p in stack['layers']}
    layer_ids={kind:f'gds:{layers[name]["gds_layer"]}:0' for kind,name in [('metal1','Metal1'),('metal2','Metal2'),('via1','Via1')]}
    if layer_ids['metal2']!=rules['source_masks']['metal2_drw']:raise ValueError('Stack and rule layer mismatch')
    def region(points,holes=()):return pya.Region(process_routing._polygon(points,list(holes),dbu))
    def candidate(value):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':normalized}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],
                'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    baseline=target.with_name('phase-cell-before-gate-metal2.gds')
    if baseline.exists():raise FileExistsError('Gate Metal2 baseline already retained')
    baseline.write_bytes(target.read_bytes());records=[]
    def screen_landing(proposal,shape_regions,allowed,source_m1):
        errors=screen_gate_escape(proposal,shape_regions=shape_regions,source_m1=source_m1,
            allowed=allowed,dbu=dbu,bounds=current['bounds_um'],layer_ids=layer_ids,
            via2_id=rules['source_masks']['via2_drw'],cont_id=f'gds:{layers["Cont"]["gds_layer"]}:0',rules=escape_rules)
        for shape,r in shape_regions:
            if shape['layer_id']==rules['source_masks']['metal2_filler'] and not (region(proposal['metal2']).sized(round(rules['wide_clearance_um']/dbu))&r).is_empty():
                errors.append({'code':'FOREIGN_METAL2_FILLER','object_ids':[shape['id']]})
        return errors
    # Reserve real, independently screened access sites for every resistor
    # before the first long wire. A late endpoint must not be covered merely
    # because its M1 conductor has no Via1 yet. These are negative keepouts;
    # source conductors/audits remain unchanged until a route is installed.
    initial=candidate(current);initial_audit=process_routing.audit_component(initial,cid)
    if initial_audit['unexpected_multinet_groups']:raise ValueError('Preexisting multinet join blocks access reservation')
    initial_contacts={p['id']:p for p in initial_audit['terminal_contacts']}
    initial_shapes=list(physical_design.component_shapes(initial,cid))
    planning_regions=[(s,region(s['outer_um'],s['holes_um'])) for s in initial_shapes]
    reservations={}
    for pair in pairs:
        terminal_id=pair['terminal_ids'][0];pin=pins[terminal_id];contact=initial_contacts[terminal_id]
        if contact['contact_status']!='resolved':raise ValueError('Unresolved resistor cannot reserve a landing')
        allowed={sid for island in initial_audit['conductive_islands']
            if island['conductive_group_id']==contact['conductive_group_id'] for sid in island['source_shape_ids']}
        source_m1=pya.Region()
        for shape,r in planning_regions:
            if shape['id'] in allowed and shape['layer_id']==layer_ids['metal1']:source_m1+=r
        foreign=[s['outer_um'] for s,r in planning_regions if s['id'] not in allowed
            and s['layer_id'] in (rules['source_masks']['metal2_drw'],rules['source_masks']['metal2_filler'])]
        reservation={'terminal_id':terminal_id,'intended_net':pair['net'],'proposal':None,'attempts':[],
            'role':'negative_route_keepout_only','installation_status':'not_installed','physical_qualified':False}
        for proposal in resistor_escape_candidates(pin,escape_rules,metal2_obstacles=foreign,clearance_um=rules['wide_clearance_um']):
            errors=screen_landing(proposal,planning_regions,allowed,source_m1)
            reservation['attempts'].append({'proposal':proposal,'diagnostics':errors})
            if errors:continue
            reservation['proposal']=proposal
            for kind in ('metal1','via1','metal2'):
                shape={'id':'reservation.'+terminal_id+'.'+kind,'layer_id':layer_ids[kind],
                    'outer_um':proposal[kind],'holes_um':[],'ownership':'negative_route_keepout_only'}
                planning_regions.append((shape,region(proposal[kind])))
            break
        reservations[terminal_id]=reservation
    for pair in pairs:
        ids=pair['terminal_ids'];pin=pins[ids[0]];name='bias_metal2_'+pair['device']
        source_candidate=candidate(current);before=process_routing.audit_component(source_candidate,cid)
        if before['unexpected_multinet_groups']:raise ValueError('Preexisting multinet join blocks gate route')
        contacts={p['id']:p for p in before['terminal_contacts']}
        if any(contacts[i]['contact_status']!='resolved' for i in ids):raise ValueError('Exact route endpoint contact unresolved')
        endpoint_groups={contacts[i]['conductive_group_id'] for i in ids}
        record={'device':pair['device'],'terminal_ids':ids,'intended_net':pair['net'],'status':'blocked',
            'source_geometry_modified':False,'physical_qualified':False,'body_access_verified':False,'landing_attempts':[]}
        if len(endpoint_groups)!=2:raise ValueError('Gate Metal2 variant requires separate source resistor/gate groups')
        shapes=list(physical_design.component_shapes(source_candidate,cid))
        shape_regions=[(s,region(s['outer_um'],s['holes_um'])) for s in shapes]
        islands=before['conductive_islands'];island_groups={i['id']:i['conductive_group_id'] for i in islands}
        allowed={sid for i in islands if i['conductive_group_id'] in endpoint_groups for sid in i['source_shape_ids']}
        resistor_allowed={sid for i in islands if i['conductive_group_id']==contacts[ids[0]]['conductive_group_id'] for sid in i['source_shape_ids']}
        source_m1=pya.Region();gate_m2=pya.Region()
        for shape,r in shape_regions:
            if shape['id'] in resistor_allowed and shape['layer_id']==layer_ids['metal1']:source_m1+=r
            if shape['id'] in allowed-resistor_allowed and shape['layer_id']==layer_ids['metal2']:gate_m2+=r
        landing=escapes[ids[1]]['landing'];end=landing['anchor_um']
        if landing['intended_net']!=pair['net'] or landing['physical_layer_id']!=layers['Metal2']['id']:
            raise ValueError('Existing gate landing intent/layer mismatch')
        claimed=region(landing['polygon_um']);anchor_box=pya.Region(pya.Box(round(end[0]/dbu)-1,round(end[1]/dbu)-1,round(end[0]/dbu)+1,round(end[1]/dbu)+1))
        if claimed.is_empty() or not (claimed-gate_m2).is_empty() or not (anchor_box-claimed).is_empty():
            raise ValueError('Existing gate landing lacks exact source-group metal support')
        reservation=reservations[ids[0]];selected=deepcopy(reservation['proposal'])
        if selected is None:
            record['reason']='NO_SOURCE_SUPPORTED_RESISTOR_RESERVATION';records.append(record);continue
        errors=screen_landing(selected,shape_regions,resistor_allowed,source_m1)
        record['landing_attempts'].append({'proposal':selected,'diagnostics':errors,'scope':'actual_current_geometry_recheck'})
        if errors:
            reservation['installation_status']='actual_geometry_rejected'
            record['reason']='RESERVED_LANDING_ACTUAL_GEOMETRY_BLOCKED';records.append(record);continue
        allowed_vias={v['id'] for v in before['via_continuity'] if v['conductive_union_admitted'] and v['contacts']
            and all(island_groups.get(c['island_id']) in endpoint_groups for c in v['contacts'])}
        forbidden=metal2_route_obstacles(shape_regions,allowed_shape_ids=allowed,allowed_via_ids=allowed_vias,rules=rules,dbu=dbu)
        forbidden=(forbidden+reserved_landing_obstacles(reservations,current_terminal_id=ids[0],rules=rules,dbu=dbu)).merged()
        route=plan_metal2_path(selected['center_um'],end,forbidden=forbidden,bounds=current['bounds_um'],width_um=rules['width_um'],dbu=dbu)
        record.update(resistor_landing=selected,route=route)
        if route['status']!='proposed':record['reason']=route['reason'];records.append(record);continue
        polygons=[];path=route['centerline_um'];h=rules['width_um']/2
        for a,b in zip(path,path[1:]):
            x0,y0=min(a[0],b[0])-h,min(a[1],b[1])-h;x1,y1=max(a[0],b[0])+h,max(a[1],b[1])+h
            polygons.append([[round(x0,9),round(y0,9)],[round(x1,9),round(y0,9)],[round(x1,9),round(y1,9)],[round(x0,9),round(y1,9)]])
        wire=region(selected['metal2'])
        for polygon in polygons:wire+=region(polygon)
        if not (wire&forbidden).is_empty() or wire.merged().area()*dbu**2<rules['minimum_area_um2']:
            record['reason']='FINAL_ROUTE_CLEARANCE_OR_AREA';records.append(record);continue
        kl=pya.Layout();kl.read(str(target));top=kl.cell(current['source']['top_cell'])
        if kl.cell(name) is not None:raise ValueError('Gate Metal2 cell identity already exists')
        cell=kl.create_cell(name)
        for kind,layer in [('metal1','Metal1'),('via1','Via1'),('metal2','Metal2')]:
            cell.shapes(kl.layer(layers[layer]['gds_layer'],0)).insert(process_routing._polygon(selected[kind],[],kl.dbu))
        for polygon in polygons:cell.shapes(kl.layer(layers['Metal2']['gds_layer'],0)).insert(process_routing._polygon(polygon,[],kl.dbu))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path_gds=target.with_name(name+'.gds')
        if path_gds.exists():raise FileExistsError('Gate Metal2 candidate already exists')
        kl.write(str(path_gds));updated=layout.import_gds(path_gds,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=GATE_M2_VERSION)
        for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant'):
            if field in current:updated[field]=deepcopy(current[field])
        preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
        for shape in updated['flattened_shapes']:
            if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='source_gate_metal2_bias_pending_extraction'
        after=process_routing.audit_component(candidate(updated),cid)
        try:validate_gate_route_partition(before,after,ids)
        except ValueError as exc:
            record.update(reason='REOPENED_PARTITION_REJECTED',detail=str(exc),rejected_candidate_gds=str(path_gds));records.append(record);continue
        new_vias=[v for v in after['via_continuity'] if name in v['id']]
        if len(new_vias)!=1 or not new_vias[0]['conductive_union_admitted']:
            record.update(reason='REOPENED_VIA_REJECTED',rejected_candidate_gds=str(path_gds));records.append(record);continue
        record.update(status='generated_resistor_to_gate_metal2',source_geometry_modified=True,
            candidate_gds=str(path_gds),reopened_terminal_partition_verified=True,via_continuity=new_vias[0])
        reservation['installation_status']='installed_and_reopened_geometrically_verified'
        target.write_bytes(path_gds.read_bytes());updated['source']['path']=str(target.resolve());current=updated;records.append(record)
    out['gate_metal2_routes']={'generator_version':GATE_M2_VERSION,'rules':rules,'records':records,'baseline_gds':str(baseline),
        'landing_reservations':reservations,
        'connected_route_count':sum(r['status']=='generated_resistor_to_gate_metal2' for r in records),
        'native_extraction':'not_run','physical_qualified':False,'body_access_verified':False,
        'limitations':['Full DRC/LVS pending','Route/via parasitics and compact boundary unpartitioned','No body or return closure','No RF qualification']}
    return current,out


def route_phase_gate_metal3(scene,manifest,gds_path,*,pdk_source):
    """Only the residual m_out_dly_ser pair; preserve seven existing M2 routes."""
    import math,pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,technology
    source=Path(pdk_source).resolve();stack=process_stack.manifest(source)
    rules=gate_metal3_rules(source);escape_rules=gate_escape_rules(source)
    target=Path(gds_path);out=deepcopy(manifest);cid=manifest['component_id'];current=deepcopy(scene)
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pairs=gate_pairs(normalized);pair=next(p for p in pairs if p['device']=='m_out_dly_ser');ids=pair['terminal_ids']
    records=manifest.get('gate_metal2_routes',{}).get('records',[])
    if len(records)!=8 or {r['device'] for r in records}!={p['device'] for p in pairs}:
        raise ValueError('Exact preceding eight-pair M2 routing report required')
    if ({r['device'] for r in records if r['status']=='generated_resistor_to_gate_metal2'}
            !={p['device'] for p in pairs if p['device']!='m_out_dly_ser'}):
        raise ValueError('Only one residual output delay-series bridge is supported')
    pins={p['id']:p for p in normalized['terminals']};layers={p['name']:p for p in stack['layers']}
    layer_ids={kind:f'gds:{layers[name]["gds_layer"]}:0' for kind,name in [('metal1','Metal1'),('metal2','Metal2'),('via1','Via1')]}
    for name,symbol in [('Metal2','metal2_drw'),('Metal3','metal3_drw'),('Via2','via2_drw'),('Via3','via3_drw')]:
        if f'gds:{layers[name]["gds_layer"]}:0'!=rules['source_masks'][symbol]:raise ValueError('Bridge stack/deck mask mismatch')
    dbu=scene['source']['precision_m']*1e6
    if abs(dbu-rules['grid_um'])>1e-9:raise ValueError('Exact bridge fabrication grid required')
    def region(points,holes=()):return pya.Region(process_routing._polygon(points,list(holes),dbu))
    def candidate(value):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':normalized}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],
                'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    original=candidate(current);before=process_routing.audit_component(original,cid)
    contacts={p['id']:p for p in before['terminal_contacts']}
    if before['unexpected_multinet_groups']:raise ValueError('Preexisting join blocks residual bridge')
    for existing in pairs:
        old_ids=existing['terminal_ids']
        if any(contacts[i]['contact_status']!='resolved' for i in old_ids):raise ValueError('Source gate/resistor contact unresolved')
        same=contacts[old_ids[0]]['conductive_group_id']==contacts[old_ids[1]]['conductive_group_id']
        if same!=(existing['device']!='m_out_dly_ser'):raise ValueError('Actual source partition differs from seven-route prerequisite')
    shapes=list(physical_design.component_shapes(original,cid));shape_regions=[(s,region(s['outer_um'],s['holes_um'])) for s in shapes]
    resistor_group=contacts[ids[0]]['conductive_group_id'];gate_group=contacts[ids[1]]['conductive_group_id']
    r_allowed={sid for i in before['conductive_islands'] if i['conductive_group_id']==resistor_group for sid in i['source_shape_ids']}
    g_allowed={sid for i in before['conductive_islands'] if i['conductive_group_id']==gate_group for sid in i['source_shape_ids']}
    source_m1=pya.Region();gate_m2=pya.Region()
    for shape,r in shape_regions:
        if shape['id'] in r_allowed and shape['layer_id']==layer_ids['metal1']:source_m1+=r
        if shape['id'] in g_allowed and shape['layer_id']==layer_ids['metal2']:gate_m2+=r
    reservation=manifest['gate_metal2_routes'].get('landing_reservations',{}).get(ids[0],{})
    selected=deepcopy(reservation.get('proposal'))
    if selected is None or reservation.get('intended_net')!=pair['net']:raise ValueError('Exact source resistor reservation required')
    # Regenerate source-supported candidates rather than trusting edited metadata.
    foreign=[s['outer_um'] for s in shapes if s['id'] not in r_allowed
        and s['layer_id'] in (rules['source_masks']['metal2_drw'],rules['source_masks']['metal2_filler'])]
    admitted=resistor_escape_candidates(pins[ids[0]],escape_rules,metal2_obstacles=foreign,clearance_um=rules['metal_clearance_um'])
    if selected not in admitted:raise ValueError('Reserved resistor landing is not a source-derived candidate')
    gate_records=[r for r in manifest['gate_escapes']['records'] if r['terminal_id']==ids[1]]
    if len(gate_records)!=1:raise ValueError('Exact residual gate landing required')
    landing=gate_records[0]['landing'];end=landing['anchor_um'];start=selected['center_um']
    if landing['intended_net']!=pair['net'] or landing['physical_layer_id']!=layers['Metal2']['id']:
        raise ValueError('Residual gate landing intent mismatch')
    if region(landing['polygon_um']).is_empty() or not (region(landing['polygon_um'])-gate_m2).is_empty():
        raise ValueError('Residual gate landing has no exact source group support')
    report={'generator_version':GATE_M3_VERSION,'device':pair['device'],'terminal_ids':ids,'intended_net':pair['net'],
        'status':'blocked','rules':rules,'source_geometry_modified':False,'physical_qualified':False,'body_access_verified':False,
        'native_extraction':'not_run','ownership':'external_access_partition_pending',
        'limitations':['Full DRC/LVS/PEX pending','Bridge parasitics and compact boundary unpartitioned','No body or RF qualification']}
    out['gate_metal3_bridge']=report
    errors=screen_gate_escape(selected,shape_regions=shape_regions,source_m1=source_m1,allowed=r_allowed,
        dbu=dbu,bounds=current['bounds_um'],layer_ids=layer_ids,via2_id=rules['source_masks']['via2_drw'],
        cont_id=f'gds:{layers["Cont"]["gds_layer"]}:0',rules=escape_rules)
    # Strict M2 lower landing isolation, including filler, beyond the short-pad subset.
    for shape,r in shape_regions:
        if shape['id'] not in r_allowed and shape['layer_id'] in (rules['source_masks']['metal2_drw'],rules['source_masks']['metal2_filler']):
            if not (region(selected['metal2']).sized(math.ceil(rules['metal_clearance_um']/dbu-1e-8))&r).is_empty():
                errors.append({'code':'RESISTOR_M2_FOREIGN_CLEARANCE','object_ids':[shape['id']]})
    report['resistor_landing']=selected;report['landing_diagnostics']=errors
    if errors:return current,out
    forbidden=pya.Region();masks=rules['source_masks']
    for shape,r in shape_regions:
        if shape['layer_id'] in (masks['metal3_drw'],masks['metal3_filler']):
            forbidden+=r.sized(math.ceil(rules['metal_clearance_um']/dbu-1e-8))
        elif shape['layer_id'] in (masks['via2_drw'],masks['via3_drw']):forbidden+=r.sized(1)
    route=plan_metal2_path(start,end,forbidden=forbidden.merged(),bounds=current['bounds_um'],width_um=rules['wire_width_um'],dbu=dbu)
    report['route']=route
    if route['status']!='proposed':return current,out
    def square(center,width):
        x,y=center;h=width/2
        return [[round(x-h,9),round(y-h,9)],[round(x+h,9),round(y-h,9)],
                [round(x+h,9),round(y+h,9)],[round(x-h,9),round(y+h,9)]]
    metal=[square(p,rules['pad_width_um']) for p in (start,end)]
    vias=[square(p,rules['via_width_um']) for p in (start,end)];h=rules['wire_width_um']/2
    for a,b in zip(route['centerline_um'],route['centerline_um'][1:]):
        x0,y0=min(a[0],b[0])-h,min(a[1],b[1])-h;x1,y1=max(a[0],b[0])+h,max(a[1],b[1])+h
        metal.append([[round(x0,9),round(y0,9)],[round(x1,9),round(y0,9)],[round(x1,9),round(y1,9)],[round(x0,9),round(y1,9)]])
    errors=screen_metal3_bridge(metal_polygons=metal,via_polygons=vias,lower_regions=[region(selected['metal2']),gate_m2],
        shape_regions=shape_regions,rules=rules,dbu=dbu,bounds=current['bounds_um'])
    report.update(metal3_polygons_um=metal,via2_polygons_um=vias,bridge_diagnostics=errors)
    if errors:return current,out
    baseline=target.with_name('phase-cell-before-gate-metal3.gds')
    if baseline.exists():raise FileExistsError('Bridge baseline already exists')
    baseline.write_bytes(target.read_bytes());name='bias_metal3_m_out_dly_ser'
    kl=pya.Layout();kl.read(str(target));top=kl.cell(current['source']['top_cell'])
    if kl.cell(name) is not None:raise ValueError('Bridge cell already exists')
    cell=kl.create_cell(name)
    for kind,layer in [('metal1','Metal1'),('via1','Via1'),('metal2','Metal2')]:
        cell.shapes(kl.layer(layers[layer]['gds_layer'],0)).insert(process_routing._polygon(selected[kind],[],kl.dbu))
    for polygon in metal:cell.shapes(kl.layer(layers['Metal3']['gds_layer'],0)).insert(process_routing._polygon(polygon,[],kl.dbu))
    for polygon in vias:cell.shapes(kl.layer(layers['Via2']['gds_layer'],0)).insert(process_routing._polygon(polygon,[],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Bridge candidate already exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=GATE_M3_VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant'):
        if field in current:updated[field]=deepcopy(current[field])
    preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='source_gate_metal3_bridge_pending_extraction'
    after=process_routing.audit_component(candidate(updated),cid)
    try:validate_gate_route_partition(before,after,ids)
    except ValueError as exc:
        report.update(reason='REOPENED_PARTITION_REJECTED',detail=str(exc),rejected_candidate_gds=str(path));return current,out
    new_vias=[v for v in after['via_continuity'] if name in v['id']]
    if len(new_vias)!=3 or not all(v['conductive_union_admitted'] for v in new_vias):
        report.update(reason='REOPENED_VIA_REJECTED',rejected_candidate_gds=str(path));return current,out
    target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    report.update(status='generated_resistor_to_gate_metal3_bridge',source_geometry_modified=True,
        baseline_gds=str(baseline),candidate_gds=str(path),reopened_terminal_partition_verified=True,via_continuity=new_vias,
        previously_connected_pairs_preserved=7,geometrically_connected_gate_pairs=8)
    return updated,out


def preserve_route_ownership(before,after,*,new_route_cell,component_id):
    """Retain every preexisting polygon's exact occurrence ownership metadata.

    Shape IDs may be renumbered during GDS import. Polygon coordinates, layer,
    holes and hierarchy occurrence must match; no bbox or nearest match is used.
    """
    metadata=('instance_id','ownership','external_em_included','mapping')
    def ring(points):
        values=[tuple(p) for p in points]
        if len(values)>1 and values[0]==values[-1]:values.pop()
        if len(values)<3:raise ValueError('Source polygon ring is incomplete')
        def rotate(seq):
            start=min(range(len(seq)),key=seq.__getitem__)
            return tuple(seq[start:]+seq[:start])
        return min(rotate(values),rotate(list(reversed(values))))
    def key(shape):
        return (shape['cell_path'],shape['layer_id'],ring(shape['outer_um']),
                tuple(sorted(ring(h) for h in shape.get('holes_um',[]))))
    originals={}
    for shape in before['flattened_shapes']:
        value={k:deepcopy(shape[k]) for k in metadata if k in shape}
        originals.setdefault(key(shape),[]).append(value)
    for values in originals.values():
        if any(value!=values[0] for value in values):
            raise ValueError('Coincident source polygons have ambiguous ownership')
    for shape in after['flattened_shapes']:
        identity=key(shape)
        if originals.get(identity):
            value=originals[identity].pop()
            for field in metadata:shape.pop(field,None)
            shape.update(value)
        elif shape['cell_path'].rsplit(':',1)[-1]==new_route_cell:
            shape.update(instance_id=component_id+'.'+new_route_cell,ownership='passive_em_pending',
                external_em_included=False,mapping='source_gate_route_verified_endpoints')
        else:raise ValueError('Reopened route changed an original polygon or hierarchy occurrence')
    if any(originals.values()):raise ValueError('Reopened route omitted preexisting physical geometry')
    return after


def gate_pairs(manifest):
    """Exact eight resistor-output to MOS-gate identities; no name/net guessing."""
    from . import phase_cell
    cid=manifest['component_id'];pins={t['id']:t for t in manifest['terminals']}
    if len(pins)!=len(manifest['terminals']):raise ValueError('Duplicate phase terminal identity')
    expected={cid+'.'+row[0] for row in phase_cell.DEVICES}
    if (len(manifest['devices'])!=8 or {d['id'] for d in manifest['devices']}!=expected
            or len(manifest['gate_resistors'])!=8
            or {d['id'] for d in manifest['gate_resistors']}!={i+'_gate' for i in expected}):
        raise ValueError('Exactly eight source MOS devices and gate resistors required')
    result=[]
    for device,role,branch,drain,source,gate in phase_cell.DEVICES:
        ids=[cid+'.'+device+'_gate.MINUS0',cid+'.'+device+'.G'];net='g_'+device
        if any(i not in pins for i in ids):raise ValueError('Exact gate/resistor terminal missing')
        if any(pins[i]['circuit_binding']['net']!=net or pins[i]['layer']!='Metal1' for i in ids):
            raise ValueError('Gate route endpoints must retain their same intended net and Metal1 layer')
        if pins[ids[0]]['circuit_binding']['pin']!='2' or pins[ids[1]]['circuit_binding']['pin']!='g':
            raise ValueError('Gate bias route cannot substitute resistor input or MOS source/drain')
        result.append({'device':device,'net':net,'terminal_ids':ids})
    return result


def gate_paths(a,b,bounds,margin):
    """Finite deterministic Manhattan alternatives, all still require screening."""
    raw=[[a,[b[0],a[1]],b],[a,[a[0],b[1]],b]]
    for x in (bounds[0]+margin,bounds[2]-margin):raw.append([a,[x,a[1]],[x,b[1]],b])
    for y in (bounds[1]+margin,bounds[3]-margin):raw.append([a,[a[0],y],[b[0],y],b])
    paths=[]
    for path in raw:
        clean=[]
        for point in path:
            point=[round(v,9) for v in point]
            if not clean or point!=clean[-1]:clean.append(point)
        if len(clean)>=2 and clean not in paths:paths.append(clean)
    return paths


def route_phase_gate_bias(scene,manifest,gds_path,*,pdk_source):
    """Opt-in same-layer real geometry; blocked alternatives remain evidence.

    Only the new build's output is modified. Each accepted route is screened,
    written to a separate candidate GDS, reopened and audited before adoption.
    No metal/via jump, source tie or full gate-control closure is inferred.
    """
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,technology
    source=Path(pdk_source).resolve();cid=manifest['component_id'];stack=process_stack.manifest(source)
    pdk_root=source.parents[4];rules=process_routing_egress.planar_rules(pdk_root,'Metal1')
    grid=rules['grid_um'];width=rules['minimum_width_um']
    # Even-grid width permits a centered conductor with all edges on the grid.
    import math
    width=math.ceil(width/(2*grid)-1e-9)*2*grid
    margin=math.ceil((rules['clearance_um']+width)/grid)*grid
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,gds_path,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=gds_path)
    pairs=gate_pairs(normalized);pins={t['id']:t for t in normalized['terminals']}
    target=Path(gds_path);base_path=target.with_name('phase-cell-before-gate-routes.gds')
    if base_path.exists():raise FileExistsError('Gate route baseline already exists')
    base_path.write_bytes(target.read_bytes())
    current=deepcopy(scene);records=[]
    def candidate(value):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':normalized}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],
                'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    initial=process_routing.audit_component(candidate(current),cid)
    if initial['unexpected_multinet_groups']:raise ValueError('Preexisting geometric net joins block gate repair')
    for pair in pairs:
        name='route_'+pair['device']+'_gate';ids=pair['terminal_ids'];net=pair['net']
        record={'generator_version':GATE_VERSION,'endpoints':ids,'net':net,'status':'blocked',
            'attempts':[],'source_geometry_modified':False,'native_rf_launches':0,'physical_qualified':False,
            'drc':'not_run','lvs':'not_run','body_access_verified':False}
        before=process_routing.audit_component(candidate(current),cid)
        a,b=[[round(v*1e6,9) for v in pins[i]['position_m'][:2]] for i in ids]
        for path in gate_paths(a,b,scene['bounds_um'],margin):
            request={'id':cid+'.'+name,'terminal_ids':ids,'centerline_um':path,'width_um':width,'return_terminal_id':None}
            try:proposal=process_routing_egress.propose(candidate(current),cid,request,pdk_source=pdk_root)
            except ValueError as exc:
                record['attempts'].append({'request':request,'status':'rejected_precondition','detail':str(exc)})
                continue
            record['attempts'].append(proposal)
            if not proposal['geometric_screen_passed']:continue
            kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
            route=kl.create_cell(name);layer=kl.layer(8,0)
            for shape in proposal['proposed_shapes']:
                if shape['layer_id']!='gds:8:0':raise ValueError('Gate proposal changed physical metal')
                route.shapes(layer).insert(process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu))
            top.insert(pya.CellInstArray(route.cell_index(),pya.Trans()))
            proposal_path=target.with_name(name+'.gds')
            if proposal_path.exists():raise FileExistsError('Gate route candidate already exists')
            kl.write(str(proposal_path))
            updated=layout.import_gds(proposal_path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=GATE_VERSION)
            for key in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant'):
                if key in current:updated[key]=deepcopy(current[key])
            preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
            after=process_routing.audit_component(candidate(updated),cid)
            contacts={t['id']:t for t in after['terminal_contacts']}
            def parts(audit):return len(next(n for n in audit['nets'] if n['net']==net)['conductive_group_ids'])
            if (after['unexpected_multinet_groups'] or any(contacts[i]['contact_status']!='resolved' for i in ids)
                    or contacts[ids[0]]['conductive_group_id']!=contacts[ids[1]]['conductive_group_id']
                    or parts(after)!=parts(before)-1):
                raise ValueError('Reopened gate route failed exact endpoint/foreign-net/partition checks')
            record.update(status='generated_endpoint_connection',route_cell=name,source_geometry_modified=True,
                candidate_gds=str(proposal_path),before_net_partition_count=parts(before),after_net_partition_count=parts(after),
                after_unexpected_join_count=0,claim='One exact resistor-output to gate conductor; selector supply/body/return and parasitics remain unresolved')
            target.write_bytes(proposal_path.read_bytes());updated['source']['path']=str(target.resolve());current=updated
            break
        if record['status']=='blocked':record['remaining']='No screened Metal1 path; upper-layer landing/via/enclosure/clearance and return partition not admitted'
        records.append(record)
    manifest['gate_bias_routes']={'generator_version':GATE_VERSION,'requested':True,'routes':records,
        'connected_route_count':sum(r['status']=='generated_endpoint_connection' for r in records),
        'baseline_gds':str(base_path),'physical_qualified':False,'native_extraction':'not_run',
        'limitations':['Selector-to-resistor PLUS0 network unconnected','No new body contact or shared return',
                      'Interconnect parasitic ownership/extraction and process DRC/LVS remain unqualified']}
    manifest['connectivity']['gate_bias_route_observation']='See gate_bias_routes; exact local pairs only, full gate/control network remains incomplete'
    return current,manifest


def route_pa_base_bias(scene,manifest,gds_path,stack,*,pdk_source,component_id,design_revision_id,architecture):
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import technology
    allowed_hierarchy={'npn13G3','CQ1','LQ1','R1','C13','route_base_bias'}
    if 'pa_feedback_recipe' in manifest:
        from . import amplifier_feedback_topology as feedback
        from metaclaw_core.rfdesign.records import same
        recorded=manifest['pa_feedback_recipe']
        expected=feedback.recipe(pdk_source,recorded.get('variant'))
        if not same(recorded,expected):
            raise ValueError('PA feedback source recipe changed before base bridge')
        allowed_hierarchy.update(p['id'] for p in expected['parts'])
    before_scene=deepcopy(scene)
    def candidate(current):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':design_revision_id,'architecture':architecture,'process_stack':stack,
            'masters':{'local_master':{'source_component_id':component_id,'kind':'amplifier','scene':current,'manifest':manifest}},
            'components':[{'component_id':component_id,'master_id':'local_master','translation_um':[0.,0.],
                           'reserved_bounds_um':scene['bounds_um']}]}
    current=candidate(scene);before=process_routing.audit_component(current,component_id)
    ids=[component_id+'.npn13G3.B',component_id+'.R1.MINUS0']
    terminals={p['id']:p for p in manifest['terminals']}
    a,b=[[round(v*1e6,9) for v in terminals[k]['position_m']] for k in ids]
    middle=[b[0],a[1]]
    request={'id':component_id+'.route_base_bias','terminal_ids':ids,
        'centerline_um':[a,middle,b],'width_um':.16,'return_terminal_id':None}
    proposal=process_routing_egress.propose(current,component_id,request,pdk_source=Path(pdk_source).parents[4])
    record={'generator_version':VERSION,'endpoints':ids,'net':'BASE','proposal':proposal,
            'status':'blocked','native_rf_launches':0,'physical_qualified':False,'drc':'not_run','lvs':'not_run'}
    if not proposal['geometric_screen_passed']:
        manifest['local_route_repairs']=[record]
        return scene,manifest
    kl=pya.Layout();kl.read(str(gds_path));top=kl.cell(scene['source']['top_cell'])
    route=kl.create_cell('route_base_bias');index=kl.layer(8,0)
    for shape in proposal['proposed_shapes']:
        polygon=process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu)
        route.shapes(index).insert(polygon)
    top.insert(pya.CellInstArray(route.cell_index(),pya.Trans()))
    # Reimport the candidate GDS before accepting its changed connectivity.
    routed_path=Path(gds_path).with_name('amplifier-routed.gds');kl.write(str(routed_path))
    updated=layout.import_gds(routed_path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    updated['parameters']=scene['parameters'];updated['component_id']=component_id
    for shape in updated['flattened_shapes']:
        local=shape['cell_path'].rsplit(':',1)[-1]
        if local not in allowed_hierarchy:raise ValueError('Repair introduced unknown hierarchy')
        shape['instance_id']=component_id+'.'+local
        shape['ownership']='compact_model' if local=='npn13G3' else 'passive_em_pending'
        shape['external_em_included']=False
        shape['mapping']='source_route_verified_endpoints' if local=='route_base_bias' else 'generated_unrouted'
    after=process_routing.audit_component(candidate(updated),component_id)
    contacts={p['id']:p for p in after['terminal_contacts']}
    if contacts[ids[0]]['conductive_group_id']!=contacts[ids[1]]['conductive_group_id']:
        raise ValueError('Regenerated GDS did not connect exact requested base/bias endpoints')
    if after['unexpected_multinet_groups']:
        raise ValueError('Regenerated repair creates a conductive net short')
    def base_parts(audit):return len(next(n for n in audit['nets'] if n['net']=='BASE')['conductive_group_ids'])
    if base_parts(after)!=base_parts(before)-1:raise ValueError('Repair did not reduce BASE partitions by exactly one')
    record.update(status='generated_endpoint_connection',source_geometry_modified=True,
        before_base_partition_count=base_parts(before),after_base_partition_count=base_parts(after),
        after_unexpected_join_count=0,remaining_base_open=True,
        claim='One exact BASE bridge generated; remaining capacitor-base access, returns and all RF gates unresolved')
    manifest['local_route_repairs']=[record]
    # Only the owned new-generation target is replaced. Historical artifacts
    # are never inputs to this function and remain untouched.
    kl.write(str(gds_path))
    updated['source']['path']=str(Path(gds_path).resolve())
    return updated,manifest
