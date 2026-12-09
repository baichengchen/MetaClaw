"""Bounded planar routing proposals against exact source process geometry.

No canonical adoption, antipad cutting, via invention, compact-access exclusion,
RF extraction or solver execution. Local width/spacing checks are not foundry DRC.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
from . import physical_design, process_routing

RULE_PATH=Path('ihp-sg13g2/libs.tech/klayout/tech/drc/rule_decks/sg13g2_tech_default.json')


def planar_rules(pdk_source,layer_name):
    """Read the pinned checkout's exact table; never substitute generic rules."""
    path=Path(pdk_source)/RULE_PATH
    if path.stat().st_size>1024**2:raise ValueError('Oversize process rule table')
    table=json.loads(path.read_text(encoding='utf-8'))['drc_rules']
    if layer_name=='Metal1':keys=['M1_a','M1_b','M1_e','M1_f']
    elif layer_name=='TopMetal2':keys=['TM2_a','TM2_b','TM2_bR']
    else:raise ValueError('Planar proposal currently supports Metal1 and TopMetal2 only')
    values={key:float(table[key]) for key in ['grid']+keys}
    if any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError('Invalid process rule')
    return {'source_path':str(path.resolve()),'source_rule_ids':keys,'raw_values_um':values,
        'grid_um':values['grid'],'minimum_width_um':values[keys[0]],
        # Apply even conditional/recommended spacing everywhere: conservative
        # local screening; no assertion that every foundry rule was evaluated.
        'clearance_um':max(values[k] for k in keys[1:]),
        'scope':'Source-table minimum width and conservative maximum selected spacing; full DRC not run'}


def propose(candidate,component_id,request,*,pdk_source):
    """Return deterministic real polygon proposals plus precise rejection reasons.

    End may be a same-net source terminal or a free landing; the latter never
    closes a declared net. Input path uses the candidate's global XY micrometres.
    The optional return terminal must name an actual existing net-zero conductor.
    """
    import pya
    required={'id','terminal_ids','centerline_um','width_um','return_terminal_id'}
    if not isinstance(request,dict) or set(request)!=required:raise ValueError('Closed planar route request required')
    identity=request['id']
    if not isinstance(identity,str) or not identity or len(identity)>100 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.' for c in identity):
        raise ValueError('Stable route identifier required')
    report=process_routing.audit_component(candidate,component_id)
    terminals={p['id']:p for p in report['lowering']['device_terminals']}
    contacts={p['id']:p for p in report['terminal_contacts']}
    ids=request['terminal_ids']
    if not isinstance(ids,list) or not 1<=len(ids)<=2 or len(set(ids))!=len(ids) or any(i not in terminals for i in ids):
        raise ValueError('One source or two distinct exact terminal IDs required')
    selected=[terminals[i] for i in ids]
    if any(contacts[i]['contact_status']!='resolved' for i in ids):raise ValueError('Source terminal contact unresolved')
    layer_id=selected[0]['physical_layer_id'];net=selected[0]['circuit_binding']['net']
    if any(p['physical_layer_id']!=layer_id or p['circuit_binding']['net']!=net for p in selected):
        raise ValueError('Planar endpoints require the same actual layer and net; no implicit via or bridge')
    layers={p['id']:p for p in candidate['process_stack']['layers']};layer=layers[layer_id]
    rules=planar_rules(pdk_source,layer['name']);grid=rules['grid_um']
    width=request['width_um'];path=request['centerline_um']
    if isinstance(width,bool) or not isinstance(width,(int,float)) or not math.isfinite(width) or width<=0:raise ValueError('Finite positive width required')
    if not isinstance(path,list) or not 2<=len(path)<=32 or any(not isinstance(p,list) or len(p)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) for p in path):
        raise ValueError('Bounded finite Manhattan path required')
    anchors=[[v*1e6 for v in t['position_m'][:2]] for t in selected]
    if any(abs(v-w)>1e-7 for v,w in zip(path[0],anchors[0])) or len(ids)==2 and any(abs(v-w)>1e-7 for v,w in zip(path[-1],anchors[1])):
        raise ValueError('Route endpoint differs from exact source terminal anchor')
    if any((a[0]==b[0])==(a[1]==b[1]) for a,b in zip(path,path[1:])):raise ValueError('Nonzero Manhattan segments required')
    component=next(x for x in candidate['components'] if x['component_id']==component_id)
    master=candidate['masters'][component['master_id']]
    precision=master['scene']['source']['precision_m'];dbu=precision*1e6
    shapes=list(physical_design.component_shapes(candidate,component_id))
    if any(s['id']==identity or s['id'].startswith(identity+'.') for s in shapes):raise ValueError('Route ID collides with source geometry')
    errors=[];blocks=[]
    def error(code,detail,objects=()):errors.append({'code':code,'detail':detail,'object_ids':list(objects)})
    if width<rules['minimum_width_um']:error('ROUTE_WIDTH_BELOW_RULE','Route width is below source-table minimum')
    polygons=[];region=pya.Region()
    for index,(a,b) in enumerate(zip(path,path[1:])):
        h=width/2;x0=min(a[0],b[0])-h;x1=max(a[0],b[0])+h;y0=min(a[1],b[1])-h;y1=max(a[1],b[1])+h
        outer=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
        if any(abs(v/grid-round(v/grid))>1e-5 for p in outer for v in p):raise ValueError('Proposed conductor is off fabrication grid; source anchors are not snapped')
        shape={'id':f'{identity}.segment{index:02d}','layer_id':f'gds:{layer["gds_layer"]}:0',
            'outer_um':outer,'holes_um':[],'ownership':'proposed_interconnect_pending_partition','proposed_net':net}
        polygons.append(shape);region.insert(process_routing._polygon(outer,[],dbu))
    region=region.merged(True,1)
    bounds=component['reserved_bounds_um']
    limit=pya.Region(pya.Box(*[round(v/dbu) for v in bounds]))
    if not (region-limit).is_empty():error('ROUTE_OUTSIDE_RESERVED_FOOTPRINT','Finite conductor exceeds canonical reservation')
    # Only exact endpoint-connected groups may be touched. Unnamed islands
    # remain obstacles rather than inheriting a guessed net from proximity.
    allowed={contacts[i]['conductive_group_id'] for i in ids}
    islands=report['conductive_islands'];shape_groups={}
    for item in islands:
        for sid in item['source_shape_ids']:shape_groups.setdefault(sid,set()).add(item['conductive_group_id'])
    layer_regions={};collisions=[];near=[]
    clearance=math.ceil(rules['clearance_um']/dbu-1e-9)
    existing_endpoint_metal=pya.Region()
    for shape in shapes:
        if shape['layer_id']==polygons[0]['layer_id'] and shape_groups.get(shape['id'],set()) and shape_groups[shape['id']]<=allowed:
            existing_endpoint_metal.insert(process_routing._polygon(shape['outer_um'],shape.get('holes_um',[]),dbu))
    # Only added material introduces new spacing interactions. Requiring the
    # already-present PCell terminal polygon to satisfy an unrelated worst-case
    # route screening rule would falsely reject every exit from narrow pins.
    # Full-region collisions stay checked below; source-cell DRC stays unrun.
    added_region=region-existing_endpoint_metal
    expanded=added_region.sized(clearance)
    for shape in shapes:
        if shape['layer_id']!=polygons[0]['layer_id']:continue
        area=pya.Region(process_routing._polygon(shape['outer_um'],shape.get('holes_um',[]),dbu))
        layer_regions[shape['id']]=area
        if shape_groups.get(shape['id'],set()) and shape_groups[shape['id']]<=allowed:continue
        if not (area&region).is_empty():collisions.append(shape['id'])
        elif not (area&expanded).is_empty():near.append(shape['id'])
    if collisions:error('ROUTE_FOREIGN_OR_UNASSIGNED_CONDUCTOR_COLLISION','Proposed conductor intersects an unowned source island',collisions)
    if near:error('ROUTE_CLEARANCE_BELOW_RULE','Foreign or unassigned drawing is inside conservative source-table spacing',near)
    by_shape={s['id']:s for s in shapes};by_island={r['id']:r for r in islands}
    for via in report['via_continuity']:
        meta=layers[via['via_layer_id']]
        if meta['z_min_m']>layer['z_min_m']+layer['thickness_m']+1e-12 or meta['z_min_m']+meta['thickness_m']<layer['z_min_m']-1e-12:continue
        shape=by_shape[via['id']]
        cut=pya.Region(process_routing._polygon(shape['outer_um'],shape.get('holes_um',[]),dbu))
        if (region&cut).is_empty():continue
        groups={by_island[c['island_id']]['conductive_group_id'] for c in via['contacts']}
        if not groups or not groups<=allowed:
            error('ROUTE_FOREIGN_VIA_CONTACT','Route intersects a via tied to a foreign or unassigned source group',[via['id']])
    # Every endpoint must have finite-area overlap with its actual source metal.
    for tid in ids:
        island=next(x for x in islands if x['id']==contacts[tid]['island_id'])
        contact=pya.Region()
        for sid in island['source_shape_ids']:
            if sid in layer_regions:contact+=layer_regions[sid]
        if (region&contact).area()<=0:error('ROUTE_ENDPOINT_CONTACT_MISSING','No finite source metal contact',[tid])
    rtn=request['return_terminal_id'];return_region=pya.Region();return_layer=None
    if rtn is not None:
        if rtn not in contacts or contacts[rtn]['net']!='0' or contacts[rtn]['contact_status']!='resolved':
            raise ValueError('Return must name an existing resolved net-zero terminal; no guessed bulk return')
        return_layer=layers[contacts[rtn]['layer_id']]
        group=contacts[rtn]['conductive_group_id']
        source_ids={sid for row in islands if row['conductive_group_id']==group and row['layer_id']==return_layer['id'] for sid in row['source_shape_ids']}
        for shape in shapes:
            if shape['id'] in source_ids:return_region.insert(process_routing._polygon(shape['outer_um'],shape.get('holes_um',[]),dbu))
    if return_layer is None or return_layer['z_min_m']+return_layer['thickness_m']>layer['z_min_m']+1e-12:
        blocks.append({'code':'SEPARATE_RETURN_PATH_UNRESOLVED','detail':'No declared underlying return sheet; coplanar return synthesis not implemented'})
        uncovered=None
    else:
        uncovered=float((region-return_region).area()*dbu**2)
        if uncovered>0:blocks.append({'code':'RETURN_COVERAGE_INCOMPLETE','detail':'Signal proposal extends beyond actual named return conductor','uncovered_area_um2':uncovered})
    # Check an entire possible lower-layer landing column, not just its top mask.
    # This is an obstacle report only: no via enclosure or substrate contact inferred.
    x,y=path[-1];h=width/2;column=pya.Region(process_routing._polygon([[x-h,y-h],[x+h,y-h],[x+h,y+h],[x-h,y+h]],[],dbu))
    column_hits=[]
    for shape in shapes:
        matches=[l for l in layers.values() if l['role']=='conductor' and shape['layer_id']==f'gds:{l["gds_layer"]}:0' and l['z_min_m']<layer['z_min_m']]
        if not matches:continue
        area=pya.Region(process_routing._polygon(shape['outer_um'],shape.get('holes_um',[]),dbu))
        if not (area&column).is_empty():column_hits.append(shape['id'])
    if column_hits:blocks.append({'code':'LOWER_LAYER_LANDING_COLUMN_OBSTRUCTED','detail':'A blind vertical via descent would intersect existing conductors; no antipad or return bypass generated','object_ids':column_hits})
    after=process_routing.audit_geometry(candidate['process_stack'],shapes+polygons,report['lowering']['device_terminals'],
        geometry_precision_m=precision,continuous_elements=report['lowering']['continuous_distributed_elements'],identity_prefix=component_id+'.')
    if after['unexpected_multinet_groups']:error('PROPOSAL_CREATES_CONDUCTIVE_NET_JOIN','Combined drawing connects distinct named circuit nets',[t for row in after['unexpected_multinet_groups'] for t in row['terminal_ids']])
    after_contacts={p['id']:p for p in after['terminal_contacts']}
    endpoints_connected=len(ids)==2 and len({after_contacts[i].get('conductive_group_id') for i in ids})==1
    blocks.extend([{'code':'COMPACT_ACCESS_PARTITION_UNVALIDATED','detail':'Source pin contact is not an admitted RF compact-model cut'},
        {'code':'FULL_PROCESS_DRC_AND_EXTRACTION_REQUIRED','detail':'Proposed routing alters parasitics; no foundry DRC, LVS or EM result'},
        {'code':'VIA_STACK_NOT_GENERATED','detail':'No vertical transition or new device substrate contact is implemented'}])
    return {'schema':'metahz.rfic-planar-route-proposal/1','design_id':candidate['design_id'],
        'design_revision_id':candidate['design_revision_id'],'architecture':candidate['architecture'],
        'component_id':component_id,'request':deepcopy(request),'process_stack_id':candidate['process_stack']['stack_id'],
        'rules':rules,'proposed_shapes':polygons,'new_conductor_count':len(polygons),
        'source_geometry_modified':False,'geometric_screen_passed':not errors,'geometry_diagnostics':errors,
        'endpoints_geometrically_connected':bool(endpoints_connected and not errors),
        'return_terminal_id':rtn,'uncovered_return_area_um2':uncovered,
        'landing_column_obstacle_ids':column_hits,'extraction_blockers':blocks,
        'admission':'proposal_only' if not errors else 'rejected','canonical_adoption':False,
        'physical_qualified':False,'fabrication_ready':False,'solver_dispatch_permitted':False}


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--component-id',required=True)
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--pdk-source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.candidate.stat().st_size>64*1024**2 or args.request.stat().st_size>65536:
        raise ValueError('Bounded candidate/request required')
    result=propose(json.loads(args.candidate.read_text(encoding='utf-8')),args.component_id,
        json.loads(args.request.read_text(encoding='utf-8')),pdk_source=args.pdk_source)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(f'{args.component_id}: {result["admission"]}; canonical adoption and solver dispatch disabled')
    return 0


if __name__=='__main__':raise SystemExit(main())
