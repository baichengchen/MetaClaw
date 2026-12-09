"""Opt-in private PA output-CMIM placement and finite collector access.

The actual process cell/model replaces only the explicit historical output
fixture. No impedance, body, wave-port or parent-array qualification is inferred.
"""
from copy import deepcopy
from pathlib import Path
import json
import math
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier,same
from . import amplifier_two_stage_routes as base,amplifier_output_block as output
from . import amplifier_bias_feed as placement,physical_rf_access as access,process_terminals

SCHEMA='metahz.rfic-two-ce-output-assembly/1'
VERSION='source-output-cmim-collector-access-20261005-v1'
FINITE_COLLECTOR_VERSION='source-output-cmim-finite-collector-access-20261005-v2'
CELL='pa_output_cmim_access'
COLLECTOR='pa_ch_00.XS2_npn13G3.C'
PLUS='pa_ch_00.XS2_C12.PLUS'
MINUS='pa_ch_00.XS2_C12.MINUS'
EXTERNAL='pa_ch_00.output_access.RF_OUT'
CHAIN=(('Via1','Metal1','Metal2'),('Via2','Metal2','Metal3'),('Via3','Metal3','Metal4'),('Via4','Metal4','Metal5'),('TopVia1','Metal5','TopMetal1'))


def rules(pdk_source):
    """Compose existing reviewed finite BEOL primitives; no invented rules."""
    lower=access.local_return_rules(pdk_source);upper=access.rules(pdk_source);m1=base.phase_return_join.rules(pdk_source)
    m2=base.process_repair.gate_metal2_rules(pdk_source);m3=lower['metal3_rules']
    values=lower['via1_rules']['raw_values_um'];masks=deepcopy(upper['masks'])
    masks.update(Metal1=m1['masks']['metal1_drw'],Metal1_filler=m1['masks']['metal1_filler'],
        Cont=m1['masks']['cont_drw'],Via1=m1['masks']['via1_drw'],Via2=lower['masks']['via2_drw'],
        Metal2=m2['source_masks']['metal2_drw'],Metal2_filler=m2['source_masks']['metal2_filler'])
    metals={k:deepcopy(v) for k,v in upper['metals'].items() if k!='TopMetal2'}
    metals.update(Metal1=dict(width=m1['width_um'],spacing=m1['clearance_um'],area=m1['minimum_area_um2'],notch=m1['values']['M1_b']),
        Metal2=dict(width=m2['width_um'],spacing=m2['wide_clearance_um'],area=m2['minimum_area_um2'],notch=m2['raw_values']['Mn_b']),
        Metal3=dict(width=m3['wire_width_um'],spacing=m3['metal_clearance_um'],area=m3['metal_minimum_area_um2'],notch=m2['raw_values']['Mn_b']))
    for name in ('Metal4','Metal5'):metals[name]['notch']=m2['raw_values']['Mn_b']
    metals['TopMetal1']['notch']=upper['values']['TM1_b']
    vias={k:deepcopy(v) for k,v in upper['vias'].items() if k!='TopVia2'}
    vias.update(Via1=dict(width=lower['via1_width_um'],spacing=lower['via1_clearance_um'],lower_enclosure=lower['via1_enclosure_um'],upper_enclosure=lower['via1_enclosure_um']),
        Via2=dict(width=lower['via2_width_um'],spacing=lower['via2_clearance_um'],lower_enclosure=lower['via2_enclosure_um'],upper_enclosure=lower['via2_enclosure_um']))
    return dict(grid_um=lower['grid_um'],masks=masks,metals=metals,vias=vias,
        authorities=dict(lower=lower,upper=upper,metal1=m1,metal2=m2),scope='conservative source BEOL screens; full selected process/native verification pending')


def _shape(identity,mask,region,dbu):
    return [dict(id=f'{identity}.{i}',layer_id=mask,ownership='passive_em_pending',**p) for i,p in enumerate(base._polygons(region,dbu))]


def _union(rows,dbu):
    import pya
    result=pya.Region()
    for row in rows:result+=base._region(row,dbu)
    return result.merged()


def stack_proposal(center,rule,dbu):
    import pya
    if len(center)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v/dbu-round(v/dbu))>1e-6 for v in center):raise ValueError('Exact-grid external collector stack centre required')
    def square(width):
        half=math.ceil(width/(2*dbu)-1e-8);x,y=[round(v/dbu) for v in center]
        return pya.Region(pya.Box(x-half,y-half,x+half,y+half))
    regions={name:square(limits['width']) for name,limits in rule['vias'].items()}
    for metal,limits in rule['metals'].items():
        width=max(limits['width'],math.sqrt(limits['area'] or 0))
        for via,lower,upper in CHAIN:
            if metal in (lower,upper):
                cut_dbu=round(rule['vias'][via]['width']/dbu)
                width=max(width,2*math.ceil(cut_dbu/2)*dbu+2*rule['vias'][via]['lower_enclosure' if lower==metal else 'upper_enclosure'])
        regions[metal]=square(width)
    # Via cuts must retain the exact process width, not the pad's even-grid
    # rounding. Odd DBU cut widths use one-sided integer coordinates.
    for name,limits in rule['vias'].items():
        width=round(limits['width']/dbu)
        if abs(width*dbu-limits['width'])>1e-9:raise ValueError('Exact process cut grid required')
        x,y=[round(v/dbu) for v in center];regions[name]=pya.Region(pya.Box(x-width//2,y-width//2,x-width//2+width,y-width//2+width))
    return regions


def screen_stack(regions,shapes,*,rule,dbu,bounds):
    """External stack may touch no original conductor or cut."""
    import pya
    errors=[];extent=pya.Region(pya.Box(0,0,*bounds))
    for name,region in regions.items():
        if not (region-extent).is_empty():errors.append('STACK_OUTSIDE_RESERVATION:'+name)
    for via,lower,upper in CHAIN:
        for side,metal in [('lower',lower),('upper',upper)]:
            if not (regions[via].sized(math.ceil(rule['vias'][via][side+'_enclosure']/dbu-1e-8))-regions[metal]).is_empty():errors.append('STACK_ENCLOSURE:'+via+':'+side)
    for name,limits in rule['metals'].items():
        r=regions[name]
        if not r.width_check(round(limits['width']/dbu)).is_empty() or limits['area'] and r.area()*dbu**2+1e-12<limits['area']:errors.append('STACK_METAL_RULE:'+name)
        for shape in shapes:
            mask=shape['layer_id'];other=base._region(shape,dbu)
            if mask in (rule['masks'][name],rule['masks'][name+'_filler']) and not (r.sized(math.ceil(limits['spacing']/dbu-1e-8))&other).is_empty():errors.append('STACK_FOREIGN_METAL:'+shape['id'])
            if mask in {rule['masks'][v] for v in rule['vias']}|{rule['masks']['Cont'],rule['masks']['Vmim'],rule['masks']['TopVia2']} and not (r&other).is_empty():errors.append('STACK_FOREIGN_CUT_CONTACT:'+shape['id'])
    for via,limits in rule['vias'].items():
        for shape in shapes:
            if shape['layer_id']==rule['masks'][via] and not (regions[via].sized(math.ceil(limits['spacing']/dbu-1e-8))&base._region(shape,dbu)).is_empty():errors.append('STACK_CUT_SPACING:'+shape['id'])
    return errors


def _wire(start,end,shapes,*,metal,allowed,rule,dbu,bounds):
    """Reuse exact Manhattan search with complete foreign-mask/cut screens."""
    import pya
    limits=rule['metals'][metal];mask=rule['masks'][metal];owned=pya.Region();foreign=pya.Region()
    for s in shapes:
        region=base._region(s,dbu)
        if s['id'] in allowed and s['layer_id']==mask:owned+=region
    all_cuts={rule['masks'][v] for v in rule['vias']}|{rule['masks']['Cont'],rule['masks']['Vmim'],rule['masks']['TopVia2']}
    for s in shapes:
        region=base._region(s,dbu)
        if s['layer_id'] in (mask,rule['masks'][metal+'_filler']) and s['id'] not in allowed:foreign+=region.sized(math.ceil(limits['spacing']/dbu-1e-8))
        elif s['layer_id'] in all_cuts and s['id'] not in allowed and not (region-owned).is_empty():foreign+=region.sized(1)
    width=math.ceil(limits['width']/(2*dbu)-1e-8)*2*dbu
    path=base.process_repair.plan_metal2_path(start,end,forbidden=foreign.merged(),bounds=[0.,0.,bounds[0]*dbu,bounds[1]*dbu],width_um=width,dbu=dbu)
    if path['status']!='proposed':return None,dict(code='NO_EXACT_'+metal+'_PATH',path=path)
    wire=pya.Region();half=round(width/(2*dbu))
    for a,b in zip(path['centerline_um'],path['centerline_um'][1:]):
        x0,y0=[round(v/dbu) for v in a];x1,y1=[round(v/dbu) for v in b]
        wire.insert(pya.Box(min(x0,x1)-half,min(y0,y1)-half,max(x0,x1)+half,max(y0,y1)+half))
    whole=(wire+owned).merged()
    if not (wire&foreign).is_empty() or whole.count()!=1 or not whole.width_check(round(limits['width']/dbu)).is_empty() or not whole.notch_check(round(limits['notch']/dbu)).is_empty():return None,dict(code='EXACT_'+metal+'_CONTACT_WIDTH_OR_NOTCH')
    if limits['area'] and wire.area()*dbu**2+1e-12<limits['area']:return None,dict(code='EXACT_'+metal+'_AREA')
    return wire,dict(path=path,width_um=width)


def _pin(record,identity,layer,role,net):
    rows=[r for r in record['terminals'] if r['id']==identity]
    if len(rows)!=1 or rows[0]['layer']!=layer or rows[0]['circuit_binding']['pin']!=role or rows[0]['circuit_binding']['net']!=net:raise ValueError('Exact source terminal/model correspondence required: '+identity)
    return rows[0]


def _finite_face_wire(face,end,shapes,*,allowed,rule,dbu,bounds):
    """Separate grid access wholly inside the unchanged finite Metal5 pin.

    A source polygon centre can legitimately lie between DBU points. It is
    retained as source metadata, never rounded into a replacement terminal.
    Candidate discovery does not admit a route: every full-width access square
    must be inside the exact face, and _wire screens the complete joined metal.
    """
    import pya
    if face.get('id')!=MINUS or face.get('layer')!='Metal5':raise ValueError('Exact source CMIM MINUS Metal5 face required')
    poly=base._region(dict(outer_um=face['polygon_um'],holes_um=face.get('holes_um',[])),dbu).merged()
    base._manhattan(poly)
    if poly.count()!=1:raise ValueError('One finite source output face required')
    owned=_union([s for s in shapes if s['id'] in allowed and s['layer_id']==rule['masks']['Metal5']],dbu)
    if not (poly-owned).is_empty():raise ValueError('Full source face must be covered by its admitted Metal5 group')
    lim=rule['metals']['Metal5'];half=math.ceil(lim['width']/(2*dbu)-1e-8)
    # Full containment differs from the base route's partial-overlap access.
    # Discover centres from an inward offset, including inner hole boundaries;
    # the exact original filled face, not the offset, grants containment.
    free=(poly.sized(-half)&pya.Region(pya.Box(half,half,bounds[0]-half,bounds[1]-half))).merged()
    candidates={tuple(round(v/dbu) for v in face['anchor_um'])};reason=None
    for polygon in free.each():
        box=polygon.bbox();points=[(box.center().x,box.center().y)]
        for ring in [list(polygon.each_point_hull())]+[list(polygon.each_point_hole(i)) for i in range(polygon.holes())]:
            for index,p in enumerate(ring):
                q=ring[(index+1)%len(ring)];points.extend([(p.x,p.y),((p.x+q.x)//2,(p.y+q.y)//2)])
        for x,y in points:
            for dx in (-1,0,1):
                for dy in (-1,0,1):candidates.add((x+dx,y+dy))
        if len(candidates)>50000:reason='ACCESS_CANDIDATE_BOUND';break
    eligible=[]
    if reason is None:
        for x,y in candidates:
            if x-half<0 or y-half<0 or x+half>bounds[0] or y+half>bounds[1]:continue
            if (pya.Region(pya.Box(x-half,y-half,x+half,y+half))-poly).is_empty():eligible.append([round(x*dbu,9),round(y*dbu,9)])
    eligible.sort(key=lambda point:(sum(abs(a-b) for a,b in zip(point,end)),sum(abs(a-b) for a,b in zip(point,face['anchor_um'])),point))
    attempts=[]
    detail=dict(policy='full_width_grid_square_inside_source_metal5_face',source_terminal=deepcopy(face),
        maximum_route_attempts=64,candidate_count=len(eligible),search_complete=False,attempts=attempts)
    if reason:return None,dict(code=reason,**detail)
    for point in eligible[:64]:
        if point==end:continue
        wire,observed=_wire(point,end,shapes,metal='Metal5',allowed=allowed,rule=rule,dbu=dbu,bounds=bounds)
        attempts.append(dict(access_center_um=point,accepted=wire is not None,detail=observed))
        if wire is not None:return wire,dict(access_center_um=point,**detail)
    return None,dict(code='NO_FULL_WIDTH_FINITE_METAL5_FACE_ACCESS',**detail)


def _collector_wire(start,end,shapes,*,source_ids,target_ids,rule,dbu,bounds):
    """Explicit v2: separate finite islands, unchanged pins, full v3 M1 screen."""
    import pya
    metal_rule=base._spacing_rule(rule['authorities']['metal1'])
    if rule['masks']['Metal1']!=metal_rule['masks']['metal1_drw'] or rule['masks']['Metal1_filler']!=metal_rule['masks']['metal1_filler']:
        raise ValueError('Exact source Metal1 drawing/filler masks required')
    lookup={s['id']:s for s in shapes}
    if len(lookup)!=len(shapes) or not source_ids or not target_ids or source_ids&target_ids or not (source_ids|target_ids)<=set(lookup):
        raise ValueError('Two independent finite source/stack identities required')
    islands=[]
    for identities in (source_ids,target_ids):
        island=pya.Region()
        for identity in identities:
            if lookup[identity]['layer_id']==rule['masks']['Metal1']:island+=base._region(lookup[identity],dbu)
        island=island.merged()
        if island.count()!=1:raise ValueError('One connected full Metal1 island per finite endpoint required')
        base._manhattan(island);islands.append(island)
    owned=(islands[0]+islands[1]).merged()
    if owned.count()!=2:raise ValueError('Collector and external stack must start disconnected')
    foreign=pya.Region();drawing=pya.Region();filler=pya.Region();foreign_ids=[]
    cuts={rule['masks'][v] for v in rule['vias']}|{rule['masks']['Cont'],rule['masks']['Vmim'],rule['masks']['TopVia2']}
    allowed=source_ids|target_ids
    for shape in shapes:
        region=base._region(shape,dbu);mask=shape['layer_id']
        if mask in (rule['masks']['Metal1'],rule['masks']['Metal1_filler']) and shape['id'] not in allowed:
            base._manhattan(region);foreign_ids.append(shape['id'])
            if mask==rule['masks']['Metal1']:drawing+=region
            else:filler+=region;foreign+=region.sized(math.ceil(metal_rule['clearance_um']/dbu-1e-8))
        elif mask in cuts and shape['id'] not in allowed and not (region-owned).is_empty():
            foreign+=region.sized(1);foreign_ids.append(shape['id'])
    foreign+=base._conditional_keepout(drawing,metal_rule,dbu);foreign=foreign.merged()
    def screen(candidate):
        return base._base_wire_screen(base._base_wire(candidate,metal_rule,dbu),owned,foreign,drawing,filler,metal_rule,dbu,source_rule_spacing=True)
    path=base._finite_access_path(islands,foreign,anchors=[list(start),list(end)],bounds=[0.,0.,bounds[0]*dbu,bounds[1]*dbu],
        rule=metal_rule,dbu=dbu,screen_endpoints=True,candidate_screen=screen)
    detail=dict(path=path,source_rule=deepcopy(metal_rule),source_shape_ids=sorted(source_ids),target_shape_ids=sorted(target_ids),
        foreign_object_ids=sorted(foreign_ids),source_anchors_um=[list(start),list(end)],scope='Finite source-island access only; source terminal geometry/anchors unchanged')
    if path['status']!='proposed':return None,dict(code='NO_FINITE_COLLECTOR_METAL1_PATH',**detail)
    wire=base._base_wire(path,metal_rule,dbu);errors=screen(path)
    if errors:return None,dict(code='PROSPECTIVE_COLLECTOR_METAL1_REJECTED',diagnostics=errors,**detail)
    return wire,detail


def plan(scene,original,placed,stack,*,rule,omit_via1=False,source_rule_spacing=False):
    """Placement is already frozen; find external stack, collector and output access."""
    import pya
    if type(omit_via1)is not bool:raise ValueError('Explicit independent Via1 control required')
    if type(source_rule_spacing)is not bool:raise ValueError('Exact finite collector policy selector required')
    if source_rule_spacing:base._spacing_rule(rule['authorities']['metal1'])
    dbu=scene['source']['precision_m']*1e6;bounds=original['reservation_size_dbu'];shapes=scene['flattened_shapes']
    collector=_pin(original,COLLECTOR,'Metal1','c','S2_COLLECTOR');plus=_pin(placed,PLUS,'TopMetal1','PLUS','S2_COLLECTOR');minus=_pin(placed,MINUS,'Metal5','MINUS','RF_OUT')
    terminals=original['terminals']+placed['terminals'];before=base._audit(scene,dict(original,terminals=terminals),stack)
    contacts={r['id']:r for r in before['terminal_contacts']};ids=[COLLECTOR,PLUS,MINUS]
    if before['unexpected_multinet_groups'] or any(contacts[i]['contact_status']!='resolved' for i in ids):raise ValueError('Source finite collector and distinct CMIM plates required')
    groups={i:contacts[i]['conductive_group_id'] for i in ids}
    if len(set(groups.values()))!=3:raise ValueError('Three independent source terminal groups required')
    def allowed(identity):return {sid for island in before['conductive_islands'] if island['conductive_group_id']==groups[identity] for sid in island['source_shape_ids']}
    part_box=placed['placed_bounds_dbu'];probe=stack_proposal([0.,0.],rule,dbu);half=max(r.bbox().right for r in probe.values())
    space=math.ceil(max(r['spacing'] for r in rule['metals'].values())/dbu-1e-8)
    # Actual placed-cap edges and collector row determine stack proposals.
    # Every stack is external to ALL existing metal and cuts; no via in MIM.
    xs={part_box[0]-space-half,part_box[2]+space+half,round(collector['anchor_um'][0]/dbu)}
    ys={part_box[1]-space-half,part_box[3]+space+half,round(collector['anchor_um'][1]/dbu)}
    rejected=[];chosen=None
    for x,y in sorted(((x,y) for x in xs for y in ys),key=lambda q:(abs(q[0]*dbu-collector['anchor_um'][0])+abs(q[1]*dbu-collector['anchor_um'][1]),q)):
        center=[x*dbu,y*dbu];regions=stack_proposal(center,rule,dbu);errors=screen_stack(regions,shapes,rule=rule,dbu=dbu,bounds=bounds)
        if errors:rejected.append(dict(center_um=center,codes=errors));continue
        generated=[]
        for name,r in regions.items():generated+=_shape('output_stack.'+name,rule['masks'][name],r,dbu)
        combined=shapes+generated
        if source_rule_spacing:
            m1,detail=_collector_wire(collector['anchor_um'],center,combined,source_ids=allowed(COLLECTOR),target_ids={s['id'] for s in generated},rule=rule,dbu=dbu,bounds=bounds)
        else:m1,detail=_wire(collector['anchor_um'],center,combined,metal='Metal1',allowed=allowed(COLLECTOR)|{s['id'] for s in generated},rule=rule,dbu=dbu,bounds=bounds)
        if m1 is None:rejected.append(dict(center_um=center,codes=[detail]));continue
        collector_detail=detail
        top,detail=_wire(center,plus['anchor_um'],combined,metal='TopMetal1',allowed=allowed(PLUS)|{s['id'] for s in generated},rule=rule,dbu=dbu,bounds=bounds)
        if top is None:rejected.append(dict(center_um=center,codes=[detail]));continue
        generated+=_shape('output_collector_m1',rule['masks']['Metal1'],m1,dbu)+_shape('output_plus_tm1',rule['masks']['TopMetal1'],top,dbu)
        chosen=(regions,generated,center,collector_detail);break
    result=dict(status='blocked',version=FINITE_COLLECTOR_VERSION if source_rule_spacing else VERSION,omit_via1=omit_via1,rejected_candidates=rejected,new_polygons=[],external_face=None,
        collector_terminal=deepcopy(collector),capacitor_terminals=deepcopy(placed['terminals']),physical_qualified=False,rf_qualified=False)
    if chosen is None:return result
    regions,generated,center,collector_detail=chosen
    if source_rule_spacing:result['collector_access']=deepcopy(collector_detail)
    # A finite new Metal5 face is on RF_OUT's actual MINUS plate, never a
    # ground/wave port. Search source-edge extensions, screen all foreign cuts.
    poly=base._region(dict(outer_um=minus['polygon_um'],holes_um=[]),dbu);b=poly.bbox();lim=rule['metals']['Metal5']
    h=math.ceil(max(lim['width'],math.sqrt(lim['area'] or 0))/(2*dbu)-1e-8)
    step=math.ceil(max(2*lim['spacing']+4*h*dbu,2*lim['width'])/dbu)
    candidates=[[(b.left-step)*dbu,((b.bottom+b.top)//2)*dbu],[(b.right+step)*dbu,((b.bottom+b.top)//2)*dbu],
        [((b.left+b.right)//2)*dbu,(b.bottom-step)*dbu],[((b.left+b.right)//2)*dbu,(b.top+step)*dbu]]
    external=None
    if source_rule_spacing:result['output_face_attempts']=[]
    for target in candidates:
        x,y=[round(v/dbu) for v in target];pad=pya.Region(pya.Box(x-h,y-h,x+h,y+h));pad_shapes=_shape('output_external_pad',rule['masks']['Metal5'],pad,dbu)
        if source_rule_spacing:
            wire,detail=_finite_face_wire(minus,target,shapes+generated+pad_shapes,allowed=allowed(MINUS)|{s['id'] for s in pad_shapes},rule=rule,dbu=dbu,bounds=bounds)
        else:wire,detail=_wire(minus['anchor_um'],target,shapes+generated+pad_shapes,metal='Metal5',allowed=allowed(MINUS)|{s['id'] for s in pad_shapes},rule=rule,dbu=dbu,bounds=bounds)
        if wire is None:
            if source_rule_spacing:result['output_face_attempts'].append(dict(target_um=target,accepted=False,detail=detail))
            continue
        # Pad was not in the original obstacle set; independently reject its
        # whole area outside bounds or against every foreign M5/cut.
        mask_allowed=allowed(MINUS);foreign=pya.Region()
        for s in shapes+generated:
            r=base._region(s,dbu)
            if s['layer_id'] in (rule['masks']['Metal5'],rule['masks']['Metal5_filler']) and s['id'] not in mask_allowed:foreign+=r.sized(math.ceil(lim['spacing']/dbu-1e-8))
            if s['layer_id'] in {rule['masks'][v] for v in rule['vias']}|{rule['masks']['Vmim'],rule['masks']['TopVia2']}:foreign+=r
        if not (pad-pya.Region(pya.Box(0,0,*bounds))).is_empty() or not (pad&foreign).is_empty():
            if source_rule_spacing:result['output_face_attempts'].append(dict(target_um=target,accepted=False,code='OUTPUT_PAD_BOUNDS_OR_FOREIGN_GEOMETRY',detail=detail))
            continue
        external=deepcopy(minus);external.update(id=EXTERNAL,device_id='pa_ch_00.output_access',terminal='RF_OUT',polygon_um=base._polygons(pad,dbu)[0]['outer_um'],anchor_um=target,
            evidence=dict(kind='generated_finite_output_face',source_terminal_id=MINUS),is_wave_port=False,
            circuit_binding=dict(device='output_access',pin='RF_OUT',net='RF_OUT',physical_net_verified=False))
        external['position_m']=[v*1e-6 for v in target];external['position_3d_m']=[*external['position_m'],minus['position_3d_m'][2]]
        if source_rule_spacing:
            result['output_face_access']=deepcopy(detail)
            result['output_face_attempts'].append(dict(target_um=target,accepted=True))
        generated+=pad_shapes+_shape('output_minus_m5',rule['masks']['Metal5'],wire,dbu);break
    if external is None:result['rejected_candidates'].append(dict(code='NO_FINITE_OUTPUT_METAL5_ACCESS'));return result
    if omit_via1:generated=[s for s in generated if not s['id'].startswith('output_stack.Via1.')]
    after=base._audit(dict(scene,flattened_shapes=shapes+generated),dict(original,terminals=terminals+[external]),stack)
    expected=base._groups(before);expected[EXTERNAL]=groups[MINUS]
    try:base.branch.check_partition(expected,base._groups(after),[] if omit_via1 else [(COLLECTOR,PLUS)])
    except ValueError as exc:result['rejected_candidates'].append(dict(code='FULL_ORIGINAL_AND_CAPACITOR_PARTITION_CHANGED',detail=str(exc)));return result
    if after['unexpected_multinet_groups']:result['rejected_candidates'].append(dict(code='FOREIGN_CIRCUIT_NET_JOIN'));return result
    result.update(status='screened_output_access',new_polygons=generated,external_face=external,stack_center_um=center,
        omitted_polygon=base._polygons(regions['Via1'],dbu) if omit_via1 else None)
    return result


def _placed_cap(layout,top,cap_root,physical,move):
    import pya
    cap=pya.Layout();cap.read(str(Path(cap_root)/'output-block.gds'))
    if layout.dbu!=cap.dbu or layout.cell(output.CELL) is not None:raise ValueError('New CMIM identity on exact source grid required')
    cell=layout.create_cell(output.CELL);cell.copy_tree(cap.cell(output.CELL))
    trans=pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu']);top.insert(pya.CellInstArray(cell.cell_index(),trans))
    dx,dy=move['translation_dbu'];dtrans=pya.DTrans(move['rotation_deg']//90,False,dx*layout.dbu,dy*layout.dbu)
    terminals=[]
    for pin in physical['terminals']:
        terminals.append(process_terminals.transform_terminal(pin,component_id='pa_ch_00',device_id=output.CELL,transform=dtrans,
            circuit_binding=deepcopy(pin['circuit_binding'])))
    shapes=[]
    for mask,region in placement._layer_regions(layout,cell).items():
        rows=_shape('output_cmim.%s.%s'%mask,'gds:%s:%s'%mask,region.transformed(trans),layout.dbu)
        for row in rows:row.update(ownership='compact_model',instance_id='pa_ch_00.'+output.CELL,external_em_included=False,mapping='generated_process_cmim')
        shapes+=rows
    box=cell.bbox().transformed(trans)
    return dict(terminals=terminals,placement=deepcopy(move),placed_bounds_dbu=[box.left,box.bottom,box.right,box.top],
        actual_source=deepcopy(physical)),shapes


def _install(layout,top,planned):
    import pya
    if layout.cell(CELL) is not None:raise ValueError('Output access cell already exists')
    cell=layout.create_cell(CELL)
    for row in planned['new_polygons']:
        prefix,layer,datatype=row['layer_id'].split(':')
        if prefix!='gds':raise ValueError('Exact process mask required')
        for polygon in base._region(row,layout.dbu).each():cell.shapes(layout.layer(int(layer),int(datatype))).insert(polygon)
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))


def _inputs(development_root,readback_root,cap_root,*,artifact_id,pdk_source,gap_um,omit_via1):
    """Fresh operation-local source admission and exact deterministic assembly."""
    import pya
    identifier(artifact_id,'artifact_id')
    original,rows,witness=base._admit(development_root,readback_root)
    cap_root=Path(cap_root).absolute();witness.tree(cap_root)
    supplied=yaml_io.read_yaml(cap_root/'request.yaml',max_bytes=32*1024**2)
    for _,path in output._pcell_files(pdk_source):witness.file(path)
    diagnostic=yaml_io.read_yaml(cap_root/'source_diagnostic/request.yaml',max_bytes=32*1024**2)
    for item in diagnostic['snapshots']:witness.file(item['original'])
    witness.current();request=output.validate_prepared(cap_root)
    physical=yaml_io.read_yaml(cap_root/'output-block.yaml',max_bytes=32*1024**2)
    if not same(request,supplied) or not same(original['source_binding'],request['source_binding']) or Path(request['pdk_source']).resolve()!=Path(pdk_source).resolve():raise ValueError('Prepared capacitor and PA source/PDK differ')
    if artifact_id in {original['artifact_id'],physical['artifact_id'],*(r['request_binding']['geometry_artifact_id'] for r in rows.values())}:raise ValueError('Distinct assembled source identity required')
    graph=output.topology(original['topology'],physical['recipe'])
    if not same(graph,request['topology']):raise ValueError('Dimension-identical PA/capacitor circuit source required')
    if type(omit_via1)is not bool or type(gap_um) not in (int,float) or not math.isfinite(gap_um) or gap_um<base.source.GAP_UM:raise ValueError('Retained design gap may not be reduced')
    _,stack=base._process_inputs(pdk_source,witness)
    witness.tree(Path(pdk_source).absolute().parent.parent/'tech/lvs/rule_decks')
    rule=rules(pdk_source)
    layout=pya.Layout();layout.read(str(Path(development_root)/'two-stage.gds'));top=layout.cell(base.source.TOP)
    cap=pya.Layout();cap.read(str(cap_root/'output-block.gds'))
    if top is None or layout.dbu!=original['dbu_um'] or cap.dbu!=layout.dbu:raise ValueError('Exact source top/grid required')
    gap=base.source.exact._units(gap_um,layout.dbu);width,height=original['reservation_size_dbu']
    fitted=placement.place_fixed(placement._region(layout,top),{output.CELL:placement._region(cap,cap.cell(output.CELL))},width=width,height=height,gap=gap,allow_rotate=False)
    placed=None;planned=None
    if fitted['status']!='blocked_no_fit':
        placed,shapes=_placed_cap(layout,top,cap_root,physical,fitted['placements'][output.CELL])
        scene=base.source.exact._read(Path(development_root)/'scene.json');scene['flattened_shapes']+=shapes
        planned=plan(scene,original,placed,stack,rule=rule,omit_via1=omit_via1)
        if planned['status']=='screened_output_access':_install(layout,top,planned)
    status='blocked_no_fit' if placed is None else planned['status']
    record=dict(schema=SCHEMA,version=VERSION,artifact_id=artifact_id,source_artifact_id=original['artifact_id'],source_binding=deepcopy(original['source_binding']),
        source_root=str(Path(development_root).resolve()),source_readback_root=str(Path(readback_root).resolve()),capacitor_root=str(cap_root.resolve()),
        source_request_binding=deepcopy(rows['positive']['request_binding']),capacitor_request=deepcopy(request),
        pdk_source=str(Path(pdk_source).resolve()),gap_um=float(gap_um),omit_via1=omit_via1,dbu_um=layout.dbu,top_cell=base.source.TOP,
        reservation_size_dbu=deepcopy(original['reservation_size_dbu']),reservation_bounds_um=deepcopy(original['reservation_bounds_um']),
        placement=fitted,capacitor=placed,plan=planned,status=status,topology=graph,
        unimplemented_fixture_leaves=[deepcopy(r) for r in original['unimplemented_fixture_leaves'] if r['id']!='CS2_C12'],
        unresolved_body_terminals=deepcopy(original['unresolved_body_terminals']),
        parasitic_ownership='cap_cmim intrinsic capacitance and compact series resistance once; new finite plates/access/coupling require extraction',
        parent_transform=None,canonical_parent_fit=False,physical_qualified=False,rf_qualified=False,adopted=False,
        full_lvs=False,body_access_qualified=False,external_return_connected=False,extracted_impedance=None)
    witness.current();return record,original,rows,witness,layout


def build(development_root,readback_root,capacitor_root,destination,*,pdk_source,artifact_id,gap_um=20.,omit_via1=False):
    record,original,rows,witness,layout=_inputs(development_root,readback_root,capacitor_root,
        artifact_id=artifact_id,pdk_source=pdk_source,gap_um=gap_um,omit_via1=omit_via1)
    out=base._destination(destination,witness);out.mkdir(parents=True,exist_ok=False)
    (out/'intended.sp').write_text('\n'.join(r['card'] for r in record['topology']['leaves'])+'\n',encoding='utf-8',newline='\n')
    yaml_io.write_yaml(out/'output-assembly.yaml',record,max_bytes=32*1024**2)
    if record['status']=='screened_output_access':
        layout.write(str(out/'output-assembly.gds'));_compare_gds(layout,out/'output-assembly.gds',record)
    witness.current();return record


def _compare_gds(expected,path,record):
    import pya
    actual=pya.Layout();actual.read(str(path));top=actual.cell(base.source.TOP);source=expected.cell(base.source.TOP)
    if actual.dbu!=expected.dbu or top is None:raise ValueError('Exact assembled source top/grid changed')
    before={expected.cell(i.cell_index).name:i for i in source.each_inst()};after={actual.cell(i.cell_index).name:i for i in top.each_inst()}
    if len(list(top.each_inst()))!=12 or len(after)!=12 or set(before)!=set(after):raise ValueError('Original ten plus capacitor and access occurrences required')
    for name,instance in before.items():
        observed=after[name]
        if instance.cplx_trans!=observed.cplx_trans or observed.is_regular_array():raise ValueError('Exact source occurrence moved')
        base.source.exact._equal(base.source.exact._observed(expected,expected.cell(instance.cell_index),pya.Trans()),base.source.exact._observed(actual,actual.cell(observed.cell_index),pya.Trans()))
    base.source.exact._equal(base.source.exact._observed(expected,source,pya.Trans()),base.source.exact._observed(actual,top,pya.Trans()))


def _verify_inputs(root):
    root=Path(root).absolute();record=yaml_io.read_yaml(root/'output-assembly.yaml',max_bytes=32*1024**2)
    if record.get('schema')!=SCHEMA or record.get('version')!=VERSION:raise ValueError('Current source output assembly required')
    actual,original,rows,witness,layout=_inputs(record['source_root'],record['source_readback_root'],record['capacitor_root'],
        artifact_id=record['artifact_id'],pdk_source=record['pdk_source'],gap_um=record['gap_um'],omit_via1=record['omit_via1'])
    witness.tree(root)
    if not same(record,actual) or not same(record,yaml_io.loads(witness.files[(root/'output-assembly.yaml').resolve()].decode('utf-8-sig'))):raise ValueError('Physical/circuit output assembly record changed')
    if (root/'intended.sp').read_text()!= '\n'.join(r['card'] for r in record['topology']['leaves'])+'\n':raise ValueError('Exact new CMIM circuit parameters changed')
    if record['status']=='screened_output_access':_compare_gds(layout,root/'output-assembly.gds',record)
    elif (root/'output-assembly.gds').exists():raise ValueError('Blocked plan cannot expose admitted parent geometry')
    witness.current();return record,original,rows,witness


def verify(root):return _verify_inputs(root)[0]


def _oracle(record,original):
    value=base.reader.expected(original);part=record['capacitor'];params=part['actual_source']['recipe']['model_parameters']
    value['devices'].append(dict(id=output.CELL,family='cap_cmim',parameters={k:dict(value=v*1e6,unit='um') for k,v in params.items()}|{'m':dict(value=1.,unit='1')},
        all_roles=deepcopy(base.reader.ALL_ROLES['cap_cmim']),source_bbox_dbu=deepcopy(part['placed_bounds_dbu']),
        pins=[dict(terminal=deepcopy(pin),native_role='mim_top' if pin['terminal']=='PLUS' else 'mim_btm') for pin in part['terminals']],interchangeable_ends=False))
    value.update(artifact_id=record['artifact_id'],expected_device_count=11)
    return value


def _context(record,original):
    value=base.reader.context(original)
    value['output_assembly']=dict(version=VERSION,omit_via1=record['omit_via1'],capacitor=deepcopy(record['capacitor']),
        topology=deepcopy(record['topology']),external_face=deepcopy(record['plan']['external_face']),
        scope='Eleven source primitives and finite collector/output access; all remaining fixtures and parent/body obligations unresolved')
    return value


def _baseline_profile(rows):return yaml_io.read_yaml(Path(rows['positive']['native_root'])/'extraction-plan.yaml',max_bytes=32*1024**2)['profile']


def prepare_native(root,destination,*,profile):
    root=Path(root).resolve(strict=True);record,original,rows,witness=_verify_inputs(root)
    if record['status']!='screened_output_access':raise ValueError('Blocked source cannot prepare native extraction')
    if not same(profile,_baseline_profile(rows)):raise ValueError('Exact source admitted profile required')
    base._destination(destination,witness)
    request=base.extraction_request.prepare('output-assembly.gds','intended.sp',input_root=root,top_cell=base.source.TOP,
        profile=profile,destination=destination,context=_context(record,original),source_binding=record['source_binding'],
        geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
    yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',dict(primitives=_oracle(record,original),external_face=record['plan']['external_face']))
    witness.current();return request


def _partition(report,count):
    devices=report['saved_inventory']['devices'];matches=report['assessment']['occurrence_matches']
    lookup={d['id']:d for d in devices};mapped={r['source_occurrence_id']:r['native_device_ids'] for r in matches}
    if (report['assessment']['status']!='PASS' or len(devices)!=count or len(lookup)!=count or len(matches)!=count or len(mapped)!=count
        or any(len(v)!=1 or v[0] not in lookup for v in mapped.values()) or len({v[0] for v in mapped.values()})!=count):raise ValueError('One-to-one actual source primitive correspondence required')
    inventory={};groups={}
    for identity,ids in mapped.items():
        device=lookup[ids[0]];roles=device['terminals']
        if len({r['role'] for r in roles})!=len(roles):raise ValueError('Duplicate native role')
        inventory[identity]=dict(family=device['family'],parameters=device['parameters'])
        for role in roles:groups[('primitive',identity,role['role'])]=role['net_id']
    for identity,row in report['pin_observations'].items():
        nets=row['full_pin_net_ids'];groups[('pin',identity)]=nets[0] if len(nets)==1 else None
    return inventory,groups


def observe_output(face,regions,*,source_dbu_um,native_dbu_um):
    """The whole finite Metal5 output face, never a point or inferred net label."""
    import pya
    from . import extraction_database as database
    if face['id']!=EXTERNAL or face['layer']!='Metal5' or face['gds_layer']!=67 or face['is_wave_port'] is not False or face['evidence']['kind']!='generated_finite_output_face':raise ValueError('Exact new finite output face required')
    polygon=database.source_polygon_dbu(face['polygon_um'],[],source_dbu_um=source_dbu_um,native_dbu_um=native_dbu_um)
    target=base.reader._polygon_region(polygon)
    if target.is_empty():raise ValueError('Finite output polygon required')
    by_net={};ids=set()
    for row in regions:
        if row['id'] in ids or row['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL' or row['dbu_um']!=native_dbu_um:raise ValueError('Unique native full-region frame required')
        ids.add(row['id'])
        if row['native_layer_symbol']!=base.reader.METALS['Metal5']:continue
        net=row['net_id']
        if not isinstance(net,str) or not net:raise ValueError('Actual native net required')
        by_net.setdefault(net,pya.Region())
        for p in row['polygons']:by_net[net]+=base.reader._polygon_region(p)
    nets=sorted(net for net,region in by_net.items() if (target-region).is_empty())
    return dict(source_terminal=deepcopy(face),source_polygon_dbu=polygon,full_pin_net_ids=nets,
        support_status='OBSERVED' if len(nets)==1 else 'UNKNOWN',association_scope='FULL_SOURCE_FINITE_OUTPUT_METAL5',physical_qualified=False)


def assess_native(baseline,current,record):
    issues=[];joined=False;output_joined=False
    try:
        if type(record['omit_via1']) is not bool:raise ValueError('Exact independent control required')
        original,old=_partition(baseline,10);actual,new=_partition(current,11)
        if set(actual)!=set(original)|{output.CELL} or not same(original,{k:actual[k] for k in original}):raise ValueError('Original ten primitive families/parameters changed')
        if actual[output.CELL]['family']!='cap_cmim':raise ValueError('Actual eleventh device must be process CMIM')
        wanted=record['capacitor']['actual_source']['recipe']['model_parameters']
        cap_device=next(d for d in current['saved_inventory']['devices'] if d['id']==next(r['native_device_ids'][0] for r in current['assessment']['occurrence_matches'] if r['source_occurrence_id']==output.CELL))
        if not base.reader._parameters(cap_device,{k:dict(value=v*1e6,unit='um') for k,v in wanted.items()}|{'m':dict(value=1.,unit='1')}):raise ValueError('Physical/circuit capacitor dimensions changed')
        if {r['role'] for r in cap_device['terminals']}!=set(base.reader.ALL_ROLES['cap_cmim']):raise ValueError('Process capacitor terminal order changed')
        cap_keys={('primitive',output.CELL,'mim_top'),('primitive',output.CELL,'mim_btm'),('pin',PLUS),('pin',MINUS)}
        if set(new)!=set(old)|cap_keys:raise ValueError('Full original/new terminal inventory changed')
        c=('pin',COLLECTOR);device_c=('primitive','XS2_npn13G3','C')
        if not old.get(c) or old.get(device_c)!=old[c] or not new.get(c) or new.get(device_c)!=new[c]:raise ValueError('Collector finite face/device support unknown')
        for pin,role in [(PLUS,'mim_top'),(MINUS,'mim_btm')]:
            if not new.get(('pin',pin)) or new.get(('primitive',output.CELL,role))!=new[('pin',pin)]:raise ValueError('Capacitor finite plate/native role correspondence unknown')
        landing=current['output_observation'];nets=landing['full_pin_net_ids']
        if not same(landing['source_terminal'],record['plan']['external_face']) or landing['support_status']!='OBSERVED' or len(nets)!=1:raise ValueError('Output face native support unknown')
        plus_expected=('new_capacitor_plus',) if record['omit_via1'] else old[c]
        minus_expected=('new_capacitor_minus',)
        old.update({('primitive',output.CELL,'mim_top'):plus_expected,('primitive',output.CELL,'mim_btm'):minus_expected,
            ('pin',PLUS):plus_expected,('pin',MINUS):minus_expected,('external',EXTERNAL):minus_expected})
        new[('external',EXTERNAL)]=nets[0]
        base.branch.check_partition(old,new,[])
        joined=new[c]==new[('pin',PLUS)];output_joined=nets[0]==new[('pin',MINUS)]
    except (ValueError,KeyError,TypeError,StopIteration) as exc:issues.append(dict(code='ELEVEN_PRIMITIVE_FULL_PARTITION_OR_FINITE_SUPPORT_UNESTABLISHED',detail=str(exc)))
    return dict(schema='metahz.rfic-two-ce-output-assembly-observation/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),omit_via1=record['omit_via1'],expected_topology_observed=not issues,
        collector_plus_same_saved_net=joined,minus_output_same_saved_net=output_joined,device_count=len(current['saved_inventory']['devices']),
        diagnostics=issues,scope='Original ten primitive and body/finite-pin partitions plus one dimension-bound CMIM and finite output access; missing Via1 must disconnect only collector access',
        raw_saved_replay_status=current.get('strict_raw_saved_replay',{}).get('status','NOT_ESTABLISHED'),
        body_access_qualified=False,external_return_connected=False,full_lvs=False,physical_qualified=False,rf_qualified=False,adopted=False)


def inspect_native(job_dir,source_root):
    """Actual saved-database readback; no extraction launch or supplied successes."""
    import pya
    from . import extraction_database as database,extraction_backend
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=Path(job_dir).resolve(strict=True);source_root=Path(source_root).resolve(strict=True)
    record,original,rows,witness=_verify_inputs(source_root);witness.tree(root)
    if record['status']!='screened_output_access':raise ValueError('Blocked source cannot be read as assembled access')
    request=yaml_io.read_yaml(root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,original))
        or Path(request['inputs']['layout']['source_path']).resolve()!=source_root/'output-assembly.gds'
        or Path(request['inputs']['intended']['source_path']).resolve()!=source_root/'intended.sp'):raise ValueError('Exact output assembly/native source binding required')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,_baseline_profile(rows)):raise ValueError('Actual source native profile changed')
    receipt=base.reader._receipt(root,request);oracle=_oracle(record,original)
    if not same(yaml_io.read_yaml(root/'source-expectation.yaml'),dict(primitives=oracle,external_face=record['plan']['external_face'])):raise ValueError('Frozen independent eleven-device expectation changed')
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml'),exit_code=0)
    if result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'} or result['reduction_map']:raise ValueError('Only unreduced recognition admitted')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    symbols=sorted({base.reader.METALS[p['terminal']['layer']] for d in oracle['devices'] if d['family']!='inductor' for p in d['pins']}|set(support['symbols']))
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in symbols:
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat private PA source required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.output.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',native_layer_symbol=symbol,
                    source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(oracle,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(oracle,saved,request=request);assessment=base.reader.assess(oracle,saved,pins,local)
    assessment['scope']='Eleven source recipe dimensions and full finite conductor-pin or inductor-semantic-port associations only'
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=assessment,strict_raw_saved_replay=database.compare(raw,saved),native_contact_regions=regions,
        output_observation=observe_output(record['plan']['external_face'],regions,source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um']),
        unavailable_conductor_symbols=unavailable,execution_receipt=receipt,source_root=str(source_root),native_root=str(root))
    summary=assess_native(rows['positive'],current,record);witness.current()
    return dict(schema='metahz.rfic-two-ce-output-assembly-readback/1',source=deepcopy(record),observation=current,summary=summary,
        physical_qualified=False,rf_qualified=False,adopted=False)
