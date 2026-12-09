"""Finite source-owned PA base/bias routes on the retained two-stage layout.

Only explicit R1 pin2 to HBT B wiring is generated. Existing device masks,
circuit bytes, unresolved fixtures, substrate semantics and reservation remain
unchanged. Geometry screening is not process signoff or extracted RF evidence.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import amplifier_two_stage_layout as source,amplifier_two_stage_physical as reader
from . import process_routing,process_repair,process_stack,phase_return_join,phase_delay_branch as branch
from . import extraction_request

SCHEMA='metahz.rfic-two-ce-base-route/1'
VERSION='source-owned-pa-base-metal1-20261005-v1'
PAIR_SCHEMA='metahz.rfic-two-ce-base-route-pair/1'
PAIR_VERSION='source-owned-pa-base-pair-metal1-20261005-v1'
ACCESS_VERSION='source-owned-pa-base-finite-access-metal1-20261005-v2'
PAIR_ACCESS_VERSION='source-owned-pa-base-pair-finite-access-metal1-20261005-v2'
SPACING_VERSION='source-owned-pa-base-width-spacing-metal1-20261005-v3'
PAIR_SPACING_VERSION='source-owned-pa-base-pair-width-spacing-metal1-20261005-v3'
SPACING_POLICY='merged_manhattan_m1_width_envelopes_no_length_exemption_v3'
CELL='two_ce_base_bias_access'
REPORT_KEYS={'schema','version','artifact_id','source_artifact_id','source_binding','source_root','source_readback_root','pdk_source',
    'source_request_binding','stage','conductor_open','plan','status','fixture_obligations','unimplemented_fixture_leaves',
    'unresolved_body_terminals','parent_transform','canonical_parent_fit','physical_qualified','rf_qualified','adopted','parasitic_ownership'}
OWNERSHIP='new finite Metal1 access requires extraction; no added compact-model parasitics'


def _destination(destination,witness):
    out=Path(destination).absolute()
    for member in (out,*out.parents):
        if member.exists() or member.is_symlink():reader._Witness._plain(member)
    for protected in list(witness.trees)+list(witness.files):
        if out==protected or out.is_relative_to(protected) or protected.is_relative_to(out):raise ValueError('New output overlaps an admitted input')
    if out.exists():raise FileExistsError('New independent output directory required')
    return out


def fixture_obligations(record):
    """Classify the actual frozen internal leaves; none is an external source."""
    roles={'RRLQ':('inductor_loss_fixture','Requires joint finite inductor loss/inductance extraction; not an additional qualified resistor'),
        'LL8':('internal_bias_choke','1uH is a diagnostic choke fixture; physical bias-feed redesign required'),
        'RRE':('emitter_access_resistance','Finite emitter metal/contact network required; .2ohm is not extracted'),
        'LLE':('emitter_return_inductance','Finite emitter/return geometry and coupled extraction required'),
        'RRSUB':('substrate_impedance_fixture','Finite process substrate/body network required; do not insert an ideal body short'),
        'CC12':('internal_output_dc_block','1uF is a diagnostic block fixture; explicit real CMIM redesign required')}
    rows=record['unimplemented_fixture_leaves']
    expected={f'{prefix}S{stage}_{name}' for stage in (1,2) for prefix,name in [('R','RLQ'),('L','L8'),('R','RE'),('L','LE'),('R','RSUB')]}|{'CS2_C12'}
    if len(rows)!=11 or {r['id'] for r in rows}!=expected:raise ValueError('Exact eleven retained internal fixture leaves required')
    return [dict(source_leaf=deepcopy(row),classification=roles[row['source_leaf_id']][0],required=roles[row['source_leaf_id']][1],
        physical_realization='unresolved',external_testbench_boundary=False,physical_qualified=False) for row in rows]


def _region(shape,dbu):return branch._region(shape,dbu)


# Executable modular-deck statements, excluding comments/log/output formatting.
# Pin the complete reviewed table, including angle rules that v3 rejects rather
# than silently applying a Manhattan approximation to unsupported source edges.
_M1_CODE="""if TABLES.include?('metal1') || BEOL
m1_a_value = drc_rules['M1_a'].to_f
m1_a_l = metal1_drw.width(m1_a_value.um, euclidian)
m1_a_l.forget
m1_b_value = drc_rules['M1_b'].to_f
m1_b_l = metal1_drw.join(metal1_filler).space(m1_b_value.um, euclidian)
m1_b_l.forget
unless PRECHECK_DRC
m1_e_value = drc_rules['M1_e'].to_f
m1_e_width = drc_rules['M1_e_w'].to_f / 2
m1_e_length = drc_rules['M1_e_cr'].to_f
m1_e_l1 = metal1_drw.sized(-1 * m1_e_width.um).sized(m1_e_width.um)
m1_e_l = metal1_drw.sep(m1_e_l1, m1_e_value.um, projection_limits(m1_e_length.um + 0.001.um, nil))
m1_e_l1.forget
m1_e_l.forget
m1_f_value = drc_rules['M1_f'].to_f
m1_f_width = drc_rules['M1_f_w'].to_f / 2
m1_f_length = drc_rules['M1_f_cr'].to_f
m1_f_l1 = metal1_drw.sized(-1 * m1_f_width.um).sized(m1_f_width.um)
m1_f_l = metal1_drw.sep(m1_f_l1, m1_f_value.um, projection_limits(m1_f_length.um + 0.001.um, nil))
m1_f_l1.forget
m1_f_l.forget
m1_g_value = drc_rules['M1_g'].to_f
m1_g_length = drc_rules['M1_g_min'].to_f
m1_g_l1 = metal1_drw.edges.with_angle(45, absolute)
m1_g_l2 = m1_g_l1.with_length(m1_g_length.um + 0.001.um, nil)
m1_g_l = m1_g_l2.width(m1_g_value.um, euclidian)
m1_g_l1.forget
m1_g_l2.forget
m1_g_l.forget
m1_i_value = drc_rules['M1_i'].to_f
m1_i_l1 = metal1_drw.edges.with_angle(45, absolute)
m1_i_l = metal1_drw.edges.sep(m1_i_l1, m1_i_value.um, euclidian)
m1_i_l1.forget
m1_i_l.forget
end
end"""
_M1_VALUES=dict(M1_a=.16,M1_b=.18,M1_d=.09,M1_e=.22,M1_e_w=.3,M1_e_cr=1.,
                M1_f=.6,M1_f_w=10.,M1_f_cr=10.,M1_g=.2,M1_g_min=.5,M1_i=.22)


def _spacing_rule(rule):
    """Re-read exact reviewed source; a caller-supplied policy label is not authority."""
    authority=rule['authority'];path=Path(authority['metal1_rules'])
    text=path.read_text(encoding='utf-8');code=[];output=False
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith('#'):continue
        if '.output(' in line:output=True
        if output:
            if line.endswith(')'):output=False
            continue
        if line.startswith('logger.info('):continue
        code.append(line)
    if output or '\n'.join(code)!=_M1_CODE:raise ValueError('Reviewed executable Metal1 rule text changed')
    values=json.loads(Path(authority['rule_table']).read_text(encoding='utf-8'))['drc_rules']
    if any(type(values.get(k)) not in (int,float) or not math.isfinite(values[k]) or values[k]!=v for k,v in _M1_VALUES.items()):
        raise ValueError('Reviewed Metal1 rule values changed')
    for key in ('M1_a','M1_b','M1_d','M1_e','M1_e_w','M1_e_cr','M1_f','M1_f_w','M1_f_cr'):
        if type(rule['values'].get(key)) not in (int,float) or rule['values'][key]!=_M1_VALUES[key]:raise ValueError('Source Metal1 rule/table disagreement')
    for key,minimum in (('width_um',values['M1_a']),('minimum_area_um2',values['M1_d']),('control_gap_um',values['M1_f'])):
        if type(rule.get(key)) not in (int,float) or not math.isfinite(rule[key]) or rule[key]<minimum:raise ValueError('Source Metal1 screen weakened')
    result=deepcopy(rule)
    result['spacing_policy']=dict(id=SPACING_POLICY,values=deepcopy(_M1_VALUES),
        rule_path=str(path),reviewed_executable_statements=code,
        projection_length_exemptions_used=False,unsupported_angles='rejected',
        scope='Conservative Manhattan modular Metal1 subset; no maximal-deck endcap, density, current capacity or RF qualification')
    return result


def _spacing_option(finite_access,source_rule_spacing):
    if type(finite_access) is not bool or type(source_rule_spacing) is not bool:raise ValueError('Exact boolean routing policies required')
    if source_rule_spacing and not finite_access:raise ValueError('Source-rule spacing requires explicit finite endpoint access')


def _manhattan(region):
    for polygon in region.each():
        for ring in [list(polygon.each_point_hull())]+[list(polygon.each_point_hole(i)) for i in range(polygon.holes())]:
            if len(ring)<4 or any(p.x!=q.x and p.y!=q.y for p,q in zip(ring,ring[1:]+ring[:1])):
                raise ValueError('Source-rule spacing supports exact Manhattan polygons only')


def _spacing_units(value,dbu):
    units=round(value/dbu)
    if units<1 or abs(units*dbu-value)>1e-9:raise ValueError('Exact native-grid spacing rule required')
    return units


def _width_core(region,width,dbu):
    half=_spacing_units(width/2,dbu)
    return region.merged().sized(-half).sized(half).merged()


def _conditional_keepout(drawing,rule,dbu):
    drawing=drawing.merged();_manhattan(drawing);values=rule['spacing_policy']['values']
    keepout=drawing.sized(_spacing_units(values['M1_b'],dbu))
    for suffix in ('e','f'):
        keepout+=_width_core(drawing,values['M1_'+suffix+'_w'],dbu).sized(_spacing_units(values['M1_'+suffix],dbu))
    return keepout.merged()


def _prospective_spacing(whole,foreign_drawing,filler,rule,dbu):
    """Check full final source union, including widened endpoint junctions."""
    values=rule['spacing_policy']['values'];drawing=(whole+foreign_drawing).merged()
    _manhattan(drawing);_manhattan(filler)
    failures=[]
    if not (drawing+filler).merged().space_check(_spacing_units(values['M1_b'],dbu)).is_empty():failures.append('M1.b')
    for suffix in ('e','f'):
        wide=_width_core(drawing,values['M1_'+suffix+'_w'],dbu)
        # Same native region separation API as the modular deck, deliberately
        # omitting its parallel-length exemption (a conservative restriction).
        if not drawing.separation_check(wide,_spacing_units(values['M1_'+suffix],dbu)).is_empty():failures.append('M1.'+suffix)
    return failures


def _polygons(region,dbu):
    return [dict(outer_um=[[p.x*dbu,p.y*dbu] for p in poly.each_point_hull()],
        holes_um=[[[p.x*dbu,p.y*dbu] for p in poly.each_point_hole(i)] for i in range(poly.holes())]) for poly in region.each()]


def _audit(scene,record,stack):
    continuous=[dict(id='pa_ch_00.'+i,terminal_ids=['pa_ch_00.'+i+'.LA','pa_ch_00.'+i+'.LB']) for i in ('LS1_LQ','LS2_LQ')]
    return process_routing.audit_geometry(stack,scene['flattened_shapes'],record['terminals'],
        geometry_precision_m=scene['source']['precision_m'],continuous_elements=continuous,identity_prefix='pa_ch_00.')


def _groups(audit):return {p['id']:p.get('conductive_group_id') for p in audit['terminal_contacts']}


def endpoints(record,stage):
    if type(stage) is not int or stage not in (1,2):raise ValueError('Explicit first or second stage required')
    ids=[f'pa_ch_00.XS{stage}_R1.MINUS0',f'pa_ch_00.XS{stage}_npn13G3.B']
    lookup={p['id']:p for p in record['terminals']}
    if len(lookup)!=len(record['terminals']) or any(i not in lookup for i in ids):raise ValueError('Exact unique PA terminals required')
    pins=[lookup[i] for i in ids]
    for pin,terminal,model_pin in zip(pins,('MINUS0','B'),('2','b')):
        if (pin['terminal']!=terminal or pin['layer']!='Metal1' or pin['gds_layer']!=8
                or pin['circuit_binding']['pin']!=model_pin or pin['circuit_binding']['net']!=f'S{stage}_BASE'):
            raise ValueError('Only exact rhigh output and HBT base on their declared source net are admitted')
    return pins


def _finite_access_centers(island,foreign,*,anchor,dbu,width_um,grid_um,bounds,screen_rule=None,target_anchor=None):
    """Design access values, never replacement source-pin anchors.

    Every accepted full-width square excludes the complete foreign keepout and
    overlaps the exact selected island by a source-grid-deep full-width strip.
    Hulls/holes define candidate coordinates, not geometric acceptance.
    """
    import pya
    half=round(width_um/(2*dbu));step=round(grid_um/dbu)
    if step<1 or abs(step*dbu-grid_um)>1e-9 or half<1 or half%step:raise ValueError('Exact source-grid access width required')
    free=(island.sized(half-step)-foreign.sized(half)).merged()
    free&=pya.Region(pya.Box(math.ceil(bounds[0]/dbu)+half,math.ceil(bounds[1]/dbu)+half,
                           math.floor(bounds[2]/dbu)-half,math.floor(bounds[3]/dbu)-half))
    candidates={tuple(round(v/dbu) for v in anchor)}
    for poly in free.each():
        box=poly.bbox();points=[(box.center().x,box.center().y)]
        for ring in [list(poly.each_point_hull())]+[list(poly.each_point_hole(i)) for i in range(poly.holes())]:
            for i,p in enumerate(ring):
                q=ring[(i+1)%len(ring)];points.extend([(p.x,p.y),((p.x+q.x)//2,(p.y+q.y)//2)])
        for x,y in points:
            for dx in (-step,0,step):
                for dy in (-step,0,step):candidates.add(((x//step)*step+dx,(y//step)*step+dy))
        if len(candidates)>50000:return [],'ACCESS_CANDIDATE_BOUND'
    accepted=[]
    for x,y in sorted(candidates):
        if x%step or y%step:continue
        tile=pya.Region(pya.Box(x-half,y-half,x+half,y+half))
        if (x-half)*dbu<bounds[0] or (y-half)*dbu<bounds[1] or (x+half)*dbu>bounds[2] or (y+half)*dbu>bounds[3]:continue
        if not (tile&foreign).is_empty():continue
        overlap=(tile&island).merged()
        if overlap.is_empty():continue
        # A point/edge touch or narrow diagonal sliver cannot become an access.
        full=any((pya.Region(pya.Box(t,y-half,t+step,y+half))-overlap).is_empty()
                 for t in range(x-half,x+half,step)) or any(
                 (pya.Region(pya.Box(x-half,t,x+half,t+step))-overlap).is_empty()
                 for t in range(y-half,y+half,step))
        if full and screen_rule is not None:
            joined=(island+tile).merged()
            if (not joined.width_check(_spacing_units(screen_rule['values']['M1_a'],dbu)).is_empty()
                    or not joined.notch_check(_spacing_units(screen_rule['values']['M1_b'],dbu)).is_empty()):continue
        if full:accepted.append([round(x*dbu,9),round(y*dbu,9)])
    if target_anchor is not None:
        if (screen_rule is None or screen_rule.get('spacing_policy',{}).get('id')!=SPACING_POLICY
                or not isinstance(target_anchor,(list,tuple)) or len(target_anchor)!=2
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in target_anchor)):
            raise ValueError('Screened finite source target required for bounded candidate selection')
        target=tuple(round(v/dbu) for v in target_anchor)
        original=tuple(round(v/dbu) for v in anchor)
        def rank(point):
            units=tuple(round(v/dbu) for v in point)
            return (sum(abs(a-b) for a,b in zip(units,target)),
                    sum(abs(a-b) for a,b in zip(units,original)),units)
        # This limits search choices, not physical admission. Every retained
        # candidate already passed the identical complete geometry screens.
        accepted=sorted(accepted,key=rank)[:512]
    elif len(accepted)>512:return [],'ACCESS_CANDIDATE_BOUND'
    return accepted,None


def _finite_access_path(islands,foreign,*,anchors,bounds,rule,dbu,screen_endpoints=False,candidate_screen=None):
    bounded_selection=screen_endpoints and rule.get('spacing_policy',{}).get('id')==SPACING_POLICY
    if candidate_screen is not None and (not bounded_selection or not callable(candidate_screen)):
        raise ValueError('Prospective candidate screening requires the explicit v3 spacing policy')
    candidates=[]
    for index,(island,anchor) in enumerate(zip(islands,anchors,strict=True)):
        found,reason=_finite_access_centers(island,foreign,anchor=anchor,dbu=dbu,width_um=rule['width_um'],grid_um=rule['grid_um'],bounds=bounds,screen_rule=rule if screen_endpoints else None,target_anchor=anchors[1-index] if bounded_selection else None)
        if reason or not found:return dict(status='blocked',reason=reason or ('NO_RULE_SCREENED_FINITE_ENDPOINT_ACCESS' if screen_endpoints else 'NO_FULL_WIDTH_FINITE_ENDPOINT_ACCESS'),visited_nodes=0)
        candidates.append(found)
    pairs=sorted(((a,b) for a in candidates[0] for b in candidates[1] if a!=b),key=lambda pair:(sum(abs(x-y) for x,y in zip(*pair)),pair))
    attempts=[]
    for a,b in pairs[:64]:
        path=process_repair.plan_metal2_path(a,b,forbidden=foreign,bounds=bounds,width_um=rule['width_um'],dbu=dbu,grid_um=rule['grid_um'])
        attempts.append(dict(access_centers_um=[a,b],status=path['status'],reason=path.get('reason'),visited_nodes=path['visited_nodes']))
        if path['status']=='proposed':
            if candidate_screen is not None:
                failures=candidate_screen(path)
                if failures:
                    attempts[-1].update(status='rejected_prospective_metal',reason='PROSPECTIVE_METAL_SCREEN_FAILED',
                        centerline_um=deepcopy(path['centerline_um']),diagnostics=deepcopy(failures))
                    continue
            value=dict(path,access_policy='finite_full_width_source_island_overlap_v2',
                source_anchors_um=deepcopy(anchors),access_centers_um=[a,b],access_attempts=attempts)
            if screen_endpoints:
                value['endpoint_union_screen']='complete_island_plus_access_tile_width_and_notch'
            if bounded_selection:
                value['endpoint_candidate_selection']=dict(policy='screened_nearest_opposite_source_anchor_then_own_anchor_then_xy',
                    maximum_candidates_per_endpoint=512,selected_counts=[len(c) for c in candidates],
                    maximum_route_attempts=64,search_completeness=False)
            return value
    result=dict(status='blocked',reason='ACCESS_ROUTE_SEARCH_BOUND' if len(pairs)>64 else 'NO_CLEAR_FINITE_ACCESS_PATH',visited_nodes=sum(a['visited_nodes'] for a in attempts),access_attempts=attempts)
    if bounded_selection:
        result['endpoint_candidate_selection']=dict(policy='screened_nearest_opposite_source_anchor_then_own_anchor_then_xy',
            maximum_candidates_per_endpoint=512,selected_counts=[len(c) for c in candidates],
            maximum_route_attempts=64,search_completeness=False)
        result['reason']='ACCESS_ROUTE_SEARCH_BOUND'
    return result


def _base_wire(path,rule,dbu):
    import pya
    half=round(rule['width_um']/(2*dbu));wire=pya.Region()
    for a,b in zip(path['centerline_um'],path['centerline_um'][1:]):
        x0,y0=[round(v/dbu) for v in a];x1,y1=[round(v/dbu) for v in b]
        wire.insert(pya.Box(min(x0,x1)-half,min(y0,y1)-half,max(x0,x1)+half,max(y0,y1)+half))
    return wire.merged()


def _base_wire_screen(wire,allowed,foreign,foreign_drawing,filler,rule,dbu,*,source_rule_spacing):
    whole=(wire+allowed).merged();failures=[]
    if not (wire&foreign).is_empty():failures.append(dict(code='FOREIGN_CONDUCTOR_OR_CUT_CONTACT'))
    if not whole.width_check(round(rule['values']['M1_a']/dbu)).is_empty() or not whole.notch_check(round(rule['values']['M1_b']/dbu)).is_empty():
        failures.append(dict(code='ENDPOINT_WIDTH_OR_NOTCH'))
    if wire.area()*dbu**2<rule['minimum_area_um2']:failures.append(dict(code='NEW_METAL_MINIMUM_AREA'))
    if whole.count()!=1:failures.append(dict(code='FINITE_ENDPOINT_CONNECTION_MISSING'))
    if source_rule_spacing:
        spacing=_prospective_spacing(whole,foreign_drawing,filler,rule,dbu)
        if spacing:failures.append(dict(code='PROSPECTIVE_SOURCE_METAL1_SPACING',rules=spacing))
    return failures


def plan_base_route(scene,record,stack,*,rule,stage=1,conductor_open=False,finite_access=False,source_rule_spacing=False):
    """Full-polygon M1/cut screens using the existing Manhattan route search."""
    import pya
    if type(conductor_open) is not bool:raise ValueError('Explicit independent gap-control selector required')
    _spacing_option(finite_access,source_rule_spacing)
    if source_rule_spacing:rule=_spacing_rule(rule)
    pins=endpoints(record,stage);ids=[p['id'] for p in pins];dbu=scene['source']['precision_m']*1e6
    shapes=scene['flattened_shapes'];lookup={s['id']:s for s in shapes}
    if len(lookup)!=len(shapes):raise ValueError('Unique actual drawing identity required')
    audit=_audit(scene,record,stack);contacts={p['id']:p for p in audit['terminal_contacts']}
    if audit['unexpected_multinet_groups']:raise ValueError('Original unrelated conductive joins require diagnosis before routing')
    if any(contacts[i]['contact_status']!='resolved' for i in ids) or len({contacts[i]['conductive_group_id'] for i in ids})!=2:
        raise ValueError('Two distinct fully supported source base/bias contacts required')
    groups={contacts[i]['conductive_group_id'] for i in ids}
    if {p['id'] for p in audit['terminal_contacts'] if p.get('conductive_group_id') in groups}!=set(ids):
        raise ValueError('Endpoint group includes another source terminal')
    allowed_ids={sid for island in audit['conductive_islands'] if island['conductive_group_id'] in groups for sid in island['source_shape_ids']}
    metal=rule['masks']['metal1_drw'];allowed=pya.Region()
    for sid in allowed_ids:
        if lookup[sid]['layer_id']==metal:allowed+=_region(lookup[sid],dbu)
    clearance=math.ceil(rule['clearance_um']/dbu-1e-8);foreign=pya.Region();foreign_ids=[]
    foreign_drawing=pya.Region();filler=pya.Region()
    for shape in shapes:
        layer=shape['layer_id'];area=_region(shape,dbu)
        if layer in (metal,rule['masks']['metal1_filler']) and shape['id'] not in allowed_ids:
            if source_rule_spacing:
                _manhattan(area)
                if layer==metal:foreign_drawing+=area
                else:filler+=area;foreign+=area.sized(clearance)
            else:foreign+=area.sized(clearance)
            foreign_ids.append(shape['id'])
        elif layer in (rule['masks']['cont_drw'],rule['masks']['via1_drw']):
            # Existing cuts wholly enclosed by the selected hard-metal islands
            # retain their old contact. No new contact may touch a foreign cut.
            if not (area-allowed).is_empty():foreign+=area.sized(1);foreign_ids.append(shape['id'])
    if source_rule_spacing:
        _manhattan(allowed)
        foreign+=_conditional_keepout(foreign_drawing,rule,dbu)
    anchors=[list(p['anchor_um']) for p in pins]
    reservation=record['reservation_bounds_um'];bounds=[0.,0.,reservation[2]-reservation[0],reservation[3]-reservation[1]]
    if finite_access:
        endpoint_regions=[]
        for pin_id in ids:
            selected=pya.Region()
            for island in audit['conductive_islands']:
                if island['conductive_group_id']==contacts[pin_id]['conductive_group_id']:
                    for sid in island['source_shape_ids']:
                        if lookup[sid]['layer_id']==metal:selected+=_region(lookup[sid],dbu)
            if selected.is_empty():raise ValueError('Finite endpoint Metal1 island unavailable')
            endpoint_regions.append(selected.merged())
        def screen_candidate(candidate):
            return _base_wire_screen(_base_wire(candidate,rule,dbu),allowed,foreign,foreign_drawing,filler,
                rule,dbu,source_rule_spacing=True)
        path=_finite_access_path(endpoint_regions,foreign.merged(),anchors=anchors,bounds=bounds,rule=rule,dbu=dbu,
            screen_endpoints=source_rule_spacing,candidate_screen=screen_candidate if source_rule_spacing else None)
    else:path=process_repair.plan_metal2_path(*anchors,forbidden=foreign.merged(),bounds=bounds,width_um=rule['width_um'],dbu=dbu)
    result=dict(schema=SCHEMA,version=SPACING_VERSION if source_rule_spacing else ACCESS_VERSION if finite_access else VERSION,stage=stage,terminal_ids=ids,net=f'S{stage}_BASE',conductor_open=conductor_open,
        rule=deepcopy(rule),source_shape_ids=sorted(allowed_ids),path=path,private_bounds_um=bounds,
        canonical_parent_fit=False,parent_transform=None,physical_qualified=False,rf_qualified=False,body_access_qualified=False,
        status='blocked',diagnostics=[],new_polygons=[],control_polygon=None)
    if path['status']!='proposed':result['diagnostics']=[dict(code='NO_ADMITTED_METAL1_PATH',detail=deepcopy(path),foreign_object_ids=foreign_ids)];return result
    half=round(rule['width_um']/(2*dbu));wire=_base_wire(path,rule,dbu)
    result['diagnostics'].extend(_base_wire_screen(wire,allowed,foreign,foreign_drawing,filler,
        rule,dbu,source_rule_spacing=source_rule_spacing))
    if result['diagnostics']:return result
    if conductor_open:
        gap=math.ceil(rule['control_gap_um']/dbu-1e-8);cut=None
        for a,b in sorted(zip(path['centerline_um'],path['centerline_um'][1:]),key=lambda pair:-sum(abs(x-y) for x,y in zip(*pair))):
            start=[round(v/dbu) for v in a];end=[round(v/dbu) for v in b];axis=int(start[0]==end[0]);length=abs(end[axis]-start[axis])
            if length<=gap+4*half:continue
            centre=[round((x+y)/2) for x,y in zip(start,end)];lo=centre[axis]-gap//2;hi=lo+gap
            proposed=pya.Region(pya.Box(lo,centre[1]-half-1,hi,centre[1]+half+1)) if axis==0 else pya.Region(pya.Box(centre[0]-half-1,lo,centre[0]+half+1,hi))
            if not (proposed&allowed).is_empty():continue
            candidate=(wire-proposed).merged()
            if candidate.count()!=2 or (candidate+allowed).merged().count()!=2:continue
            if not candidate.width_check(round(rule['values']['M1_a']/dbu)).is_empty():continue
            if not candidate.notch_check(round(rule['values']['M1_b']/dbu)).is_empty():continue
            if not candidate.space_check(round(rule['control_gap_um']/dbu)).is_empty():continue
            if any(poly.area()*dbu**2<rule['minimum_area_um2'] for poly in candidate.each()):continue
            cut=proposed;wire=candidate;break
        if cut is None:result['diagnostics'].append(dict(code='NO_INDEPENDENT_SOURCE_FREE_GAP'));return result
        result['control_polygon']=_polygons(cut,dbu)
        if source_rule_spacing:
            failures=_prospective_spacing((wire+allowed).merged(),foreign_drawing,filler,rule,dbu)
            if failures:
                result['diagnostics'].append(dict(code='CONTROL_SOURCE_METAL1_SPACING',rules=failures));return result
    proposed=[dict(id=f'pa_base_access.{i}',layer_id=metal,**p) for i,p in enumerate(_polygons(wire,dbu))]
    after=_audit(dict(scene,flattened_shapes=shapes+proposed),record,stack)
    try:branch.check_partition(_groups(audit),_groups(after),[] if conductor_open else [tuple(ids)])
    except ValueError as exc:result['diagnostics'].append(dict(code='FULL_SOURCE_PARTITION_CHANGED',detail=str(exc)))
    if after['unexpected_multinet_groups']:result['diagnostics'].append(dict(code='UNEXPECTED_CIRCUIT_NET_JOIN'))
    if not result['diagnostics']:result.update(status='screened_local_metal_only',new_polygons=proposed)
    return result


def _admit(development_root,readback_root,witness=None):
    from .circuit_diagnostic_export import _native_pair_inputs
    development=Path(development_root).resolve(strict=True);readback=Path(readback_root).resolve(strict=True)
    if witness is not None:raise ValueError('Public source admission must create its own private witness')
    witness,rows,roots,development=_native_pair_inputs(reader,readback,development)
    for case,row in rows.items():
        mode={'serializer_aware':True} if 'serializer_aware_replay' in row else {}
        observed=reader._inspect_current(roots[case],development,witness,**mode)
        if not same(observed,row):raise ValueError('Actual PA native association readback changed')
    if rows['positive']['assessment']['status']!='PASS' or rows['omitted_c_int']['control_assertion']['status']!='EXPECTED_OMISSION_DETECTED':
        raise ValueError('Actual ten-primitive association and independent XC_INT omission required')
    record=source.verify(development);witness.current();return record,rows,witness


def plan_base_pair(scene,record,stack,*,rule,open_stage=None,finite_access=False,source_rule_spacing=False):
    """Route both actual bias/base pairs, screening stage2 against stage1 metal.

    A control removes only one new span. Neither old source shapes nor the
    other stage's route are removed, and the final partition is checked against
    the original source. No partial pair is admitted when either route blocks.
    """
    if open_stage is not None and (type(open_stage) is not int or open_stage not in (1,2)):
        raise ValueError('Independent pair control names stage1 or stage2')
    _spacing_option(finite_access,source_rule_spacing)
    if source_rule_spacing:rule=_spacing_rule(rule)
    working=deepcopy(scene);plans=[];new=[];diagnostics=[]
    before=_audit(scene,record,stack)
    # Freeze the positive plan for both stages first. The independently omitted
    # span cannot influence stage2 route choice or geometry.
    for stage in (1,2):
        part=plan_base_route(working,record,stack,rule=rule,stage=stage,finite_access=finite_access,source_rule_spacing=source_rule_spacing)
        if part['status']!='screened_local_metal_only':
            diagnostics.append(dict(code='PAIR_STAGE_BLOCKED',stage=stage,detail=deepcopy(part)))
            break
        part=deepcopy(part)
        for index,shape in enumerate(part['new_polygons']):shape['id']=f'pa_base_pair.s{stage}.{index}'
        plans.append(part);working['flattened_shapes'].extend(deepcopy(part['new_polygons']))
    if not diagnostics and open_stage is not None:
        control_scene=deepcopy(scene)
        if open_stage==2:control_scene['flattened_shapes'].extend(deepcopy(plans[0]['new_polygons']))
        control=plan_base_route(control_scene,record,stack,rule=rule,stage=open_stage,conductor_open=True,finite_access=finite_access,source_rule_spacing=source_rule_spacing)
        if control['status']!='screened_local_metal_only' or not same(control['path'],plans[open_stage-1]['path']):
            diagnostics.append(dict(code='PAIR_CONTROL_NOT_INDEPENDENT',stage=open_stage,detail=deepcopy(control)))
        else:
            for index,shape in enumerate(control['new_polygons']):shape['id']=f'pa_base_pair.s{open_stage}.{index}'
            plans[open_stage-1]=control
    if not diagnostics:
        new=[deepcopy(s) for part in plans for s in part['new_polygons']]
        after=_audit(dict(scene,flattened_shapes=scene['flattened_shapes']+new),record,stack)
        edges=[tuple(part['terminal_ids']) for part in plans if not part['conductor_open']]
        try:branch.check_partition(_groups(before),_groups(after),edges)
        except ValueError as exc:diagnostics.append(dict(code='PAIR_FULL_SOURCE_PARTITION_CHANGED',detail=str(exc)))
        if after['unexpected_multinet_groups']:diagnostics.append(dict(code='PAIR_UNEXPECTED_CIRCUIT_NET_JOIN'))
    return dict(schema=PAIR_SCHEMA,version=PAIR_SPACING_VERSION if source_rule_spacing else PAIR_ACCESS_VERSION if finite_access else PAIR_VERSION,stage=[1,2],conductor_open=[open_stage==1,open_stage==2],
        rule=deepcopy(rule),routes=plans,terminal_ids=[p['id'] for stage in (1,2) for p in endpoints(record,stage)],
        status='blocked' if diagnostics else 'screened_local_metal_only',diagnostics=diagnostics,
        new_polygons=[] if diagnostics else new,private_bounds_um=[0.,0.,record['reservation_bounds_um'][2]-record['reservation_bounds_um'][0],record['reservation_bounds_um'][3]-record['reservation_bounds_um'][1]],
        canonical_parent_fit=False,parent_transform=None,physical_qualified=False,rf_qualified=False,body_access_qualified=False)


def _plan(scene,record,stack,*,rule,stage,conductor_open,finite_access=False,source_rule_spacing=False):
    if type(stage) is list:
        if stage!=[1,2] or any(type(v) is not int for v in stage) or type(conductor_open) is not list or len(conductor_open)!=2 or any(type(v) is not bool for v in conductor_open) or sum(conductor_open)>1:
            raise ValueError('Exact two-stage pair and one independent control required')
        open_stage=next((i+1 for i,v in enumerate(conductor_open) if v),None)
        return plan_base_pair(scene,record,stack,rule=rule,open_stage=open_stage,finite_access=finite_access,source_rule_spacing=source_rule_spacing)
    return plan_base_route(scene,record,stack,rule=rule,stage=stage,conductor_open=conductor_open,finite_access=finite_access,source_rule_spacing=source_rule_spacing)


def build_pair(development_root,readback_root,destination,*,pdk_source,artifact_id,open_stage=None,finite_access=False,source_rule_spacing=False):
    if open_stage is not None and (type(open_stage) is not int or open_stage not in (1,2)):
        raise ValueError('Independent pair control names stage1 or stage2')
    return build(development_root,readback_root,destination,pdk_source=pdk_source,artifact_id=artifact_id,
                 stage=[1,2],conductor_open=[open_stage==1,open_stage==2],finite_access=finite_access,source_rule_spacing=source_rule_spacing)


def positive_routes(report):
    """Declared prior unions for downstream source operators; no admission token."""
    if type(report['stage']) is int:
        if report['stage'] not in (1,2) or report['conductor_open'] is not False:raise ValueError('Exact positive base route required')
        parts=[dict(report['plan'],stage=report['stage'],conductor_open=False)]
    else:
        if (report.get('schema')!=PAIR_SCHEMA or report.get('version') not in (PAIR_VERSION,PAIR_ACCESS_VERSION,PAIR_SPACING_VERSION) or type(report['stage']) is not list or report['stage']!=[1,2] or any(type(v) is not int for v in report['stage'])
                or report['conductor_open']!=[False,False] or any(type(v) is not bool for v in report['conductor_open'])):
            raise ValueError('Exact positive base-route pair required')
        parts=report['plan']['routes']
        if len(parts)!=2 or [p['stage'] for p in parts]!=[1,2] or any(type(p['stage']) is not int or p['conductor_open'] is not False for p in parts):raise ValueError('Pair route declarations changed')
    for part in parts:
        stage=part['stage']
        if part['terminal_ids']!=[f'pa_ch_00.XS{stage}_R1.MINUS0',f'pa_ch_00.XS{stage}_npn13G3.B']:raise ValueError('Exact source-owned prior pair endpoints required')
        if report.get('version') in (ACCESS_VERSION,PAIR_ACCESS_VERSION,SPACING_VERSION,PAIR_SPACING_VERSION) and (part.get('version')!=(SPACING_VERSION if report.get('version') in (SPACING_VERSION,PAIR_SPACING_VERSION) else ACCESS_VERSION) or part.get('path',{}).get('access_policy')!='finite_full_width_source_island_overlap_v2'):
            raise ValueError('Finite-access source version and recorded access policy differ')
        if report.get('version') in (SPACING_VERSION,PAIR_SPACING_VERSION) and part.get('rule',{}).get('spacing_policy',{}).get('id')!=SPACING_POLICY:raise ValueError('Source-spacing policy differs from declared version')
    return deepcopy(parts)


def _process_inputs(pdk_source,witness):
    # Capture source bytes before parsing rule/stack values. The rule helper's
    # reused gate rule reader consumes only this local reviewed deck tree.
    root=Path(pdk_source).absolute();tech=root.parent.parent/'tech'
    witness.tree(tech/'drc/rule_decks')
    for path in (root/'sg13g2_tech.json',tech/'xsect/sg13g2_for_EM.xs',tech/'sg13g2.lyp',source.scene_io.ASSETS/'SG13G2.xml'):
        witness.file(path)
    rule=phase_return_join.rules(root);stack=process_stack.manifest(root);witness.current();return rule,stack


def build(development_root,readback_root,destination,*,pdk_source,artifact_id,stage=1,conductor_open=False,finite_access=False,source_rule_spacing=False):
    """Create a distinct source candidate, never modify the baseline or intent."""
    import pya
    _spacing_option(finite_access,source_rule_spacing)
    identifier(artifact_id,'artifact_id');record,rows,witness=_admit(development_root,readback_root)
    if artifact_id in {r['request_binding']['geometry_artifact_id'] for r in rows.values()}:raise ValueError('New route artifact identity required')
    original=Path(development_root).resolve(strict=True);source_pdk=Path(pdk_source).resolve(strict=True)
    rule,stack=_process_inputs(source_pdk,witness)
    scene=source.exact._read(original/'scene.json')
    plan=_plan(scene,record,stack,rule=rule,stage=stage,conductor_open=conductor_open,finite_access=finite_access,source_rule_spacing=source_rule_spacing)
    out=_destination(destination,witness)
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema=plan['schema'],version=plan['version'],artifact_id=artifact_id,source_artifact_id=record['artifact_id'],source_binding=deepcopy(record['source_binding']),
        source_root=str(original),source_readback_root=str(Path(readback_root).resolve(strict=True)),pdk_source=str(source_pdk),
        source_request_binding=deepcopy(rows['positive']['request_binding']),stage=stage,conductor_open=conductor_open,plan=plan,
        status='blocked' if plan['status']=='blocked' else 'generated_local_base_route',fixture_obligations=fixture_obligations(record),
        unimplemented_fixture_leaves=deepcopy(record['unimplemented_fixture_leaves']),unresolved_body_terminals=deepcopy(record['unresolved_body_terminals']),
        parent_transform=None,canonical_parent_fit=False,physical_qualified=False,rf_qualified=False,adopted=False,
        parasitic_ownership=OWNERSHIP)
    (out/'intended.sp').write_bytes((original/'intended.sp').read_bytes())
    if plan['status']!='blocked':
        layout=pya.Layout();layout.read(str(original/'two-stage.gds'));top=layout.cell(source.TOP)
        cell=layout.create_cell(CELL);mask=rule['masks']['metal1_drw'].split(':');layer=layout.layer(int(mask[1]),int(mask[2]))
        for poly in plan['new_polygons']:cell.shapes(layer).insert(process_routing._polygon(poly['outer_um'],poly['holes_um'],layout.dbu))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));layout.write(str(out/'routed.gds'))
        _verify_gds(original,out,plan)
    yaml_io.write_yaml(out/'route.yaml',report);witness.current();return report


def _verify_gds(original,root,plan):
    """Exact original masks/text/hierarchy plus exactly the planned new metal."""
    import pya
    before=pya.Layout();before.read(str(original/'two-stage.gds'));after=pya.Layout();after.read(str(root/'routed.gds'))
    old=before.cell(source.TOP);top=after.cell(source.TOP)
    if top is None or before.dbu!=after.dbu:raise ValueError('Source top/grid changed')
    instances=list(top.each_inst());originals={before.cell(i.cell_index).name:i for i in old.each_inst()}
    if len(instances)!=len(originals)+1 or {after.cell(i.cell_index).name for i in instances}!=set(originals)|{CELL}:raise ValueError('Route changed occurrence inventory')
    for instance in instances:
        name=after.cell(instance.cell_index).name
        if name==CELL:
            if instance.trans!=pya.Trans() or instance.is_regular_array():raise ValueError('New route transform changed')
            continue
        prior=originals[name]
        if instance.cplx_trans!=prior.cplx_trans or instance.is_regular_array():raise ValueError('Original primitive placement changed')
        source.exact._equal(source.exact._observed(after,after.cell(instance.cell_index),pya.Trans()),source.exact._observed(before,before.cell(prior.cell_index),pya.Trans()))
    expected=before.create_cell(CELL);mask=plan['rule']['masks']['metal1_drw'].split(':');index=before.layer(int(mask[1]),int(mask[2]))
    for poly in plan['new_polygons']:expected.shapes(index).insert(process_routing._polygon(poly['outer_um'],poly['holes_um'],before.dbu))
    old.insert(pya.CellInstArray(expected.cell_index(),pya.Trans()))
    source.exact._equal(source.exact._observed(after,top,pya.Trans()),source.exact._observed(before,old,pya.Trans()))


def _verify_inputs(root):
    root=Path(root).resolve(strict=True);report=yaml_io.read_yaml(root/'route.yaml',max_bytes=32*1024**2)
    if set(report)!=REPORT_KEYS or (report['schema'],report['version']) not in ((SCHEMA,VERSION),(PAIR_SCHEMA,PAIR_VERSION),(SCHEMA,ACCESS_VERSION),(PAIR_SCHEMA,PAIR_ACCESS_VERSION),(SCHEMA,SPACING_VERSION),(PAIR_SCHEMA,PAIR_SPACING_VERSION)):raise ValueError('Known closed PA routing source required')
    identifier(report['artifact_id'],'artifact_id')
    record,rows,witness=_admit(report['source_root'],report['source_readback_root']);witness.tree(root)
    if not same(report,yaml_io.loads(witness.files[root/'route.yaml'].decode('utf-8-sig'))):raise ValueError('Route metadata changed during admission')
    if report['artifact_id'] in {r['request_binding']['geometry_artifact_id'] for r in rows.values()}:raise ValueError('New route artifact identity required')
    source_pdk=Path(report['pdk_source']).resolve(strict=True);rule,stack=_process_inputs(source_pdk,witness)
    original=Path(report['source_root']);scene=source.exact._read(original/'scene.json')
    plan=_plan(scene,record,stack,rule=rule,stage=report['stage'],conductor_open=report['conductor_open'],finite_access=report['version'] in (ACCESS_VERSION,PAIR_ACCESS_VERSION,SPACING_VERSION,PAIR_SPACING_VERSION),source_rule_spacing=report['version'] in (SPACING_VERSION,PAIR_SPACING_VERSION))
    if (report['schema'],report['version'])!=(plan['schema'],plan['version']):raise ValueError('Route schema and stage selection differ')
    if not same(plan,report['plan']) or report['source_artifact_id']!=record['artifact_id'] or not same(report['source_binding'],record['source_binding']) or not same(report['source_request_binding'],rows['positive']['request_binding']):raise ValueError('PA source/plan binding changed')
    if report['status']!='generated_local_base_route' or plan['status']!='screened_local_metal_only':raise ValueError('Blocked route has no native admission')
    if (root/'intended.sp').read_bytes()!=(original/'intended.sp').read_bytes():raise ValueError('Original circuit was changed')
    if not same(report['fixture_obligations'],fixture_obligations(record)) or not same(report['unimplemented_fixture_leaves'],record['unimplemented_fixture_leaves']) or not same(report['unresolved_body_terminals'],record['unresolved_body_terminals']):raise ValueError('Unresolved source obligations changed')
    if report['parent_transform'] is not None or report['canonical_parent_fit'] is not False or report['parasitic_ownership']!=OWNERSHIP or any(report[k] is not False for k in ('physical_qualified','rf_qualified','adopted')):raise ValueError('Local route cannot promote parent or RF qualification')
    _verify_gds(original,root,plan);witness.current();return report,record,rows,witness


def verify(root):
    """Public verification always re-admits actual current source and baseline."""
    return _verify_inputs(root)[0]


def prepare_native(root,destination,*,profile):
    root=Path(root).resolve(strict=True);report,record,rows,witness=_verify_inputs(root);ctx=reader.context(record)
    if profile['profile_id']!=rows['positive']['request_binding']['profile_id']:raise ValueError('Same admitted primitive/native profile required')
    _destination(destination,witness)
    ctx['local_base_route']=dict(version=report['version'],stage=report['stage'],conductor_open=report['conductor_open'],terminal_ids=report['plan']['terminal_ids'])
    request=extraction_request.prepare('routed.gds','intended.sp',input_root=root,top_cell=source.TOP,profile=profile,destination=destination,
        context=ctx,source_binding=report['source_binding'],geometry_artifact_id=report['artifact_id'],component_id='pa_ch_00',required_families=reader.FAMILIES)
    yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',reader.expected(record));witness.current();return request


def assess_native(baseline,current,plan):
    """Every finite source pin and native primitive role keeps its partition.

    The only permitted union is the explicit resistor-output/base pair. Body
    and semiconductor roles participate in this check but are not qualified.
    """
    diagnostics=[];ids=plan['terminal_ids'];parts=plan['routes'] if plan.get('schema')==PAIR_SCHEMA else [plan]
    if plan.get('schema')==PAIR_SCHEMA and ([p['stage'] for p in parts]!=[1,2] or len(parts)!=2):raise ValueError('Exact paired route stages required')
    edges=[tuple(p['terminal_ids']) for p in parts if not p['conductor_open']]
    old_pins={k:row['full_pin_net_ids'][0] if len(row['full_pin_net_ids'])==1 else None for k,row in baseline['pin_observations'].items()}
    new_pins={k:row['full_pin_net_ids'][0] if len(row['full_pin_net_ids'])==1 else None for k,row in current['pin_observations'].items()}
    try:branch.check_partition(old_pins,new_pins,edges)
    except ValueError as exc:diagnostics.append(dict(code='FINITE_PIN_PARTITION_CHANGED',detail=str(exc)))
    if current['assessment']['status']!='PASS':diagnostics.append(dict(code='SOURCE_PRIMITIVE_ASSOCIATION_UNESTABLISHED',detail=deepcopy(current['assessment']['issues'])))
    def primitive_rows(report):
        matches={r['source_occurrence_id']:r['native_device_ids'] for r in report['assessment']['occurrence_matches']}
        devices={d['id']:d for d in report['saved_inventory']['devices']};groups={};inventory={}
        if len(devices)!=10 or len(matches)!=10 or any(len(v)!=1 or v[0] not in devices for v in matches.values()):raise ValueError('Ten unique actual primitive correspondences required')
        if len({v[0] for v in matches.values()})!=10:raise ValueError('Native device correspondence reused')
        for source_id,matched in matches.items():
            d=devices[matched[0]];inventory[source_id]=dict(family=d['family'],parameters=d['parameters'])
            for t in d['terminals']:groups[(source_id,t['role'])]=t['net_id']
        return inventory,groups
    try:
        a,old=primitive_rows(baseline);b,new=primitive_rows(current)
        if not same(a,b):raise ValueError('Actual primitive family/parameter inventory changed')
        primitive_edge=[((f'XS{p["stage"]}_R1','rhigh_2'),(f'XS{p["stage"]}_npn13G3','B')) for p in parts if not p['conductor_open']]
        branch.check_partition(old,new,primitive_edge)
    except ValueError as exc:diagnostics.append(dict(code='FULL_PRIMITIVE_PARTITION_OR_PARAMETERS_CHANGED',detail=str(exc)))
    joined=[]
    for part in parts:
        a,b=part['terminal_ids'];connected=bool(new_pins.get(a) and new_pins.get(b) and new_pins[a]==new_pins[b]);joined.append(connected)
        if connected==part['conductor_open']:diagnostics.append(dict(code='CONTROL_OR_JOIN_NOT_OBSERVED',stage=part['stage']))
    result=dict(schema='metahz.rfic-two-ce-base-route-observation/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),stage=plan['stage'],conductor_open=plan['conductor_open'],
        base_pair_same_saved_net=all(joined),device_count=len(current['saved_inventory']['devices']),expected_topology_observed=not diagnostics,
        diagnostics=diagnostics,scope='One local resistor-output to HBT-base Metal1 route; unchanged full native primitive and finite-pin partitions except explicit union',
        body_access_qualified=False,external_return_connected=False,full_lvs=False,physical_qualified=False,rf_qualified=False,adopted=False)
    if len(parts)==2:
        result.update(schema='metahz.rfic-two-ce-base-route-pair-observation/1',base_pairs_same_saved_net=joined,
            scope='Two local resistor-output to HBT-base Metal1 routes; unchanged full native primitive and finite-pin partitions except declared stage unions')
    return result


def inspect_native(job_dir,route_root):
    """Read actual native database/import for this exact independently verified route."""
    import pya
    from . import extraction_database as database,extraction_backend
    from metaclaw_core.rfdesign import extraction_evidence
    from .extraction_queries import _read
    root=Path(job_dir).resolve(strict=True);route_root=Path(route_root).resolve(strict=True)
    route,record,rows,witness=_verify_inputs(route_root);witness.tree(root)
    request=yaml_io.read_yaml(root/'request.yaml');extraction_request.validate_staged(request,root)
    ctx=reader.context(record);ctx['local_base_route']=dict(version=route['version'],stage=route['stage'],conductor_open=route['conductor_open'],terminal_ids=route['plan']['terminal_ids'])
    if (request['geometry_artifact_id']!=route['artifact_id'] or request['component_id']!='pa_ch_00' or request['top_cell']!=source.TOP
        or request['required_families']!=reader.FAMILIES or not same(request['source_binding'],route['source_binding']) or not same(request['context'],ctx)
        or Path(request['inputs']['layout']['source_path']).resolve()!=route_root/'routed.gds'
        or Path(request['inputs']['intended']['source_path']).resolve()!=route_root/'intended.sp'):
        raise ValueError('Actual route/native source binding differs')
    profile=reader._admitted_profile(root,request)
    if profile['profile_id']!=rows['positive']['request_binding']['profile_id']:raise ValueError('Native route profile changed')
    receipt=reader._receipt(root,request);oracle=reader.expected(record)
    if not same(yaml_io.read_yaml(root/'source-expectation.yaml'),oracle):raise ValueError('Native route oracle changed')
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml'),exit_code=0)
    if result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'} or result['reduction_map']:
        raise ValueError('Only unreduced native recognition observed here')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    port_support=reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    symbols=sorted({reader.METALS[p['terminal']['layer']] for d in oracle['devices'] if d['family']!='inductor' for p in d['pins']}|set(port_support['symbols']))
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in symbols:
        if symbol not in bindings or sum(l['name']==symbol for l in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat PA route context required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.route.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',native_layer_symbol=symbol,
                    source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=reader._pin_observations(oracle,regions,native_dbu_um=request['dbu_um'],inductor_support=port_support)
    local=reader._device_local_support(oracle,saved,request=request)
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=reader.assess(oracle,saved,pins,local),strict_raw_saved_replay=database.compare(raw,saved),native_contact_regions=regions,
        unavailable_conductor_symbols=unavailable,execution_receipt=receipt,source_root=str(route_root),native_root=str(root))
    summary=assess_native(rows['positive'],current,route['plan']);witness.current()
    return dict(schema='metahz.rfic-two-ce-base-route-readback/1',route=deepcopy(route),observation=current,summary=summary,
        physical_qualified=False,rf_qualified=False,adopted=False)
