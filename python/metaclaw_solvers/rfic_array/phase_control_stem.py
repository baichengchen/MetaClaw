"""Opt-in finite M1 stem between two verified SEL resistor-side pair rails.

No driver, gate-output bypass, semiconductor body tie or RF model is added.
The complete original-mask inventory remains in the local source manifest for
replay; portable repair metadata omits that duplicate inventory while retaining
all current geometry. Portable metadata alone cannot run this validator.
"""
from copy import deepcopy
from pathlib import Path
import math
from . import phase_control_bus as pairs, phase_delay_branch as branch, phase_return_join as returns
from . import phase_rf_bus, phase_rf_output, physical_components, physical_design
from . import physical_rf_access as access, process_repair, process_routing, process_stack, process_terminals

VERSION='ihp-phase-sel-pair-stem-20261004-v1'
CELL='phase_sel_pair_stem_v1'
KEY='selector_pair_stem'
ROLES=(*pairs.ROLES,*pairs.OUTPUT_ROLES)
CONDUCTIVE_SYMBOLS=frozenset([f'metal{i}_con' for i in range(1,6)]+['topmetal1_con','topmetal2_con'])


def _union_edges(terminal_ids,opened):
    """Partition API takes endpoint pairs, not a four-member union group.

    Admission already proves [0,1] and [2,3] are complete separate pairs.
    The positive stem adds only the one edge between those two groups.
    """
    if type(opened) is not bool or len(terminal_ids)!=4 or len(set(terminal_ids))!=4:
        raise ValueError('Four unique selector terminals and explicit control required')
    return [] if opened else [(terminal_ids[0],terminal_ids[2])]


def _scalar(s):
    return s['net_ids'][0] if s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(s['net_ids'])==1 else None


def _shape_record(shapes,dbu):
    """Exact integer geometry/ownership inventory; no digest or count-only gate."""
    rows=[]
    for s in shapes:
        rows.append([s['layer_id'],[list(p) for p in branch._ring(s['outer_um'],dbu)],
            [[list(p) for p in h] for h in sorted(branch._ring(h,dbu) for h in s.get('holes_um',[]))],
            s.get('cell_path'),s.get('instance_id'),s.get('ownership'),s.get('external_em_included')])
    return sorted(rows,key=repr)


def _base(scene,manifest):
    sc=deepcopy(scene);sc['flattened_shapes']=[s for s in sc['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=CELL]
    mf=deepcopy(manifest);mf.pop(KEY,None)
    return sc,mf


def _select(scene,manifest,stack,rule,audit):
    cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6
    shapes=list(physical_design.component_shapes(branch._candidate(scene,manifest,stack),cid))
    pins={p['id']:p for p in audit['terminal_contacts']};terminals={t['id']:t for t in manifest['terminals']}
    tids=[cid+'.'+r for r in ROLES];groups=[];rails=[];allowed=[]
    for key,cell,roles in ((pairs.KEY,pairs.CELL,pairs.ROLES),(pairs.OUTPUT_KEY,pairs.OUTPUT_CELL,pairs.OUTPUT_ROLES)):
        record=manifest[key];ids=[cid+'.'+r for r in roles]
        if record['diagnostic_open'] is not False:raise ValueError('Two positive existing selector pairs required')
        for tid in ids:
            t=terminals[tid];p=pins[tid]
            if (t['terminal']!='PLUS0' or t['circuit_binding']['pin']!='1' or t['circuit_binding']['net']!='SEL'
                    or p['net']!='SEL' or p['contact_status']!='resolved'):
                raise ValueError('Exact rhigh pin1/PLUS0 SEL access required')
            device=next((d for d in manifest['gate_resistors'] if d['id']==tid.rsplit('.',1)[0]),None)
            if device is None or device['model']!='rhigh':raise ValueError('Actual rhigh selector source required')
        group=pins[ids[0]]['conductive_group_id'];groups.append(group)
        if group is None or pins[ids[1]]['conductive_group_id']!=group or {t for t,p in pins.items() if p.get('conductive_group_id')==group}!=set(ids):
            raise ValueError('Each original pair group must contain exactly its two PLUS0 terminals')
        rows=[s for s in shapes if s['cell_path'].rsplit(':',1)[-1]==cell and s['layer_id']==rule['masks']['metal1_drw']]
        if len(rows)!=1 or branch._inventory(rows,dbu)!=branch._inventory([dict(p,layer_id=rule['masks']['metal1_drw']) for p in record['installed']['polygons']],dbu):
            raise ValueError('One complete unchanged source pair rail required')
        source_ids={s for island in audit['conductive_islands'] if island['conductive_group_id']==group for s in island['source_shape_ids']}
        members=[s for s in shapes if s['id'] in source_ids and s['layer_id']==rule['masks']['metal1_drw']]
        expected=[*record['source_shapes'],*rows]
        if branch._inventory(members,dbu)!=branch._inventory(expected,dbu):raise ValueError('Selector source group contains unexpected metal access')
        rails.append(rows[0]);allowed.extend(members)
    if groups[0]==groups[1]:raise ValueError('Two still-separate selector pair groups required')
    return rails,allowed,shapes,tids


def _require(scene,manifest,gds,ob,summary,drc,control,pdk):
    binding=ob['request_binding'];prior=manifest.get(pairs.OUTPUT_KEY,{})
    required=('expected_topology_observed','selector_pair_same_saved_net','prior_selector_input_pair_preserved',
        'primitive_inventory_preserved','terminal_statuses_preserved','expected_partition_observed',
        'full_original_native_polygons_preserved','prior_common_input_bus_preserved','prior_common_output_bus_preserved',
        'prior_joined_local_return_preserved','separate_native_body_net_preserved','prior_gate_body_finger_relations_preserved',
        'inherited_distributed_classifications_current')
    if (KEY in manifest or prior.get('status')!='generated_sel_output_pair' or prior.get('diagnostic_open') is not False
            or summary.get('schema')!='metahz.phase-sel-output-pair-observation/1' or summary.get('request_binding')!=binding
            or summary.get('diagnostic_open') is not False or summary.get('device_count')!=48
            or any(summary.get(k) is not False for k in ('physical_qualified','rf_node_merge','body_access_verified','external_ground_connected'))
            or any(summary.get(k) is not True for k in required) or summary.get('diagnostics')!=[]
            or binding['component_id']!=manifest['component_id'] or binding['source_revision_id']!=manifest['design_revision_id']
            or manifest['body_contract']!=physical_components.common_body_contract(pdk)):
        raise ValueError('Exact admitted positive16 native source required')
    ds=drc.get('source_binding',{})
    if (drc.get('schema')!='metahz.ihp-process-rule-result/1' or drc.get('rule_set')!='main_core'
            or drc.get('execution_status')!='PROCESS_COMPLETED' or drc.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(drc.get('violation_count')) is not int or drc['violation_count']!=0
            or ds.get('artifact_id')!=binding['geometry_artifact_id'] or ds.get('component_id')!=binding['component_id']
            or ds.get('design_revision_id')!=binding['source_revision_id'] or ds.get('architecture')!=manifest['architecture']):
        raise ValueError('Exact positive16 selected main_core result required')
    cb=control.get('request_binding',{})
    if (control.get('schema')!=summary['schema'] or control.get('diagnostic_open') is not True
            or control.get('expected_topology_observed') is not True or control.get('selector_pair_same_saved_net') is not False
            or any(control.get(k) is not True for k in required if k!='selector_pair_same_saved_net')
            or control.get('diagnostics')!=[] or control.get('device_count')!=48
            or any(control.get(k) is not False for k in ('physical_qualified','rf_node_merge','body_access_verified','external_ground_connected'))
            or control.get('baseline_request_binding')!=summary.get('baseline_request_binding')
            or not isinstance(summary.get('baseline_request_binding'),dict)
            or any(cb.get(k)!=binding[k] for k in ('component_id','source_revision_id','profile_id','dbu_um'))
            or cb.get('geometry_artifact_id')==binding['geometry_artifact_id']):
        raise ValueError('Exact independent output16 conductor gap required')
    target=Path(gds).resolve(strict=True);source=Path(ob['phase']['observation']['source_master']).resolve(strict=True)
    if target==source or target.read_bytes()!=source.read_bytes():raise ValueError('Separate unchanged positive16 source copy required')
    pairs.validate_output_geometry(scene,manifest,pdk_source=pdk)
    return binding


def plan_stem(rails,allowed,shapes,*,rule,dbu,bounds,conductor_open=False,gap_location='center'):
    """Deterministic source-grid interval search; no guessed corridor or new cut."""
    import pya
    if type(conductor_open) is not bool or gap_location not in ('center','input_attachment') or len(rails)!=2:
        raise ValueError('Two rails and explicit supported new-stem control required')
    if gap_location!='center' and not conductor_open:raise ValueError('Endpoint control requires an open stem')
    if not math.isfinite(dbu) or dbu<=0 or abs(rule['grid_um']/dbu-round(rule['grid_um']/dbu))>1e-7:
        raise ValueError('Exact integral source routing grid required')
    lookup={s['id']:s for s in shapes};ids={s['id'] for s in allowed}
    if len(lookup)!=len(shapes) or len(ids)!=len(allowed) or any(s['id'] not in lookup or not branch._same_shape(s,lookup[s['id']],dbu) for s in [*allowed,*rails]):
        raise ValueError('Exact unique original full source shapes required')
    regions=[branch._region(s,dbu) for s in rails];boxes=[r.bbox() for r in regions]
    if any(s['layer_id']!=rule['masks']['metal1_drw'] or r.count()!=1 or r.area()!=b.area() for s,r,b in zip(rails,regions,boxes)):
        raise ValueError('Full rectangular source Metal1 rails required')
    a,b=boxes
    if a.top>=b.bottom:raise ValueError('Ordered separated input/output rail rows required')
    grid=round(rule['grid_um']/dbu);width=round(rule['width_um']/dbu)
    if width<=0 or width%2 or width*dbu!=rule['width_um']:raise ValueError('Even source-grid width required')
    half=width//2;space=math.ceil(rule['clearance_um']/dbu-1e-9)
    y0=(a.bottom+a.top)//2;y1=(b.bottom+b.top)//2
    if (a.bottom+a.top)%2 or (b.bottom+b.top)%2 or y0%grid or y1%grid:raise ValueError('Exact source-grid rail centers required')
    lo=math.ceil((max(a.left,b.left)+half)/grid)*grid;hi=math.floor((min(a.right,b.right)-half)/grid)*grid
    intervals=[(lo,hi)] if lo<=hi else [];obstacles=[]
    for s in shapes:
        if s['id'] in ids:continue
        layer=s['layer_id']
        if layer not in (rule['masks']['metal1_drw'],rule['masks']['metal1_filler'],rule['masks']['cont_drw'],rule['masks']['via1_drw']):continue
        r=branch._region(s,dbu);inflation=half+(space if layer in (rule['masks']['metal1_drw'],rule['masks']['metal1_filler']) else 0)
        box=r.bbox()
        if box.top<y0-half or box.bottom>y1+half:continue
        left=math.floor((box.left-inflation)/grid)*grid;right=math.ceil((box.right+inflation)/grid)*grid
        if right<lo or left>hi:continue
        obstacles.append({'code':'STEM_FOREIGN_METAL_CLEARANCE' if inflation>half else 'STEM_FOREIGN_CUT_CONTACT','object_id':s['id']})
        intervals=[piece for start,end in intervals for piece in ((start,min(end,left-grid)),(max(start,right+grid),end)) if piece[0]<=piece[1]]
    candidates=[];mid=round((lo+hi)/(2*grid))*grid
    for start,end in sorted(intervals,key=lambda r:(abs((r[0]+r[1])/2-mid),r)):
        for x in (min(end,max(start,mid)),round((start+end)/(2*grid))*grid,start,end):
            if start<=x<=end and x not in candidates:candidates.append(x)
    permitted=pya.Region()
    for s in allowed:permitted+=branch._region(s,dbu)
    limit=branch._region({'outer_um':returns._rect(*bounds),'holes_um':[]},dbu);errors=[];chosen=None
    for x in candidates:
        wire=pya.Region(pya.Box(x-half,y0-half,x+half,y1+half));whole=(permitted+wire).merged();current=[]
        if not (wire-limit).is_empty():current.append({'code':'STEM_OUTSIDE_SOURCE_BOUNDS'})
        if any((wire&r).area()<=0 for r in regions):current.append({'code':'STEM_ENDPOINT_CONTACT_MISSING'})
        if (whole.count()!=1 or not whole.width_check(width).is_empty() or not whole.notch_check(round(rule['values']['M1_b']/dbu)).is_empty()
                or wire.area()*dbu**2<rule['minimum_area_um2']):current.append({'code':'STEM_WIDTH_AREA_OR_NOTCH'})
        for s in shapes:
            if s['id'] in ids:continue
            r=branch._region(s,dbu);layer=s['layer_id']
            if layer in (rule['masks']['metal1_drw'],rule['masks']['metal1_filler']) and not (wire.sized(space)&r).is_empty():current.append({'code':'STEM_FOREIGN_METAL_CLEARANCE','object_id':s['id']})
            if layer in (rule['masks']['cont_drw'],rule['masks']['via1_drw']) and not (wire&r).is_empty():current.append({'code':'STEM_FOREIGN_CUT_CONTACT','object_id':s['id']})
        if not current:chosen=(x,wire);break
        errors.extend(current)
    if chosen is None:return {'status':'blocked','reason':'NO_CLEAR_SAME_LAYER_STEM','screen_diagnostics':errors or obstacles or [{'code':'NO_COMMON_RAIL_INTERVAL'}],
        'new_via_count':0,'new_contact_count':0}
    x,wire=chosen;gap=None;installed=wire
    if conductor_open:
        gap_units=round(rule['control_gap_um']/dbu)
        if gap_units<=0 or gap_units%2:raise ValueError('Even exact source-grid gap required')
        center=round((y0+y1)/(2*grid))*grid if gap_location=='center' else math.ceil((a.top+gap_units+space)/grid)*grid
        cut=pya.Region(pya.Box(x-width,center-gap_units//2,x+width,center+gap_units//2))
        if not (cut&permitted).is_empty():raise ValueError('Control gap intersects original pair geometry')
        installed=(wire-cut).merged();parts=list(installed.each())
        membership=sorted(sorted(i for i,e in enumerate(regions) if (pya.Region(p)&e).area()>0) for p in parts)
        if membership!=[[0],[1]] or any(p.area()*dbu**2<rule['minimum_area_um2'] for p in parts):raise ValueError('Stem gap must leave one valid piece on each complete source pair')
        gap={'polygon_um':returns._rect((x-width)*dbu,(center-gap_units//2)*dbu,(x+width)*dbu,(center+gap_units//2)*dbu),
            'length_um':rule['control_gap_um'],'location':gap_location,'scope':'Only new stem; original pair rails preserved; expected two-plus-two partition'}
    polys=[{'outer_um':[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hull()],
        'holes_um':[[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hole(i)] for i in range(p.holes())]} for p in installed.each()]
    return {'status':'proposed','centerline_um':[[round(x*dbu,9),round(y0*dbu,9)],[round(x*dbu,9),round(y1*dbu,9)]],
        'length_um':round((y1-y0)*dbu,9),'width_um':rule['width_um'],'installed':polys,'gap':gap,'screen_diagnostics':[],
        'new_via_count':0,'new_contact_count':0}


def join_sel_stem(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,control_assessment,conductor_open=False):
    """Add one new stem or its central gap only after admitted pair16 evidence."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    if type(conductor_open) is not bool:raise ValueError('Explicit boolean stem control required')
    ob=source_observation;binding=_require(scene,manifest,gds_path,ob,prior_assessment,process_assessment,control_assessment,pdk_source)
    cid=manifest['component_id'];stack=process_stack.manifest(pdk_source);rule=returns.rules(pdk_source)
    dbu=scene['source']['precision_m']*1e6;current=deepcopy(scene);out=deepcopy(manifest);target=Path(gds_path)
    if process_terminals.line_characterization_ports(manifest,stack,gds_file=target)!=manifest['ports']:raise ValueError('Original physical ports differ')
    before=process_routing.audit_component(branch._candidate(current,manifest,stack),cid)
    if before['unexpected_multinet_groups'] or len([r for r in before['distributed_access_validation'] if r['status']=='geometrically_classified'])!=2:
        raise ValueError('Both inherited distributed paths required')
    rails,allowed,shapes,tids=_select(current,manifest,stack,rule,before);pins=pairs._pins(ob)
    supports=[returns._support(s,ob,dbu,symbol='metal1_con') for s in rails];nets=[_scalar(s) for s in supports]
    if None in nets or len(set(nets))!=2:raise ValueError('Two complete distinct native source pair rails required')
    for i,tid in enumerate(tids):
        p=pins[tid]
        if p['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or p['net_ids']!=[nets[i//2]]:raise ValueError('Actual selector terminal support differs from source pair')
    if {t for t,p in pins.items() if len(p['net_ids'])==1 and p['net_ids'][0] in nets}!=set(tids):raise ValueError('Selector pair shares another terminal net')
    if set(returns._body_nets(ob))&set(nets):raise ValueError('Selector pair shares native body')
    plan=plan_stem(rails,allowed,shapes,rule=rule,dbu=dbu,bounds=scene['bounds_um'],conductor_open=conductor_open)
    record={'generator_version':VERSION,'status':'blocked','source_geometry_modified':False,'diagnostic_open':conductor_open,
        'terminal_ids':tids,'intended_net':'SEL','source_observation_binding':deepcopy(binding),
        'prior_control_observation_binding':deepcopy(control_assessment['request_binding']),'source_shapes':deepcopy(rails),
        'source_native_support':supports,'original_shape_inventory':_shape_record(current['flattened_shapes'],dbu),
        'rules':rule,'plan':plan,'original_ports':deepcopy(manifest['ports']),
        'ownership':'external_control_access_partition_pending','native_extraction':'not_run','new_via_count':0,
        'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,'rf_node_merge':False,'adoptable':False,
        'scope':'Finite four-terminal SEL resistor-side bus only; SEL_N, driver, timing and RF remain unqualified'}
    out[KEY]=record
    if plan['status']!='proposed':return current,out
    record['installed']={'polygons':deepcopy(plan['installed']),'gap':deepcopy(plan['gap'])}
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(CELL) is not None:raise ValueError('Immutable SEL stem exists')
    cell=kl.create_cell(CELL);_,layer,datatype=rule['masks']['metal1_drw'].split(':')
    for s in plan['installed']:cell.shapes(kl.layer(int(layer),int(datatype))).insert(process_routing._polygon(s['outer_um'],s['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(CELL+'.gds')
    if path.exists():raise FileExistsError('SEL stem candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=CELL,component_id=cid)
    for s in updated['flattened_shapes']:
        if s['cell_path'].rsplit(':',1)[-1]==CELL:s['mapping']='finite_sel_stem_external_parasitics_pending'
    record['status']='generated_sel_pair_stem';after=process_routing.audit_component(branch._candidate(updated,out,stack),cid)
    try:
        validate_geometry(updated,out,pdk_source=pdk_source)
        old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']};new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
        branch.check_partition(old,new,_union_edges(tids,conductor_open))
        if after['unexpected_multinet_groups'] or len([r for r in after['distributed_access_validation'] if r['status']=='geometrically_classified'])!=2:
            raise ValueError('Inherited distributed paths changed')
        preserved=access.validate_reference_vias(before,after,before_shapes=shapes,
            after_shapes=list(physical_design.component_shapes(branch._candidate(updated,out,stack),cid)),dbu=dbu)
        if process_terminals.line_characterization_ports(manifest,stack,gds_file=path)!=manifest['ports']:raise ValueError('Actual 3D ports changed')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_SELECTOR_STEM_REJECTED',detail=str(error),rejected_candidate_gds=str(path));return current,out
    baseline=target.with_name('phase-cell-before-sel-stem.gds')
    if baseline.exists():raise FileExistsError('SEL stem baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),original_polygons_preserved=True,
        original_ports_preserved=True,via_preservation=preserved,inherited_distributed_classifications_current=True,
        prior_partitions_preserved_except_selector_plus_union=True)
    return updated,out


def validate_geometry(scene,manifest,*,pdk_source):
    record=manifest[KEY];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6;rule=returns.rules(pdk_source)
    if (record['generator_version']!=VERSION or record['status']!='generated_sel_pair_stem' or record['rules']!=rule
            or record['intended_net']!='SEL' or record['terminal_ids']!=[cid+'.'+r for r in ROLES]
            or record['original_ports']!=manifest['ports'] or type(record['diagnostic_open']) is not bool
            or any(record.get(k) is not False for k in ('physical_qualified','body_access_verified','external_ground_connected','rf_node_merge','adoptable'))):
        raise ValueError('Exact current SEL stem intent/rules/ports required')
    base,mf=_base(scene,manifest)
    if _shape_record(base['flattened_shapes'],dbu)!=record['original_shape_inventory']:raise ValueError('Complete original mask/ownership inventory changed')
    # Existing pair screens intentionally reject a foreign touching wire. Replay
    # those operators on exact pre-stem geometry, then assess the new union here.
    pairs.validate_output_geometry(base,mf,pdk_source=pdk_source)
    stack=process_stack.manifest(pdk_source);audit=process_routing.audit_component(branch._candidate(base,mf,stack),cid)
    rails,allowed,shapes,tids=_select(base,mf,stack,rule,audit)
    if len(record['source_shapes'])!=2 or any(not branch._same_shape(a,b,dbu) for a,b in zip(rails,record['source_shapes'])):raise ValueError('Original complete pair rail changed')
    plan=plan_stem(rails,allowed,shapes,rule=rule,dbu=dbu,bounds=scene['bounds_um'],conductor_open=record['diagnostic_open'])
    if plan!=record['plan'] or plan['status']!='proposed':raise ValueError('Stem does not match source-grid plan')
    installed={'polygons':deepcopy(plan['installed']),'gap':deepcopy(plan['gap'])}
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==CELL]
    expected=[dict(s,layer_id=rule['masks']['metal1_drw']) for s in installed['polygons']]
    if (installed!=record['installed'] or branch._inventory(actual,dbu)!=branch._inventory(expected,dbu)
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual stem/control masks or ownership differ')
    return {'exact_selector_stem_route_control':True,'complete_original_masks_preserved':True,'physical_qualified':False}


def _primitive(value):
    ids=set();pins={}
    for d in value['phase']['observation']['saved_inventory']['devices']:
        key=(d['id'],d['name'],d['family'],d['raw_locator']['device_id'],d['raw_locator']['transform'],tuple(sorted((p['name'],p['value'],p['unit']) for p in d['parameters'])))
        if key in ids:raise ValueError('Duplicate native primitive')
        ids.add(key)
        for p in d['terminals']:
            pk=(key,p['role'])
            if pk in pins:raise ValueError('Duplicate native primitive role')
            pins[pk]=p['net_id']
    return ids,pins


def assess(observed,manifest,scene,*,baseline_observation,pdk_source):
    """Exact two-pair union, complete old conductor and primitive partitions."""
    validate_geometry(scene,manifest,pdk_source=pdk_source)
    record=manifest[KEY];cid=manifest['component_id'];opened=record['diagnostic_open'];baseline=baseline_observation;binding=observed['request_binding']
    if (record['source_observation_binding']!=baseline['request_binding']
            or any(binding[k]!=baseline['request_binding'][k] for k in ('component_id','source_revision_id','profile_id','dbu_um'))
            or binding['component_id']!=cid or binding['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Distinct current stem and exact positive16 baseline required')
    dbu=scene['source']['precision_m']*1e6;old_pins,new_pins=pairs._pins(baseline),pairs._pins(observed)
    old={k:(v['net_ids'][0] if len(v['net_ids'])==1 else None) for k,v in old_pins.items()}
    new={k:(v['net_ids'][0] if len(v['net_ids'])==1 else None) for k,v in new_pins.items()};tids=record['terminal_ids']
    source_nets=[old.get(t) for t in tids]
    if (None in source_nets or source_nets[0]!=source_nets[1] or source_nets[2]!=source_nets[3] or source_nets[0]==source_nets[2]):raise ValueError('Two distinct complete original selector pairs required')
    statuses=set(old_pins)==set(new_pins) and all(old_pins[k]['status']==new_pins[k]['status'] for k in old_pins)
    oi,op=_primitive(baseline);ni,np=_primitive(observed);old.update(op);new.update(np);inventory=oi==ni and len(oi)==48;diagnostics=[]
    for source_name,rows in [('native',baseline['native_regions']),('contact',baseline['phase']['observation']['contact_regions'])]:
        target=observed['native_regions'] if source_name=='native' else observed['phase']['observation']['contact_regions']
        if any(r['native_layer_symbol'] not in CONDUCTIVE_SYMBOLS for r in [*rows,*target]):raise ValueError('Unsupported old-region symbol: full conductor preservation unavailable')
        for ri,row in enumerate(rows):
            for pi,polygon in enumerate(row['polygons']):
                support=access.full_polygon_support(polygon,target,symbol=row['native_layer_symbol']);key=f'old_region:{source_name}:{ri}:{pi}'
                old[key]=row['net_id'];new[key]=_scalar(support)
                if new[key] is None:diagnostics.append({'code':'OLD_NATIVE_POLYGON_SUPPORT_LOST','key':key})
    try:branch.check_partition(old,new,_union_edges(tids,opened));partition=True
    except ValueError as error:partition=False;diagnostics.append({'code':'UNEXPECTED_NATIVE_PARTITION','detail':str(error)})
    source=[returns._support(s,observed,dbu,symbol='metal1_con') for s in record['source_shapes']]
    terminal_support=[]
    for tid in tids:
        terminal=next(t for t in manifest['terminals'] if t['id']==tid)
        terminal_support.append(returns._support({'outer_um':terminal['polygon_um'],'holes_um':[]},observed,dbu,symbol='metal1_con'))
    wire=[returns._support(s,observed,dbu,symbol='metal1_con') for s in record['installed']['polygons']]
    endpoints=all(_scalar(s) is not None and _scalar(s)==new.get(t) for s,t in zip(terminal_support,tids))
    pair_ok=endpoints and all(_scalar(source[i]) is not None and _scalar(source[i])==new.get(tids[2*i])==new.get(tids[2*i+1]) for i in range(2))
    joined=pair_ok and _scalar(source[0])==_scalar(source[1]);permitted={new.get(t) for t in tids}
    wire_ok=bool(wire) and all(_scalar(s) is not None and _scalar(s) in permitted for s in wire)
    if opened:wire_ok=wire_ok and {_scalar(s) for s in wire}==permitted and len(permitted)==2
    gates=[new.get(t['id']) for t in manifest['terminals'] if t.get('terminal')=='MINUS0' and t.get('device_id','').endswith('_gate')]
    gate_ok=len(gates)==8 and None not in gates and not set(gates)&permitted
    body=returns._body_nets(observed);body_separate=not set(body)&permitted
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in
        ('parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    sheets=[returns._support(s,observed,dbu) for s in manifest[returns.KEY]['source_sheets']]
    return_ok=all(_scalar(s) is not None for s in sheets) and _scalar(sheets[0])==_scalar(sheets[1]) and _scalar(sheets[0]) not in permitted and _scalar(sheets[0]) not in body
    audit=process_routing.audit_component(branch._candidate(scene,manifest,process_stack.manifest(pdk_source)),cid)
    distributed=not audit['unexpected_multinet_groups'] and len([v for v in audit['distributed_access_validation'] if v['status']=='geometrically_classified'])==2
    input_nets=[new.get(cid+'.'+r) for r in phase_rf_bus.ROLES];output_nets=[new.get(cid+'.'+r) for r in phase_rf_output.ROLES]
    input_ok=None not in input_nets and len(set(input_nets))==1 and not set(input_nets)&(permitted|set(body)|{_scalar(sheets[0])})
    output_ok=None not in output_nets and len(set(output_nets))==1 and not set(output_nets)&(permitted|set(body)|set(input_nets)|{_scalar(sheets[0])})
    good=all((inventory,statuses,partition,pair_ok,joined!=opened,wire_ok,gate_ok,body_separate,prior,return_ok,distributed,input_ok,output_ok)) and not diagnostics
    return {'schema':'metahz.phase-sel-stem-observation/1','request_binding':deepcopy(binding),'baseline_request_binding':deepcopy(baseline['request_binding']),
        'diagnostic_open':opened,'device_count':len(ni),'primitive_inventory_preserved':inventory,'terminal_statuses_preserved':statuses,
        'expected_partition_observed':partition,'full_original_native_polygons_preserved':not any(d['code']=='OLD_NATIVE_POLYGON_SUPPORT_LOST' for d in diagnostics),
        'selector_all_four_same_saved_net':joined,'source_selector_pairs_preserved':pair_ok,'gate_outputs_separate_from_selector':gate_ok,
        'prior_common_input_bus_preserved':input_ok,'prior_common_output_bus_preserved':output_ok,'source_rail_support':source,
        'selector_terminal_support':terminal_support,'new_wire_support':wire,'prior_joined_local_return_preserved':return_ok,
        'separate_native_body_net_preserved':body_separate,'prior_gate_body_finger_relations_preserved':prior,
        'inherited_distributed_classifications_current':distributed,'expected_topology_observed':good,'diagnostics':diagnostics,
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'scope':'Finite four-terminal SEL resistor-side bus only; SEL_N, driver, timing, RF/PEX/LVS and body-domain qualification remain unestablished'}
