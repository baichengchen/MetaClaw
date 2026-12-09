"""Source-bound finite common SEL input pair bus; no switch or RF-model bypass.

This opt-in production operator connects only two actual rhigh PLUS0
accesses. Existing branch, return, body and gate geometry stays immutable.
"""
from copy import deepcopy
from pathlib import Path
from . import physical_design,physical_rf_access as access,phase_delay_branch as branch
from . import phase_rf_output,phase_rf_bus,phase_return_join,physical_components,process_repair,process_routing,process_stack,process_terminals

VERSION='ihp-phase-sel-input-pair-20261004-v1'
CELL='phase_sel_input_pair_v1'
KEY='selector_input_pair'
ROLES=('m_in_ref_sh_gate.PLUS0','m_in_dly_ser_gate.PLUS0')
OUTPUT_VERSION='ihp-phase-sel-output-pair-20261004-v1'
OUTPUT_CELL='phase_sel_output_pair_v1'
OUTPUT_KEY='selector_output_pair'
OUTPUT_ROLES=('m_out_ref_sh_gate.PLUS0','m_out_dly_ser_gate.PLUS0')


def _variant(row):
    if row=='input':return KEY,CELL,VERSION,ROLES
    if row=='output':return OUTPUT_KEY,OUTPUT_CELL,OUTPUT_VERSION,OUTPUT_ROLES
    raise ValueError('Explicit source-bound input/output selector row required')


_pins=phase_rf_bus._pins


def _select(scene,manifest,stack,rule,audit,*,row='input'):
    _,_,_,roles=_variant(row)
    cid=manifest['component_id'];shapes=list(physical_design.component_shapes(branch._candidate(scene,manifest,stack),cid))
    pins={p['id']:p for p in audit['terminal_contacts']};tids=[cid+'.'+r for r in roles];selected=[]
    for tid in tids:
        pin=pins[tid]
        terminal=next((p for p in manifest['terminals'] if p['id']==tid),None)
        device=next((d for d in manifest['gate_resistors'] if d['id']==tid.rsplit('.',1)[0]),None)
        if (terminal is None or device is None or device['model']!='rhigh' or terminal['terminal']!='PLUS0'
                or terminal['circuit_binding']['pin']!='1' or terminal['circuit_binding']['net']!='SEL'):
            raise ValueError('Exact rhigh pin1/PLUS0 selector binding required')
        if pin['net']!='SEL' or pin['contact_status']!='resolved':raise ValueError('Exact resistor PLUS0 SEL pin role required')
        ids={sid for island in audit['conductive_islands'] if island['conductive_group_id']==pin['conductive_group_id'] for sid in island['source_shape_ids']}
        matches=[s for s in shapes if s['id'] in ids and s['layer_id']==rule['masks']['metal1_drw'] and s.get('instance_id')==tid.rsplit('.',1)[0]]
        if len(matches)!=1:raise ValueError('One exact full resistor-owned Metal1 PLUS0 access required')
        actual=branch._region(matches[0],scene['source']['precision_m']*1e6)
        support=branch._region({'outer_um':terminal['polygon_um'],'holes_um':[]},scene['source']['precision_m']*1e6)
        if not (actual^support).is_empty():raise ValueError('Exact complete PLUS0 source polygon required')
        selected.append(dict(deepcopy(matches[0]),endpoint_terminal_id=tid))
    groups={pins[t]['conductive_group_id'] for t in tids}
    if len(groups)!=2 or {t for t,p in pins.items() if p.get('conductive_group_id') in groups}!=set(tids):
        raise ValueError('SEL endpoints must be two isolated source-terminal groups')
    return selected,shapes,tids


def _require(scene,manifest,gds,observed,assessment,process,control,pdk_source,*,row='input'):
    key,_,_,_=_variant(row)
    prior_key=phase_rf_output.KEY if row=='input' else KEY
    prior_status='generated_common_rf_output' if row=='input' else 'generated_sel_input_pair'
    prior_schema='metahz.phase-common-rf-output-observation/1' if row=='input' else 'metahz.phase-sel-input-pair-observation/1'
    joined_key='output_sources_same_saved_net' if row=='input' else 'selector_pair_same_saved_net'
    binding=observed['request_binding'];drc=process.get('source_binding',{});prior=manifest[prior_key]
    if (manifest.get(key) or prior['status']!=prior_status or prior['diagnostic_open'] is not False
            or assessment.get('schema')!=prior_schema or assessment.get('diagnostic_open') is not False
            or assessment.get('request_binding')!=binding or assessment.get('expected_topology_observed') is not True
            or assessment.get(joined_key) is not True or assessment.get('prior_common_input_bus_preserved') is not True or assessment.get('prior_joined_local_return_preserved') is not True or assessment.get('separate_native_body_net_preserved') is not True
            or (row=='output' and assessment.get('prior_common_output_bus_preserved') is not True)
            or assessment.get('device_count')!=48 or binding['component_id']!=manifest['component_id']
            or binding['source_revision_id']!=manifest['design_revision_id']
            or manifest['body_contract']!=physical_components.common_body_contract(pdk_source)
            or process.get('schema')!='metahz.ihp-process-rule-result/1' or process.get('rule_set')!='main_core'
            or process.get('execution_status')!='PROCESS_COMPLETED' or process.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(process.get('violation_count')) is not int or process['violation_count']!=0
            or drc.get('artifact_id')!=binding['geometry_artifact_id'] or drc.get('component_id')!=binding['component_id']
            or drc.get('design_revision_id')!=binding['source_revision_id'] or drc.get('architecture')!=manifest['architecture']):
        raise ValueError('Exact positive'+('14' if row=='input' else '15')+' native/main_core/common-body source required')
    if (not isinstance(assessment.get('baseline_request_binding'),dict) or control.get('schema')!=assessment['schema'] or control.get('diagnostic_open') is not True
            or control.get('expected_topology_observed') is not True or control.get('device_count')!=48
            or control.get(joined_key) is not False
            or control.get('baseline_request_binding')!=assessment.get('baseline_request_binding')
            or control.get('request_binding',{}).get('component_id')!=binding['component_id']
            or control.get('request_binding',{}).get('source_revision_id')!=binding['source_revision_id']
            or control.get('request_binding',{}).get('geometry_artifact_id')==binding['geometry_artifact_id']):
        raise ValueError('Exact independent '+('output14' if row=='input' else 'selector15')+' gap observation required')
    original=Path(observed['phase']['observation']['source_master']).resolve(strict=True);target=Path(gds).resolve(strict=True)
    if original==target or original.read_bytes()!=target.read_bytes():raise ValueError('Separate unchanged source copy required')
    if row=='output':validate_geometry(scene,manifest,pdk_source=pdk_source)
    else:phase_rf_output.validate_geometry(scene,manifest,pdk_source=pdk_source)
    return binding



def plan_pair(endpoints,shapes,*,rule,dbu,bounds,conductor_open=False):
    """Only the derived straight path between two same-row M1 resistor pads."""
    import math,pya
    if type(conductor_open) is not bool or len(endpoints)!=2:raise ValueError('Two endpoints and explicit control required')
    lookup={s['id']:s for s in shapes};ids={s['id'] for s in endpoints}
    if len(lookup)!=len(shapes) or len(ids)!=2 or any(s['id'] not in lookup or not branch._same_shape(s,lookup[s['id']],dbu) for s in endpoints):
        raise ValueError('Exact unique original source shapes required')
    regions=[branch._region(s,dbu) for s in endpoints];boxes=[r.bbox() for r in regions]
    if any(s['layer_id']!=rule['masks']['metal1_drw'] or r.count()!=1 or r.area()!=b.area() for s,r,b in zip(endpoints,regions,boxes)):
        raise ValueError('Full rectangular actual Metal1 endpoint required')
    a,b=boxes;centres=[[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2] for box in boxes]
    if a.right>=b.left or centres[0][1]!=centres[1][1]:raise ValueError('Separate ordered same-row source pads required')
    if any(abs(v/rule['grid_um']-round(v/rule['grid_um']))>1e-7 for point in centres for v in point):raise ValueError('Exact source-grid route centers required')
    x0,y=centres[0];x1,_=centres[1];width=rule['width_um'];rect=phase_return_join._rect
    polygon=rect(x0-width/2,y-width/2,x1+width/2,y+width/2)
    wire=branch._region({'outer_um':polygon,'holes_um':[]},dbu);allowed=(regions[0]+regions[1]).merged();errors=[]
    limit=branch._region({'outer_um':rect(*bounds),'holes_um':[]},dbu)
    if not (wire-limit).is_empty():errors.append({'code':'SELECTOR_OUTSIDE_SOURCE_BOUNDS'})
    if any((wire&r).area()<=0 for r in regions):errors.append({'code':'SELECTOR_ENDPOINT_CONTACT_MISSING'})
    whole=(wire+allowed).merged()
    if (whole.count()!=1 or not whole.width_check(round(width/dbu)).is_empty()
            or not whole.notch_check(round(rule['values']['M1_b']/dbu)).is_empty()
            or wire.area()*dbu**2<rule['minimum_area_um2']):errors.append({'code':'SELECTOR_WIDTH_AREA_OR_NOTCH'})
    space=math.ceil(rule['clearance_um']/dbu-1e-9)
    for shape in shapes:
        if shape['id'] in ids:continue
        layer=shape['layer_id'];r=branch._region(shape,dbu)
        if layer in (rule['masks']['metal1_drw'],rule['masks']['metal1_filler']) and not (wire.sized(space)&r).is_empty():
            errors.append({'code':'SELECTOR_FOREIGN_METAL_CLEARANCE','object_id':shape['id']})
        if layer in (rule['masks']['cont_drw'],rule['masks']['via1_drw']) and not (wire&r).is_empty():
            old_contact=(layer==rule['masks']['cont_drw'] and any(shape.get('instance_id')==s.get('instance_id')
                and s.get('instance_id') is not None and (r-e).is_empty() for s,e in zip(endpoints,regions)))
            if not old_contact:errors.append({'code':'SELECTOR_FOREIGN_CUT_CONTACT','object_id':shape['id']})
    gap=None;installed=[{'outer_um':polygon,'holes_um':[]}]
    if conductor_open:
        center=round(((x0+x1)/2)/rule['grid_um'])*rule['grid_um'];half=rule['control_gap_um']/2
        gap_polygon=rect(center-half,y-width,center+half,y+width)
        cut=branch._region({'outer_um':gap_polygon,'holes_um':[]},dbu)
        if not (cut&allowed).is_empty():raise ValueError('Gap intersects original resistor pad')
        opened=(wire-cut).merged();pieces=list(opened.each())
        membership=sorted(sorted(i for i,e in enumerate(regions) if (pya.Region(p)&e).area()>0) for p in pieces)
        if membership!=[[0],[1]]:raise ValueError('Independent selector gap must split two endpoint pieces')
        if any(p.area()*dbu**2<rule['minimum_area_um2'] for p in pieces):raise ValueError('Selector control piece below source area rule')
        installed=[{'outer_um':[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hull()],
            'holes_um':[[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hole(i)] for i in range(p.holes())]} for p in pieces]
        gap={'polygon_um':gap_polygon,'length_um':rule['control_gap_um'],'scope':'only new Metal1; original resistor pads unchanged'}
    return {'status':'blocked' if errors else 'proposed','centerline_um':centres,'length_um':round(x1-x0,9),
        'width_um':width,'positive_polygon_um':polygon,'installed':installed,'gap':gap,'screen_diagnostics':errors,
        'new_via_count':0,'new_contact_count':0}


def join_sel_pair(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,control_assessment,conductor_open=False):
    """Connect only current SEL sources with exact full-mask routing screens."""
    return _join_pair(scene,manifest,gds_path,pdk_source=pdk_source,source_observation=source_observation,
        prior_assessment=prior_assessment,process_assessment=process_assessment,control_assessment=control_assessment,
        conductor_open=conductor_open,row='input')


def join_sel_output_pair(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,control_assessment,conductor_open=False):
    """Add only the output-row pin1 pair after actual positive/control15."""
    return _join_pair(scene,manifest,gds_path,pdk_source=pdk_source,source_observation=source_observation,
        prior_assessment=prior_assessment,process_assessment=process_assessment,control_assessment=control_assessment,
        conductor_open=conductor_open,row='output')


def _join_pair(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,control_assessment,conductor_open,row):
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    key,cell_name,version,_=_variant(row)
    if type(conductor_open) is not bool:raise ValueError('Explicit boolean conductor control required')
    ob=source_observation;binding=_require(scene,manifest,gds_path,ob,prior_assessment,process_assessment,control_assessment,pdk_source,row=row)
    cid=manifest['component_id'];stack=process_stack.manifest(pdk_source);rule=phase_return_join.rules(pdk_source)
    dbu=scene['source']['precision_m']*1e6;current=deepcopy(scene);out=deepcopy(manifest);target=Path(gds_path)
    if process_terminals.line_characterization_ports(manifest,stack,gds_file=target)!=manifest['ports']:raise ValueError('Actual original3D ports differ')
    before=process_routing.audit_component(branch._candidate(current,manifest,stack),cid)
    if before['unexpected_multinet_groups'] or len([r for r in before['distributed_access_validation'] if r['status']=='geometrically_classified'])!=2:
        raise ValueError('Both actual inherited distributed paths required')
    selected,shapes,tids=_select(current,manifest,stack,rule,before,row=row);native=_pins(ob);supports=[]
    for source,tid in zip(selected,tids):
        support=phase_return_join._support(source,ob,dbu,symbol='metal1_con');supports.append(support)
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or native[tid]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or support['net_ids']!=native[tid]['net_ids']:
            raise ValueError('Complete source rail and actual native SEL pin support differ')
    groups={native[t]['net_ids'][0] for t in tids}
    if len(groups)!=2 or {t for t,p in native.items() if len(p['net_ids'])==1 and p['net_ids'][0] in groups}!=set(tids):
        raise ValueError('Native selector groups include another source terminal')
    if set(phase_return_join._body_nets(ob))&groups:raise ValueError('Native selector endpoint is on body group')
    plan=plan_pair(selected,shapes,rule=rule,dbu=dbu,bounds=scene['bounds_um'],conductor_open=conductor_open)
    record={'generator_version':version,'status':'blocked','source_geometry_modified':False,'diagnostic_open':conductor_open,
        'terminal_ids':tids,'intended_net':'SEL','source_observation_binding':deepcopy(binding),'prior_control_observation_binding':deepcopy(control_assessment['request_binding']),'source_shapes':deepcopy(selected),
        'source_native_support':supports,'rules':rule,'plan':plan,'original_ports':deepcopy(manifest['ports']),
        'ownership':'external_control_access_partition_pending','native_extraction':'not_run','new_via_count':0,
        'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,'rf_node_merge':False,'adoptable':False,
        'scope':'Finite common selector resistor-side pair only; both RF buses preserved; no complete SEL/SEL_N bus, driver connection or RF qualification'}
    out[key]=record
    if plan['status']!='proposed':return current,out
    installed={'polygons':deepcopy(plan['installed']),'gap':deepcopy(plan['gap'])};record['installed']=installed
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(cell_name) is not None:raise ValueError('Immutable SEL '+row+' pair bus exists')
    cell=kl.create_cell(cell_name);_,layer,datatype=rule['masks']['metal1_drw'].split(':')
    for shape in installed['polygons']:cell.shapes(kl.layer(int(layer),int(datatype))).insert(process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(cell_name+'.gds')
    if path.exists():raise FileExistsError('SEL '+row+' pair candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=version)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=cell_name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==cell_name:shape['mapping']='finite_sel_'+row+'_pair_external_parasitics_pending'
    record['status']='generated_sel_'+row+'_pair';after=process_routing.audit_component(branch._candidate(updated,out,stack),cid)
    try:
        _validate_geometry(updated,out,pdk_source=pdk_source,row=row)
        old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']};new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
        branch.check_partition(old,new,[] if conductor_open else [tids])
        if after['unexpected_multinet_groups'] or len([v for v in after['distributed_access_validation'] if v['status']=='geometrically_classified'])!=2:
            raise ValueError('Inherited distributed paths changed')
        preserved=access.validate_reference_vias(before,after,before_shapes=shapes,
            after_shapes=list(physical_design.component_shapes(branch._candidate(updated,out,stack),cid)),dbu=dbu)
        if process_terminals.line_characterization_ports(manifest,stack,gds_file=path)!=manifest['ports']:raise ValueError('Original actual3D ports changed')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_SELECTOR_PAIR_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-sel-'+row+'-pair.gds')
    if baseline.exists():raise FileExistsError('SEL '+row+' pair baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),original_polygons_preserved=True,
        original_ports_preserved=True,via_preservation=preserved,inherited_distributed_classifications_current=True,
        prior_partitions_preserved_except_selector_plus_union=True)
    return updated,out


def validate_geometry(scene,manifest,*,pdk_source):
    return _validate_geometry(scene,manifest,pdk_source=pdk_source,row='input')


def validate_output_geometry(scene,manifest,*,pdk_source):
    return _validate_geometry(scene,manifest,pdk_source=pdk_source,row='output')


def _validate_geometry(scene,manifest,*,pdk_source,row):
    key,cell_name,version,roles=_variant(row)
    record=manifest[key];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6;rule=phase_return_join.rules(pdk_source)
    if (record['generator_version']!=version or record['status']!='generated_sel_'+row+'_pair' or record['rules']!=rule
            or record['intended_net']!='SEL' or record['terminal_ids']!=[cid+'.'+r for r in roles]
            or record['original_ports']!=manifest['ports'] or type(record['diagnostic_open']) is not bool):
        raise ValueError('Exact current SEL '+row+' pair intent, rules and ports required')
    base=deepcopy(scene);base['flattened_shapes']=[s for s in base['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=cell_name]
    mf=deepcopy(manifest);mf.pop(key);stack=process_stack.manifest(pdk_source);audit=process_routing.audit_component(branch._candidate(base,mf,stack),cid)
    selected,shapes,tids=_select(base,mf,stack,rule,audit,row=row)
    if any(not branch._same_shape(a,b,dbu) for a,b in zip(selected,record['source_shapes'])):raise ValueError('Actual source rail occurrence changed')
    plan=plan_pair(selected,shapes,rule=rule,dbu=dbu,bounds=scene['bounds_um'],conductor_open=record['diagnostic_open'])
    if plan!=record['plan'] or plan['status']!='proposed':raise ValueError('Current selector pair fails exact original full-mask plan')
    installed={'polygons':deepcopy(plan['installed']),'gap':deepcopy(plan['gap'])}
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==cell_name]
    expected=[dict(p,layer_id=rule['masks']['metal1_drw']) for p in installed['polygons']]
    if (installed!=record['installed'] or branch._inventory(actual,dbu)!=branch._inventory(expected,dbu)
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual selector pair/control masks or external ownership differ')
    # The input-pair validator executes the same RF-output validation itself.
    # Preserve that full transitive chain once, on these exact current inputs.
    if row=='output':validate_geometry(scene,manifest,pdk_source=pdk_source)
    else:phase_rf_output.validate_geometry(scene,manifest,pdk_source=pdk_source)
    return {'exact_selector_pair_route_control':True,'prior_rf_buses_geometry_preserved':True,'physical_qualified':False}


def assess(observed,manifest,scene,*,baseline_observation,pdk_source):
    """All primitive/source/old finite geometry partitions; one admitted union."""
    return _assess(observed,manifest,scene,baseline_observation=baseline_observation,pdk_source=pdk_source,row='input')


def assess_output(observed,manifest,scene,*,baseline_observation,pdk_source):
    """One new output pair union, with full input-pair and old-region preservation."""
    return _assess(observed,manifest,scene,baseline_observation=baseline_observation,pdk_source=pdk_source,row='output')


def _assess(observed,manifest,scene,*,baseline_observation,pdk_source,row):
    selector_row=row
    key,_,_,_=_variant(row)
    record=manifest[key];cid=manifest['component_id'];opened=record['diagnostic_open'];baseline=baseline_observation;binding=observed['request_binding']
    _validate_geometry(scene,manifest,pdk_source=pdk_source,row=row)
    if (record['source_observation_binding']!=baseline['request_binding'] or binding['component_id']!=cid
            or binding['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or binding['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']
            or binding['dbu_um']!=baseline['request_binding']['dbu_um']):raise ValueError('Distinct current selector pair and exact prior baseline required')
    dbu=scene['source']['precision_m']*1e6;old_pins,new_pins=_pins(baseline),_pins(observed)
    old={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in old_pins.items()};new={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in new_pins.items()}
    tids=record['terminal_ids'];statuses=set(old_pins)==set(new_pins) and all(old_pins[k]['status']==new_pins[k]['status'] for k in old_pins)
    if len({old.get(t) for t in tids})!=2 or any(old.get(t) is None for t in tids):raise ValueError('Two distinct observed selector endpoints required')
    def primitive(value):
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
    oi,op=primitive(baseline);ni,np=primitive(observed);old.update(op);new.update(np);inventory=oi==ni and len(oi)==48
    diagnostics=[]
    def scalar(s):return s['net_ids'][0] if s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(s['net_ids'])==1 else None
    # Output16 adds the actually persisted M2 access/guard support. Historical
    # input15's observation scope remains unchanged; do not upgrade old claims.
    preserved_symbols=('metal1_con','metal3_con','topmetal2_con')+(('metal2_con',) if selector_row=='output' else ())
    for source_name,rows in [('native',baseline['native_regions']),('contact',baseline['phase']['observation']['contact_regions'])]:
        target=observed['native_regions'] if source_name=='native' else observed['phase']['observation']['contact_regions']
        if selector_row=='output':
            unknown={r['native_layer_symbol'] for r in [*rows,*target]}-set(preserved_symbols)
            for symbol in sorted(unknown):
                diagnostics.append({'code':'OLD_NATIVE_POLYGON_SUPPORT_LOST','key':'layer:'+source_name+':'+symbol,
                    'reason':'UNADMITTED_NATIVE_LAYER_SYMBOL','native_layer_symbol':symbol})
        for ri,row in enumerate(rows):
            symbol=row['native_layer_symbol']
            if symbol not in preserved_symbols:continue
            for pi,polygon in enumerate(row['polygons']):
                support=access.full_polygon_support(polygon,target,symbol=symbol);key=f'old_region:{source_name}:{ri}:{pi}'
                old[key]=row['net_id'];new[key]=scalar(support)
                if new[key] is None:diagnostics.append({'code':'OLD_NATIVE_POLYGON_SUPPORT_LOST','key':key})
    try:branch.check_partition(old,new,[] if opened else [tids]);partition=True
    except ValueError as error:partition=False;diagnostics.append({'code':'UNEXPECTED_NATIVE_PARTITION','detail':str(error)})
    source=[phase_return_join._support(s,observed,dbu,symbol='metal1_con') for s in record['source_shapes']]
    wire=[phase_return_join._support(dict(s,id='wire'),observed,dbu,symbol='metal1_con') for s in record['installed']['polygons']]
    endpoints=all(scalar(s) is not None and scalar(s)==new[t] for s,t in zip(source,tids))
    joined=endpoints and scalar(source[0])==scalar(source[1]);permitted={new.get(t) for t in tids}
    wire_ok=all(scalar(s) is not None and scalar(s) in permitted for s in wire) and bool(wire)
    if opened:wire_ok=wire_ok and {scalar(s) for s in wire}==permitted
    body=phase_return_join._body_nets(observed);body_separate=not set(body)&permitted
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in
        ('parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    sheets=[phase_return_join._support(s,observed,dbu) for s in manifest[phase_return_join.KEY]['source_sheets']]
    return_ok=all(scalar(s) is not None for s in sheets) and scalar(sheets[0])==scalar(sheets[1]) and scalar(sheets[0]) not in permitted and scalar(sheets[0]) not in body
    audit=process_routing.audit_component(branch._candidate(scene,manifest,process_stack.manifest(pdk_source)),cid)
    distributed=not audit['unexpected_multinet_groups'] and len([v for v in audit['distributed_access_validation'] if v['status']=='geometrically_classified'])==2
    input_ids=[cid+'.'+r for r in phase_rf_bus.ROLES]
    input_nets=[new.get(t) for t in input_ids]
    input_preserved=(all(n is not None for n in input_nets) and len(set(input_nets))==1
        and not set(input_nets)&permitted and not set(input_nets)&set(body)
        and input_nets[0]!=scalar(sheets[0]))
    output_ids=[cid+'.'+r for r in phase_rf_output.ROLES]
    output_nets=[new.get(t) for t in output_ids]
    output_preserved=(all(n is not None for n in output_nets) and len(set(output_nets))==1
        and not set(output_nets)&(permitted|set(body)|set(input_nets)) and output_nets[0]!=scalar(sheets[0]))
    extra={}
    if selector_row=='output':
        input_pair=[new.get(cid+'.'+r) for r in ROLES]
        extra['prior_selector_input_pair_preserved']=(all(n is not None for n in input_pair)
            and len(set(input_pair))==1 and not set(input_pair)&(permitted|set(body)|set(input_nets)|set(output_nets))
            and input_pair[0]!=scalar(sheets[0]))
    good=all(extra.values()) and output_preserved and input_preserved and not diagnostics and inventory and statuses and partition and endpoints and joined!=opened and wire_ok and body_separate and prior and return_ok and distributed
    return {'schema':'metahz.phase-sel-'+selector_row+'-pair-observation/1','request_binding':deepcopy(binding),'baseline_request_binding':deepcopy(baseline['request_binding']),
        'diagnostic_open':opened,'device_count':len(ni),'primitive_inventory_preserved':inventory,'terminal_statuses_preserved':statuses,
        'expected_partition_observed':partition,'full_original_native_polygons_preserved':not any(d['code']=='OLD_NATIVE_POLYGON_SUPPORT_LOST' for d in diagnostics),
        'selector_pair_same_saved_net':joined,'prior_common_input_bus_preserved':input_preserved,'prior_common_output_bus_preserved':output_preserved,'source_rail_support':source,'new_wire_support':wire,'prior_joined_local_return_preserved':return_ok,
        'separate_native_body_net_preserved':body_separate,'prior_gate_body_finger_relations_preserved':prior,
        'inherited_distributed_classifications_current':distributed,'expected_topology_observed':good,'diagnostics':diagnostics,
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        **extra,
        'scope':('Finite common selector resistor-side pair only; no complete selector buses, parent driver, RF/PEX/LVS or body-domain qualification'
            if selector_row=='input' else 'Finite output selector resistor-side pair only; prior input pair preserved and separate; no complete selector buses, parent driver, RF/PEX/LVS or body-domain qualification')}









