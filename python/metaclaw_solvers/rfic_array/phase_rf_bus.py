"""Source-bound finite common RF input bus; no switch or RF-model bypass.

This opt-in production operator connects the two actual input series drain
accesses. Existing branch, return, body and gate geometry stays immutable.
"""
from copy import deepcopy
from pathlib import Path
from . import physical_design,physical_rf_access as access,phase_delay_branch as branch
from . import phase_return_join,physical_components,process_repair,process_routing,process_stack,process_terminals

LEGACY_VERSION='ihp-phase-common-rf-input-20261004-v1'
VERSION='ihp-phase-common-rf-input-20261004-v2'
CELL='phase_common_rf_input_v1'
KEY='common_rf_input_bus'
ROLES=('m_in_ref_ser.D','m_in_dly_ser.D')


def _pins(observed):
    rows=observed['phase']['observation']['terminal_observations'];result={p['terminal_id']:p for p in rows}
    if len(result)!=len(rows) or any(len(p['net_ids'])>1 for p in rows):raise ValueError('Unique unambiguous native source terminal observations required')
    return result


def _select(scene,manifest,stack,rule,audit):
    cid=manifest['component_id'];shapes=list(physical_design.component_shapes(branch._candidate(scene,manifest,stack),cid))
    pins={p['id']:p for p in audit['terminal_contacts']};tids=[cid+'.'+r for r in ROLES];selected=[]
    for tid in tids:
        pin=pins[tid]
        if pin['net']!='RF_IN' or pin['contact_status']!='resolved':raise ValueError('Exact series drain RF_IN pin role required')
        ids={sid for island in audit['conductive_islands'] if island['conductive_group_id']==pin['conductive_group_id'] for sid in island['source_shape_ids']}
        matches=[s for s in shapes if s['id'] in ids and s['layer_id']==rule['source_masks']['metal3_drw'] and s.get('instance_id')==tid.rsplit('.',1)[0]]
        if len(matches)!=1:raise ValueError('One exact full device-owned Metal3 drain access required')
        selected.append(dict(deepcopy(matches[0]),endpoint_terminal_id=tid))
    groups={pins[t]['conductive_group_id'] for t in tids}
    if len(groups)!=2 or {t for t,p in pins.items() if p.get('conductive_group_id') in groups}!=set(tids):
        raise ValueError('RF_IN endpoints must be two isolated source-terminal groups')
    return selected,shapes,tids


def _require(scene,manifest,gds,observed,assessment,process,pdk_source):
    binding=observed['request_binding'];drc=process.get('source_binding',{});prior=manifest[phase_return_join.KEY]
    if (manifest.get(KEY) or prior['status']!='generated_local_return_sheet_join' or prior['diagnostic_open'] is not False
            or assessment.get('schema')!='metahz.phase-local-return-join-observation/1' or assessment.get('diagnostic_open') is not False
            or assessment.get('request_binding')!=binding or assessment.get('expected_topology_observed') is not True
            or assessment.get('local_sheets_same_saved_net') is not True or assessment.get('separate_native_body_net_preserved') is not True
            or assessment.get('device_count')!=48 or binding['component_id']!=manifest['component_id']
            or binding['source_revision_id']!=manifest['design_revision_id']
            or manifest['body_contract']!=physical_components.common_body_contract(pdk_source)
            or process.get('schema')!='metahz.ihp-process-rule-result/1' or process.get('rule_set')!='main_core'
            or process.get('execution_status')!='PROCESS_COMPLETED' or process.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(process.get('violation_count')) is not int or process['violation_count']!=0
            or drc.get('artifact_id')!=binding['geometry_artifact_id'] or drc.get('component_id')!=binding['component_id']
            or drc.get('design_revision_id')!=binding['source_revision_id'] or drc.get('architecture')!=manifest['architecture']):
        raise ValueError('Exact positive12 native/main_core/common-body source required')
    original=Path(observed['phase']['observation']['source_master']).resolve(strict=True);target=Path(gds).resolve(strict=True)
    if original==target or original.read_bytes()!=target.read_bytes():raise ValueError('Separate unchanged source copy required')
    phase_return_join.validate_geometry(scene,manifest,pdk_source=pdk_source)
    return binding



def _install_endpoint_safe(plan,*,rule,dbu,source_shapes,shape_regions,conductor_open=False):
    """Close only a rectangular self-notch at an already contacted endpoint.

    Endpoint exemption from foreign-net screening is not a notch waiver. The
    immutable endpoint rail and planned wire must already form one island.
    Fill only their exact sub-Mn.b parallel-edge gap, then re-screen the fill.
    """
    import math,pya
    minimum=float(rule['authority']['values_um']['Mn_b']);threshold=round(minimum/dbu)
    if threshold<=0 or abs(threshold*dbu-minimum)>1e-9:raise ValueError('Exact source Mn.b grid required')
    raw=access.shunt_route_polygons(plan,rule=rule,dbu=dbu,source_shapes=source_shapes)
    rectangles=[branch._region(s,dbu) for s in raw['polygons']]
    wire=pya.Region();endpoints=pya.Region()
    for r in rectangles:wire+=r
    for s in source_shapes:endpoints+=branch._region(s,dbu)
    base=(wire+endpoints).merged()
    if base.count()!=1:raise ValueError('Endpoint self-notch requires an already connected wire island')
    forbidden=pya.Region();ids={s['id'] for s in source_shapes};masks=rule['source_masks']
    clearance=math.ceil(rule['metal_clearance_um']/dbu-1e-8)
    for shape,r in shape_regions:
        if shape['id'] in ids:continue
        if shape['layer_id'] in (masks['metal3_drw'],masks['metal3_filler']):forbidden+=r.sized(clearance)
        elif shape['layer_id'] in (masks['via2_drw'],masks['via3_drw']) and not (r-endpoints).is_empty():forbidden+=r.sized(1)
    added=pya.Region();findings=[]
    for source in source_shapes:
        endpoint=branch._region(source,dbu);a=endpoint.bbox()
        terminal=source.get('endpoint_terminal_id')
        if not isinstance(terminal,str) or not terminal:raise ValueError('Scoped endpoint terminal identity required')
        identity={'terminal_id':terminal,'occurrence':source.get('cell_path'),'instance_id':source.get('instance_id'),
            'layer_id':source['layer_id'],'polygon_dbu':{'outer_dbu':[list(v) for v in branch._ring(source['outer_um'],dbu)],
                'holes_dbu':[[list(v) for v in ring] for ring in sorted(branch._ring(h,dbu) for h in source.get('holes_um',[]))]}}
        if endpoint.count()!=1 or endpoint.area()!=a.area():raise ValueError('Rectangular original endpoint required')
        for index,r in enumerate(rectangles):
            b=r.bbox()
            if r.count()!=1 or r.area()!=b.area():raise ValueError('Exact rectangular planned segment required')
            gaps=[];left,right=(a,b) if a.left<=b.left else (b,a)
            if 0<right.left-left.right<threshold and max(a.bottom,b.bottom)<min(a.top,b.top):
                gaps.append(pya.Box(left.right,max(a.bottom,b.bottom),right.left,min(a.top,b.top)))
            lower,upper=(a,b) if a.bottom<=b.bottom else (b,a)
            if 0<upper.bottom-lower.top<threshold and max(a.left,b.left)<min(a.right,b.right):
                gaps.append(pya.Box(max(a.left,b.left),lower.top,min(a.right,b.right),upper.bottom))
            for gap in gaps:
                missing=(pya.Region(gap)-base-added).merged()
                if missing.is_empty():continue
                if not (missing&forbidden).is_empty():raise ValueError('Endpoint notch fill contacts foreign metal/filler/cut clearance')
                previous=(base+added).merged();updated=(previous+missing).merged()
                before=previous.notch_check(threshold).size();after=updated.notch_check(threshold).size()
                if updated.count()!=1 or after>=before:raise ValueError('Endpoint fill does not reduce same-island notch')
                if not updated.width_check(round(rule['wire_width_um']/dbu)).is_empty():raise ValueError('Endpoint notch fill violates wire width')
                findings.append({'endpoint':identity,'planned_segment_index':index,
                    'notch_count_before':before,'notch_count_after':after,'added_area_um2':missing.area()*dbu**2})
                added+=missing
    if not (base+added).merged().notch_check(threshold).is_empty():raise ValueError('Unrepaired wire/endpoint Mn.b notch')
    def polygons(region):
        return [{'outer_um':[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hull()],
            'holes_um':[[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hole(i)] for i in range(p.holes())]} for p in region.each()]
    installed=access.shunt_route_polygons(plan,rule=rule,dbu=dbu,source_shapes=source_shapes,conductor_open=conductor_open)
    installed['polygons']+=polygons(added.merged())
    actual=pya.Region()
    for s in installed['polygons']:actual+=branch._region(s,dbu)
    actual.merge();pieces=list(actual.each());ends=[branch._region(s,dbu) for s in source_shapes]
    membership=sorted([sorted(i for i,e in enumerate(ends) if (pya.Region(p)&e).area()>0) for p in pieces])
    if membership!=([[0],[1]] if conductor_open else [[0,1]]):raise ValueError('Endpoint notch repair changed intended wire/control partition')
    if conductor_open:
        gap=installed['gap']['polygon_um'];cut=pya.Region(process_routing._polygon(gap,[],dbu))
        if not (added&cut).is_empty():raise ValueError('Endpoint fill bypasses the independent conductor-open control')
    installed['polygons']=polygons(actual)
    installed['endpoint_notch_repair']={'policy':'connected_endpoint_parallel_gap_v1','rule':'Mn.b',
        'minimum_space_or_notch_um':minimum,'source':deepcopy(rule['authority']),
        'fills':findings,'polygons':polygons(added.merged()),'scope':'local source geometry screen; official DRC pending'}
    return installed


def join_input_bus(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,conductor_open=False):
    """Connect only current RF_IN drains with exact full-mask routing screens."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    if type(conductor_open) is not bool:raise ValueError('Explicit boolean conductor control required')
    ob=source_observation;binding=_require(scene,manifest,gds_path,ob,prior_assessment,process_assessment,pdk_source)
    cid=manifest['component_id'];stack=process_stack.manifest(pdk_source);rule=process_repair.gate_metal3_rules(pdk_source)
    dbu=scene['source']['precision_m']*1e6;current=deepcopy(scene);out=deepcopy(manifest);target=Path(gds_path)
    if process_terminals.line_characterization_ports(manifest,stack,gds_file=target)!=manifest['ports']:raise ValueError('Actual original3D ports differ')
    before=process_routing.audit_component(branch._candidate(current,manifest,stack),cid)
    if before['unexpected_multinet_groups'] or len([r for r in before['distributed_access_validation'] if r['status']=='geometrically_classified'])!=2:
        raise ValueError('Both actual inherited distributed paths required')
    selected,shapes,tids=_select(current,manifest,stack,rule,before);native=_pins(ob);supports=[]
    for source,tid in zip(selected,tids):
        support=phase_return_join._support(source,ob,dbu,symbol='metal3_con');supports.append(support)
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or native[tid]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or support['net_ids']!=native[tid]['net_ids']:
            raise ValueError('Complete source rail and actual native RF_IN pin support differ')
    groups={native[t]['net_ids'][0] for t in tids}
    if len(groups)!=2 or {t for t,p in native.items() if len(p['net_ids'])==1 and p['net_ids'][0] in groups}!=set(tids):
        raise ValueError('Native input groups include another source terminal')
    if set(phase_return_join._body_nets(ob))&groups:raise ValueError('Native input endpoint is on body group')
    regions=[(s,branch._region(s,dbu)) for s in shapes]
    plan=access.plan_reference_shunt(regions,endpoint_ids=[s['id'] for s in selected],rule=rule,dbu=dbu,bounds=scene['bounds_um'])
    record={'generator_version':VERSION,'status':'blocked','source_geometry_modified':False,'diagnostic_open':conductor_open,
        'terminal_ids':tids,'intended_net':'RF_IN','source_observation_binding':deepcopy(binding),'source_shapes':deepcopy(selected),
        'source_native_support':supports,'rules':rule,'plan':plan,'original_ports':deepcopy(manifest['ports']),
        'ownership':'external_rf_access_partition_pending','native_extraction':'not_run','new_via_count':0,
        'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,'rf_node_merge':False,'adoptable':False,
        'scope':'Finite common input drain bus only; no output bus, parent source port, passive extraction or RF qualification'}
    out[KEY]=record
    if plan['status']!='proposed':return current,out
    try:installed=_install_endpoint_safe(plan,rule=rule,dbu=dbu,source_shapes=selected,shape_regions=regions,conductor_open=conductor_open)
    except ValueError as error:
        record.update(reason='ENDPOINT_NOTCH_SCREEN_FAILED',detail=str(error));return current,out
    record['installed']=installed
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(CELL) is not None:raise ValueError('Immutable RF input bus exists')
    cell=kl.create_cell(CELL);_,layer,datatype=rule['source_masks']['metal3_drw'].split(':')
    for shape in installed['polygons']:cell.shapes(kl.layer(int(layer),int(datatype))).insert(process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(CELL+'.gds')
    if path.exists():raise FileExistsError('RF input candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=CELL,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==CELL:shape['mapping']='finite_common_rf_input_external_parasitics_pending'
    record['status']='generated_common_rf_input';after=process_routing.audit_component(branch._candidate(updated,out,stack),cid)
    try:
        validate_geometry(updated,out,pdk_source=pdk_source)
        old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']};new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
        branch.check_partition(old,new,[] if conductor_open else [tids])
        if after['unexpected_multinet_groups'] or len([v for v in after['distributed_access_validation'] if v['status']=='geometrically_classified'])!=2:
            raise ValueError('Inherited distributed paths changed')
        preserved=access.validate_reference_vias(before,after,before_shapes=shapes,
            after_shapes=list(physical_design.component_shapes(branch._candidate(updated,out,stack),cid)),dbu=dbu)
        phase_return_join.validate_geometry(updated,out,pdk_source=pdk_source)
        if process_terminals.line_characterization_ports(manifest,stack,gds_file=path)!=manifest['ports']:raise ValueError('Original actual3D ports changed')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_RF_INPUT_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-common-rf-input.gds')
    if baseline.exists():raise FileExistsError('RF input baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),original_polygons_preserved=True,
        original_ports_preserved=True,via_preservation=preserved,inherited_distributed_classifications_current=True,
        prior_partitions_preserved_except_input_drain_union=True)
    return updated,out


def validate_geometry(scene,manifest,*,pdk_source):
    record=manifest[KEY];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6;rule=process_repair.gate_metal3_rules(pdk_source)
    if (record['generator_version'] not in (VERSION,LEGACY_VERSION) or record['status']!='generated_common_rf_input' or record['rules']!=rule
            or record['intended_net']!='RF_IN' or record['terminal_ids']!=[cid+'.'+r for r in ROLES]
            or record['original_ports']!=manifest['ports'] or type(record['diagnostic_open']) is not bool):
        raise ValueError('Exact current RF input intent, rules and ports required')
    base=deepcopy(scene);base['flattened_shapes']=[s for s in base['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=CELL]
    mf=deepcopy(manifest);mf.pop(KEY);stack=process_stack.manifest(pdk_source);audit=process_routing.audit_component(branch._candidate(base,mf,stack),cid)
    selected,shapes,tids=_select(base,mf,stack,rule,audit)
    if any(not branch._same_shape(a,b,dbu) for a,b in zip(selected,record['source_shapes'])):raise ValueError('Actual source rail occurrence changed')
    plan=access.plan_reference_shunt([(s,branch._region(s,dbu)) for s in shapes],endpoint_ids=[s['id'] for s in selected],
        rule=rule,dbu=dbu,bounds=scene['bounds_um'],fixed_plan=record['plan'])
    if plan['status']!='proposed' or plan['polygons_um']!=record['plan']['polygons_um']:raise ValueError('Current input bus fails exact full-polygon source screen')
    if record['generator_version']==LEGACY_VERSION:
        installed=access.shunt_route_polygons(plan,rule=rule,dbu=dbu,source_shapes=selected,conductor_open=record['diagnostic_open'])
    else:
        installed=_install_endpoint_safe(plan,rule=rule,dbu=dbu,source_shapes=selected,shape_regions=[(s,branch._region(s,dbu)) for s in shapes],conductor_open=record['diagnostic_open'])
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==CELL]
    expected=[dict(p,layer_id=rule['source_masks']['metal3_drw']) for p in installed['polygons']]
    if (installed!=record['installed'] or branch._inventory(actual,dbu)!=branch._inventory(expected,dbu)
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual input bus/control masks or external ownership differ')
    return {'exact_input_rail_route_control':True,'physical_qualified':False}


def assess(observed,manifest,scene,*,baseline_observation,pdk_source):
    """All primitive/source/old finite geometry partitions; one admitted union."""
    record=manifest[KEY];cid=manifest['component_id'];opened=record['diagnostic_open'];baseline=baseline_observation;binding=observed['request_binding']
    validate_geometry(scene,manifest,pdk_source=pdk_source)
    if (record['source_observation_binding']!=baseline['request_binding'] or binding['component_id']!=cid
            or binding['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or binding['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']
            or binding['dbu_um']!=baseline['request_binding']['dbu_um']):raise ValueError('Distinct current input bus and exact12 baseline required')
    dbu=scene['source']['precision_m']*1e6;old_pins,new_pins=_pins(baseline),_pins(observed)
    old={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in old_pins.items()};new={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in new_pins.items()}
    tids=record['terminal_ids'];statuses=set(old_pins)==set(new_pins) and all(old_pins[k]['status']==new_pins[k]['status'] for k in old_pins)
    if len({old.get(t) for t in tids})!=2 or any(old.get(t) is None for t in tids):raise ValueError('Two distinct observed input endpoints required')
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
    for source_name,rows in [('native',baseline['native_regions']),('contact',baseline['phase']['observation']['contact_regions'])]:
        target=observed['native_regions'] if source_name=='native' else observed['phase']['observation']['contact_regions']
        for ri,row in enumerate(rows):
            symbol=row['native_layer_symbol']
            if symbol not in ('metal1_con','metal3_con','topmetal2_con'):continue
            for pi,polygon in enumerate(row['polygons']):
                support=access.full_polygon_support(polygon,target,symbol=symbol);key=f'old_region:{source_name}:{ri}:{pi}'
                old[key]=row['net_id'];new[key]=scalar(support)
                if new[key] is None:diagnostics.append({'code':'OLD_NATIVE_POLYGON_SUPPORT_LOST','key':key})
    try:branch.check_partition(old,new,[] if opened else [tids]);partition=True
    except ValueError as error:partition=False;diagnostics.append({'code':'UNEXPECTED_NATIVE_PARTITION','detail':str(error)})
    source=[phase_return_join._support(s,observed,dbu,symbol='metal3_con') for s in record['source_shapes']]
    wire=[phase_return_join._support(dict(s,id='wire'),observed,dbu,symbol='metal3_con') for s in record['installed']['polygons']]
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
    good=not diagnostics and inventory and statuses and partition and endpoints and joined!=opened and wire_ok and body_separate and prior and return_ok and distributed
    return {'schema':'metahz.phase-common-rf-input-observation/1','request_binding':deepcopy(binding),'baseline_request_binding':deepcopy(baseline['request_binding']),
        'diagnostic_open':opened,'device_count':len(ni),'primitive_inventory_preserved':inventory,'terminal_statuses_preserved':statuses,
        'expected_partition_observed':partition,'full_original_native_polygons_preserved':not any(d['code']=='OLD_NATIVE_POLYGON_SUPPORT_LOST' for d in diagnostics),
        'input_drains_same_saved_net':joined,'source_rail_support':source,'new_wire_support':wire,'prior_joined_local_return_preserved':return_ok,
        'separate_native_body_net_preserved':body_separate,'prior_gate_body_finger_relations_preserved':prior,
        'inherited_distributed_classifications_current':distributed,'expected_topology_observed':good,'diagnostics':diagnostics,
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'scope':'Finite common input drain bus only; no parent source port, RF/PEX/LVS or body-domain qualification'}




