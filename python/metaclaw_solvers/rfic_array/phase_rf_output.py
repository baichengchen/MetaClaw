"""Source-bound finite common RF output bus; no switch or RF-model bypass.

This opt-in production operator connects the two actual output series source
accesses. Existing branch, return, body and gate geometry stays immutable.
"""
from copy import deepcopy
from pathlib import Path
from . import physical_design,physical_rf_access as access,phase_delay_branch as branch
from . import phase_rf_bus,phase_return_join,physical_components,process_repair,process_routing,process_stack,process_terminals

VERSION='ihp-phase-common-rf-output-20261004-v2'
CELL='phase_common_rf_output_v1'
KEY='common_rf_output_bus'
ROLES=('m_out_ref_ser.S','m_out_dly_ser.S')


_pins=phase_rf_bus._pins
_install_endpoint_safe=phase_rf_bus._install_endpoint_safe


def _select(scene,manifest,stack,rule,audit):
    cid=manifest['component_id'];shapes=list(physical_design.component_shapes(branch._candidate(scene,manifest,stack),cid))
    pins={p['id']:p for p in audit['terminal_contacts']};tids=[cid+'.'+r for r in ROLES];selected=[]
    for tid in tids:
        pin=pins[tid]
        if pin['net']!='RF_OUT' or pin['contact_status']!='resolved':raise ValueError('Exact series source RF_OUT pin role required')
        ids={sid for island in audit['conductive_islands'] if island['conductive_group_id']==pin['conductive_group_id'] for sid in island['source_shape_ids']}
        matches=[s for s in shapes if s['id'] in ids and s['layer_id']==rule['source_masks']['metal3_drw'] and s.get('instance_id')==tid.rsplit('.',1)[0]]
        if len(matches)!=1:raise ValueError('One exact full device-owned Metal3 source access required')
        selected.append(dict(deepcopy(matches[0]),endpoint_terminal_id=tid))
    groups={pins[t]['conductive_group_id'] for t in tids}
    if len(groups)!=2 or {t for t,p in pins.items() if p.get('conductive_group_id') in groups}!=set(tids):
        raise ValueError('RF_OUT endpoints must be two isolated source-terminal groups')
    return selected,shapes,tids


def _require(scene,manifest,gds,observed,assessment,process,pdk_source):
    binding=observed['request_binding'];drc=process.get('source_binding',{});prior=manifest[phase_rf_bus.KEY]
    if (manifest.get(KEY) or prior['status']!='generated_common_rf_input' or prior['diagnostic_open'] is not False
            or assessment.get('schema')!='metahz.phase-common-rf-input-observation/1' or assessment.get('diagnostic_open') is not False
            or assessment.get('request_binding')!=binding or assessment.get('expected_topology_observed') is not True
            or assessment.get('input_drains_same_saved_net') is not True or assessment.get('prior_joined_local_return_preserved') is not True or assessment.get('separate_native_body_net_preserved') is not True
            or assessment.get('device_count')!=48 or binding['component_id']!=manifest['component_id']
            or binding['source_revision_id']!=manifest['design_revision_id']
            or manifest['body_contract']!=physical_components.common_body_contract(pdk_source)
            or process.get('schema')!='metahz.ihp-process-rule-result/1' or process.get('rule_set')!='main_core'
            or process.get('execution_status')!='PROCESS_COMPLETED' or process.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(process.get('violation_count')) is not int or process['violation_count']!=0
            or drc.get('artifact_id')!=binding['geometry_artifact_id'] or drc.get('component_id')!=binding['component_id']
            or drc.get('design_revision_id')!=binding['source_revision_id'] or drc.get('architecture')!=manifest['architecture']):
        raise ValueError('Exact positive13 native/main_core/common-body source required')
    original=Path(observed['phase']['observation']['source_master']).resolve(strict=True);target=Path(gds).resolve(strict=True)
    if original==target or original.read_bytes()!=target.read_bytes():raise ValueError('Separate unchanged source copy required')
    phase_rf_bus.validate_geometry(scene,manifest,pdk_source=pdk_source)
    return binding


def join_output_bus(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,conductor_open=False):
    """Connect only current RF_OUT sources with exact full-mask routing screens."""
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
            raise ValueError('Complete source rail and actual native RF_OUT pin support differ')
    groups={native[t]['net_ids'][0] for t in tids}
    if len(groups)!=2 or {t for t,p in native.items() if len(p['net_ids'])==1 and p['net_ids'][0] in groups}!=set(tids):
        raise ValueError('Native output groups include another source terminal')
    if set(phase_return_join._body_nets(ob))&groups:raise ValueError('Native output endpoint is on body group')
    regions=[(s,branch._region(s,dbu)) for s in shapes]
    plan=access.plan_reference_shunt(regions,endpoint_ids=[s['id'] for s in selected],rule=rule,dbu=dbu,bounds=scene['bounds_um'])
    record={'generator_version':VERSION,'status':'blocked','source_geometry_modified':False,'diagnostic_open':conductor_open,
        'terminal_ids':tids,'intended_net':'RF_OUT','source_observation_binding':deepcopy(binding),'source_shapes':deepcopy(selected),
        'source_native_support':supports,'rules':rule,'plan':plan,'original_ports':deepcopy(manifest['ports']),
        'ownership':'external_rf_access_partition_pending','native_extraction':'not_run','new_via_count':0,
        'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,'rf_node_merge':False,'adoptable':False,
        'scope':'Finite common output source bus only; input bus preserved; no parent load port, passive extraction or RF qualification'}
    out[KEY]=record
    if plan['status']!='proposed':return current,out
    try:installed=_install_endpoint_safe(plan,rule=rule,dbu=dbu,source_shapes=selected,shape_regions=regions,conductor_open=conductor_open)
    except ValueError as error:
        record.update(reason='ENDPOINT_NOTCH_SCREEN_FAILED',detail=str(error));return current,out
    record['installed']=installed
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(CELL) is not None:raise ValueError('Immutable RF output bus exists')
    cell=kl.create_cell(CELL);_,layer,datatype=rule['source_masks']['metal3_drw'].split(':')
    for shape in installed['polygons']:cell.shapes(kl.layer(int(layer),int(datatype))).insert(process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(CELL+'.gds')
    if path.exists():raise FileExistsError('RF output candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=CELL,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==CELL:shape['mapping']='finite_common_rf_output_external_parasitics_pending'
    record['status']='generated_common_rf_output';after=process_routing.audit_component(branch._candidate(updated,out,stack),cid)
    try:
        validate_geometry(updated,out,pdk_source=pdk_source)
        old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']};new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
        branch.check_partition(old,new,[] if conductor_open else [tids])
        if after['unexpected_multinet_groups'] or len([v for v in after['distributed_access_validation'] if v['status']=='geometrically_classified'])!=2:
            raise ValueError('Inherited distributed paths changed')
        preserved=access.validate_reference_vias(before,after,before_shapes=shapes,
            after_shapes=list(physical_design.component_shapes(branch._candidate(updated,out,stack),cid)),dbu=dbu)
        phase_rf_bus.validate_geometry(updated,out,pdk_source=pdk_source)
        if process_terminals.line_characterization_ports(manifest,stack,gds_file=path)!=manifest['ports']:raise ValueError('Original actual3D ports changed')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_RF_OUTPUT_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-common-rf-output.gds')
    if baseline.exists():raise FileExistsError('RF output baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),original_polygons_preserved=True,
        original_ports_preserved=True,via_preservation=preserved,inherited_distributed_classifications_current=True,
        prior_partitions_preserved_except_output_source_union=True)
    return updated,out


def validate_geometry(scene,manifest,*,pdk_source):
    record=manifest[KEY];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6;rule=process_repair.gate_metal3_rules(pdk_source)
    if (record['generator_version']!=VERSION or record['status']!='generated_common_rf_output' or record['rules']!=rule
            or record['intended_net']!='RF_OUT' or record['terminal_ids']!=[cid+'.'+r for r in ROLES]
            or record['original_ports']!=manifest['ports'] or type(record['diagnostic_open']) is not bool):
        raise ValueError('Exact current RF output intent, rules and ports required')
    base=deepcopy(scene);base['flattened_shapes']=[s for s in base['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=CELL]
    mf=deepcopy(manifest);mf.pop(KEY);stack=process_stack.manifest(pdk_source);audit=process_routing.audit_component(branch._candidate(base,mf,stack),cid)
    selected,shapes,tids=_select(base,mf,stack,rule,audit)
    if any(not branch._same_shape(a,b,dbu) for a,b in zip(selected,record['source_shapes'])):raise ValueError('Actual source rail occurrence changed')
    plan=access.plan_reference_shunt([(s,branch._region(s,dbu)) for s in shapes],endpoint_ids=[s['id'] for s in selected],
        rule=rule,dbu=dbu,bounds=scene['bounds_um'],fixed_plan=record['plan'])
    if plan['status']!='proposed' or plan['polygons_um']!=record['plan']['polygons_um']:raise ValueError('Current output bus fails exact full-polygon source screen')
    installed=_install_endpoint_safe(plan,rule=rule,dbu=dbu,source_shapes=selected,shape_regions=[(s,branch._region(s,dbu)) for s in shapes],conductor_open=record['diagnostic_open'])
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==CELL]
    expected=[dict(p,layer_id=rule['source_masks']['metal3_drw']) for p in installed['polygons']]
    if (installed!=record['installed'] or branch._inventory(actual,dbu)!=branch._inventory(expected,dbu)
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual output bus/control masks or external ownership differ')
    phase_rf_bus.validate_geometry(scene,manifest,pdk_source=pdk_source)
    return {'exact_output_rail_route_control':True,'prior_input_geometry_preserved':True,'physical_qualified':False}


def assess(observed,manifest,scene,*,baseline_observation,pdk_source):
    """All primitive/source/old finite geometry partitions; one admitted union."""
    record=manifest[KEY];cid=manifest['component_id'];opened=record['diagnostic_open'];baseline=baseline_observation;binding=observed['request_binding']
    validate_geometry(scene,manifest,pdk_source=pdk_source)
    if (record['source_observation_binding']!=baseline['request_binding'] or binding['component_id']!=cid
            or binding['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or binding['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']
            or binding['dbu_um']!=baseline['request_binding']['dbu_um']):raise ValueError('Distinct current output bus and exact13 baseline required')
    dbu=scene['source']['precision_m']*1e6;old_pins,new_pins=_pins(baseline),_pins(observed)
    old={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in old_pins.items()};new={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in new_pins.items()}
    tids=record['terminal_ids'];statuses=set(old_pins)==set(new_pins) and all(old_pins[k]['status']==new_pins[k]['status'] for k in old_pins)
    if len({old.get(t) for t in tids})!=2 or any(old.get(t) is None for t in tids):raise ValueError('Two distinct observed output endpoints required')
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
    input_ids=[cid+'.'+r for r in phase_rf_bus.ROLES]
    input_nets=[new.get(t) for t in input_ids]
    input_preserved=(all(n is not None for n in input_nets) and len(set(input_nets))==1
        and not set(input_nets)&permitted and not set(input_nets)&set(body)
        and input_nets[0]!=scalar(sheets[0]))
    good=input_preserved and not diagnostics and inventory and statuses and partition and endpoints and joined!=opened and wire_ok and body_separate and prior and return_ok and distributed
    return {'schema':'metahz.phase-common-rf-output-observation/1','request_binding':deepcopy(binding),'baseline_request_binding':deepcopy(baseline['request_binding']),
        'diagnostic_open':opened,'device_count':len(ni),'primitive_inventory_preserved':inventory,'terminal_statuses_preserved':statuses,
        'expected_partition_observed':partition,'full_original_native_polygons_preserved':not any(d['code']=='OLD_NATIVE_POLYGON_SUPPORT_LOST' for d in diagnostics),
        'output_sources_same_saved_net':joined,'prior_common_input_bus_preserved':input_preserved,'source_rail_support':source,'new_wire_support':wire,'prior_joined_local_return_preserved':return_ok,
        'separate_native_body_net_preserved':body_separate,'prior_gate_body_finger_relations_preserved':prior,
        'inherited_distributed_classifications_current':distributed,'expected_topology_observed':good,'diagnostics':diagnostics,
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'scope':'Finite common output source bus only; no parent load port, RF/PEX/LVS or body-domain qualification'}




