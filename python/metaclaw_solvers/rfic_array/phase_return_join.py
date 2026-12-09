"""Opt-in finite Metal1 join of the two generated phase return sheets.

The source sheets, native device bodies and RF planes are independent inputs.
No semiconductor tie, implicit net alias or external ground is introduced.
Generation and native observation replay run only in the caller's owned job.
"""
from copy import deepcopy
from pathlib import Path
import json
import math
import re
from . import phase_delay_branch as branch,physical_rf_access as access
from . import physical_components,physical_design,process_repair,process_routing,process_stack,process_terminals

VERSION='ihp-phase-local-return-join-20261004-v1'
CELL='phase_local_return_join_v1'
KEY='local_return_sheet_join'


def rules(pdk_source):
    """Read actual local Metal1 masks/rules; no new foundry assumptions."""
    base=process_repair.gate_metal3_rules(pdk_source)
    root=Path(pdk_source).resolve().parents[3]/'libs.tech/klayout/tech/drc/rule_decks'
    table=root/'sg13g2_tech_default.json';raw=json.loads(table.read_text())['drc_rules']
    values={k:float(raw[k]) for k in ('M1_a','M1_b','M1_d','M1_e','M1_e_w','M1_e_cr','M1_f','M1_f_w','M1_f_cr')}
    if any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError('Positive finite source Metal1 rules required')
    declarations=root/'layers_def.drc';text=declarations.read_text();masks={}
    for symbol in ('metal1_drw','metal1_filler','cont_drw','via1_drw'):
        matches=re.findall(r'^'+symbol+r'\s*=\s*get_polygons\((\d+),\s*(\d+)\)',text,re.M)
        if len(matches)!=1:raise ValueError('Unique actual Metal1/cut layer declaration required')
        masks[symbol]='gds:'+':'.join(matches[0])
    width=root/'beol/5_16_metal1.drc';width_text=width.read_text()
    for token in ('metal1_drw.width','metal1_drw.join(metal1_filler).space',"drc_rules['M1_f']"):
        if token not in width_text:raise ValueError('Reviewed source Metal1 rule changed')
    maximal=root/'sg13g2_maximal.drc';area=[(i,line) for i,line in enumerate(maximal.read_text().splitlines(),1) if '.output("M1.d",' in line]
    if len(area)!=1:raise ValueError('Unique source minimum Metal1 area rule required')
    match=re.search(r'= ([0-9.]+)"\)',area[0][1])
    if not match or float(match.group(1))!=values['M1_d']:raise ValueError('Metal1 area declaration/table differs')
    grid=base['grid_um'];wire_width=math.ceil(values['M1_a']/(2*grid)-1e-9)*2*grid
    clearance=max(values['M1_b'],values['M1_e'],values['M1_f'])
    return {'grid_um':grid,'width_um':wire_width,'minimum_area_um2':values['M1_d'],'clearance_um':clearance,
        'control_gap_um':math.ceil(clearance/grid-1e-9)*grid,'masks':masks,'values':values,
        'authority':{'rule_table':str(table),'layer_declarations':str(declarations),'metal1_rules':str(width),
            'area_rule':{'path':str(maximal),'line':area[0][0],'text':area[0][1]}},
        'scope':'Conservative local Metal1 geometry subset; no current-capacity, RF, density or full-process qualification'}


def _shape(identity,layer,polygon):
    return {'id':identity,'layer_id':layer,'outer_um':polygon,'holes_um':[]}


def _rect(x0,y0,x1,y1):
    return [[round(x0,9),round(y0,9)],[round(x1,9),round(y0,9)],[round(x1,9),round(y1,9)],[round(x0,9),round(y1,9)]]


def plan_join(sheets,shapes,*,rule,dbu,bounds,conductor_open=False):
    """A finite central candidate, checked against full foreign polygons/cuts."""
    import pya
    if type(conductor_open) is not bool or len(sheets)!=2 or len({s['id'] for s in shapes})!=len(shapes):
        raise ValueError('Two exact source sheets, unique objects and explicit control required')
    selected={s['id']:s for s in sheets};lookup={s['id']:s for s in shapes}
    if len(selected)!=2 or any(lookup.get(s['id'])!=s for s in sheets):raise ValueError('Exact sheet objects absent')
    regions=[branch._region(s,dbu) for s in sheets];boxes=[r.bbox() for r in regions]
    for s,r,box in zip(sheets,regions,boxes):
        if s['layer_id']!=rule['masks']['metal1_drw'] or s.get('ownership')!='passive_em' or r.count()!=1 or r.area()!=box.area():
            raise ValueError('Original full rectangular passive Metal1 sheets required')
    first,second=boxes
    if first.top>=second.bottom:raise ValueError('Separate vertically ordered source return sheets required')
    lo=max(first.left,second.left)*dbu;hi=min(first.right,second.right)*dbu
    width=rule['width_um'];grid=rule['grid_um'];x=round(((lo+hi)/2)/grid)*grid
    if hi-lo<width or x-width/2<lo or x+width/2>hi:raise ValueError('Finite common source sheet X interval absent')
    y0=first.top*dbu-width;y1=second.bottom*dbu+width
    polygon=_rect(x-width/2,y0,x+width/2,y1);wire=branch._region(_shape('wire','x',polygon),dbu)
    errors=[];limit=branch._region(_shape('limit','x',_rect(*bounds)),dbu)
    if not (wire-limit).is_empty():errors.append({'code':'RETURN_JOIN_OUTSIDE_SOURCE_BOUNDS'})
    if any((wire&r).area()<=0 for r in regions):errors.append({'code':'RETURN_JOIN_FINITE_SHEET_CONTACT_MISSING'})
    if not wire.width_check(round(rule['width_um']/dbu)).is_empty() or wire.area()*dbu**2<rule['minimum_area_um2']-1e-12:
        errors.append({'code':'RETURN_JOIN_WIDTH_OR_AREA'})
    spacing=math.ceil(rule['clearance_um']/dbu-1e-9)
    for shape in shapes:
        if shape['id'] in selected:continue
        layer=shape['layer_id'];r=branch._region(shape,dbu)
        if layer in (rule['masks']['metal1_drw'],rule['masks']['metal1_filler']) and not (wire.sized(spacing)&r).is_empty():
            errors.append({'code':'RETURN_JOIN_FOREIGN_METAL_CLEARANCE','object_id':shape['id']})
        if layer in (rule['masks']['cont_drw'],rule['masks']['via1_drw']) and not (wire&r).is_empty():
            errors.append({'code':'RETURN_JOIN_FOREIGN_CONTACT_OR_VIA','object_id':shape['id']})
    gap=None;installed=[{'outer_um':polygon,'holes_um':[]}]
    if conductor_open:
        center=round(((first.top+second.bottom)*dbu/2)/grid)*grid;half=rule['control_gap_um']/2
        cut=branch._region(_shape('cut','x',_rect(x-width,center-half,x+width,center+half)),dbu)
        if not (cut&(regions[0]+regions[1])).is_empty():raise ValueError('Control cannot remove original source metal')
        opened=(wire-cut).merged()
        if opened.count()!=2:raise ValueError('Independent control must split only the new bridge')
        installed=[{'outer_um':[[round(p.x*dbu,9),round(p.y*dbu,9)] for p in poly.each_point_hull()],
            'holes_um':[[[round(p.x*dbu,9),round(p.y*dbu,9)] for p in poly.each_point_hole(i)] for i in range(poly.holes())]} for poly in opened.each()]
        if any(branch._region(_shape('piece','x',s['outer_um']),dbu).area()*dbu**2<rule['minimum_area_um2'] for s in installed):
            raise ValueError('Control pieces fail local source minimum area')
        gap={'polygon_um':_rect(x-width,center-half,x+width,center+half),'length_um':rule['control_gap_um'],
            'scope':'Only new Metal1, original sheets unchanged'}
    return {'status':'blocked' if errors else 'proposed','centerline_um':[[round(x,9),round(y0,9)],[round(x,9),round(y1,9)]],
        'length_um':round(y1-y0,9),'width_um':width,'positive_polygon_um':polygon,'installed':installed,'gap':gap,
        'screen_diagnostics':errors,'source_sheet_ids':[s['id'] for s in sheets],'new_via_count':0,'new_contact_count':0}


def _sheets(scene,manifest,rule,dbu):
    originals=[manifest['local_reference_return']['return_sheet'],manifest['delay_branch_routes']['plan']['return_sheet']]
    selected=[]
    for old in originals:
        matches=[s for s in scene['flattened_shapes'] if branch._same_shape(s,old,dbu)]
        if len(matches)!=1 or matches[0]['layer_id']!=rule['masks']['metal1_drw']:raise ValueError('Exact original return sheet occurrence missing')
        selected.append(matches[0])
    return selected


def _support(shape,observed,dbu,*,symbol='metal1_con'):
    from . import extraction_database as database
    query=database.source_polygon_dbu(shape['outer_um'],shape.get('holes_um',[]),source_dbu_um=dbu,native_dbu_um=observed['request_binding']['dbu_um'])
    rows=observed['phase']['observation']['contact_regions'] if symbol=='metal1_con' else observed['native_regions']
    return access.full_polygon_support(query,rows,symbol=symbol)


def _body_nets(observed):
    devices=observed['phase']['observation']['saved_inventory']['devices'];nets=[];families={}
    for device in devices:
        # Saved L2N is after the official RF MOS model alias; do not invent
        # an equivalence from arbitrary unknown native device families.
        role={'sg13_lv_nmos':'B','rhigh':'rhigh_sub'}.get(device['family'])
        if role is None:raise ValueError('Unreviewed phase primitive body semantics')
        pins=[t for t in device['terminals'] if t['role']==role]
        if len(pins)!=1 or not pins[0]['net_id']:raise ValueError('Explicit native primitive body net unavailable')
        nets.append(pins[0]['net_id']);families[device['family']]=families.get(device['family'],0)+1
    if families!={'sg13_lv_nmos':40,'rhigh':8} or len(set(nets))!=1:raise ValueError('Exact40-finger/eight-resistor common body observation required')
    return sorted(set(nets))


def _admit(scene,manifest,gds,observed,assessment,process,pdk_source):
    binding=observed['request_binding'];drc=process.get('source_binding',{})
    if (manifest.get(KEY) or manifest['delay_branch_routes']['control'] is not None
            or assessment.get('schema')!='metahz.phase-delay-branch-observation/1' or assessment.get('control') is not None
            or assessment.get('request_binding')!=binding or assessment.get('expected_topology_observed') is not True
            or assessment.get('device_count')!=48 or binding['component_id']!=manifest['component_id']
            or binding['source_revision_id']!=manifest['design_revision_id']
            or manifest['body_contract']!=physical_components.common_body_contract(pdk_source)
            or process.get('schema')!='metahz.ihp-process-rule-result/1' or process.get('rule_set')!='main_core'
            or process.get('execution_status')!='PROCESS_COMPLETED' or process.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(process.get('violation_count')) is not int or process['violation_count']!=0
            or drc.get('artifact_id')!=binding['geometry_artifact_id'] or drc.get('component_id')!=binding['component_id']
            or drc.get('design_revision_id')!=binding['source_revision_id'] or drc.get('architecture')!=manifest['architecture']):
        raise ValueError('Exact positive11 native/main_core/common-body source required')
    original=Path(observed['phase']['observation']['source_master']).resolve(strict=True);target=Path(gds).resolve(strict=True)
    if original==target or original.read_bytes()!=target.read_bytes():raise ValueError('Separate unchanged source copy required')
    return binding


def join_local_return_sheets(scene,manifest,gds_path,*,pdk_source,source_observation,prior_assessment,process_assessment,conductor_open=False):
    """Production operator: explicit captured evidence, source-only finite join."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    if type(conductor_open) is not bool:raise ValueError('Explicit boolean control required')
    ob=source_observation;binding=_admit(scene,manifest,gds_path,ob,prior_assessment,process_assessment,pdk_source)
    cid=manifest['component_id'];stack=process_stack.manifest(pdk_source);rule=rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    sheets=_sheets(scene,manifest,rule,dbu);body=_body_nets(ob);supports=[_support(s,ob,dbu) for s in sheets]
    if (any(s['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' for s in supports) or supports[0]['net_ids']==supports[1]['net_ids']
            or any(set(s['net_ids'])&set(body) for s in supports)):
        raise ValueError('Two distinct fully supported return sheets separate from native body required')
    native={p['terminal_id']:p for p in ob['phase']['observation']['terminal_observations']}
    for suffix,support in zip(('ref','dly'),supports):
        for side in ('in','out'):
            pin=native[cid+'.m_'+side+'_'+suffix+'_sh.S']
            if pin['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or pin['net_ids']!=support['net_ids']:raise ValueError('Current local shunt/sheet support differs')
    target=Path(gds_path);current=deepcopy(scene);out=deepcopy(manifest)
    if process_terminals.line_characterization_ports(manifest,stack,gds_file=target)!=manifest['ports']:raise ValueError('Actual original3D ports changed')
    before=process_routing.audit_component(branch._candidate(current,manifest,stack),cid)
    if before['unexpected_multinet_groups'] or len([v for v in before['distributed_access_validation'] if v['status']=='geometrically_classified'])!=2:
        raise ValueError('Both actual distributed source classifications required')
    plan=plan_join(sheets,current['flattened_shapes'],rule=rule,dbu=dbu,bounds=scene['bounds_um'],conductor_open=conductor_open)
    record={'generator_version':VERSION,'status':'blocked','source_geometry_modified':False,'diagnostic_open':conductor_open,
        'source_observation_binding':deepcopy(binding),'source_sheets':deepcopy(sheets),'source_native_sheet_support':supports,
        'source_native_body_nets':body,'rules':rule,'plan':plan,'original_ports':deepcopy(manifest['ports']),
        'body_contract':deepcopy(manifest['body_contract']),'ownership':'external_return_network_pending',
        'native_extraction':'not_run','physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'rf_node_merge':False,'adoptable':False,'new_via_count':0,'new_contact_count':0,
        'scope':'Two local Metal1 sheets only; parent ground, finite RF return impedance and substrate domain remain unqualified'}
    out[KEY]=record
    if plan['status']!='proposed':return current,out
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(CELL) is not None:raise ValueError('Immutable return join already exists')
    cell=kl.create_cell(CELL);_,layer,datatype=rule['masks']['metal1_drw'].split(':')
    for shape in plan['installed']:cell.shapes(kl.layer(int(layer),int(datatype))).insert(process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(CELL+'.gds')
    if path.exists():raise FileExistsError('Return join candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=CELL,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==CELL:shape['mapping']='finite_local_return_network_external_parasitics_pending'
    record['status']='generated_local_return_sheet_join'
    after=process_routing.audit_component(branch._candidate(updated,out,stack),cid)
    try:
        validate_geometry(updated,out,pdk_source=pdk_source)
        old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']}
        new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
        branch.check_partition(old,new,[] if conductor_open else [(cid+'.tl_ref.return_a',cid+'.tl_dly.return_a')])
        if after['unexpected_multinet_groups'] or len([v for v in after['distributed_access_validation'] if v['status']=='geometrically_classified'])!=2:
            raise ValueError('Inherited distributed classifications no longer current')
        preserved=access.validate_reference_vias(before,after,
            before_shapes=list(physical_design.component_shapes(branch._candidate(current,manifest,stack),cid)),
            after_shapes=list(physical_design.component_shapes(branch._candidate(updated,out,stack),cid)),dbu=dbu)
        if process_terminals.line_characterization_ports(manifest,stack,gds_file=path)!=manifest['ports']:raise ValueError('Original actual3D ports changed')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_RETURN_JOIN_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-local-return-join.gds')
    if baseline.exists():raise FileExistsError('Return join baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),original_polygons_preserved=True,
        original_ports_preserved=True,via_preservation=preserved,inherited_distributed_classifications_current=True,
        prior_partitions_preserved_except_two_sheet_union=True)
    return updated,out


def validate_geometry(scene,manifest,*,pdk_source):
    """Reproduce exact current source plan and masks; no native query."""
    record=manifest[KEY];rule=rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    if (record['generator_version']!=VERSION or record['status']!='generated_local_return_sheet_join'
            or record['rules']!=rule or record['original_ports']!=manifest['ports']
            or record['body_contract']!=manifest['body_contract'] or record['body_contract']!=physical_components.common_body_contract(pdk_source)):
        raise ValueError('Current return join source/rules/body/ports differ')
    base=deepcopy(scene);base['flattened_shapes']=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=CELL]
    sheets=_sheets(base,manifest,rule,dbu)
    if any(not branch._same_shape(a,b,dbu) for a,b in zip(sheets,record['source_sheets'])):raise ValueError('Return source sheet occurrence changed')
    plan=plan_join(sheets,base['flattened_shapes'],rule=rule,dbu=dbu,bounds=scene['bounds_um'],conductor_open=record['diagnostic_open'])
    # Source import may renumber polygon IDs; polygon/occurrence matches above
    # bind endpoints independently of those unstable enumeration indices.
    normalized=deepcopy(plan);normalized['source_sheet_ids']=record['plan']['source_sheet_ids']
    if plan['status']!='proposed' or normalized!=record['plan']:raise ValueError('Current return plan differs or fails actual foreign screen')
    actual=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==CELL]
    expected=[dict(s,layer_id=rule['masks']['metal1_drw']) for s in plan['installed']]
    if (branch._inventory(actual,dbu)!=branch._inventory(expected,dbu)
            or any(s.get('ownership')!='passive_em_pending' or s.get('external_em_included') is not False for s in actual)):
        raise ValueError('Actual new return conductor/control inventory or ownership differs')
    return {'exact_masks_and_source_sheets':True,'new_via_count':0,'new_contact_count':0,'physical_qualified':False}


def assess(observed,manifest,scene,*,baseline_observation,pdk_source):
    """Saved-native control discrimination and complete old terminal partitions."""
    record=manifest[KEY];baseline=baseline_observation;cid=manifest['component_id'];opened=record['diagnostic_open']
    validate_geometry(scene,manifest,pdk_source=pdk_source);binding=observed['request_binding'];dbu=scene['source']['precision_m']*1e6
    if (record['source_observation_binding']!=baseline['request_binding'] or binding['component_id']!=cid
            or binding['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or binding['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']
            or binding['dbu_um']!=baseline['request_binding']['dbu_um']):
        raise ValueError('Distinct current return join and exact positive11 baseline required')
    diagnostics=[];supports=[]
    def scalar(support):
        return support['net_ids'][0] if support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(support['net_ids'])==1 else None
    def pins(value):
        source=value['phase']['observation']['terminal_observations'];result={p['terminal_id']:p for p in source}
        if len(result)!=len(source):raise ValueError('Duplicate saved source terminal observation')
        if any(len(p['net_ids'])>1 for p in source):raise ValueError('Ambiguous source terminal support')
        return result
    old_pins,new_pins=pins(baseline),pins(observed)
    old={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in old_pins.items()}
    new={k:(v['net_ids'][0] if v['net_ids'] else None) for k,v in new_pins.items()}
    statuses=set(old_pins)==set(new_pins) and all(old_pins[k]['status']==new_pins[k]['status'] for k in old_pins)
    sheet_support=[]
    for index,sheet in enumerate(record['source_sheets']):
        a,b=_support(sheet,baseline,dbu),_support(sheet,observed,dbu);key='return_sheet:'+str(index)
        old[key]=scalar(a);new[key]=scalar(b);sheet_support.append(b)
        supports.append({'kind':'source_sheet','object_id':sheet['id'],'before':a,'after':b})
        if scalar(a) is None or scalar(b) is None:diagnostics.append({'code':'FULL_SHEET_NATIVE_SUPPORT_MISSING','object_id':sheet['id']})
    if old['return_sheet:0'] is None or old['return_sheet:1'] is None or old['return_sheet:0']==old['return_sheet:1']:
        raise ValueError('Distinct baseline sheet net support required')
    def primitive(value):
        identities=set();terminals={}
        for device in value['phase']['observation']['saved_inventory']['devices']:
            key=(device['id'],device['name'],device['family'],device['raw_locator']['device_id'],device['raw_locator']['transform'],
                tuple(sorted((p['name'],p['value'],p['unit']) for p in device['parameters'])))
            if key in identities:raise ValueError('Duplicate native primitive')
            identities.add(key)
            for pin in device['terminals']:
                pk=(key,pin['role'])
                if pk in terminals:raise ValueError('Duplicate native primitive role')
                terminals[pk]=pin['net_id']
        return identities,terminals
    old_ids,old_terms=primitive(baseline);new_ids,new_terms=primitive(observed)
    old.update(old_terms);new.update(new_terms);inventory=old_ids==new_ids and len(old_ids)==48
    # Every retained old Metal1/M3/TM2 polygon participates in the partition
    # comparison. This includes previous wire controls' endpoints/landings;
    # no nearest-point or unqueried old line can hide an extra join.
    for source_name,rows in [('native',baseline['native_regions']),('contact',baseline['phase']['observation']['contact_regions'])]:
        target=observed['native_regions'] if source_name=='native' else observed['phase']['observation']['contact_regions']
        for ri,row in enumerate(rows):
            symbol=row['native_layer_symbol']
            if symbol not in ('metal1_con','metal3_con','topmetal2_con'):continue
            for pi,polygon in enumerate(row['polygons']):
                support=access.full_polygon_support(polygon,target,symbol=symbol);key=f'old_region:{source_name}:{ri}:{pi}'
                old[key]=row['net_id'];new[key]=scalar(support)
                if new[key] is None:diagnostics.append({'code':'OLD_NATIVE_POLYGON_SUPPORT_LOST','key':key,'symbol':symbol})
    try:
        branch.check_partition(old,new,[] if opened else [('return_sheet:0','return_sheet:1')]);partition=True
    except ValueError as error:
        partition=False;diagnostics.append({'code':'UNEXPECTED_NATIVE_PARTITION','detail':str(error)})
    body_old=_body_nets(baseline);body_new=_body_nets(observed)
    body_separate=not set(body_old)&{old['return_sheet:0'],old['return_sheet:1']} and not set(body_new)&{new['return_sheet:0'],new['return_sheet:1']}
    wires=[]
    for index,shape in enumerate(record['plan']['installed']):
        support=_support(dict(shape,id='new_metal1_'+str(index)),observed,dbu);wires.append(support)
    finite=all(scalar(s) is not None for s in sheet_support+wires)
    if opened:
        wire_ok=finite and len(wires)==2 and {scalar(s) for s in wires}=={scalar(s) for s in sheet_support} and scalar(sheet_support[0])!=scalar(sheet_support[1])
    else:
        wire_ok=finite and len(wires)==1 and scalar(wires[0])==scalar(sheet_support[0])==scalar(sheet_support[1])
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in
        ('parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    audit=process_routing.audit_component(branch._candidate(scene,manifest,process_stack.manifest(pdk_source)),cid)
    distributed=not audit['unexpected_multinet_groups'] and len([v for v in audit['distributed_access_validation'] if v['status']=='geometrically_classified'])==2
    good=not diagnostics and inventory and statuses and partition and body_separate and wire_ok and prior and distributed
    return {'schema':'metahz.phase-local-return-join-observation/1','request_binding':deepcopy(binding),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'diagnostic_open':opened,'device_count':len(new_ids),
        'primitive_inventory_preserved':inventory,'terminal_statuses_preserved':statuses,'expected_partition_observed':partition,
        'full_original_native_polygons_preserved':not any(d['code']=='OLD_NATIVE_POLYGON_SUPPORT_LOST' for d in diagnostics),
        'sheet_and_wire_support':supports,'new_wire_support':wires,'local_sheets_same_saved_net':finite and scalar(sheet_support[0])==scalar(sheet_support[1]),
        'independent_gap_or_connection_observed':wire_ok,'separate_native_body_net_preserved':body_separate,
        'prior_gate_body_finger_relations_preserved':prior,'inherited_distributed_classifications_current':distributed,
        'expected_topology_observed':good,'diagnostics':diagnostics,'rf_node_merge':False,'physical_qualified':False,
        'body_access_verified':False,'external_ground_connected':False,
        'scope':'Local Metal1 return sheets; no external ground, substrate-domain, current-capacity or RF qualification'}
