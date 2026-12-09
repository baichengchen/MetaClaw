"""DEC05 finite Metal1 return development, with circuit lowering blocked.

This is not common-return23 and does not change its independent-body contract.
Native semiconductor membership, hard-metal islands and an unextracted RF
substrate network are deliberately separate observations. No RF dispatcher.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier,same
from . import driver_common_return as legacy
from . import driver_selector_route as selector,driver_output_access as output
from . import phase_driver_parent as parent,channel_layout as layout
from . import physical_rf_access as access,process_repair as repair,phase_return_join as returns
from . import phase_control_complement as polygons,extraction_database as database
from . import extraction_request,extraction_backend

SCHEMA='metahz.rfic-driver-common-bias-finite-return/1'
VERSION='ihp-driver-common-bias-finite-m1-return-v1'
ACCESS_VERSION='ihp-driver-common-bias-finite-island-m1-return-v2'
CELL='driver_common_bias_finite_return_24dev'
ACCESS_CELL='driver_common_bias_finite_island_return_v2'
ESCAPE_VERSION='ihp-driver-common-bias-via1-metal2-return-v3'
ESCAPE_CELL='driver_common_bias_via1_metal2_return_v3'
ESCAPE_SCOPE='DEC05 finite Via1/Metal2 return development only; unchanged eight circuit ports; common DC membership is not finite substrate RF extraction, body qualification or external ground'
ESCAPE_CONTROLS=(None,'driver_via1','phase_via1','wire_gap')
EXISTING_VERSION='ihp-driver-common-bias-existing-phase-via1-metal2-return-v4'
EXISTING_CELL='driver_common_bias_existing_phase_access_v4'
EXISTING_SCOPE='DEC05 finite existing phase Via1/M2 access plus new driver Via1 and M2 wire; unchanged eight circuit ports; common DC membership is not finite substrate RF extraction or body/ground/RF qualification'
EXISTING_CONTROLS=(None,'driver_via1','wire_gap')
METAL3_VERSION='ihp-driver-common-bias-existing-phase-metal3-return-v5'
METAL3_CELL='driver_common_bias_existing_phase_metal3_v5'
METAL3_CONTROLS=(None,'driver_via1','driver_via2','wire_gap')
METAL3_SCOPE='DEC05 preserved finite phase M1/Via1/M2/Via2/M3 chain and new driver stack/M3 wire; unchanged eight ports, substrate RF unextracted, no body/ground/RF qualification'
ENDPOINTS=legacy.ENDPOINTS
PORT_MAPPING={'VSS_DRIVER':'VSS_DRIVER','GND':'GND','SUBSTRATE':'SUBSTRATE'}
LOWERING='blocked_missing_finite_substrate_network'
SCOPE='DEC05 private finite Metal1 VSS-to-GND path with common DC-bias intent; unchanged circuit ports; finite contact/substrate RF network unextracted; no body, external ground, RF or parent qualification'


def _claims():
    return dict(intended_circuit_changed=False,port_mapping=deepcopy(PORT_MAPPING),circuit_lowering_status=LOWERING,
        finite_substrate_network='not_extracted',dc_bias_intent='explicit_development_common_bias',
        body_access_verified=False,body_domain_qualified=False,external_ground_connected=False,
        physical_qualified=False,rf_qualified=False,parent_adopted=False)


def _intent(original):
    """Validate exact original wrapper while returning every original byte."""
    if not isinstance(original,bytes):raise ValueError('Original complete circuit bytes required')
    expected=[f'.subckt {parent.TOP} RF_IN RF_OUT CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER GND SUBSTRATE',
        f'XDRIVER CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER SEL SEL_N {parent.driver.TOP}',
        'XPHASE RF_IN RF_OUT SEL SEL_N GND SUBSTRATE pc_ch_00']
    if any(original.splitlines().count(line.encode())!=1 for line in expected):
        raise ValueError('Unchanged original separate parent circuit ports required')
    return original


def _selected(endpoints,shapes,regions,rule):
    """Choose only finite source connected islands, never all shapes on a net."""
    import pya
    if [e['id'] for e in endpoints]!=list(ENDPOINTS) or len({e['native_net_id'] for e in endpoints})!=2:
        raise ValueError('Two distinct exact original endpoint domains required')
    if len({s['id'] for s in shapes})!=len(shapes):raise ValueError('Unique original source shapes required')
    source=pya.Region();pieces=[]
    for shape in shapes:
        region=output._region(shape,.001)
        if shape['layer_id']==rule['masks']['metal1_drw']:source+=region;pieces.append((shape,region))
    islands=[pya.Region(p) for p in source.merged().each()];groups=[];allowed=set();supports=[]
    for endpoint in endpoints:
        faces=pya.Region()
        if not endpoint['faces'] or not isinstance(endpoint['native_net_id'],str) or not endpoint['native_net_id']:
            raise ValueError('Finite endpoint faces and native identity required')
        for face in endpoint['faces']:
            if face['layer_id']!=rule['masks']['metal1_drw']:raise ValueError('Source Metal1 face required')
            found=legacy._full(face,regions)
            if found['net_ids']!=[endpoint['native_net_id']]:raise ValueError('Exact source face/native association differs')
            faces+=output._region(face,.001);supports.append(found)
        selected=[r for r in islands if not faces.is_empty() and (faces-r).is_empty()]
        if len(selected)!=1:raise ValueError('One connected source Metal1 island must cover all endpoint faces')
        group=selected[0]
        x,y=[layout._units(v,.001) for v in endpoint['anchor_um']]
        if not (pya.Region(pya.Box(x-1,y-1,x+1,y+1))-group).is_empty():
            raise ValueError('Anchor is outside the finite selected source island')
        # The entire selected island, not just its pin label, has one admitted
        # semantic Metal1 support. A same-net remote body island stays foreign.
        for shape,region in pieces:
            if not (region&group).is_empty():
                if not (region-group).is_empty():raise ValueError('Source shape straddles selected island')
                if legacy._full(shape,regions)['net_ids']!=[endpoint['native_net_id']]:raise ValueError('Selected island has ambiguous native support')
                allowed.add(shape['id'])
        groups.append(group)
    if not (groups[0]&groups[1]).is_empty():raise ValueError('Original endpoint Metal1 islands already touch')
    return groups,allowed,supports


def plan(endpoints,shapes,regions,*,rule,bounds,wire_gap=False,finite_access=False):
    import pya
    selector._control(wire_gap)
    if type(finite_access) is not bool:raise ValueError('Explicit boolean finite access policy required')
    groups,allowed,supports=_selected(endpoints,shapes,regions,rule)
    original=(groups[0]+groups[1]).merged();foreign=pya.Region()
    spacing=math.ceil(rule['clearance_um']/.001-1e-9)
    for shape in shapes:
        if shape['id'] in allowed:continue
        region=output._region(shape,.001)
        if shape['layer_id'] in (rule['masks']['metal1_drw'],rule['masks']['metal1_filler']):foreign+=region.sized(spacing)
        elif shape['layer_id'] in (rule['masks']['cont_drw'],rule['masks']['via1_drw']):
            if not (region-original).is_empty():foreign+=region.sized(1)
    if finite_access:
        # Reuse finite polygon access enumeration, not PA electrical intent or
        # its optional spacing policy. Original source pins stay unchanged.
        from .amplifier_two_stage_routes import _finite_access_path
        if rule['clearance_um']!=.6:raise ValueError('Finite return retains the original conservative clearance')
        route=_finite_access_path(groups,foreign.merged(),anchors=[e['anchor_um'] for e in endpoints],
            bounds=bounds,rule=rule,dbu=.001,screen_endpoints=True)
    else:
        route=repair.plan_metal2_path(endpoints[0]['anchor_um'],endpoints[1]['anchor_um'],forbidden=foreign.merged(),
            bounds=bounds,width_um=rule['width_um'],dbu=.001,grid_um=rule['grid_um'])
    base=dict(wire_gap=wire_gap,selected_source_shape_ids=sorted(allowed),source_support=supports,route=route,added_cuts=0)
    if route['status']!='proposed':return dict(base,status='blocked',reason=route['reason'])
    for point in route['centerline_um']:
        for value in point:layout._units(value,rule['grid_um'])
    wire=polygons._path_region(route['centerline_um'],rule['width_um'],.001).merged()
    if not (wire&foreign).is_empty() or not legacy._screen(wire+original,rule,.001):
        return dict(base,status='blocked',reason='FINITE_RETURN_FULL_UNION_RULE_SCREEN')
    if [0,1] not in selector._members(wire+original,groups):raise ValueError('Finite source endpoint path absent')
    cut=None;opened=None;step=layout.conversion_factor(rule['grid_um'],.001)
    half=layout._units(rule['width_um']/2,.001);gap=math.ceil(rule['control_gap_um']/(2*rule['grid_um']))*2*step
    for a,b in sorted(zip(route['centerline_um'],route['centerline_um'][1:]),key=lambda pair:-sum(abs(x-y) for x,y in zip(*pair))):
        axis=0 if a[1]==b[1] else 1;mid=[round((a[i]+b[i])/(2*rule['grid_um']))*step for i in (0,1)]
        lo=mid.copy();hi=mid.copy();lo[axis]-=gap//2;hi[axis]+=gap//2;lo[1-axis]-=half+1;hi[1-axis]+=half+1
        candidate=pya.Region(pya.Box(*lo,*hi));trial=(wire-candidate).merged()
        if not (candidate&original).is_empty() or [0,1] in selector._members(trial+original,groups) or not legacy._screen(trial+original,rule,.001):continue
        cut=polygons._polygons(candidate,.001)[0];opened=trial;break
    if cut is None:return dict(base,status='blocked',reason='NO_SOURCE_PRESERVING_FINITE_RETURN_GAP')
    installed=[dict(p,id=f'finite_return_wire_{i}',layer_id=rule['masks']['metal1_drw'],ownership='finite_external_return_network_unextracted')
        for i,p in enumerate(polygons._polygons(opened if wire_gap else wire,.001))]
    for shape in installed:database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=rule['grid_um'],native_dbu_um=.001)
    return dict(base,status='proposed',gap=cut,installed=installed,
        expected_old_net_union=[] if wire_gap else [e['native_net_id'] for e in endpoints])


def _metal_support(endpoints,installed,regions):
    import pya
    conductor=pya.Region()
    for row in regions:
        if row['native_layer_symbol']=='metal1_con':
            for polygon in row['polygons']:
                shape=pya.Polygon([pya.Point(*point) for point in database._ring(polygon['outer_dbu'])])
                for hole in polygon['holes_dbu']:shape.insert_hole([pya.Point(*point) for point in database._ring(hole)])
                conductor+=pya.Region(shape)
    islands=[pya.Region(p) for p in conductor.merged().each()];faces=[];ids=[]
    for endpoint in endpoints:
        region=pya.Region()
        for face in endpoint['faces']:region+=output._region(face,.001)
        faces.append(region);ids.append(endpoint['id'])
    for shape in installed:faces.append(output._region(shape,.001));ids.append(shape['id'])
    associations=[]
    for identity,face in zip(ids,faces):
        found=[i for i,region in enumerate(islands) if not face.is_empty() and (face-region).is_empty()]
        associations.append(dict(id=identity,full_connected_island_indices=found))
    complete=all(len(row['full_connected_island_indices'])==1 for row in associations)
    endpoints_same=complete and associations[0]['full_connected_island_indices']==associations[1]['full_connected_island_indices']
    endpoint_islands={i for row in associations[:2] for i in row['full_connected_island_indices']}
    wire_attached=complete and bool(installed) and all(row['full_connected_island_indices'][0] in endpoint_islands for row in associations[2:])
    return dict(full_polygon_support=associations,complete=complete,endpoints_same_island=endpoints_same,
        wire_faces_attached=wire_attached,scope='Geometric connected components of actual saved semantic Metal1; independent of native net labels')


def _common_domain(saved,vss):
    body=legacy._phase_body_nets(saved)
    if body!={vss}:raise ValueError('Exact observed shared phase-body/driver-VSS domain required')
    for device in saved['devices']:
        if device['family']=='sg13_lv_nmos' and next(p['value'] for p in device['parameters'] if p['name']=='rfmode')==0:
            terminals={t['role']:t['net_id'] for t in device['terminals']}
            if terminals['S']!=vss or terminals['B']!=vss:raise ValueError('Original four driver NMOS source/body roles must share the observed VSS domain')
    return body


def assess(record,original,saved,regions,*,unavailable=()):
    gap=selector._control(record['wire_gap']);nets=[e['native_net_id'] for e in record['endpoints']]
    if record['status']!='generated_finite_return_unlowered' or any(not same(record.get(k),v) for k,v in _claims().items()):raise ValueError('Exact unlowered DEC05 development intent required')
    if [e['id'] for e in record['endpoints']]!=list(ENDPOINTS) or len(set(nets))!=2 or saved['dbu_um']!=.001 or original['saved_inventory']['dbu_um']!=.001:raise ValueError('Exact original endpoint domains/grid required')
    old_body=_common_domain(original['saved_inventory'],nets[0]);new_body=legacy._phase_body_nets(saved)
    # Scope is the observed common DC domain, not any arbitrary body topology.
    if old_body!={nets[0]}:raise ValueError('Exact observed shared phase-body/driver-VSS domain required')
    mapping=parent._map_conductors(original['native_regions'],regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    issues=[];accepted=[]
    for diagnostic in mapping['diagnostics']:
        if not gap and diagnostic['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and set(diagnostic['source_nets'])==set(nets):accepted.append(diagnostic)
        else:issues.append(diagnostic)
    primitives=parent._primitive_correspondence({'source':{'devices':original['saved_inventory']['devices'],'net_map':mapping['net_map']}},saved)
    issues+=deepcopy(primitives['diagnostics'])+output._body_partition(primitives,mapping['net_map'])
    current=[mapping['net_map'].get(n) for n in nets];relation=parent._relation(*current)
    if relation!=('DISTINCT_SAVED_NATIVE_NETS' if gap else 'SAME_SAVED_NATIVE_NET'):issues.append({'code':'FROZEN_NATIVE_ENDPOINT_RELATION_FAILED'})
    if new_body!={mapping['net_map'].get(nets[0])}:issues.append({'code':'COMMON_DC_BODY_RELATION_CHANGED'})
    supports=[]
    for shape in [face for endpoint in record['endpoints'] for face in endpoint['faces']]+record['plan']['installed']:
        found=access.full_polygon_support(output._poly(shape,.001),regions,symbol='metal1_con');supports.append(found)
        if found['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(found['net_ids'])!=1 or found['net_ids'][0] not in current:issues.append({'code':'FINITE_RETURN_SEMANTIC_M1_SUPPORT_FAILED'})
    hard=_metal_support(record['endpoints'],record['plan']['installed'],regions)
    if not hard['complete'] or not hard['wire_faces_attached'] or hard['endpoints_same_island']==gap:issues.append({'code':'FINITE_RETURN_HARD_METAL_PARTITION_FAILED'})
    if unavailable:issues.append({'code':'NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'})
    return dict(schema='metahz.rfic-driver-common-bias-finite-return-assessment/1',wire_gap=gap,device_count=len(saved['devices']),
        original_conductor_support=mapping,accepted_declared_union=accepted,primitive_correspondence=primitives,
        native_endpoint_relation=relation,hard_metal_path=hard,semantic_metal1_support=supports,
        expected_topology_observed=not issues,diagnostics=issues,scope=SCOPE,**_claims())


def _geometry(ctx,pdk_source):
    """Exact finite faces from admitted original masters, without net expansion."""
    import pya
    kl=pya.Layout();kl.read(str(ctx.source/'parent.gds'));top=kl.cell(ctx.record['top_cell'])
    if kl.dbu!=.001 or top is None or any(kl.cell(name) is not None for name in (CELL,ACCESS_CELL,ESCAPE_CELL,EXISTING_CELL,METAL3_CELL)):raise ValueError('Exact prior parent/grid required')
    shapes=[]
    for (layer,datatype),region in sorted(layout._observed(kl,top,pya.Trans())[0].items()):
        for polygon in region.merged().each():shapes.append(output._shape(f'old_{layer}_{datatype}_{len(shapes)}',f'gds:{layer}:{datatype}',pya.Region(polygon),.001))
    rule=returns.rules(pdk_source);original=ctx.batch.admission[0];occ={o['component_id']:o for o in original['occurrences']}
    driver=ctx.batch.inputs.read(Path(original['source_driver_root'])/'driver.json');shift=occ['control_driver_ch_00']['translation_um']
    if [layout._units(v,.001) for v in shift]!=occ['control_driver_ch_00']['translation_dbu']:raise ValueError('Driver transform differs')
    pins=[p for p in driver['terminals'] if p['terminal']=='VSS']
    if {p['id'] for p in pins}!={'control_driver_ch_00.SEL.VSS','control_driver_ch_00.SEL_N.VSS'}:raise ValueError('Both exact original VSS pin unions required')
    faces=[]
    for pin in pins:
        for i,polygon in enumerate(pin['polygons']):
            if polygon['layer']!='Metal1':raise ValueError('Original VSS Metal1 required')
            faces.append(selector._shift_shape(dict(polygon,id=pin['id']+str(i),layer_id=rule['masks']['metal1_drw']),shift))
    names=[legacy._full(face,ctx.original['native_regions'])['net_ids'][0] for face in faces]
    if len(set(names))!=1:raise ValueError('Both complete source VSS faces must share one saved domain')
    vss=names[0];_common_domain(ctx.original['saved_inventory'],vss)
    candidate=ctx.batch.inputs.read(Path(original['source_phase_root'])/'process-geometry.json')
    entry=next(e for e in candidate['components'] if e['component_id']=='pc_ch_00');manifest=candidate['masters'][entry['master_id']]['manifest']
    pins=[p for p in manifest['terminals'] if p['id']=='pc_ch_00.m_in_ref_sh.S']
    if len(pins)!=1 or pins[0]['circuit_binding']['net']!='0' or pins[0]['circuit_binding']['pin']!='s':raise ValueError('Exact phase hard-GND source pin required')
    pin=pins[0];pshift=occ['pc_ch_00']['translation_um']
    if [layout._units(v,.001) for v in pshift]!=occ['pc_ch_00']['translation_dbu']:raise ValueError('Phase transform differs')
    face=selector._shift_shape(output._plain(pin['id'],rule['masks']['metal1_drw'],pin['polygon_um']),pshift)
    ground=legacy._full(face,ctx.original['native_regions'])['net_ids'][0]
    first=faces[0]['outer_um'];anchor=[(min(p[i] for p in first)+max(p[i] for p in first))/2 for i in (0,1)]
    endpoints=[dict(id=ENDPOINTS[0],native_net_id=vss,faces=faces,anchor_um=anchor),
        dict(id=ENDPOINTS[1],native_net_id=ground,faces=[face],anchor_um=[round(pin['anchor_um'][i]+pshift[i],12) for i in (0,1)])]
    _selected(endpoints,shapes,ctx.original['native_regions'],rule)
    bounds=[round(v+pshift[i%2],12) for i,v in enumerate(original['private_placement']['phase_reservation_local_um'])]
    return kl,top,shapes,endpoints,rule,bounds


def _generate(ctx,out,pdk_source,artifact_id,gap,*,finite_access=False):
    import pya
    identifier(artifact_id,'finite common-bias artifact')
    kl,top,shapes,endpoints,rule,bounds=_geometry(ctx,pdk_source)
    old=_intent((ctx.source/'intended-parent.cir').read_bytes())
    proposal=plan(endpoints,shapes,ctx.original['native_regions'],rule=rule,bounds=bounds,wire_gap=gap,finite_access=finite_access)
    record=dict(schema=SCHEMA,version=ACCESS_VERSION if finite_access else VERSION,artifact_id=artifact_id,source_binding=deepcopy(ctx.record['source_binding']),
        source_root=str(ctx.source),source_cases=deepcopy(ctx.rows),source_readback=str(ctx.readback),source_rule_result=str(ctx.rules_path),
        baseline_request_binding=deepcopy(ctx.original['request_binding']),top_cell=top.name,dbu_um=.001,scope=SCOPE,
        source_circuit_retained='source-intended-parent.cir',endpoints=endpoints,rules=rule,bounds_um=bounds,
        plan=proposal,wire_gap=gap,status='blocked',native_extraction='not_run',process_rules='not_run',**_claims())
    ctx.check();out.mkdir(parents=True,exist_ok=False);(out/'source-intended-parent.cir').write_bytes(old)
    if proposal['status']=='proposed':
        cell_name=ACCESS_CELL if finite_access else CELL;cell=kl.create_cell(cell_name)
        for shape in proposal['installed']:
            _,layer,datatype=shape['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(output._region(shape,.001))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));kl.write(str(out/'parent.gds'))
        before=pya.Layout();before.read(str(ctx.source/'parent.gds'));after=pya.Layout();after.read(str(out/'parent.gds'))
        selector._preserved(before,after,top.name,proposal['installed'],owned_cell=cell_name)
        (out/'intended-parent.cir').write_bytes(old);(out/'project.json').write_bytes((ctx.source/'project.json').read_bytes())
        record['status']='generated_finite_return_unlowered'
    ctx.check();yaml_io.write_yaml(out/'common-bias-return.yaml',record,max_bytes=layout.LIMIT);return record


def _record(root):
    record=parent._yaml(Path(root)/'common-bias-return.yaml');identifier(record['artifact_id'],'finite return artifact');selector._control(record['wire_gap'])
    if (record.get('schema')!=SCHEMA or record.get('version') not in (VERSION,ACCESS_VERSION) or record.get('scope')!=SCOPE
        or record.get('status')!='generated_finite_return_unlowered' or record.get('source_circuit_retained')!='source-intended-parent.cir'
        or record.get('native_extraction')!='not_run' or record.get('process_rules')!='not_run'
        or any(not same(record.get(k),v) for k,v in _claims().items())):raise ValueError('Exact unlowered finite-return source contract required')
    return record


def _verify(root,ctx,pdk_source):
    import pya
    root=output._Inputs.plain(root);ctx.batch.inputs.tree(root);ctx.check();record=_record(root)
    if (output._Inputs.plain(record['source_root'])!=ctx.source or not same(record['source_cases'],ctx.rows)
        or output._Inputs.plain(record['source_readback'])!=ctx.readback or output._Inputs.plain(record['source_rule_result'])!=ctx.rules_path):raise ValueError('Exact admitted source changed')
    kl,top,shapes,endpoints,rule,bounds=_geometry(ctx,pdk_source)
    finite_access=record['version']==ACCESS_VERSION
    proposal=plan(endpoints,shapes,ctx.original['native_regions'],rule=rule,bounds=bounds,wire_gap=record['wire_gap'],finite_access=finite_access)
    expected=dict(source_binding=ctx.record['source_binding'],baseline_request_binding=ctx.original['request_binding'],top_cell=top.name,
        dbu_um=.001,endpoints=endpoints,rules=rule,bounds_um=bounds,plan=proposal)
    if proposal['status']!='proposed' or any(not same(record[k],v) for k,v in expected.items()):raise ValueError('Exact finite return plan changed')
    current=pya.Layout();current.read(str(root/'parent.gds'))
    if current.dbu!=.001:raise ValueError('Source grid changed')
    selector._preserved(kl,current,top.name,proposal['installed'],owned_cell=ACCESS_CELL if finite_access else CELL)
    old=_intent((ctx.source/'intended-parent.cir').read_bytes())
    if any((root/name).read_bytes()!=old for name in ('source-intended-parent.cir','intended-parent.cir')) or (root/'project.json').read_bytes()!=(ctx.source/'project.json').read_bytes():raise ValueError('Original source circuit/ports/project changed')
    ctx.check();return record


def _native_context(record):
    if record.get('version')==METAL3_VERSION:
        control=_metal3_control(record['control'])
        return dict(mode='component_local_with_parent_obligations',parent_obligations=deepcopy(parent.OBLIGATIONS),scope=METAL3_SCOPE,
            baseline_request_binding=record['baseline_request_binding'],control=control,expected_device_count=56,
            source_route_version=METAL3_VERSION,circuit_lowering_status=LOWERING,intended_circuit_changed=False,port_mapping=deepcopy(PORT_MAPPING))
    if record.get('version')==EXISTING_VERSION:
        control=record['control']
        if control not in EXISTING_CONTROLS or isinstance(control,bool):raise ValueError('Exact v4 control required')
        return dict(mode='component_local_with_parent_obligations',parent_obligations=deepcopy(parent.OBLIGATIONS),scope=EXISTING_SCOPE,
            baseline_request_binding=record['baseline_request_binding'],control=control,expected_device_count=56,
            source_route_version=EXISTING_VERSION,circuit_lowering_status=LOWERING,intended_circuit_changed=False,port_mapping=deepcopy(PORT_MAPPING))
    if record.get('version')==ESCAPE_VERSION:
        return dict(mode='component_local_with_parent_obligations',parent_obligations=deepcopy(parent.OBLIGATIONS),scope=ESCAPE_SCOPE,
            baseline_request_binding=record['baseline_request_binding'],control=_escape_control(record['control']),expected_device_count=56,
            source_route_version=ESCAPE_VERSION,circuit_lowering_status=LOWERING,intended_circuit_changed=False,port_mapping=deepcopy(PORT_MAPPING))
    context=dict(mode='component_local_with_parent_obligations',parent_obligations=deepcopy(parent.OBLIGATIONS),scope=SCOPE,
        baseline_request_binding=record['baseline_request_binding'],wire_gap=record['wire_gap'],expected_device_count=56,
        circuit_lowering_status=LOWERING,intended_circuit_changed=False,port_mapping=deepcopy(PORT_MAPPING))
    if record.get('version')==ACCESS_VERSION:context['source_route_version']=ACCESS_VERSION
    return context


def prepare_pair(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled=None,finite_access=False):
    if type(finite_access) is not bool:raise ValueError('Explicit boolean finite access policy required')
    rows=legacy._rows(route_cases,new=True);receipt=output._output_path(receipt_path)
    if receipt.exists():raise FileExistsError('Finite-return receipt is immutable')
    paths=[Path(row[key]) for row in rows for key in ('source','native')]
    ctx=legacy._Context(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,outputs=[receipt,*paths],cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Original complete profile required')
    done=[];seen={key:set() for key in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            ctx.check();root=Path(row['source']);record=_generate(ctx,root,pdk_source,row['artifact_id'],row['wire_gap'],finite_access=finite_access);ctx.batch.inputs.tree(root);ctx.check()
            if record['status']!='generated_finite_return_unlowered':raise ValueError('Finite return plan blocked; original and exact proposal retained')
            record=_verify(root,ctx,pdk_source)
            request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=record['top_cell'],profile=ctx.profile,destination=row['native'],
                source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='ch_00',required_families=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos'],context=_native_context(record))
            prepared=extraction_backend.prepare(request,row['native'],profile=ctx.profile);ctx.batch.inputs.native(row['native']);ctx.check()
            if not same(ctx.batch.inputs.read(Path(row['native'])/'extraction-plan.yaml'),prepared):raise ValueError('Frozen finite-return plan changed')
            output._request_identity(request,seen);done.append(row)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(receipt,'prepare_common_bias_finite_return',done,error,inputs=ctx.batch.inputs);raise error
    output._batch_receipt(receipt,'prepare_common_bias_finite_return',done,inputs=ctx.batch.inputs);return done


def _inspect(native,source,record,ctx):
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_reconciliation,channel_observations
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    request=ctx.batch.inputs.read(native/'request.yaml');extraction_request.validate_staged(request,native)
    if (request['context']!=_native_context(record) or request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='ch_00'
        or request['source_binding']!=record['source_binding'] or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['profile_id']!=ctx.profile['profile_id'] or request['top_cell']!=record['top_cell'] or request['dbu_um']!=.001
        or request['required_families']!=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos']
        or output._Inputs.plain(request['inputs']['layout']['source_path'])!=source/'parent.gds'
        or output._Inputs.plain(request['inputs']['intended']['source_path'])!=source/'intended-parent.cir'):
        raise ValueError('Exact recognition-only finite-return source and unchanged circuit required')
    receipt=ctx.batch.inputs.read(native/'execution.yaml');tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED'
        or receipt.get('process_release')!='owned context closed' or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):raise ValueError('Actual stopped owned extraction required')
    result=ctx.batch.inputs.read(native/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=native)
    if result['recognition']['status']!='complete' or result['reduction_map']!=[] or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}:raise ValueError('Unreduced recognition-only native import required')
    profile=extraction_reconciliation._admitted_profile(native,request)
    if not same(profile,ctx.profile):raise ValueError('Complete original profile required')
    raw=ctx.batch.inputs.read(native/'native/raw-extraction.json')
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat saved observation required')
    bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist();db.read_l2n(str(database._bounded(native/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=record['top_cell'],dbu_um=.001,
        source_bindings=bindings,rule_locators=database.connection_rule_locators(native/'native/deck'),families=profile['families'])
    symbols={row['native_layer_symbol'] for row in ctx.original['native_regions']}|{'metal1_con'}
    if record.get('version') in (ESCAPE_VERSION,EXISTING_VERSION,METAL3_VERSION):symbols.add('metal2_con')
    if record.get('version')==METAL3_VERSION:symbols.add('metal3_con')
    if not symbols<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown original conductor symbol')
    regions,unavailable=channel_observations._regions(db,saved,bindings,symbols)
    assessor=assess_metal3_access if record.get('version')==METAL3_VERSION else assess_existing_access if record.get('version')==EXISTING_VERSION else assess_escape if record.get('version')==ESCAPE_VERSION else assess
    report=assessor(record,ctx.original,saved,regions,unavailable=unavailable)
    extraction_request.validate_staged(request,native);ctx.check()
    schema='metahz.rfic-driver-common-bias-existing-phase-access-observation/1' if record.get('version')==EXISTING_VERSION else 'metahz.rfic-driver-common-bias-via1-metal2-observation/1' if record.get('version')==ESCAPE_VERSION else 'metahz.rfic-driver-common-bias-finite-return-observation/1'
    if record.get('version')==METAL3_VERSION:schema='metahz.rfic-driver-common-bias-existing-phase-metal3-observation/1'
    return dict(schema=schema,request_binding={k:request[k] for k in database.IDENTITY},
        source_root=str(source),source_database=str(native/'native/result.l2n'),saved_inventory=saved,native_regions=regions,
        unavailable_queries=unavailable,assessment=report,raw_saved_replay=database.compare(raw,saved),
        raw_diagnostics=deepcopy(raw.get('diagnostics',[])),normalized_diagnostics=deepcopy(result['diagnostics']),**_claims())


def inspect_pair(route_cases,*,pdk_source,destination,selected_rule_result,cancelled=None,include_projection=False):
    if type(include_projection) is not bool:raise ValueError('Projection flag must be boolean')
    rows=legacy._rows(route_cases,new=False);out=output._output_path(destination)
    if out.exists():raise FileExistsError('Finite-return readback is immutable')
    first=_record(rows[0]['source'])
    ctx=legacy._Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=[out],cancelled=cancelled)
    for row in rows:ctx.batch.inputs.tree(row['source']);ctx.batch.inputs.native(row['native'])
    ctx.batch.inputs.rules(selected_rule_result);output._safe_outputs(ctx.batch.inputs,[out]);ctx.check();out.mkdir(parents=True,exist_ok=False)
    done=[];seen={key:set() for key in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            record=_verify(row['source'],ctx,pdk_source)
            if record['artifact_id']!=row['artifact_id'] or record['wire_gap']!=row['wire_gap']:raise ValueError('Finite-return case identity changed')
            native=Path(row['native']);output._request_identity(ctx.batch.inputs.read(native/'request.yaml'),seen)
            report=_inspect(native,Path(row['source']),record,ctx);summary=deepcopy(report['assessment'])
            if not row['wire_gap']:
                summary['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=Path(row['source'])/'parent.gds',top_cell=record['top_cell'],
                    source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
            observation=out/(row['name']+'-native-observation.json');assessment=out/(row['name']+'-summary.yaml')
            observation.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');yaml_io.write_yaml(assessment,summary,max_bytes=layout.LIMIT)
            ctx.batch.inputs.add(observation);ctx.batch.inputs.add(assessment);ctx.check();done.append(dict(name=row['name'],request_binding=report['request_binding'],assessment=summary))
            if summary['expected_topology_observed'] is not True:raise ValueError('Actual finite-return assertion failed; evidence retained')
        if include_projection:
            from .parent_projection import _write_routed_projection
            positive=next(row for row in rows if row['wire_gap'] is False)
            _write_routed_projection(_record(positive['source']),ctx,out,source_root=positive['source'])
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(out/'batch-receipt.yaml','inspect_common_bias_finite_return',done,error,inputs=ctx.batch.inputs);raise error
    answer=dict(cases=done,**_claims())
    yaml_io.write_yaml(out/'summary.yaml',answer,max_bytes=layout.LIMIT)
    output._batch_receipt(out/'batch-receipt.yaml','inspect_common_bias_finite_return',done,inputs=ctx.batch.inputs)
    return answer


def escape_rules(pdk_source):
    """Separate short-landing and long-wire policies; v1/v2 remain unchanged."""
    rule=polygons.rules(pdk_source)
    # The complete source expressions and maximal M2.c1 endcap are retained.
    # Bridge rules are not used: this variant installs no Via2/Metal3.
    rule.pop('bridge')
    rule['scope']=ESCAPE_SCOPE
    return rule


def existing_access_rules(pdk_source):
    rule=escape_rules(pdk_source);rule['scope']=EXISTING_SCOPE
    root=Path(rule['escape']['source_path']).parent;maximal=root/'sg13g2_maximal.drc';lines=maximal.read_text().splitlines()
    evidence=[]
    for label in ('V1.c1','M2.c1'):
        matches=[(i,line) for i,line in enumerate(lines,1) if f'.output("{label}",' in line]
        if len(matches)!=1:raise ValueError('Unique actual existing Via1 endcap authority required')
        i,line=matches[0]
        if 'one_side_allowed, two_opposite_sides_allowed' not in '\n'.join(lines[max(0,i-8):i]):raise ValueError('Reviewed directional Via1 endcap rule changed')
        evidence.append(dict(path=str(maximal),line=i,text=line))
    rule['existing_via_policy']=dict(method='full_cut_both_layers;base_enclosure;at_least_one_complete_opposite_endcap_pair',
        scope='Conservative sufficient directional-endcap subset, not maximal DRC execution',source=evidence)
    return rule


def _directional_enclosure(cut,metal,minimum,endcap):
    import pya
    base=math.ceil(minimum/.001-1e-9);end=math.ceil(endcap/.001-1e-9);box=cut.bbox()
    x=pya.Region(pya.Box(box.left-end,box.bottom,box.right+end,box.top))
    y=pya.Region(pya.Box(box.left,box.bottom-end,box.right,box.top+end))
    return dict(base_complete=(cut.sized(base)-metal).is_empty(),opposite_x_complete=(x-metal).is_empty(),opposite_y_complete=(y-metal).is_empty())


def _enclosed(value):return value['base_complete'] and (value['opposite_x_complete'] or value['opposite_y_complete'])


def existing_phase_access(endpoint,group,shapes,regions,*,rule):
    """Traverse only whole physical cuts rooted at this finite source island.

    Complete saved support corroborates geometry. It never expands allowed
    material by net name, and does not traverse Via2, Metal3 or semiconductor.
    """
    if endpoint['id']!=ENDPOINTS[1]:raise ValueError('Only the original phase GND source access is admitted')
    values=rule['escape']['raw_values_um'];masks=rule['wire']['source_masks'];cuts=[];uppers={};rejected=[]
    metal=[(s,output._region(s,.001)) for s in shapes if s['layer_id']==masks['metal2_drw']]
    def full(face,symbol):
        return [access.full_polygon_support(output._poly(p,.001),regions,symbol=symbol) for p in polygons._polygons(face,.001)]
    def supported(rows):return bool(rows) and all(r['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and r['net_ids']==[endpoint['native_net_id']] for r in rows)
    for shape in shapes:
        if shape['layer_id']!=rule['lower']['masks']['via1_drw']:continue
        cut=output._region(shape,.001)
        if (cut&group).is_empty():continue
        box=cut.bbox();low=_directional_enclosure(cut,group,values['V1_c'],values['V1_c1']);lo_support=full(cut,'metal1_con')
        candidates=[(s,r) for s,r in metal if not (cut&r).is_empty()]
        reason=None
        if cut.area()!=box.area() or box.width()!=box.height() or box.width()!=layout._units(values['V1_a'],.001):reason='NONCANONICAL_SOURCE_VIA1'
        elif not (cut-group).is_empty() or not _enclosed(low):reason='SOURCE_VIA1_LOWER_FACE_OR_ENDCAP_INCOMPLETE'
        elif not supported(lo_support):reason='SOURCE_VIA1_LOWER_NATIVE_SUPPORT_UNAVAILABLE'
        elif len(candidates)!=1:reason='SOURCE_VIA1_UPPER_AMBIGUOUS_OR_ABSENT'
        if reason is None:
            upper,region=candidates[0];hi=_directional_enclosure(cut,region,values['Mn_c'],values['M2_c1'])
            hi_face=full(cut,'metal2_con');hi_whole=full(region,'metal2_con')
            if not (cut-region).is_empty() or not _enclosed(hi):reason='SOURCE_VIA1_UPPER_FACE_OR_ENDCAP_INCOMPLETE'
            elif not supported(hi_face) or not supported(hi_whole):reason='SOURCE_VIA1_WHOLE_UPPER_NATIVE_SUPPORT_UNAVAILABLE'
            else:
                cuts.append(dict(shape=deepcopy(shape),lower_enclosure=low,upper_enclosure=hi,lower_native_support=lo_support,upper_cut_native_support=hi_face,upper_shape_id=upper['id']))
                uppers[upper['id']]=dict(shape=deepcopy(upper),native_support=hi_whole)
        if reason is not None:rejected.append(dict(id=shape['id'],reason=reason))
    base=dict(endpoint_id=endpoint['id'],native_net_id=endpoint['native_net_id'],source_cuts=cuts,rejected_cuts=rejected,
        policy=deepcopy(rule['existing_via_policy']),scope='Finite original M1/Via1/M2 path only; no source ownership change or same-net expansion')
    if rejected or not cuts or len(uppers)!=1:
        return dict(base,status='blocked',reason='EXISTING_PHASE_ACCESS_INCOMPLETE_OR_AMBIGUOUS',upper_candidates=list(uppers.values()))
    return dict(base,status='supported',upper=next(iter(uppers.values())))


def plan_existing_access(endpoints,shapes,regions,*,rule,bounds,control=None):
    """V4 preserves all original cuts; only one new driver cut is installed."""
    import pya
    from heapq import nsmallest
    from .amplifier_two_stage_routes import _finite_access_centers
    if control not in EXISTING_CONTROLS or isinstance(control,bool):raise ValueError('V4 permits only new driver Via1 omission or new wire gap')
    lower,wire=rule['lower'],rule['wire'];groups,allowed,support=_selected(endpoints,shapes,regions,lower)
    existing=existing_phase_access(endpoints[1],groups[1],shapes,regions,rule=rule)
    base=dict(control=control,selected_source_shape_ids=sorted(allowed),source_support=support,existing_phase_access=existing)
    if existing['status']!='supported':return dict(base,status='blocked',reason=existing['reason'])
    own={s['id'] for s in shapes if s['id'] in allowed and not (output._region(s,.001)&groups[0]).is_empty()}
    drivers,driver_search=_landing_candidates(groups[0],endpoints[0],shapes,own,rule=rule,bounds=bounds)
    old_upper=existing['upper']['shape'];upper=output._region(old_upper,.001)
    excluded={old_upper['id']}|{v['shape']['id'] for v in existing['source_cuts']}
    # The only exemptions are this exact rooted upper polygon and its proved
    # cuts. Remote same-net M2 and every Via2 remain foreign obstacles.
    foreign=polygons._metal2_obstacles([(s,output._region(s,.001)) for s in shapes if s['id'] not in excluded],wire_rule=wire,dbu=.001)
    centers,reason=_finite_access_centers(upper,foreign,anchor=endpoints[1]['anchor_um'],dbu=.001,width_um=wire['width_um'],
        grid_um=wire['grid_um'],bounds=bounds)
    phase=[];half=layout._units(wire['width_um']/2,.001)
    for center in centers:
        x,y=[layout._units(v,.001) for v in center];tile=pya.Region(pya.Box(x-half,y-half,x+half,y+half))
        if _escape_screen((upper+tile).merged(),wire):phase.append(center)
    base['landing_search']=[driver_search,dict(endpoint_id=endpoints[1]['id'],candidate_centers=len(centers),accepted_count=len(phase),candidate_reason=reason,
        existing_upper_shape_id=old_upper['id'],existing_via1_count=len(existing['source_cuts']))]
    if not drivers or not phase:return dict(base,status='blocked',reason='NO_CLEAR_SOURCE_DRIVER_VIA_OR_EXISTING_PHASE_M2_ACCESS')
    pairs=nsmallest(64,((a,b) for a in drivers for b in phase),key=lambda pair:(sum(abs(x-y) for x,y in zip(pair[0]['center_um'],pair[1])),pair[0]['center_um'],pair[1],pair[0]['orientation']))
    attempts=[];chosen=None
    for driver,center in pairs:
        pad=polygons._r(driver['metal2'],.001)
        if not pad.separation_check(upper,layout._units(wire['wide_clearance_um'],.001)).is_empty():continue
        path=repair.plan_metal2_path(driver['center_um'],center,forbidden=foreign,bounds=bounds,width_um=wire['width_um'],dbu=.001,grid_um=wire['grid_um'])
        attempts.append(dict(centers=[driver['center_um'],center],status=path['status'],reason=path.get('reason')))
        if path['status']!='proposed':continue
        added=(polygons._path_region(path['centerline_um'],wire['width_um'],.001)+pad).merged();whole=(added+upper).merged()
        if not (added&foreign).is_empty() or not _escape_screen(whole,wire):continue
        if [0,1] not in selector._members(whole,[pad,upper]):continue
        if not polygons._wide_material(whole,wire_rule=wire,dbu=.001).is_empty():continue
        chosen=(driver,center,path,added,whole,pad);break
    base['attempts']=attempts
    if chosen is None:return dict(base,status='blocked',reason='NO_CLEAR_EXISTING_PHASE_METAL2_PATH',candidate_pair_limit=64)
    driver,center,path,added,whole,pad=chosen;gap=None;opened=None
    for start,end in sorted(zip(path['centerline_um'],path['centerline_um'][1:]),key=lambda ab:-sum(abs(x-y) for x,y in zip(*ab))):
        axis=0 if start[1]==end[1] else 1;grid=wire['grid_um'];step=layout.conversion_factor(grid,.001)
        mid=[round((start[i]+end[i])/(2*grid))*step for i in (0,1)];size=math.ceil(wire['wide_clearance_um']/(2*grid))*2*step
        lo=mid.copy();hi=mid.copy();lo[axis]-=size//2;hi[axis]+=size//2;lo[1-axis]-=half+1;hi[1-axis]+=half+1
        cut=pya.Region(pya.Box(*lo,*hi));trial=(added-cut).merged()
        if not (cut&(upper+pad)).is_empty() or [0,1] in selector._members(trial+upper,[pad,upper]) or not _escape_screen(trial+upper,wire):continue
        gap=polygons._polygons(cut,.001)[0];opened=trial;break
    if gap is None:return dict(base,status='blocked',reason='NO_SOURCE_PRESERVING_EXISTING_ACCESS_WIRE_GAP')
    installed=[dict(id='common_bias_driver_m1',layer_id=lower['masks']['metal1_drw'],outer_um=driver['metal1'],holes_um=[],ownership='finite_external_return_network_unextracted')]
    if control!='driver_via1':installed.append(dict(id='common_bias_driver_via1',layer_id=lower['masks']['via1_drw'],outer_um=driver['via1'],holes_um=[],ownership='finite_external_return_network_unextracted'))
    for i,p in enumerate(polygons._polygons(opened if control=='wire_gap' else added,.001)):
        installed.append(dict(p,id=f'common_bias_existing_m2_wire_{i}',layer_id=wire['source_masks']['metal2_drw'],ownership='finite_external_return_network_unextracted'))
    for s in installed:database.source_polygon_dbu(s['outer_um'],s['holes_um'],source_dbu_um=wire['grid_um'],native_dbu_um=.001)
    return dict(base,status='proposed',driver_landing=driver,phase_access_center_um=center,route=path,gap=gap,installed=installed,
        added_cuts=0 if control=='driver_via1' else 1,preserved_existing_cut_ids=[v['shape']['id'] for v in existing['source_cuts']],
        expected_old_net_union=[] if control else [e['native_net_id'] for e in endpoints])


def metal3_access_rules(pdk_source):
    """Additive v5 source rules; earlier policies and replay remain unchanged."""
    rule=existing_access_rules(pdk_source);rule['bridge']=repair.gate_metal3_rules(pdk_source)
    if rule['bridge']['grid_um']!=rule['wire']['grid_um']:raise ValueError('One exact process grid required')
    rule['scope']=METAL3_SCOPE
    return rule


def existing_phase_metal3_access(endpoint,group,shapes,regions,*,rule):
    """Only full finite Via2 faces on the already proved phase M2 island."""
    first=existing_phase_access(endpoint,group,shapes,regions,rule=rule)
    if first['status']!='supported':return dict(status='blocked',reason='PHASE_VIA1_CHAIN_UNAVAILABLE',metal2_access=first)
    br=rule['bridge'];masks=br['source_masks'];lower=output._region(first['upper']['shape'],.001)
    margin=layout._units(br['enclosure_um'],.001);size=layout._units(br['via_width_um'],.001)
    uppers={};cuts=[];rejected=[]
    def full(shape,symbol):return access.full_polygon_support(output._poly(shape,.001),regions,symbol=symbol)
    def supported(value):return value['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and value['net_ids']==[endpoint['native_net_id']]
    for shape in shapes:
        if shape['layer_id']!=masks['via2_drw']:continue
        cut=output._region(shape,.001)
        if (cut&lower).is_empty():continue
        box=cut.bbox();candidates=[s for s in shapes if s['layer_id']==masks['metal3_drw'] and not (cut&output._region(s,.001)).is_empty()]
        reason=None;lo=full(shape,'metal2_con')
        if box.width()!=size or box.height()!=size or cut.area()!=box.area():reason='NONCANONICAL_SOURCE_VIA2'
        elif not (cut.sized(margin)-lower).is_empty():reason='SOURCE_VIA2_LOWER_ENCLOSURE_INCOMPLETE'
        elif not supported(lo):reason='SOURCE_VIA2_LOWER_NATIVE_SUPPORT_UNAVAILABLE'
        elif len(candidates)!=1:reason='SOURCE_VIA2_UPPER_AMBIGUOUS_OR_ABSENT'
        if reason is None:
            upper=candidates[0];hi=output._region(upper,.001);upper_face=full(shape,'metal3_con');whole=full(upper,'metal3_con')
            if not (cut.sized(margin)-hi).is_empty():reason='SOURCE_VIA2_UPPER_ENCLOSURE_INCOMPLETE'
            elif not supported(upper_face) or not supported(whole):reason='SOURCE_VIA2_WHOLE_UPPER_SUPPORT_UNAVAILABLE'
            else:
                cuts.append(dict(shape=deepcopy(shape),lower_native_support=lo,upper_cut_native_support=upper_face,
                    upper_shape_id=upper['id'],complete_lower_enclosure=True,complete_upper_enclosure=True))
                uppers[upper['id']]=dict(shape=deepcopy(upper),native_support=whole)
        if reason is not None:rejected.append(dict(id=shape['id'],reason=reason))
    base=dict(endpoint_id=endpoint['id'],native_net_id=endpoint['native_net_id'],metal2_access=first,source_via2=cuts,rejected_cuts=rejected,
        policy='Complete rectangular source Via2; conservative all-side source enclosure; whole lower/upper saved support; no same-net expansion')
    if rejected or not cuts or len(uppers)!=1:return dict(base,status='blocked',reason='EXISTING_PHASE_METAL3_CHAIN_INCOMPLETE_OR_AMBIGUOUS',upper_candidates=list(uppers.values()))
    return dict(base,status='supported',upper=next(iter(uppers.values())))


def _metal3_foreign(shape_regions,rule,excluded):
    import pya
    br=rule['bridge'];m=br['source_masks'];blocked=pya.Region();space=layout._units(br['metal_clearance_um'],.001)
    for s,r in shape_regions:
        if s['id'] in excluded:continue
        if s['layer_id'] in (m['metal3_drw'],m['metal3_filler']):blocked+=r.sized(space)
        elif s['layer_id'] in (m['via2_drw'],m['via3_drw']):blocked+=r.sized(1)
    return blocked.merged()


def _screen_new_metal3(added,whole,driver_cut,driver_lower,base,chain,*,rule,bounds):
    """One NEW cut: full faces and exact foreign screens, no old-metal waiver."""
    import pya
    br=rule['bridge'];m=br['source_masks'];margin=layout._units(br['enclosure_um'],.001)
    size=layout._units(br['via_width_um'],.001);spacing=layout._units(br['via_clearance_um'],.001)
    clearance=layout._units(br['metal_clearance_um'],.001);errors=[]
    limit=pya.Region(pya.Box(*[layout._units(v,.001) for v in bounds]))
    if not (added-limit).is_empty():errors.append(dict(code='NEW_METAL3_OUTSIDE_FOOTPRINT'))
    box=driver_cut.bbox()
    if box.width()!=size or box.height()!=size or driver_cut.area()!=box.area():errors.append(dict(code='NEW_VIA2_SIZE'))
    if not (driver_cut.sized(margin)-driver_lower).is_empty():errors.append(dict(code='NEW_VIA2_LOWER_ENCLOSURE'))
    if not (driver_cut.sized(margin)-whole).is_empty():errors.append(dict(code='NEW_VIA2_UPPER_ENCLOSURE'))
    if whole.count()!=1 or not _escape_screen(whole,rule['wire']):errors.append(dict(code='METAL3_UNION_WIDTH_NOTCH_AREA_OR_PARTITION'))
    if not polygons._wide_material(whole,wire_rule=rule['wire'],dbu=.001).is_empty():errors.append(dict(code='NEW_WIDE_METAL3_UNSUPPORTED'))
    own=chain['upper']['shape']['id'];owncuts={c['shape']['id'] for c in chain['source_via2']}
    for s,r in base:
        lid=s['layer_id']
        if lid in (m['metal3_drw'],m['metal3_filler']) and s['id']!=own and not (added.sized(clearance)&r).is_empty():
            errors.append(dict(code='FOREIGN_METAL3_CONTACT_OR_CLEARANCE',object_id=s['id']))
        if lid==m['via2_drw']:
            # Even original chain cuts retain spacing against the NEW cut.
            if not (driver_cut.sized(spacing)&r).is_empty():errors.append(dict(code='FOREIGN_VIA2_SPACING',object_id=s['id']))
            if s['id'] not in owncuts and not (added&r).is_empty():errors.append(dict(code='FOREIGN_VIA2_UPPER_CONTACT',object_id=s['id']))
            if not (driver_lower&r).is_empty():errors.append(dict(code='FOREIGN_VIA2_LOWER_CONTACT',object_id=s['id']))
        if lid==m['via3_drw'] and not (added&r).is_empty():errors.append(dict(code='FOREIGN_VIA3_LOWER_CONTACT',object_id=s['id']))
        if lid in (m['metal2_drw'],m['metal2_filler']) and not (driver_cut&r).is_empty():errors.append(dict(code='NEW_VIA2_FOREIGN_LOWER_CONTACT',object_id=s['id']))
    return errors


def metal3_hard_path(endpoints,installed,regions,*,rule,chain):
    """Saved three-layer islands plus explicit finite cuts, never net labels."""
    import pya
    symbols=('metal1_con','metal2_con','metal3_con');layers={s:pya.Region() for s in symbols}
    for row in regions:
        symbol=row['native_layer_symbol']
        if symbol not in layers:continue
        for p in row['polygons']:
            poly=pya.Polygon([pya.Point(*v) for v in database._ring(p['outer_dbu'])])
            for hole in p['holes_dbu']:poly.insert_hole([pya.Point(*v) for v in database._ring(hole)])
            layers[symbol].insert(poly)
    islands={s:[pya.Region(p) for p in r.merged().each()] for s,r in layers.items()}
    parents={(s,i):(s,i) for s,parts in islands.items() for i in range(len(parts))}
    def root(node):
        while parents[node]!=node:node=parents[node]
        return node
    def support(face,s):return [(s,i) for i,r in enumerate(islands[s]) if not face.is_empty() and (face-r).is_empty()]
    original1=chain['metal2_access']['source_cuts'];original2=chain['source_via2']
    cuts=[(c['shape'],'via1',True) for c in original1]+[(c['shape'],'via2',False) for c in original2]
    for s in installed:
        if s['layer_id']==rule['lower']['masks']['via1_drw']:cuts.append((s,'via1',False))
        elif s['layer_id']==rule['bridge']['source_masks']['via2_drw']:cuts.append((s,'via2',False))
    records=[];valid=True
    for shape,kind,directional in cuts:
        cut=output._region(shape,.001);a,b=('metal1_con','metal2_con') if kind=='via1' else ('metal2_con','metal3_con')
        lo=support(cut,a);hi=support(cut,b);good=len(lo)==len(hi)==1
        if good:
            l=islands[a][lo[0][1]];h=islands[b][hi[0][1]]
            if directional:
                v=rule['escape']['raw_values_um'];good=_enclosed(_directional_enclosure(cut,l,v['V1_c'],v['V1_c1'])) and _enclosed(_directional_enclosure(cut,h,v['Mn_c'],v['M2_c1']))
            else:
                margin=rule['bridge']['enclosure_um'] if kind=='via2' else max(rule['escape']['raw_values_um'][k] for k in ('V1_c1','M2_c1'))
                enclosed=cut.sized(layout._units(margin,.001));good=(enclosed-l).is_empty() and (enclosed-h).is_empty()
        records.append(dict(id=shape['id'],kind=kind,lower=[list(n) for n in lo],upper=[list(n) for n in hi],finite_faces_complete=bool(good)))
        if good:parents[root(hi[0])]=root(lo[0])
        else:valid=False
    nodes=[]
    for endpoint in endpoints:
        face=pya.Region()
        for f in endpoint['faces']:face+=output._region(f,.001)
        found=support(face,'metal1_con');nodes.append(found);valid=valid and len(found)==1
    mask={rule['lower']['masks']['metal1_drw']:'metal1_con',rule['wire']['source_masks']['metal2_drw']:'metal2_con',rule['bridge']['source_masks']['metal3_drw']:'metal3_con'}
    conductors=[]
    for shape in installed+[chain['metal2_access']['upper']['shape'],chain['upper']['shape']]:
        if shape['layer_id'] not in mask:continue
        found=support(output._region(shape,.001),mask[shape['layer_id']]);conductors.append(dict(id=shape['id'],islands=found));valid=valid and len(found)==1
    endpoint_roots={root(n[0]) for n in nodes if len(n)==1}
    return dict(complete=bool(valid),endpoints_same_island=bool(valid and root(nodes[0][0])==root(nodes[1][0])),
        wire_faces_attached=bool(valid and all(root(c['islands'][0]) in endpoint_roots for c in conductors)),
        endpoints=[[list(n) for n in found] for found in nodes],cut_faces=records,
        conductor_faces=[dict(id=c['id'],islands=[list(n) for n in c['islands']]) for c in conductors],
        scope='Finite saved M1/M2/M3 and exact declared cuts only; no semiconductor or net-name graph edges')


def plan_metal3_access(endpoints,shapes,regions,*,rule,bounds,control=None):
    """V5 source-only geometry plan; old masks/ports/phase cuts remain intact."""
    import pya
    from heapq import nsmallest
    from .amplifier_two_stage_routes import _finite_access_centers
    if control is not None and (type(control) is not str or control not in METAL3_CONTROLS):raise ValueError('Only new driver Via1/Via2 or new wire controls admitted')
    groups,allowed,support=_selected(endpoints,shapes,regions,rule['lower'])
    chain=existing_phase_metal3_access(endpoints[1],groups[1],shapes,regions,rule=rule)
    base=dict(version=METAL3_VERSION,scope=METAL3_SCOPE,control=control,selected_source_shape_ids=sorted(allowed),source_support=support,existing_phase_chain=chain)
    if chain['status']!='supported':return dict(base,status='blocked',reason=chain['reason'])
    br=rule['bridge'];wire=rule['wire'];base_regions=[(s,output._region(s,.001)) for s in shapes]
    own={s['id'] for s,r in base_regions if s['id'] in allowed and not (r&groups[0]).is_empty()}
    drivers,search=_landing_candidates(groups[0],endpoints[0],shapes,own,rule=rule,bounds=bounds)
    upper=output._region(chain['upper']['shape'],.001)
    excluded={chain['upper']['shape']['id']}|{c['shape']['id'] for c in chain['source_via2']}
    foreign=_metal3_foreign(base_regions,rule,excluded)
    phase,reason=_finite_access_centers(upper,foreign,anchor=endpoints[0]['anchor_um'],dbu=.001,width_um=br['wire_width_um'],grid_um=br['grid_um'],bounds=bounds)
    half=layout._units(br['wire_width_um']/2,.001);accepted=[]
    for p in phase:
        x,y=[layout._units(v,.001) for v in p]
        if _escape_screen((upper+pya.Region(pya.Box(x-half,y-half,x+half,y+half))).merged(),wire):accepted.append(p)
    stacks=[];rejected=[]
    for driver in drivers:
        pad=polygons._r(polygons._square(driver['center_um'],br['pad_width_um'],.001),.001)
        cut=polygons._r(polygons._square(driver['center_um'],br['via_width_um'],.001),.001)
        lower=polygons._r(driver['metal2'],.001)
        errors=[]
        if not (cut.sized(layout._units(br['enclosure_um'],.001))-lower).is_empty():errors.append(dict(code='NEW_DRIVER_VIA2_LOWER_ENCLOSURE'))
        if not (pad&foreign).is_empty():errors.append(dict(code='NEW_DRIVER_METAL3_PAD_FOREIGN'))
        for s,r in base_regions:
            if s['layer_id']==br['source_masks']['via2_drw'] and not (cut.sized(layout._units(br['via_clearance_um'],.001))&r).is_empty():errors.append(dict(code='NEW_DRIVER_VIA2_SPACING',object_id=s['id']))
        if errors:
            if len(rejected)<32:rejected.append(dict(center_um=driver['center_um'],diagnostics=errors))
        else:stacks.append(driver)
    base['landing_search']=[dict(search,metal3_stack_count=len(stacks),stack_rejections=rejected),dict(endpoint_id=endpoints[1]['id'],candidate_centers=len(phase),accepted_count=len(accepted),candidate_reason=reason,existing_upper_shape_id=chain['upper']['shape']['id'])]
    if not stacks or not accepted:return dict(base,status='blocked',reason='NO_CLEAR_DRIVER_STACK_OR_EXISTING_PHASE_METAL3_ACCESS')
    pairs=nsmallest(64,((a,b) for a in stacks for b in accepted),key=lambda pair:(sum(abs(x-y) for x,y in zip(pair[0]['center_um'],pair[1])),pair[0]['center_um'],pair[1],pair[0]['orientation']))
    attempts=[];chosen=None
    for driver,center in pairs:
        path=repair.plan_metal2_path(driver['center_um'],center,forbidden=foreign,bounds=bounds,width_um=br['wire_width_um'],dbu=.001,grid_um=br['grid_um'])
        attempt=dict(centers=[driver['center_um'],center],status=path['status'],reason=path.get('reason'),visited_nodes=path.get('visited_nodes'));attempts.append(attempt)
        if path['status']!='proposed':continue
        pad=polygons._r(polygons._square(driver['center_um'],br['pad_width_um'],.001),.001)
        cut=polygons._r(polygons._square(driver['center_um'],br['via_width_um'],.001),.001);lower=polygons._r(driver['metal2'],.001)
        added=(polygons._path_region(path['centerline_um'],br['wire_width_um'],.001)+pad).merged();whole=(added+upper).merged()
        errors=_screen_new_metal3(added,whole,cut,lower,base_regions,chain,rule=rule,bounds=bounds)
        if errors:attempt['screen_diagnostics']=errors;continue
        if [0,1] not in selector._members(whole,[pad,upper]):attempt['reason']='SOURCE_METAL3_PARTITION_FAILED';continue
        chosen=(driver,center,path,added,whole,pad,cut);break
    base['attempts']=attempts
    if chosen is None:return dict(base,status='blocked',reason='NO_CLEAR_EXISTING_PHASE_METAL3_PATH',candidate_pair_limit=64)
    driver,center,path,added,whole,pad,cut=chosen;gap=None;opened=None
    for a,b in sorted(zip(path['centerline_um'],path['centerline_um'][1:]),key=lambda ab:-sum(abs(x-y) for x,y in zip(*ab))):
        axis=0 if a[1]==b[1] else 1;grid=br['grid_um'];step=layout.conversion_factor(grid,.001)
        mid=[round((a[i]+b[i])/(2*grid))*step for i in (0,1)];size=math.ceil(br['metal_clearance_um']/(2*grid))*2*step
        lo=mid.copy();hi=mid.copy();lo[axis]-=size//2;hi[axis]+=size//2;lo[1-axis]-=half+1;hi[1-axis]+=half+1
        removed=pya.Region(pya.Box(*lo,*hi));trial=(added-removed).merged()
        if not (removed&(upper+pad)).is_empty() or [0,1] in selector._members(trial+upper,[pad,upper]) or not _escape_screen(trial+upper,wire):continue
        gap=polygons._polygons(removed,.001)[0];opened=trial;break
    if gap is None:return dict(base,status='blocked',reason='NO_SOURCE_PRESERVING_METAL3_WIRE_GAP')
    installed=[]
    for key,lid in [('metal1',rule['lower']['masks']['metal1_drw']),('via1',rule['lower']['masks']['via1_drw']),('metal2',wire['source_masks']['metal2_drw'])]:
        if key=='via1' and control=='driver_via1':continue
        installed.append(dict(id='common_bias_driver_'+key,layer_id=lid,outer_um=driver[key],holes_um=[],ownership='finite_external_return_network_unextracted'))
    if control!='driver_via2':installed.append(dict(id='common_bias_driver_via2',layer_id=br['source_masks']['via2_drw'],outer_um=polygons._square(driver['center_um'],br['via_width_um'],.001),holes_um=[],ownership='finite_external_return_network_unextracted'))
    for i,p in enumerate(polygons._polygons(opened if control=='wire_gap' else added,.001)):
        installed.append(dict(p,id=f'common_bias_metal3_wire_{i}',layer_id=br['source_masks']['metal3_drw'],ownership='finite_external_return_network_unextracted'))
    for s in installed:database.source_polygon_dbu(s['outer_um'],s['holes_um'],source_dbu_um=br['grid_um'],native_dbu_um=.001)
    # Independent geometric graph of the proposed masks; this is NOT native evidence.
    source_regions=[]
    mask_symbols={rule['lower']['masks']['metal1_drw']:'metal1_con',wire['source_masks']['metal2_drw']:'metal2_con',br['source_masks']['metal3_drw']:'metal3_con'}
    for s in shapes+installed:
        if s['layer_id'] in mask_symbols:source_regions.append(dict(native_layer_symbol=mask_symbols[s['layer_id']],polygons=[output._poly(s,.001)]))
    graph=metal3_hard_path(endpoints,installed,source_regions,rule=rule,chain=chain)
    if not graph['complete'] or not graph['wire_faces_attached'] or graph['endpoints_same_island']!=(control is None):
        return dict(base,status='blocked',reason='SOURCE_METAL3_CAUSAL_PARTITION_FAILED',source_geometry_graph=graph)
    return dict(base,status='proposed',driver_landing=driver,phase_access_center_um=center,route=path,gap=gap,installed=installed,source_geometry_graph=graph,
        preserved_existing_cut_ids=[c['shape']['id'] for c in chain['metal2_access']['source_cuts']+chain['source_via2']],
        added_cuts=1 if control in ('driver_via1','driver_via2') else 2,expected_old_net_union=[] if control else [e['native_net_id'] for e in endpoints],**_claims())


def _escape_control(control):
    if control not in ESCAPE_CONTROLS or isinstance(control,bool):
        raise ValueError('Explicit positive, one new Via1 omission, or new Metal2 gap required')
    return control


def _escape_screen(region,rule):
    """Full M2 width/notch/area and inter-piece separation, not centerlines."""
    import pya
    parts=[pya.Region(p) for p in region.merged().each()];v=rule['raw_values']
    for i,p in enumerate(parts):
        if (not p.width_check(layout._units(v['Mn_a'],.001)).is_empty()
            or not p.notch_check(layout._units(v['Mn_b'],.001)).is_empty()
            or p.area()*1e-6+1e-12<rule['minimum_area_um2']):return False
        if any(not p.separation_check(q,math.ceil(rule['wide_clearance_um']/.001-1e-9)).is_empty() for q in parts[:i]):return False
    return True


def _landing_candidates(group,endpoint,shapes,allowed,*,rule,bounds):
    """Finite original-island access; no extension based on a native net name."""
    import pya
    from .amplifier_two_stage_routes import _finite_access_centers
    lower,escape,wire=rule['lower'],rule['escape'],rule['wire'];dbu=.001
    values=escape['raw_values_um'];pad=escape['pad_width_um'];length=escape['metal2_length_um'];grid=escape['grid_um']
    if max(pad,length)>=min(values['M1_e_cr'],values['M1_f_cr'],values['Mn_e_cr'],values['Mn_f_cr']):
        raise ValueError('Escape exceeds the independently bounded short-landing rule domain')
    if pad!=math.ceil(max(values['V1_a']+2*max(values['V1_c'],values['V1_c1'],values['Mn_c'],values['M2_c1']),values['M1_a'],values['Mn_a'])/(2*grid)-1e-9)*2*grid:
        raise ValueError('Exact source Via1 pad dimensions required')
    shape_regions=[(s,output._region(s,dbu)) for s in shapes];foreign=pya.Region()
    for shape,r in shape_regions:
        if shape['id'] not in allowed and shape['layer_id'] in (lower['masks']['metal1_drw'],lower['masks']['metal1_filler']):
            foreign+=r.sized(math.ceil(escape['metal1_clearance_um']/dbu-1e-9))
    centers,reason=_finite_access_centers(group,foreign.merged(),anchor=endpoint['anchor_um'],dbu=dbu,
        width_um=pad,grid_um=grid,bounds=bounds,screen_rule=lower)
    accepted=[];rejections=[]
    upper_forbidden=polygons._metal2_obstacles(shape_regions,wire_rule=wire,dbu=dbu)
    for center in centers:
        # Both orientations derive from the same source endcap and area rules.
        for orientation in (0,1):
            def rect(w,h):
                x,y=center
                return [[round(x-w/2,9),round(y-h/2,9)],[round(x+w/2,9),round(y-h/2,9)],
                    [round(x+w/2,9),round(y+h/2,9)],[round(x-w/2,9),round(y+h/2,9)]]
            candidate=dict(center_um=list(center),orientation=orientation,metal1=rect(pad,pad),
                metal2=rect(length if orientation==0 else pad,pad if orientation==0 else length),
                via1=rect(escape['cut_width_um'],escape['cut_width_um']))
            errors=repair.screen_gate_escape(candidate,shape_regions=shape_regions,source_m1=group,allowed=allowed,
                dbu=dbu,bounds=bounds,layer_ids={'metal1':lower['masks']['metal1_drw'],'metal2':wire['source_masks']['metal2_drw'],
                'via1':lower['masks']['via1_drw']},via2_id=wire['source_masks']['via2_drw'],cont_id=lower['masks']['cont_drw'],rules=escape)
            upper=polygons._r(candidate['metal2'],dbu);joined=(group+polygons._r(candidate['metal1'],dbu)).merged()
            if not (upper&upper_forbidden).is_empty():errors.append({'code':'UPPER_FOREIGN_METAL_FILLER_OR_CUT'})
            if (not joined.width_check(layout._units(values['M1_a'],dbu)).is_empty()
                or not joined.notch_check(layout._units(values['M1_b'],dbu)).is_empty()):errors.append({'code':'LOWER_UNION_WIDTH_OR_NOTCH'})
            if not errors:accepted.append(candidate)
            elif len(rejections)<32:rejections.append(dict(center_um=center,orientation=orientation,diagnostics=errors))
    return accepted,dict(endpoint_id=endpoint['id'],candidate_centers=len(centers),accepted_count=len(accepted),
        candidate_reason=reason,rejections=rejections,truncated_rejections=len(centers)*2>len(rejections)+len(accepted))


def _escape_hard_path(endpoints,installed,regions,*,rule,existing_access=None):
    """Actual saved layer islands joined only by complete, explicit new cuts.

    These narrow paths intentionally do not expand through old semiconductor
    or remote same-net material. Each cut needs complete actual lower/upper
    conductor coverage, independently of extracted net equality.
    """
    import pya
    layers={symbol:pya.Region() for symbol in ('metal1_con','metal2_con')}
    for row in regions:
        if row['native_layer_symbol'] in layers:
            for polygon in row['polygons']:
                shape=pya.Polygon([pya.Point(*p) for p in database._ring(polygon['outer_dbu'])])
                for hole in polygon['holes_dbu']:shape.insert_hole([pya.Point(*p) for p in database._ring(hole)])
                layers[row['native_layer_symbol']]+=pya.Region(shape)
    islands={k:[pya.Region(p) for p in v.merged().each()] for k,v in layers.items()}
    nodes=[(symbol,i) for symbol,rows in islands.items() for i in range(len(rows))];parent_map={n:n for n in nodes}
    def root(n):
        while parent_map[n]!=n:n=parent_map[n]
        return n
    def support(face,symbol):return [(symbol,i) for i,r in enumerate(islands[symbol]) if not face.is_empty() and (face-r).is_empty()]
    cut_rows=[];valid=True
    for shape in installed:
        if shape['layer_id']!=rule['lower']['masks']['via1_drw']:continue
        cut=output._region(shape,.001)
        margin=layout._units(max(rule['escape']['raw_values_um'][k] for k in ('V1_c1','M2_c1')),.001)
        low=support(cut.sized(margin),'metal1_con');high=support(cut.sized(margin),'metal2_con')
        good=len(low)==len(high)==1
        cut_rows.append(dict(id=shape['id'],complete_lower=low,complete_upper=high,finite_faces_complete=good))
        if good:parent_map[root(high[0])]=root(low[0])
        else:valid=False
    if existing_access is not None:
        values=rule['escape']['raw_values_um']
        for row in existing_access['source_cuts']:
            shape=row['shape'];cut=output._region(shape,.001)
            low=support(cut,'metal1_con');high=support(cut,'metal2_con');good=len(low)==len(high)==1
            if good:
                good=(_enclosed(_directional_enclosure(cut,islands['metal1_con'][low[0][1]],values['V1_c'],values['V1_c1']))
                    and _enclosed(_directional_enclosure(cut,islands['metal2_con'][high[0][1]],values['Mn_c'],values['M2_c1'])))
            cut_rows.append(dict(id=shape['id'],complete_lower=low,complete_upper=high,finite_faces_complete=bool(good),source='preserved_original_via1'))
            if good:parent_map[root(high[0])]=root(low[0])
            else:valid=False
    endpoint_nodes=[]
    for endpoint in endpoints:
        face=pya.Region()
        for shape in endpoint['faces']:face+=output._region(shape,.001)
        found=support(face,'metal1_con');endpoint_nodes.append(found)
        valid=valid and len(found)==1
    associations=[]
    masks={rule['lower']['masks']['metal1_drw']:'metal1_con',rule['wire']['source_masks']['metal2_drw']:'metal2_con'}
    conductors=installed+([existing_access['upper']['shape']] if existing_access is not None else [])
    for shape in conductors:
        if shape['layer_id'] not in masks:continue
        found=support(output._region(shape,.001),masks[shape['layer_id']]);associations.append(dict(id=shape['id'],islands=found))
        valid=valid and len(found)==1
    roots={root(row[0]) for row in endpoint_nodes if len(row)==1}
    attached=valid and all(root(row['islands'][0]) in roots for row in associations)
    same_island=valid and root(endpoint_nodes[0][0])==root(endpoint_nodes[1][0])
    return dict(complete=bool(valid),endpoints_same_island=bool(same_island),wire_faces_attached=bool(attached),
        endpoints=endpoint_nodes,cut_faces=cut_rows,conductor_faces=associations,
        scope='Saved finite M1/M2 islands plus full-face explicit new and source-proven original Via1; native net names do not create graph edges' if existing_access is not None else 'Saved finite M1/M2 islands plus full-face explicit new Via1 only; native net names do not create graph edges')


def plan_escape(endpoints,shapes,regions,*,rule,bounds,control=None):
    """Explicit v3. A blocked landing/path is retained; original shapes stay fixed."""
    import pya
    control=_escape_control(control);lower,wire=rule['lower'],rule['wire'];dbu=.001
    groups,allowed,supports=_selected(endpoints,shapes,regions,lower)
    options=[];reports=[]
    for group,endpoint in zip(groups,endpoints):
        own={s['id'] for s in shapes if s['id'] in allowed and not (output._region(s,dbu)&group).is_empty()}
        candidates,report=_landing_candidates(group,endpoint,shapes,own,rule=rule,bounds=bounds)
        options.append(candidates);reports.append(report)
    base=dict(control=control,selected_source_shape_ids=sorted(allowed),source_support=supports,landing_search=reports)
    if any(not x for x in options):return dict(base,status='blocked',reason='NO_CLEAR_SOURCE_VIA1_METAL2_LANDING')
    foreign=polygons._metal2_obstacles([(s,output._region(s,dbu)) for s in shapes],wire_rule=wire,dbu=dbu)
    # Full finite faces reserve both endpoints. No virtual landing is allowed
    # to clear an original obstacle; every candidate already passed all masks.
    from heapq import nsmallest
    ordered=nsmallest(64,((a,b) for a in options[0] for b in options[1]),
        key=lambda pair:(sum(abs(a-b) for a,b in zip(pair[0]['center_um'],pair[1]['center_um'])),pair[0]['center_um'],pair[1]['center_um'],pair[0]['orientation'],pair[1]['orientation']))
    attempts=[];chosen=None
    for a,b in ordered:
        pads=[polygons._r(v['metal2'],dbu) for v in (a,b)]
        if not pads[0].separation_check(pads[1],layout._units(wire['wide_clearance_um'],dbu)).is_empty():continue
        lower_pads=[polygons._r(v['metal1'],dbu) for v in (a,b)]
        if not (lower_pads[0]+groups[0]).separation_check(lower_pads[1]+groups[1],layout._units(lower['clearance_um'],dbu)).is_empty():continue
        cuts=[polygons._r(v['via1'],dbu) for v in (a,b)]
        if not cuts[0].separation_check(cuts[1],math.ceil(rule['escape']['via1_clearance_um']/dbu-1e-9)).is_empty():continue
        route=repair.plan_metal2_path(a['center_um'],b['center_um'],forbidden=foreign,bounds=bounds,
            width_um=wire['width_um'],dbu=dbu,grid_um=wire['grid_um'])
        attempts.append(dict(centers=[a['center_um'],b['center_um']],status=route['status'],reason=route.get('reason')))
        if route['status']!='proposed':continue
        path=polygons._path_region(route['centerline_um'],wire['width_um'],dbu).merged();whole=(path+pads[0]+pads[1]).merged()
        if not (whole&foreign).is_empty() or not _escape_screen(whole,wire):continue
        if [0,1] not in selector._members(whole,pads):continue
        if not polygons._wide_material(whole,wire_rule=wire,dbu=dbu).is_empty():continue
        chosen=(a,b,route,path,whole,pads);break
    base['attempts']=attempts
    if chosen is None:return dict(base,status='blocked',reason='NO_CLEAR_RESERVED_METAL2_PATH',candidate_pair_limit=64)
    a,b,route,path,whole,pads=chosen;cut=None;opened=None
    for start,end in sorted(zip(route['centerline_um'],route['centerline_um'][1:]),key=lambda ab:-sum(abs(x-y) for x,y in zip(*ab))):
        axis=0 if start[1]==end[1] else 1;grid=wire['grid_um'];step=layout.conversion_factor(grid,dbu)
        mid=[round((start[i]+end[i])/(2*grid))*step for i in (0,1)]
        width=layout._units(wire['width_um']/2,dbu);gap=math.ceil(wire['wide_clearance_um']/(2*grid))*2*step
        lo=mid.copy();hi=mid.copy();lo[axis]-=gap//2;hi[axis]+=gap//2;lo[1-axis]-=width+1;hi[1-axis]+=width+1
        candidate=pya.Region(pya.Box(*lo,*hi));trial=(whole-candidate).merged()
        if not (candidate&(pads[0]+pads[1])).is_empty() or [0,1] in selector._members(trial,pads) or not _escape_screen(trial,wire):continue
        cut=polygons._polygons(candidate,dbu)[0];opened=trial;break
    if cut is None:return dict(base,status='blocked',reason='NO_SOURCE_PRESERVING_METAL2_GAP')
    installed=[]
    for index,proposal in enumerate((a,b)):
        for key,lid in [('metal1',lower['masks']['metal1_drw']),('via1',lower['masks']['via1_drw'])]:
            if key=='via1' and control==('driver_via1' if index==0 else 'phase_via1'):continue
            installed.append(dict(id=f'common_bias_access_{index}_{key}',layer_id=lid,outer_um=proposal[key],holes_um=[],ownership='finite_external_return_network_unextracted'))
    for i,p in enumerate(polygons._polygons(opened if control=='wire_gap' else whole,dbu)):
        installed.append(dict(p,id=f'common_bias_m2_{i}',layer_id=wire['source_masks']['metal2_drw'],ownership='finite_external_return_network_unextracted'))
    for shape in installed:database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=wire['grid_um'],native_dbu_um=dbu)
    return dict(base,status='proposed',landings=[a,b],route=route,gap=cut,installed=installed,
        added_cuts=1 if control in ('driver_via1','phase_via1') else 2,
        expected_old_net_union=[] if control else [e['native_net_id'] for e in endpoints])


def assess_escape(record,original,saved,regions,*,unavailable=()):
    return _assess_upper_access(record,original,saved,regions,unavailable=unavailable,existing_phase=False)


def assess_existing_access(record,original,saved,regions,*,unavailable=()):
    return _assess_upper_access(record,original,saved,regions,unavailable=unavailable,existing_phase=True)


def _metal3_control(control):
    if control is not None and (type(control) is not str or control not in METAL3_CONTROLS):raise ValueError('Exact new driver Via1/Via2 or wire control required')
    return control


def _upper_policy(existing_phase,metal3=False):
    if type(existing_phase) is not bool or type(metal3) is not bool or (metal3 and not existing_phase):raise ValueError('Explicit rooted upper-access policy required')
    if metal3:return METAL3_VERSION,METAL3_SCOPE,METAL3_CELL,metal3_access_rules,plan_metal3_access,_metal3_control
    return (EXISTING_VERSION,EXISTING_SCOPE,EXISTING_CELL,existing_access_rules,plan_existing_access,_escape_control) if existing_phase else (ESCAPE_VERSION,ESCAPE_SCOPE,ESCAPE_CELL,escape_rules,plan_escape,_escape_control)


def assess_metal3_access(record,original,saved,regions,*,unavailable=()):
    """Exact saved three-layer path; no circuit/body/RF qualification."""
    return _assess_upper_access(record,original,saved,regions,unavailable=unavailable,existing_phase=True,metal3=True)


def _assess_upper_access(record,original,saved,regions,*,unavailable,existing_phase,metal3=False):
    version,scope,_,_,_,validate_control=_upper_policy(existing_phase,metal3)
    control=validate_control(record['control']);nets=[e['native_net_id'] for e in record['endpoints']]
    if existing_phase and not metal3 and control not in EXISTING_CONTROLS:raise ValueError('V4 cannot omit an original phase cut')
    if (record.get('version')!=version or record.get('scope')!=scope or record.get('status')!='generated_finite_return_unlowered'
        or record['plan']['control']!=control or any(not same(record.get(k),v) for k,v in _claims().items())):
        raise ValueError('Exact explicit v3 unlowered source required')
    if [e['id'] for e in record['endpoints']]!=list(ENDPOINTS) or len(set(nets))!=2 or saved['dbu_um']!=.001 or original['saved_inventory']['dbu_um']!=.001:
        raise ValueError('Exact original endpoint identities and grids required')
    _common_domain(original['saved_inventory'],nets[0]);new_body=legacy._phase_body_nets(saved)
    mapping=parent._map_conductors(original['native_regions'],regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    issues=[];accepted=[]
    for diagnostic in mapping['diagnostics']:
        if control is None and diagnostic['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and set(diagnostic['source_nets'])==set(nets):accepted.append(diagnostic)
        else:issues.append(diagnostic)
    primitives=parent._primitive_correspondence({'source':{'devices':original['saved_inventory']['devices'],'net_map':mapping['net_map']}},saved)
    issues+=deepcopy(primitives['diagnostics'])+output._body_partition(primitives,mapping['net_map'])
    current=[mapping['net_map'].get(n) for n in nets];relation=parent._relation(*current)
    if relation!=('SAME_SAVED_NATIVE_NET' if control is None else 'DISTINCT_SAVED_NATIVE_NETS'):issues.append({'code':'FROZEN_NATIVE_ENDPOINT_RELATION_FAILED'})
    if new_body!={mapping['net_map'].get(nets[0])}:issues.append({'code':'COMMON_DC_BODY_RELATION_CHANGED'})
    masks={record['rules']['lower']['masks']['metal1_drw']:'metal1_con',record['rules']['wire']['source_masks']['metal2_drw']:'metal2_con'}
    if metal3:masks[record['rules']['bridge']['source_masks']['metal3_drw']]='metal3_con'
    supports=[]
    chain=record['plan']['existing_phase_chain'] if metal3 else None
    existing=chain['metal2_access'] if metal3 else record['plan']['existing_phase_access'] if existing_phase else None
    if existing is not None and (existing['status']!='supported' or existing['endpoint_id']!=ENDPOINTS[1] or existing['native_net_id']!=nets[1] or not existing['source_cuts']):raise ValueError('Exact source-rooted existing access required')
    old_upper=[existing['upper']['shape']] if existing is not None else []
    if metal3:
        if chain['status']!='supported' or chain['endpoint_id']!=ENDPOINTS[1] or chain['native_net_id']!=nets[1] or not chain['source_via2']:raise ValueError('Exact source-rooted Via2/M3 chain required')
        old_upper.append(chain['upper']['shape'])
    for shape in [f for endpoint in record['endpoints'] for f in endpoint['faces']]+record['plan']['installed']+old_upper:
        if shape['layer_id'] not in masks:continue
        found=access.full_polygon_support(output._poly(shape,.001),regions,symbol=masks[shape['layer_id']]);supports.append(dict(id=shape['id'],symbol=masks[shape['layer_id']],support=found))
        if found['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(found['net_ids'])!=1 or found['net_ids'][0] not in current:issues.append({'code':'FINITE_RETURN_SEMANTIC_CONDUCTOR_SUPPORT_FAILED','id':shape['id']})
    hard=metal3_hard_path(record['endpoints'],record['plan']['installed'],regions,rule=record['rules'],chain=chain) if metal3 else _escape_hard_path(record['endpoints'],record['plan']['installed'],regions,rule=record['rules'],existing_access=existing)
    if not hard['complete'] or not hard['wire_faces_attached'] or hard['endpoints_same_island']!=(control is None):issues.append({'code':'FINITE_RETURN_HARD_METAL_PARTITION_FAILED'})
    if unavailable:issues.append({'code':'NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'})
    return dict(schema='metahz.rfic-driver-common-bias-existing-phase-metal3-assessment/1' if metal3 else 'metahz.rfic-driver-common-bias-existing-phase-access-assessment/1' if existing_phase else 'metahz.rfic-driver-common-bias-via1-metal2-assessment/1',source_route_version=version,control=control,
        device_count=len(saved['devices']),original_conductor_support=mapping,accepted_declared_union=accepted,
        primitive_correspondence=primitives,native_endpoint_relation=relation,hard_metal_path=hard,semantic_conductor_support=supports,
        expected_topology_observed=not issues,diagnostics=issues,scope=scope,**_claims())


def _escape_generate(ctx,out,pdk_source,artifact_id,control,*,existing_phase=False,metal3=False):
    import pya
    version,scope,cell_name,rule_builder,planner,validate_control=_upper_policy(existing_phase,metal3)
    identifier(artifact_id,'finite upper return artifact');control=validate_control(control)
    kl,top,shapes,endpoints,_,bounds=_geometry(ctx,pdk_source);rule=rule_builder(pdk_source)
    old=_intent((ctx.source/'intended-parent.cir').read_bytes())
    proposal=planner(endpoints,shapes,ctx.original['native_regions'],rule=rule,bounds=bounds,control=control)
    record=dict(schema=SCHEMA,version=version,artifact_id=artifact_id,source_binding=deepcopy(ctx.record['source_binding']),
        source_root=str(ctx.source),source_cases=deepcopy(ctx.rows),source_readback=str(ctx.readback),source_rule_result=str(ctx.rules_path),
        baseline_request_binding=deepcopy(ctx.original['request_binding']),top_cell=top.name,dbu_um=.001,scope=scope,
        source_circuit_retained='source-intended-parent.cir',endpoints=endpoints,rules=rule,bounds_um=bounds,plan=proposal,control=control,
        status='blocked',native_extraction='not_run',process_rules='not_run',**_claims())
    ctx.check();out.mkdir(parents=True,exist_ok=False);(out/'source-intended-parent.cir').write_bytes(old)
    if proposal['status']=='proposed':
        cell=kl.create_cell(cell_name)
        for shape in proposal['installed']:
            _,layer,datatype=shape['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(output._region(shape,.001))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));kl.write(str(out/'parent.gds'))
        before=pya.Layout();before.read(str(ctx.source/'parent.gds'));after=pya.Layout();after.read(str(out/'parent.gds'))
        selector._preserved(before,after,top.name,proposal['installed'],owned_cell=cell_name)
        (out/'intended-parent.cir').write_bytes(old);(out/'project.json').write_bytes((ctx.source/'project.json').read_bytes());record['status']='generated_finite_return_unlowered'
    ctx.check();yaml_io.write_yaml(out/'common-bias-return.yaml',record,max_bytes=layout.LIMIT);return record


def _escape_record(root,*,existing_phase=False,metal3=False):
    version,scope,_,_,_,validate_control=_upper_policy(existing_phase,metal3)
    record=parent._yaml(Path(root)/'common-bias-return.yaml');identifier(record['artifact_id'],'finite upper return artifact');validate_control(record['control'])
    if existing_phase and not metal3 and record['control'] not in EXISTING_CONTROLS:raise ValueError('V4 cannot omit original phase cuts')
    if (record.get('schema')!=SCHEMA or record.get('version')!=version or record.get('scope')!=scope
        or record.get('status')!='generated_finite_return_unlowered' or record.get('source_circuit_retained')!='source-intended-parent.cir'
        or record.get('native_extraction')!='not_run' or record.get('process_rules')!='not_run'
        or any(not same(record.get(k),v) for k,v in _claims().items())):raise ValueError('Exact distinct v3 source contract required')
    return record


def _escape_verify(root,ctx,pdk_source,*,existing_phase=False,metal3=False):
    import pya
    _,_,cell_name,rule_builder,planner,_=_upper_policy(existing_phase,metal3)
    root=output._Inputs.plain(root);ctx.batch.inputs.tree(root);ctx.check();record=_escape_record(root,existing_phase=existing_phase,metal3=metal3)
    if (output._Inputs.plain(record['source_root'])!=ctx.source or not same(record['source_cases'],ctx.rows)
        or output._Inputs.plain(record['source_readback'])!=ctx.readback or output._Inputs.plain(record['source_rule_result'])!=ctx.rules_path):raise ValueError('Exact admitted source changed')
    kl,top,shapes,endpoints,_,bounds=_geometry(ctx,pdk_source);rule=rule_builder(pdk_source)
    proposal=planner(endpoints,shapes,ctx.original['native_regions'],rule=rule,bounds=bounds,control=record['control'])
    expected=dict(source_binding=ctx.record['source_binding'],baseline_request_binding=ctx.original['request_binding'],top_cell=top.name,
        dbu_um=.001,endpoints=endpoints,rules=rule,bounds_um=bounds,plan=proposal)
    if proposal['status']!='proposed' or any(not same(record[k],v) for k,v in expected.items()):raise ValueError('Exact v3 finite source plan changed')
    current=pya.Layout();current.read(str(root/'parent.gds'))
    if current.dbu!=.001:raise ValueError('Source grid changed')
    selector._preserved(kl,current,top.name,proposal['installed'],owned_cell=cell_name)
    old=_intent((ctx.source/'intended-parent.cir').read_bytes())
    if any((root/name).read_bytes()!=old for name in ('source-intended-parent.cir','intended-parent.cir')) or (root/'project.json').read_bytes()!=(ctx.source/'project.json').read_bytes():raise ValueError('Original circuit, eight ports or project changed')
    ctx.check();return record


def _escape_rows(cases,*,new,existing_phase=False,metal3=False):
    *_,validate_control=_upper_policy(existing_phase,metal3)
    names=('positive','driver_via1','driver_via2','wire_gap') if metal3 else ('positive','driver_via1','wire_gap') if existing_phase else ('positive','driver_via1','phase_via1','wire_gap')
    controls=METAL3_CONTROLS if metal3 else EXISTING_CONTROLS if existing_phase else ESCAPE_CONTROLS
    if not isinstance(cases,list) or len(cases)!=len(names):raise ValueError('Complete positive and exact causal controls required')
    rows=[];paths=[];artifacts=set()
    for row,name,control in zip(cases,names,controls):
        if set(row)!={'name','control','source','native','artifact_id'} or row['name']!=name or row['control']!=control:raise ValueError('Exact ordered independent v3 controls required')
        validate_control(row['control']);identifier(row['artifact_id'],'finite upper return artifact')
        if row['artifact_id'] in artifacts:raise ValueError('Distinct v3 artifact identities required')
        artifacts.add(row['artifact_id']);result=deepcopy(row)
        for key in ('source','native'):
            path=output._output_path(row[key]) if new else output._Inputs.plain(row[key])
            if new and path.exists():raise FileExistsError('Existing candidate/native directory is immutable')
            if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):raise ValueError('Disjoint source/native case namespaces required')
            paths.append(path);result[key]=str(path)
        rows.append(result)
    return rows


def prepare_escape_cases(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled=None):
    return _prepare_upper_cases(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,
        profile=profile,route_cases=route_cases,receipt_path=receipt_path,cancelled=cancelled,existing_phase=False)


def prepare_existing_access_cases(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled=None):
    return _prepare_upper_cases(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,
        profile=profile,route_cases=route_cases,receipt_path=receipt_path,cancelled=cancelled,existing_phase=True)


def prepare_metal3_access_cases(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled=None):
    """Fresh four-case v5 preparation; full source22 admission remains required."""
    return _prepare_upper_cases(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,
        profile=profile,route_cases=route_cases,receipt_path=receipt_path,cancelled=cancelled,existing_phase=True,metal3=True)


def _prepare_upper_cases(source,*,cases,readback,selected_rule_result,pdk_source,profile,route_cases,receipt_path,cancelled,existing_phase,metal3=False):
    rows=_escape_rows(route_cases,new=True,existing_phase=existing_phase,metal3=metal3);receipt=output._output_path(receipt_path)
    operation='prepare_common_bias_existing_phase_metal3' if metal3 else 'prepare_common_bias_existing_phase_access' if existing_phase else 'prepare_common_bias_via1_metal2'
    if receipt.exists():raise FileExistsError('Finite M2 return receipt is immutable')
    paths=[Path(row[key]) for row in rows for key in ('source','native')]
    if any(receipt==p or receipt.is_relative_to(p) or p.is_relative_to(receipt) for p in paths):raise ValueError('Receipt must be outside case directories')
    ctx=legacy._Context(source,cases=cases,readback=readback,selected_rule_result=selected_rule_result,pdk_source=pdk_source,outputs=[receipt,*paths],cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Original complete profile required')
    done=[];seen={key:set() for key in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            ctx.check();root=Path(row['source']);record=_escape_generate(ctx,root,pdk_source,row['artifact_id'],row['control'],existing_phase=existing_phase,metal3=metal3);ctx.batch.inputs.tree(root);ctx.check()
            if record['status']!='generated_finite_return_unlowered':raise ValueError('V3 source plan blocked; exact original and proposed evidence retained')
            record=_escape_verify(root,ctx,pdk_source,existing_phase=existing_phase,metal3=metal3)
            request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=record['top_cell'],profile=ctx.profile,destination=row['native'],
                source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='ch_00',required_families=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos'],context=_native_context(record))
            prepared=extraction_backend.prepare(request,row['native'],profile=ctx.profile);ctx.batch.inputs.native(row['native']);ctx.check()
            if not same(ctx.batch.inputs.read(Path(row['native'])/'extraction-plan.yaml'),prepared):raise ValueError('Frozen v3 plan changed')
            output._request_identity(request,seen);done.append(row)
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(receipt,operation,done,error,inputs=ctx.batch.inputs);raise error
    output._batch_receipt(receipt,operation,done,inputs=ctx.batch.inputs);return done


def inspect_escape_cases(route_cases,*,pdk_source,destination,selected_rule_result,cancelled=None):
    """Explicit v3 reader; intentionally no legacy projection/portable admission."""
    return _inspect_upper_cases(route_cases,pdk_source=pdk_source,destination=destination,selected_rule_result=selected_rule_result,cancelled=cancelled,existing_phase=False)


def inspect_existing_access_cases(route_cases,*,pdk_source,destination,selected_rule_result,cancelled=None):
    """Explicit v4 reader; intentionally no legacy projection/portable admission."""
    return _inspect_upper_cases(route_cases,pdk_source=pdk_source,destination=destination,selected_rule_result=selected_rule_result,cancelled=cancelled,existing_phase=True)


def inspect_metal3_access_cases(route_cases,*,pdk_source,destination,selected_rule_result,cancelled=None):
    """Actual v5 saved readback; no legacy portable/body/RF promotion."""
    return _inspect_upper_cases(route_cases,pdk_source=pdk_source,destination=destination,selected_rule_result=selected_rule_result,cancelled=cancelled,existing_phase=True,metal3=True)


def _inspect_upper_cases(route_cases,*,pdk_source,destination,selected_rule_result,cancelled,existing_phase,metal3=False):
    rows=_escape_rows(route_cases,new=False,existing_phase=existing_phase,metal3=metal3);out=output._output_path(destination)
    operation='inspect_common_bias_existing_phase_metal3' if metal3 else 'inspect_common_bias_existing_phase_access' if existing_phase else 'inspect_common_bias_via1_metal2'
    if out.exists():raise FileExistsError('Finite M2 readback is immutable')
    first=_escape_record(rows[0]['source'],existing_phase=existing_phase,metal3=metal3)
    ctx=legacy._Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=[out],cancelled=cancelled)
    for row in rows:ctx.batch.inputs.tree(row['source']);ctx.batch.inputs.native(row['native'])
    ctx.batch.inputs.rules(selected_rule_result);output._safe_outputs(ctx.batch.inputs,[out]);ctx.check();out.mkdir(parents=True,exist_ok=False)
    done=[];seen={key:set() for key in ('request_id','attempt_id','nonce')}
    try:
        for row in rows:
            record=_escape_verify(row['source'],ctx,pdk_source,existing_phase=existing_phase,metal3=metal3)
            if record['artifact_id']!=row['artifact_id'] or record['control']!=row['control']:raise ValueError('V3 case identity changed')
            native=Path(row['native']);output._request_identity(ctx.batch.inputs.read(native/'request.yaml'),seen)
            report=_inspect(native,Path(row['source']),record,ctx);summary=deepcopy(report['assessment'])
            if row['control'] is None:
                summary['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=Path(row['source'])/'parent.gds',top_cell=record['top_cell'],
                    source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
            observation=out/(row['name']+'-native-observation.json');assessment=out/(row['name']+'-summary.yaml')
            observation.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');yaml_io.write_yaml(assessment,summary,max_bytes=layout.LIMIT)
            ctx.batch.inputs.add(observation);ctx.batch.inputs.add(assessment);ctx.check();done.append(dict(name=row['name'],request_binding=report['request_binding'],assessment=summary))
            if summary['expected_topology_observed'] is not True:raise ValueError('Actual v3 assertion failed; evidence retained')
        ctx.check()
    except Exception as error:
        try:ctx.batch.inputs.current()
        except Exception as changed:
            if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
            else:error=changed
        output._batch_receipt(out/'batch-receipt.yaml',operation,done,error,inputs=ctx.batch.inputs);raise error
    answer=dict(version=METAL3_VERSION if metal3 else EXISTING_VERSION if existing_phase else ESCAPE_VERSION,cases=done,**_claims());yaml_io.write_yaml(out/'summary.yaml',answer,max_bytes=layout.LIMIT)
    output._batch_receipt(out/'batch-receipt.yaml',operation,done,inputs=ctx.batch.inputs);return answer
