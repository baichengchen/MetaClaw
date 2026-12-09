"""Finite Metal2 emitter access, distinct from emitter/substrate impedance.

No source pin is snapped, no metal is called ground, and no extracted R/L is
invented. A new external landing remains an unextracted emitter reference face.
"""
from copy import deepcopy
from pathlib import Path
import math
import json
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier,same
from . import amplifier_two_stage_routes as base,process_repair,process_routing

SCHEMA='metahz.rfic-two-ce-emitter-access/1'
VERSION='source-finite-emitter-metal2-20261005-v1'
PAIR_SCHEMA='metahz.rfic-two-ce-emitter-access-pair/1'
PAIR_VERSION='source-finite-both-emitters-metal2-20261005-v1'
CELL='two_ce_emitter_metal2_access'
OWNERSHIP='new external Metal2 requires coupled access extraction; no .2ohm/2pH equivalence assigned'
REPORT_KEYS={'schema','version','artifact_id','source_artifact_id','source_binding','source_request_binding','source_root',
    'source_readback_root','input_gds','prior_base_route','pdk_source','plan','status','physical_qualified','rf_qualified','adopted',
    'unimplemented_fixture_leaves','unresolved_body_terminals','circuit_ownership','parent_transform','canonical_parent_fit','external_return_connected'}


def endpoint(record,stage):
    if type(stage) is not int or stage not in (1,2):raise ValueError('Exact existing PA stage required')
    identity=f'pa_ch_00.XS{stage}_npn13G3.E'
    rows=[p for p in record['terminals'] if p['id']==identity]
    if len(rows)!=1:raise ValueError('One actual finite HBT emitter required')
    pin=rows[0]
    if (pin['terminal']!='E' or pin['layer']!='Metal2' or pin['gds_layer']!=10
        or pin['circuit_binding']['pin']!='e' or pin['circuit_binding']['net']!=f'S{stage}_EMITTER'):
        raise ValueError('Exact source emitter/model terminal correspondence required')
    return pin


def plan(scene,record,stack,*,rule,stage=1,extension_um=3.,conductor_open=False):
    import pya
    if type(conductor_open) is not bool:raise ValueError('Explicit independent metal-gap control required')
    pin=endpoint(record,stage);dbu=scene['source']['precision_m']*1e6
    if type(extension_um) not in (int,float) or not math.isfinite(extension_um) or extension_um<=0 or abs(extension_um/dbu-round(extension_um/dbu))>1e-6:
        raise ValueError('Positive exact-grid design extension required')
    shape_regions=[(s,base._region(s,dbu)) for s in scene['flattened_shapes']]
    if len({s['id'] for s,r in shape_regions})!=len(shape_regions):raise ValueError('Unique physical object IDs required')
    audit=base._audit(scene,record,stack);contacts={p['id']:p for p in audit['terminal_contacts']}
    current=contacts[pin['id']]
    if current['contact_status']!='resolved':raise ValueError('Whole finite emitter pin support required')
    group=current['conductive_group_id']
    if {p['id'] for p in audit['terminal_contacts'] if p.get('conductive_group_id')==group}!={pin['id']}:
        raise ValueError('Emitter source island contains another declared terminal')
    allowed={i for island in audit['conductive_islands'] if island['conductive_group_id']==group for i in island['source_shape_ids']}
    island_groups={r['id']:r['conductive_group_id'] for r in audit['conductive_islands']}
    vias={v['id'] for v in audit['via_continuity'] if v['conductive_union_admitted'] and v['contacts']
        and all(island_groups[c['island_id']]==group for c in v['contacts'])}
    foreign=process_repair.metal2_route_obstacles(shape_regions,allowed_shape_ids=allowed,allowed_via_ids=vias,rules=rule,dbu=dbu)
    source=pya.Region()
    for s,r in shape_regions:
        if s['id'] in allowed and s['layer_id']==rule['source_masks']['metal2_drw']:source+=r
    source=source.merged();face=pya.Region(process_routing._polygon(pin['polygon_um'],[],dbu));box=face.bbox()
    if face.count()!=1 or face.area()!=box.area() or not (face-source).is_empty():raise ValueError('Exact rectangular source emitter face required')
    width=round(rule['width_um']/dbu);half=width//2;extension=round(extension_um/dbu)
    gap=math.ceil(rule['wide_clearance_um']/dbu-1e-8)
    if width<2 or width!=2*half or extension<=gap+4*width:raise ValueError('Extension too short for independent finite gap and landing')
    extent=record['reservation_size_dbu'];bounds=pya.Region(pya.Box(0,0,*extent))
    if abs(dbu-rule['grid_um'])>1e-12:raise ValueError('Exact shared source/grid required')
    # Coordinates are constructed on the source grid INSIDE the original face;
    # the original (possibly half-grid) centroid is never changed or reused as
    # a snapped terminal. Edge choices are a finite source-derived catalogue.
    ys=sorted({box.bottom+half,box.top-half,(box.bottom+box.top)//2})
    xs=sorted({box.left+half,box.right-half,(box.left+box.right)//2})
    candidates=[]
    for y in ys:
        if not box.bottom+half<=y<=box.top-half:continue
        candidates.extend([('left',pya.Box(box.left-extension,y-half,box.left+width,y+half),pya.Box(box.left-extension,y-half,box.left-extension+width,y+half)),
            ('right',pya.Box(box.right-width,y-half,box.right+extension,y+half),pya.Box(box.right+extension-width,y-half,box.right+extension,y+half))])
    for x in xs:
        if not box.left+half<=x<=box.right-half:continue
        candidates.extend([('down',pya.Box(x-half,box.bottom-extension,x+half,box.bottom+width),pya.Box(x-half,box.bottom-extension,x+half,box.bottom-extension+width)),
            ('up',pya.Box(x-half,box.top-width,x+half,box.top+extension),pya.Box(x-half,box.top+extension-width,x+half,box.top+extension))])
    failures=[];chosen=None
    for direction,wire_box,pad in candidates:
        wire=pya.Region(wire_box);landing=pya.Region(pad);whole=(source+wire).merged()
        problems=[]
        if not (wire-bounds).is_empty():problems.append('OUTSIDE_RESERVATION')
        if not (wire&foreign).is_empty():problems.append('FOREIGN_METAL_OR_CUT')
        if not (landing&source).is_empty():problems.append('LANDING_NOT_EXTERNAL_TO_ORIGINAL_EMITTER')
        if whole.count()!=1:problems.append('NO_FINITE_SOURCE_CONNECTION')
        if not whole.width_check(round(rule['raw_values']['Mn_a']/dbu)).is_empty() or not whole.notch_check(round(rule['raw_values']['Mn_b']/dbu)).is_empty():problems.append('SOURCE_ENDPOINT_WIDTH_OR_NOTCH')
        if wire.area()*dbu**2<rule['minimum_area_um2']:problems.append('METAL_AREA')
        if problems:failures.append(dict(direction=direction,wire=base._polygons(wire,dbu),codes=problems));continue
        cut=None
        if conductor_open:
            if direction in ('left','right'):
                low,high=(wire_box.left+width,box.left) if direction=='left' else (box.right,wire_box.right-width)
                midpoint=(low+high)//2;cut=pya.Region(pya.Box(midpoint-gap//2,wire_box.bottom-1,midpoint-gap//2+gap,wire_box.top+1))
            else:
                low,high=(wire_box.bottom+width,box.bottom) if direction=='down' else (box.top,wire_box.top-width)
                midpoint=(low+high)//2;cut=pya.Region(pya.Box(wire_box.left-1,midpoint-gap//2,wire_box.right+1,midpoint-gap//2+gap))
            split=(wire-cut).merged()
            if not (cut&(source+landing)).is_empty() or split.count()!=2 or (split+source).merged().count()!=2:
                failures.append(dict(direction=direction,codes=['NONDISCRIMINATING_GAP']));continue
            if any(p.area()*dbu**2<rule['minimum_area_um2'] for p in split.each()) or not split.width_check(width).is_empty() or not split.space_check(gap).is_empty():
                failures.append(dict(direction=direction,codes=['GAP_WIDTH_SPACING_OR_AREA']));continue
            wire=split
        chosen=(direction,wire,landing,cut);break
    result=dict(schema=SCHEMA,version=VERSION,stage=stage,conductor_open=conductor_open,extension_um=extension_um,rule=deepcopy(rule),
        source_terminal=deepcopy(pin),status='blocked',rejected_candidates=failures,new_polygons=[],landing=None,
        original_anchor_unchanged=deepcopy(pin['anchor_um']),external_return_connected=False,body_access_qualified=False,
        extracted_resistance_ohm=None,extracted_inductance_H=None,physical_qualified=False,rf_qualified=False)
    if chosen is None:return result
    direction,wire,landing,cut=chosen
    added=[dict(id=f'emitter_access.{i}',layer_id=rule['source_masks']['metal2_drw'],ownership='passive_em_pending',external_em_included=False,**p) for i,p in enumerate(base._polygons(wire,dbu))]
    port=deepcopy(pin);port.update(id=f'pa_ch_00.emitter_access_s{stage}.landing',device_id=f'pa_ch_00.emitter_access_s{stage}',terminal='external_emitter_face',
        polygon_um=base._polygons(landing,dbu)[0]['outer_um'],circuit_binding=dict(device=f'emitter_access_s{stage}',pin='external',net=f'S{stage}_EMITTER',physical_net_verified=False))
    # This is an external conductor face, not a newly invented compact pin.
    port['anchor_um']=None;port.pop('position_m',None);port.pop('position_3d_m',None)
    port['evidence']={'kind':'generated_external_metal_face','generator_version':VERSION,
        'source_terminal_id':pin['id'],'compact_device_terminal':False}
    port['is_wave_port']=False
    after=base._audit(dict(scene,flattened_shapes=scene['flattened_shapes']+added),dict(record,terminals=record['terminals']+[port]),stack)
    expected=base._groups(audit);expected[port['id']]='separate_external_landing' if conductor_open else group
    base.branch.check_partition(expected,base._groups(after),[])
    if after['unexpected_multinet_groups']!=audit['unexpected_multinet_groups']:raise ValueError('Access changed foreign circuit-net joins')
    result.update(status='screened_local_emitter_access',new_polygons=added,landing=port,direction=direction,
        control_polygon=None if cut is None else base._polygons(cut,dbu))
    return result


def plan_pair(scene,record,stack,*,rule,extension_um=3.,open_stage=None):
    """Install both independently screened faces; controls cut only one route.

    Stage2 is planned against the positive stage1 metal. A control never gets
    a newly optimized route or moving face; its gap must subtract from that
    exact positive route. The final audit checks both faces jointly.
    """
    if open_stage is not None and (type(open_stage) is not int or open_stage not in (1,2)):
        raise ValueError('One explicit emitter gap stage or positive pair required')
    positives=[];inputs=[];working=deepcopy(scene)
    result=dict(schema=PAIR_SCHEMA,version=PAIR_VERSION,open_stage=open_stage,conductor_open=open_stage is not None,
        extension_um=extension_um,parts=[],new_polygons=[],status='blocked',diagnostics=[],
        external_return_connected=False,body_access_qualified=False,extracted_resistance_ohm=None,
        extracted_inductance_H=None,physical_qualified=False,rf_qualified=False)
    def scoped(part):
        part=deepcopy(part)
        for i,row in enumerate(part['new_polygons']):row['id']=f'emitter_access.s{part["stage"]}.{i}'
        return part
    for stage in (1,2):
        inputs.append(deepcopy(working))
        part=scoped(plan(working,record,stack,rule=rule,stage=stage,extension_um=extension_um))
        if part['status']!='screened_local_emitter_access':
            result['diagnostics'].append(dict(code='EMITTER_STAGE_BLOCKED',stage=stage,plan=part));return result
        positives.append(part);working['flattened_shapes']+=deepcopy(part['new_polygons'])
    selected=deepcopy(positives)
    if open_stage is not None:
        control=scoped(plan(inputs[open_stage-1],record,stack,rule=rule,stage=open_stage,extension_um=extension_um,conductor_open=True))
        if control['status']!='screened_local_emitter_access':
            result['diagnostics'].append(dict(code='EMITTER_CONTROL_BLOCKED',stage=open_stage,plan=control));return result
        old=positives[open_stage-1];dbu=scene['source']['precision_m']*1e6
        import pya
        a=pya.Region();b=pya.Region()
        for row in old['new_polygons']:a+=base._region(row,dbu)
        for row in control['new_polygons']:b+=base._region(row,dbu)
        if not same(control['landing'],old['landing']) or control['direction']!=old['direction'] or not (b-a).is_empty() or (a-b).is_empty():
            result['diagnostics'].append(dict(code='CONTROL_CHANGED_POSITIVE_ROUTE_OR_FACE',stage=open_stage));return result
        selected[open_stage-1]=control
    polygons=[row for part in selected for row in part['new_polygons']]
    if len({r['id'] for r in polygons})!=len(polygons) or {r['id'] for r in polygons}&{r['id'] for r in scene['flattened_shapes']}:
        raise ValueError('Unique new scoped emitter objects required')
    before=base._audit(scene,record,stack)
    after=base._audit(dict(scene,flattened_shapes=scene['flattened_shapes']+polygons),
        dict(record,terminals=record['terminals']+[part['landing'] for part in selected]),stack)
    expected=base._groups(before)
    for part in selected:
        expected[part['landing']['id']]=('isolated_emitter_face',part['stage']) if part['conductor_open'] else expected[part['source_terminal']['id']]
    base.branch.check_partition(expected,base._groups(after),[])
    if after['unexpected_multinet_groups']!=before['unexpected_multinet_groups']:raise ValueError('Joint emitter accesses changed foreign circuit nets')
    result.update(status='screened_local_emitter_access',parts=selected,new_polygons=polygons)
    return result


def access_plans(record,*,positive_only=False):
    """Typed enumeration for downstream consumers, not source admission."""
    value=record['plan']
    if record.get('schema')==PAIR_SCHEMA:
        if record.get('version')!=PAIR_VERSION or value.get('schema')!=PAIR_SCHEMA or value.get('version')!=PAIR_VERSION:
            raise ValueError('Exact cumulative emitter version required')
        parts=value['parts'];control=value['open_stage']
        if control is not None and (type(control) is not int or control not in (1,2)):raise ValueError('Exact pair gap stage required')
        if len(parts)!=2 or [p['stage'] for p in parts]!=[1,2] or value['conductor_open'] is not (control is not None):raise ValueError('Complete ordered emitter pair required')
        if any(p['conductor_open'] is not (p['stage']==control) for p in parts):raise ValueError('Only declared emitter gap may differ')
    else:parts=[value]
    if any(p['status']!='screened_local_emitter_access' or not p['landing'] for p in parts):raise ValueError('Screened finite emitter plans required')
    if positive_only and any(p['conductor_open'] is not False for p in parts):raise ValueError('Only positive cumulative emitter source may be reused')
    return parts


def _require_base_pair(prior):
    if prior is None or prior.get('schema')!=base.PAIR_SCHEMA or [p['stage'] for p in base.positive_routes(prior)]!=[1,2]:
        raise ValueError('Cumulative emitters require the exact positive both-stage base-route lineage')


def build(development_root,readback_root,destination,*,pdk_source,artifact_id,stage=1,extension_um=3.,conductor_open=False,base_route_root=None):
    return _build(development_root,readback_root,destination,pdk_source=pdk_source,artifact_id=artifact_id,stage=stage,
        extension_um=extension_um,conductor_open=conductor_open,base_route_root=base_route_root,pair=False,open_stage=None)


def build_pair(development_root,readback_root,destination,*,pdk_source,artifact_id,base_route_root,extension_um=3.,open_stage=None):
    return _build(development_root,readback_root,destination,pdk_source=pdk_source,artifact_id=artifact_id,stage=1,
        extension_um=extension_um,conductor_open=False,base_route_root=base_route_root,pair=True,open_stage=open_stage)


def _build(development_root,readback_root,destination,*,pdk_source,artifact_id,stage,extension_um,conductor_open,base_route_root,pair,open_stage):
    import pya
    identifier(artifact_id,'artifact_id')
    if base_route_root is None:
        original,rows,witness=base._admit(development_root,readback_root);input_gds=Path(development_root).resolve()/'two-stage.gds';prior=None
    else:
        prior,original,rows,witness=base._verify_inputs(base_route_root);input_gds=Path(base_route_root).resolve()/'routed.gds'
        base.positive_routes(prior)
        if Path(prior['source_root']).resolve()!=Path(development_root).resolve() or Path(prior['source_readback_root']).resolve()!=Path(readback_root).resolve():raise ValueError('Exact positive previous route required')
    if pair:_require_base_pair(prior)
    if artifact_id in {r['request_binding']['geometry_artifact_id'] for r in rows.values()} or prior and artifact_id==prior['artifact_id']:raise ValueError('New emitter access identity required')
    out=base._destination(destination,witness);_,stack=base._process_inputs(pdk_source,witness);rule=process_repair.gate_metal2_rules(pdk_source)
    scene=base.source.exact._read(Path(development_root)/'scene.json')
    if prior:scene['flattened_shapes']+=deepcopy(prior['plan']['new_polygons'])
    result=plan_pair(scene,original,stack,rule=rule,extension_um=extension_um,open_stage=open_stage) if pair else plan(scene,original,stack,rule=rule,stage=stage,extension_um=extension_um,conductor_open=conductor_open)
    out.mkdir(parents=True,exist_ok=False)
    record=dict(schema=PAIR_SCHEMA if pair else SCHEMA,version=PAIR_VERSION if pair else VERSION,artifact_id=artifact_id,source_artifact_id=original['artifact_id'],source_binding=deepcopy(original['source_binding']),
        source_root=str(Path(development_root).resolve()),source_readback_root=str(Path(readback_root).resolve()),input_gds=str(input_gds),prior_base_route=prior,
        source_request_binding=deepcopy(rows['positive']['request_binding']),
        pdk_source=str(Path(pdk_source).resolve()),plan=result,status=result['status'],physical_qualified=False,rf_qualified=False,adopted=False,
        unimplemented_fixture_leaves=deepcopy(original['unimplemented_fixture_leaves']),unresolved_body_terminals=deepcopy(original['unresolved_body_terminals']),
        circuit_ownership=OWNERSHIP,
        parent_transform=None,canonical_parent_fit=False,external_return_connected=False)
    (out/'intended.sp').write_bytes((Path(development_root)/'intended.sp').read_bytes())
    if result['status']=='screened_local_emitter_access':
        layout=pya.Layout();layout.read(str(input_gds));top=layout.cell(base.source.TOP)
        cell=layout.create_cell(CELL)
        for polygon in result['new_polygons']:cell.shapes(layout.layer(10,0)).insert(process_routing._polygon(polygon['outer_um'],polygon['holes_um'],layout.dbu))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));layout.write(str(out/'emitter-access.gds'))
        _verify_gds(input_gds,out/'emitter-access.gds',record)
    yaml_io.write_yaml(out/'emitter-access.yaml',record,max_bytes=32*1024**2);witness.current();return record


def _verify_inputs(root):
    """Recompute the exact source plan and all GDS masks; no acceptance cache."""
    root=Path(root).resolve(strict=True);record=yaml_io.read_yaml(root/'emitter-access.yaml',max_bytes=32*1024**2)
    pair=record.get('schema')==PAIR_SCHEMA
    if set(record)!=REPORT_KEYS or (record['schema'],record['version']) not in ((SCHEMA,VERSION),(PAIR_SCHEMA,PAIR_VERSION)):raise ValueError('Current closed emitter access source required')
    identifier(record['artifact_id'],'artifact_id')
    prior_root=None if record['prior_base_route'] is None else Path(record['input_gds']).parent
    if prior_root is None:
        original,rows,witness=base._admit(record['source_root'],record['source_readback_root'])
        input_gds=Path(record['source_root'])/'two-stage.gds'
    else:
        prior,original,rows,witness=base._verify_inputs(prior_root)
        base.positive_routes(prior)
        if not same(prior,record['prior_base_route']):raise ValueError('Original positive base route changed')
        input_gds=prior_root/'routed.gds'
        if Path(prior['source_root']).resolve()!=Path(record['source_root']).resolve() or Path(prior['source_readback_root']).resolve()!=Path(record['source_readback_root']).resolve():raise ValueError('Original source/readback changed')
    if pair:_require_base_pair(record['prior_base_route'])
    if Path(record['input_gds']).resolve()!=input_gds.resolve() or record['source_artifact_id']!=original['artifact_id'] or not same(record['source_binding'],original['source_binding']):raise ValueError('Original emitter source binding changed')
    witness.tree(root)
    if not same(record,yaml_io.loads(witness.files[root/'emitter-access.yaml'].decode('utf-8-sig'))):raise ValueError('Emitter metadata changed during admission')
    if not same(record['source_request_binding'],rows['positive']['request_binding']) or record['artifact_id'] in {r['request_binding']['geometry_artifact_id'] for r in rows.values()}:raise ValueError('Exact original native reference/new source identity required')
    _,stack=base._process_inputs(record['pdk_source'],witness)
    rule=process_repair.gate_metal2_rules(record['pdk_source']);scene=base.source.exact._read(Path(record['source_root'])/'scene.json')
    if prior_root is not None:scene['flattened_shapes']+=deepcopy(record['prior_base_route']['plan']['new_polygons'])
    requested=record['plan']
    actual=plan_pair(scene,original,stack,rule=rule,extension_um=requested['extension_um'],open_stage=requested['open_stage']) if pair else plan(scene,original,stack,rule=rule,stage=requested['stage'],extension_um=requested['extension_um'],conductor_open=requested['conductor_open'])
    if not same(actual,requested) or record['status']!=actual['status']:raise ValueError('Emitter source plan changed')
    if (root/'intended.sp').read_bytes()!=(Path(record['source_root'])/'intended.sp').read_bytes():raise ValueError('Emitter access must preserve circuit bytes')
    if any(record[k] is not False for k in ('physical_qualified','rf_qualified','adopted','canonical_parent_fit','external_return_connected')) or record['parent_transform'] is not None or record['circuit_ownership']!=OWNERSHIP:raise ValueError('Emitter access cannot promote parent or RF qualification')
    for key in ('unimplemented_fixture_leaves','unresolved_body_terminals'):
        if not same(record[key],original[key]):raise ValueError('Original unresolved physical obligations changed')
    if actual['status']=='screened_local_emitter_access':_verify_gds(input_gds,root/'emitter-access.gds',record)
    elif (root/'emitter-access.gds').exists():raise ValueError('Blocked source plan cannot have admitted output GDS')
    witness.current();return record,original,rows,witness


def verify(root):
    return _verify_inputs(root)[0]


def _verify_gds(original_gds,current_gds,record):
    import pya
    old=pya.Layout();old.read(str(original_gds));current=pya.Layout();current.read(str(current_gds));top=old.cell(base.source.TOP)
    if current.dbu!=old.dbu or current.cell(base.source.TOP) is None or old.cell(CELL) is not None:raise ValueError('Original emitter source top/grid changed')
    prior={old.cell(i.cell_index).name:i for i in top.each_inst()};after={current.cell(i.cell_index).name:i for i in current.cell(base.source.TOP).each_inst()}
    if set(after)!=set(prior)|{CELL} or len(list(current.cell(base.source.TOP).each_inst()))!=len(prior)+1:raise ValueError('Emitter access changed source occurrence inventory')
    for name,instance in prior.items():
        if instance.cplx_trans!=after[name].cplx_trans or after[name].is_regular_array():raise ValueError('Original source placement changed')
        base.source.exact._equal(base.source.exact._observed(old,old.cell(instance.cell_index),pya.Trans()),base.source.exact._observed(current,current.cell(after[name].cell_index),pya.Trans()))
    if after[CELL].trans!=pya.Trans() or after[CELL].is_regular_array():raise ValueError('New access moved')
    added=old.create_cell(CELL)
    for polygon in record['plan']['new_polygons']:added.shapes(old.layer(10,0)).insert(process_routing._polygon(polygon['outer_um'],polygon['holes_um'],old.dbu))
    top.insert(pya.CellInstArray(added.cell_index(),pya.Trans()))
    base.source.exact._equal(base.source.exact._observed(old,top,pya.Trans()),base.source.exact._observed(current,current.cell(base.source.TOP),pya.Trans()))


def _context(record,original):
    value=base.reader.context(original)
    if record.get('schema')==PAIR_SCHEMA:
        value['local_emitter_access_pair']=dict(version=PAIR_VERSION,open_stage=record['plan']['open_stage'],
            plans=deepcopy(access_plans(record)),prior_base_route=deepcopy(record['prior_base_route']),
            scope='Two distinct finite external Metal2 emitter faces; no emitter impedance or external return')
        return value
    value['local_emitter_access']=dict(version=VERSION,stage=record['plan']['stage'],
        conductor_open=record['plan']['conductor_open'],source_terminal=deepcopy(record['plan']['source_terminal']),
        external_landing=deepcopy(record['plan']['landing']),prior_base_route=deepcopy(record['prior_base_route']),
        scope='One finite external Metal2 emitter face; no extracted RE/LE or external return')
    return value


def _oracle(record,original):
    if record.get('schema')==PAIR_SCHEMA:
        return dict(primitive_expectation=base.reader.expected(original),external_landings=[deepcopy(p['landing']) for p in access_plans(record)])
    return dict(primitive_expectation=base.reader.expected(original),external_landing=deepcopy(record['plan']['landing']))


def _baseline_profile(rows):
    return yaml_io.read_yaml(Path(rows['positive']['native_root'])/'extraction-plan.yaml',max_bytes=32*1024**2)['profile']


def prepare_native(root,destination,*,profile):
    """Freeze a source-bound native request; never launches a worker."""
    root=Path(root).resolve(strict=True);record,original,rows,witness=_verify_inputs(root)
    if record['status']!='screened_local_emitter_access':raise ValueError('Blocked emitter geometry cannot prepare native extraction')
    if not same(profile,_baseline_profile(rows)):raise ValueError('Exact original admitted native profile required')
    base._destination(destination,witness)
    request=base.extraction_request.prepare('emitter-access.gds','intended.sp',input_root=root,top_cell=base.source.TOP,
        profile=profile,destination=destination,context=_context(record,original),source_binding=record['source_binding'],
        geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
    yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',_oracle(record,original));witness.current();return request


def observe_landing(landing,regions,*,source_dbu_um,native_dbu_um):
    """Full finite named-Metal2 support only; no nearest-net or point fallback."""
    import pya
    from . import extraction_database as database
    if (landing['layer']!='Metal2' or landing['gds_layer']!=10 or landing['terminal']!='external_emitter_face'
        or landing['evidence'].get('kind')!='generated_external_metal_face'
        or landing['evidence'].get('compact_device_terminal') is not False):raise ValueError('Exact generated external emitter face required')
    polygon=database.source_polygon_dbu(landing['polygon_um'],[],source_dbu_um=source_dbu_um,native_dbu_um=native_dbu_um)
    face=base.reader._polygon_region(polygon)
    if face.is_empty():raise ValueError('Finite external emitter face required')
    by_net={};ids=set();symbol=base.reader.METALS['Metal2']
    for row in regions:
        if row['id'] in ids or row['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL' or row['dbu_um']!=native_dbu_um:
            raise ValueError('Exact unique native circuit-local polygon regions required')
        ids.add(row['id'])
        if row['native_layer_symbol']!=symbol:continue
        net=row['net_id']
        if not isinstance(net,str) or not net:raise ValueError('Actual native net identity required')
        by_net.setdefault(net,pya.Region())
        for coordinates in row['polygons']:by_net[net]+=base.reader._polygon_region(coordinates)
    nets=sorted(net for net,region in by_net.items() if (face-region).is_empty())
    return dict(full_pin_net_ids=nets,source_polygon_dbu=polygon,source_terminal=deepcopy(landing),
        association_scope='SOURCE_FINITE_EXTERNAL_EMITTER_FACE',native_symbols=[symbol],
        support_status='OBSERVED' if len(nets)==1 else 'UNKNOWN',hard_conductor_access_verified=False,
        body_access_qualified=False,physical_qualified=False)


def _primitive_partition(report):
    matches=report['assessment']['occurrence_matches'];devices=report['saved_inventory']['devices']
    by_device={d['id']:d for d in devices};by_source={r['source_occurrence_id']:r['native_device_ids'] for r in matches}
    if len(devices)!=10 or len(by_device)!=10 or len(matches)!=10 or len(by_source)!=10 or any(len(v)!=1 or v[0] not in by_device for v in by_source.values()) or len({v[0] for v in by_source.values()})!=10:
        raise ValueError('Ten distinct actual primitive correspondences required')
    inventory={};groups={}
    for source_id,matched in by_source.items():
        device=by_device[matched[0]];roles=device['terminals']
        if len({t['role'] for t in roles})!=len(roles):raise ValueError('Repeated primitive terminal role')
        inventory[source_id]=dict(family=device['family'],parameters=device['parameters'])
        for terminal in roles:groups[('primitive',source_id,terminal['role'])]=terminal['net_id']
    return inventory,groups


def assess_native(baseline,current,record):
    """Joint primitive/pin partition, including bodies and one new face.

    A source-verified prior base route permits only its declared B/pin2 union.
    The gap landing must be distinct from EVERY original terminal/primitive.
    """
    if record.get('schema')==PAIR_SCHEMA:return assess_pair_native(baseline,current,record)
    plan=record['plan'];source_id=plan['source_terminal']['id'];landing_id=plan['landing']['id'];issues=[]
    if type(plan['conductor_open']) is not bool:raise ValueError('Exact control required')
    def pins(report):
        return {('pin',key):value['full_pin_net_ids'][0] if len(value['full_pin_net_ids'])==1 else None
            for key,value in report['pin_observations'].items()}
    before_pins=pins(baseline);after_pins=pins(current)
    try:
        if baseline['assessment']['status']!='PASS' or current['assessment']['status']!='PASS':raise ValueError('Actual primitive source association unestablished')
        inventory,old=_primitive_partition(baseline);other,new=_primitive_partition(current)
        if not same(inventory,other):raise ValueError('Actual primitive parameters/families changed')
        if set(before_pins)!=set(after_pins):raise ValueError('Original finite-pin inventory changed')
        old.update(before_pins);new.update(after_pins)
        emitter=('pin',source_id);primitive=('primitive',f'XS{plan["stage"]}_npn13G3','E')
        if not old.get(emitter) or old.get(primitive)!=old[emitter]:raise ValueError('Original E face/primitive correspondence unknown')
        landing=current['landing_observation'];nets=landing['full_pin_net_ids']
        if not same(landing['source_terminal'],plan['landing']) or landing['support_status']!='OBSERVED' or len(nets)!=1:raise ValueError('Finite landing native support unknown')
        if not after_pins.get(emitter) or new.get(primitive)!=after_pins[emitter]:raise ValueError('Current E face/primitive correspondence unknown')
        key=('external_landing',landing_id)
        old[key]=('independent_external_landing',) if plan['conductor_open'] else old[emitter];new[key]=nets[0]
        edges=[];prior=record['prior_base_route']
        if prior is not None:
            for part in base.positive_routes(prior):
                ids=part['terminal_ids'];stage=part['stage']
                edges.extend([(('pin',ids[0]),('pin',ids[1])),
                    (('primitive',f'XS{stage}_R1','rhigh_2'),('primitive',f'XS{stage}_npn13G3','B'))])
        base.branch.check_partition(old,new,edges)
    except (ValueError,KeyError,TypeError) as exc:issues.append(dict(code='FULL_SOURCE_PRIMITIVE_PIN_OR_ACCESS_PARTITION_UNESTABLISHED',detail=str(exc)))
    landing=current.get('landing_observation',{});nets=landing.get('full_pin_net_ids',[]);emitter_net=after_pins.get(('pin',source_id))
    known=len(nets)==1 and bool(emitter_net) and landing.get('support_status')=='OBSERVED'
    connected=bool(known and nets[0]==emitter_net)
    if not known:issues.append(dict(code='FINITE_EMITTER_OR_LANDING_SUPPORT_UNKNOWN'))
    elif connected==plan['conductor_open']:issues.append(dict(code='INDEPENDENT_GAP_OR_EMITTER_JOIN_NOT_OBSERVED'))
    return dict(schema='metahz.rfic-two-ce-emitter-access-observation/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),stage=plan['stage'],conductor_open=plan['conductor_open'],
        landing_support='OBSERVED' if known else 'UNKNOWN',emitter_landing_same_saved_net=connected,
        expected_topology_observed=not issues,device_count=len(current['saved_inventory']['devices']),diagnostics=issues,
        scope='Finite external emitter face only; all original primitive/body/finite-pin partitions except separately declared prior base union',
        extracted_resistance_ohm=None,extracted_inductance_H=None,body_access_qualified=False,external_return_connected=False,
        full_lvs=False,physical_qualified=False,rf_qualified=False,adopted=False)


def assess_pair_native(baseline,current,record):
    """Both emitter faces, all ten primitives, prior base joins, no other union."""
    parts=access_plans(record);issues=[];relations=[]
    def pins(report):
        return {('pin',key):value['full_pin_net_ids'][0] if len(value['full_pin_net_ids'])==1 else None
            for key,value in report['pin_observations'].items()}
    before_pins=pins(baseline);after_pins=pins(current)
    try:
        _require_base_pair(record['prior_base_route'])
        if baseline['assessment']['status']!='PASS' or current['assessment']['status']!='PASS':raise ValueError('Actual primitive source association unestablished')
        inventory,old=_primitive_partition(baseline);other,new=_primitive_partition(current)
        if not same(inventory,other):raise ValueError('Actual primitive parameters/families changed')
        if set(before_pins)!=set(after_pins):raise ValueError('Original finite-pin inventory changed')
        old.update(before_pins);new.update(after_pins)
        if set(current['landing_observations'])!={'1','2'}:raise ValueError('Exactly both finite native emitter landings required')
        for part in parts:
            stage=part['stage'];key=('pin',part['source_terminal']['id']);primitive=('primitive',f'XS{stage}_npn13G3','E')
            if not old.get(key) or old.get(primitive)!=old[key] or not new.get(key) or new.get(primitive)!=new[key]:
                raise ValueError('Exact original/current E finite face and primitive support required')
            observed=current['landing_observations'][str(stage)];nets=observed['full_pin_net_ids']
            if not same(observed['source_terminal'],part['landing']) or observed['support_status']!='OBSERVED' or len(nets)!=1 or not nets[0]:
                raise ValueError('Finite emitter landing support unknown')
            external=('external_landing',part['landing']['id'])
            old[external]=('independent_external_landing',stage) if part['conductor_open'] else old[key]
            new[external]=nets[0]
        edges=[]
        for prior in base.positive_routes(record['prior_base_route']):
            a,b=prior['terminal_ids'];stage=prior['stage']
            edges.extend([(('pin',a),('pin',b)),(('primitive',f'XS{stage}_R1','rhigh_2'),('primitive',f'XS{stage}_npn13G3','B'))])
        base.branch.check_partition(old,new,edges)
        if current.get('unavailable_conductor_symbols'):raise ValueError('Required native conductor query unavailable')
    except (ValueError,KeyError,TypeError) as exc:
        issues.append(dict(code='FULL_PAIR_PRIMITIVE_PIN_ACCESS_PARTITION_UNESTABLISHED',detail=str(exc)))
    for part in parts:
        observed=current.get('landing_observations',{}).get(str(part['stage']),{});nets=observed.get('full_pin_net_ids',[])
        net=after_pins.get(('pin',part['source_terminal']['id']));known=len(nets)==1 and bool(net) and observed.get('support_status')=='OBSERVED'
        joined=bool(known and nets[0]==net)
        if not known:issues.append(dict(code='FINITE_EMITTER_OR_LANDING_SUPPORT_UNKNOWN',stage=part['stage']))
        elif joined==part['conductor_open']:issues.append(dict(code='INDEPENDENT_GAP_OR_EMITTER_JOIN_NOT_OBSERVED',stage=part['stage']))
        relations.append(dict(stage=part['stage'],conductor_open=part['conductor_open'],landing_support='OBSERVED' if known else 'UNKNOWN',emitter_landing_same_saved_net=joined))
    return dict(schema='metahz.rfic-two-ce-emitter-access-pair-observation/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),open_stage=record['plan']['open_stage'],stages=relations,
        expected_topology_observed=not issues,device_count=len(current['saved_inventory']['devices']),diagnostics=issues,
        scope='Two external emitter faces; original primitive/body/pin partition and only admitted both-stage base unions',
        extracted_resistance_ohm=None,extracted_inductance_H=None,body_access_qualified=False,external_return_connected=False,
        full_lvs=False,physical_qualified=False,rf_qualified=False,adopted=False)


def inspect_native(job_dir,source_root):
    """Independently reopen the actual saved database for this exact source."""
    return _inspect_current(job_dir,source_root)[0]


def _inspect_current(job_dir,source_root):
    """Fresh readback plus its private operation witness; no supplied trust.

    Coordinators can consume the already-admitted source in the returned
    report and merge this witness into the same operation. Every invocation
    still admits the complete source and independently reads its native DB.
    """
    import pya
    from . import extraction_database as database,extraction_backend
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=Path(job_dir).resolve(strict=True);source_root=Path(source_root).resolve(strict=True)
    record,original,rows,witness=_verify_inputs(source_root);witness.tree(root)
    if record['status']!='screened_local_emitter_access':raise ValueError('Blocked source cannot have admitted native readback')
    request=yaml_io.read_yaml(root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,original))
        or Path(request['inputs']['layout']['source_path']).resolve()!=source_root/'emitter-access.gds'
        or Path(request['inputs']['intended']['source_path']).resolve()!=source_root/'intended.sp'):
        raise ValueError('Actual emitter request/source differs')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,_baseline_profile(rows)):raise ValueError('Original native profile changed')
    receipt=base.reader._receipt(root,request);expectation=_oracle(record,original);oracle=expectation['primitive_expectation']
    if not same(yaml_io.read_yaml(root/'source-expectation.yaml'),expectation):raise ValueError('Frozen independent source expectation changed')
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml'),exit_code=0)
    if result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'} or result['reduction_map']:
        raise ValueError('Only unreduced native recognition admitted here')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    symbols=sorted({base.reader.METALS[p['terminal']['layer']] for d in oracle['devices'] if d['family']!='inductor' for p in d['pins']}|set(support['symbols'])|{base.reader.METALS['Metal2']})
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in symbols:
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat PA emitter context required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.emitter.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',native_layer_symbol=symbol,
                    source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(oracle,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(oracle,saved,request=request)
    plans=access_plans(record)
    landings={str(p['stage']):observe_landing(p['landing'],regions,source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um']) for p in plans}
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=base.reader.assess(oracle,saved,pins,local),strict_raw_saved_replay=database.compare(raw,saved),native_contact_regions=regions,
        unavailable_conductor_symbols=unavailable,execution_receipt=receipt,source_root=str(source_root),native_root=str(root))
    if record.get('schema')==PAIR_SCHEMA:current['landing_observations']=landings
    else:current['landing_observation']=landings[str(record['plan']['stage'])]
    summary=assess_native(rows['positive'],current,record);witness.current()
    report=dict(schema='metahz.rfic-two-ce-emitter-access-readback/1',source=deepcopy(record),observation=current,summary=summary,
        physical_qualified=False,rf_qualified=False,adopted=False)
    return report,witness
