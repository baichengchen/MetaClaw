"""Exact block-local parent masks for the existing RFIC process workspace.

The public authors admit the actual source/native chain. This module neither
places a parent on the die nor turns a source pin into a qualified RF port.
All masks remain two-dimensional, including masks with known BEOL elevations:
there is no silently shared electromagnetic stack for this compound block.
"""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path

from metaclaw_core.rfdesign import process_geometry
from metaclaw_core.rfdesign.records import same
from . import driver_output_access as outputs
from . import phase_driver_parent as parent
from . import channel_layout


def _master(scene, component_id, layers, *, devices=None):
    lookup={row['id']:row for row in scene['layers']}
    masks=[]
    for shape in scene['flattened_shapes']:
        layer=lookup[shape['layer_id']]
        lid=f"mask:{layer['gds_layer']}:{layer['datatype']}"
        layers.setdefault(lid,dict(id=lid,name=layer['name'],role='source_mask_2d',
            material=None,color=layer.get('color') or '#8997aa',
            gds_layer=layer['gds_layer'],datatype=layer['datatype'],
            z_min_m=None,thickness_m=None))
        masks.append(dict(id=shape['id'],source_shape_id=shape['id'],layer_id=lid,
            outer_m=[[v*1e-6 for v in point] for point in shape['outer_um']],
            holes_m=[[[v*1e-6 for v in point] for point in ring] for ring in shape['holes_um']],
            source_cell_path=shape['cell_path'],source_instance_id=shape.get('instance_id'),
            ownership=shape.get('ownership','unresolved'),z_min_m=None,thickness_m=None,
            external_em_included=False,render_scope='top_view_only'))
    result=dict(id=component_id,source_component_id=component_id,polygons=[],mask_polygons_2d=masks,
        source_top_cell=scene['source']['top_cell'])
    if devices is not None:result['source_devices']=deepcopy(devices)
    return result


def _phase_pins(terminals, shift):
    result=[]
    for source in terminals:
        row={k:deepcopy(source[k]) for k in ('id','device_id','terminal','layer','polygon_um',
            'circuit_binding','evidence','external_routing') if k in source}
        row['component_id']='pc_ch_00'
        row['position_m']=[source['position_m'][i]+shift[i] for i in range(2)]
        row['polygon_um']=[[v+shift[i]*1e6 for i,v in enumerate(point)] for point in source['polygon_um']]
        # Source annotations are displayed in the same XY frame. Original
        # process port records are retained separately, never silently lowered.
        row['circuit_binding']['physical_net_verified']=False
        result.append(row)
    return result


def _driver_pins(terminals, shift):
    result=[]
    for source in terminals:
        for index,poly in enumerate(source['polygons']):
            if poly.get('holes_um'):raise ValueError('Driver LEF finite pin with holes needs explicit annotation support')
            points=poly['outer_um'];xs=[p[0] for p in points];ys=[p[1] for p in points]
            # These are exact source LEF rectangles admitted by the driver
            # generator, not a centroid used to prove electrical connectivity.
            if len(points)!=4 or len(set(xs))!=2 or len(set(ys))!=2:
                raise ValueError('Exact source LEF rectangle required for display anchor')
            result.append(dict(id=source['id']+(f'.piece{index}' if len(source['polygons'])>1 else ''),
                component_id='control_driver_ch_00',device_id=source['instance_id'],
                terminal=source['terminal'],layer=poly['layer'],
                position_m=[(min(xs)+max(xs))/2*1e-6+shift[0],(min(ys)+max(ys))/2*1e-6+shift[1]],
                polygon_um=[[v+shift[i]*1e6 for i,v in enumerate(point)] for point in points],
                circuit_binding=dict(device=source['instance_id'],pin=source['terminal'],net=source['intended_net'],
                    binding_scope='recorded_source_intent_only',physical_net_verified=False),
                evidence=source['source'],external_routing=source['external_routing']))
    return result


def _project(record, base, phase, driver_scene, driver, project, *, additions=(), circuit_change=None, circuit_intent=None):
    """Internal conversion after operation-owned source admission; no dispatch."""
    occurrences=base['occurrences'];origin=occurrences[0]['translation_dbu'];dbu=base['dbu_um']
    if [o['component_id'] for o in occurrences]!=['pc_ch_00','control_driver_ch_00'] or dbu!=.001:
        raise ValueError('Exact admitted two-occurrence parent required')
    artifact=record['artifact_id'];layers={};masters={};instances=[];members=[]
    for index,(occurrence,scene) in enumerate(zip(occurrences,(phase['scene'],driver_scene),strict=True)):
        cid=occurrence['component_id'];translation=occurrence['translation_dbu']
        shift=[(translation[i]-origin[i])*dbu*1e-6 for i in range(2)]
        devices=None
        if index==0:
            devices=[]
            for device in phase['manifest']['devices']:
                row=dict(id=device['id'],model=device.get('model'),cell_name=device.get('cell_name'),
                    parameters=deepcopy(device.get('parameters',{})))
                if 'source_generator' in device:row['generator']=device['source_generator']
                devices.append(row)
        masters[cid]=_master(scene,cid,layers,devices=devices)
        terminals=(_phase_pins(phase['manifest']['terminals'],shift) if index==0
                   else _driver_pins(driver['terminals'],shift))
        instances.append(dict(component_id=cid,channel_id='ch_00',body_id=None,master_id=cid,
            translation_m=[*shift,0.],rotation_rad=0,scale=1,replaces_shape_id=None,
            fits_reserved_footprint=True,terminals=terminals,source_ports=deepcopy(occurrence['source_ports'])))
        members.append(dict(component_id=cid,source_translation_dbu=deepcopy(translation)))
    if additions:
        cid='ch_00.interconnect';shapes=[];source_layers=[];seen=set()
        for shape in additions:
            _,layer,datatype=shape['layer_id'].split(':');layer=int(layer);datatype=int(datatype)
            if shape['layer_id'] not in seen:
                seen.add(shape['layer_id']);source_layers.append(dict(id=shape['layer_id'],name=f'GDS {layer}/{datatype}',
                    gds_layer=layer,datatype=datatype,color='#5f93a8'))
            shapes.append(dict(id=shape['id'],layer_id=shape['layer_id'],outer_um=deepcopy(shape['outer_um']),
                holes_um=deepcopy(shape.get('holes_um',[])),cell_path=shape.get('source_cell_path',record['top_cell']+'/'+outputs.CELL),
                instance_id=cid,ownership='external_access_partition_pending'))
        route_top=outputs.CELL if record['schema']==outputs.SCHEMA else record['top_cell']
        masters[cid]=_master(dict(layers=source_layers,flattened_shapes=shapes,source={'top_cell':route_top}),cid,layers)
        shift=[-v*dbu*1e-6 for v in origin]
        instances.append(dict(component_id=cid,channel_id='ch_00',body_id=None,master_id=cid,
            translation_m=[*shift,0.],rotation_rad=0,scale=1,replaces_shape_id=None,
            fits_reserved_footprint=True,terminals=[],source_ports=[]))
        members.append(dict(component_id=cid,source_translation_dbu=[0,0]))
    compound=dict(owner_component_id='ch_00',coordinate_frame='CHANNEL_BLOCK_LOCAL_M',parent_transform=None,
        canonical_project_adopted=False,fit_source=dict(component_id='pc_ch_00',
            reservation_bounds_um=deepcopy(base['private_placement']['phase_reservation_local_um'])),
        source_parent=dict(schema=record['schema'],version=record['generator_version'] if record['schema']==parent.SCHEMA else record['version'],artifact_id=artifact,
            top_cell=record['top_cell'],dbu_um=dbu,display_origin_dbu=deepcopy(origin)),occurrences=members)
    if circuit_change is not None:compound['circuit_change']=deepcopy(circuit_change)
    if circuit_intent is not None:compound['circuit_intent']=deepcopy(circuit_intent)
    projection=dict(schema='metahz.rfic-array-process-projection/1',artifact_id=artifact,
        source_revision_id=base['source_binding']['design_revision_id'],architecture=base['source_binding']['architecture'],
        technology_ref='ihp_sg13g2_open_preview',units='m',source_input=process_geometry.source_input(project),
        source_layers=list(layers.values()),masters=masters,instances=instances,compound=compound,
        source_z_reference='No shared process z model; all exact source masks retained in XY',z_translation_m=0.,
        z_alignment_scope='channel block-local source inspection; no die or EM placement',
        fit_passed=True,fit_issues=[],omitted_unknown_elevation_shapes=[],physical_qualified=False,
        fabrication_ready=False,solver_admission='blocked',
        connectivity='Actual source masks only; native relationships require their separately admitted observations')
    binding=process_geometry.make_binding(project,artifact,['ch_00'],compound=compound)
    process_geometry.validate_projection(projection,binding=binding)
    return dict(projection=projection,binding=binding)


def _source_projection(record, base, parent_root, *, additions=(), circuit_change=None, circuit_intent=None):
    phase_candidate=channel_layout._read(Path(base['source_phase_root'])/'process-geometry.json')
    phase_entry=next(r for r in phase_candidate['components'] if r['component_id']=='pc_ch_00')
    phase=phase_candidate['masters'][phase_entry['master_id']]
    driver_root=Path(base['source_driver_root'])
    return _project(record,base,phase,channel_layout._read(driver_root/'scene.json'),
        channel_layout._read(driver_root/'driver.json'),channel_layout._read(Path(parent_root)/'project.json'),
        additions=additions,circuit_change=circuit_change,circuit_intent=circuit_intent)


def _routed_projection(record, context, *, source_root=None):
    """Convert one already-admitted selector operation's complete owned masks.

    Called only inside its readback lifetime; no public admission bypass or
    independent evidence status is created. Old child masks remain untouched.
    """
    from . import driver_selector_route as selector
    from . import driver_common_return as common_return
    from . import driver_common_bias_return as common_bias
    specifications={selector.SCHEMA:(selector.VERSION,selector.CELL,'selector-route.yaml'),
        selector.SEL_SCHEMA:(selector.SEL_VERSION,selector.SEL_CELL,'selector-access.yaml'),
        common_return.SCHEMA:(common_return.VERSION,common_return.CELL,'common-return.yaml'),
        common_bias.SCHEMA:(common_bias.VERSION,common_bias.CELL,'common-bias-return.yaml'),
        outputs.SCHEMA:(outputs.VERSION,outputs.CELL,'output-access.yaml')}
    metal3=record['schema']==common_bias.SCHEMA and record['version']==common_bias.METAL3_VERSION
    if metal3:specifications[common_bias.SCHEMA]=(common_bias.METAL3_VERSION,common_bias.METAL3_CELL,'common-bias-return.yaml')
    sequence=[outputs.SCHEMA,selector.SCHEMA]+([selector.SEL_SCHEMA] if record['schema'] in (selector.SEL_SCHEMA,common_return.SCHEMA,common_bias.SCHEMA) else [])
    circuit_change=None;circuit_intent=None
    if record['schema']==common_bias.SCHEMA:
        sequence.append(common_bias.SCHEMA)
        inputs=context.batch.inputs;context.check()
        if source_root is None:raise ValueError('Captured finite-return source root required')
        source_root=inputs.plain(source_root)
        if (not same(inputs.read(source_root/'common-bias-return.yaml'),record)
            or record.get('status')!='generated_finite_return_unlowered'
            or record.get('source_circuit_retained')!='source-intended-parent.cir'
            or any(not same(record.get(k),v) for k,v in common_bias._claims().items())):
            raise ValueError('Exact unchanged-port finite-return source required')
        paths=[source_root/'source-intended-parent.cir',source_root/'intended-parent.cir',Path(record['source_root'])/'intended-parent.cir']
        try:original,current,prior=[inputs.files[inputs.plain(p)] for p in paths]
        except KeyError as error:raise ValueError('Finite-return circuit is outside captured inputs') from error
        if original!=prior or current!=common_bias._intent(original):raise ValueError('Finite-return circuit bytes changed')
        circuit_intent=deepcopy(process_geometry.COMMON_BIAS_INTENT)
    if record['schema']==common_return.SCHEMA:
        sequence.append(common_return.SCHEMA)
        inputs=context.batch.inputs
        context.check()
        if source_root is None:raise ValueError('Captured common-return source root required')
        source_root=inputs.plain(source_root)
        if (not same(inputs.read(source_root/'common-return.yaml'),record)
            or record.get('status')!='generated_common_return'
            or not same(record.get('port_mapping'),common_return.PORT_MAPPING)
            or record.get('intended_circuit_changed') is not True
            or record.get('source_circuit_retained')!='source-intended-parent.cir'):
            raise ValueError('Exact common-return source circuit record required')
        paths=[source_root/'source-intended-parent.cir',source_root/'intended-parent.cir',
               Path(record['source_root'])/'intended-parent.cir']
        # All three were captured by this operation's complete source witness.
        # No caller-supplied bytes, new admission token, or second native replay.
        try:original,current,prior=[inputs.files[inputs.plain(p)] for p in paths]
        except KeyError as error:raise ValueError('Common-return circuit is outside captured inputs') from error
        if original!=prior or current!=common_return.common_return_circuit(original):
            raise ValueError('Original/current common-return circuit bytes differ')
        circuit_change=deepcopy(process_geometry.COMMON_RETURN_INTENT)
    elif record['schema'] not in (selector.SCHEMA,selector.SEL_SCHEMA,common_bias.SCHEMA):raise ValueError('Explicit admitted selector source required')
    current=record;groups=[]
    for schema in reversed(sequence):
        version,cell,_=specifications[schema]
        if current['schema']!=schema or current['version']!=version or current['top_cell']!=record['top_cell']:
            raise ValueError('Exact ordered selector source chain required')
        if ((schema==outputs.SCHEMA and current['omit_via1'] is not None)
            or (schema==selector.SCHEMA and current['wire_gap'] is not False)
            or (schema==common_return.SCHEMA and current['wire_gap'] is not False)
            or (schema==common_bias.SCHEMA and (current['control'] is not None if metal3 else current['wire_gap'] is not False))
            or (schema==selector.SEL_SCHEMA and current['control'] is not None)):
            raise ValueError('Negative controls cannot become current display geometry')
        shapes=current['installed'] if schema==outputs.SCHEMA else current['plan']['installed']
        groups.append([dict(deepcopy(s),source_cell_path=record['top_cell']+'/'+cell) for s in shapes])
        if schema!=outputs.SCHEMA:
            previous_schema=sequence[sequence.index(schema)-1]
            current=context.batch.inputs.read(Path(current['source_root'])/specifications[previous_schema][2])
    additions=[shape for group in reversed(groups) for shape in group]
    if len({s['id'] for s in additions})!=len(additions):raise ValueError('Duplicate parent-owned source shape identity')
    context.check()
    result=_source_projection(record,context.batch.admission[0],context.batch.paths[0],additions=additions,circuit_change=circuit_change,circuit_intent=circuit_intent)
    context.check();return result


def _write_routed_projection(record,context,destination,*,source_root=None):
    """Owned readback output, captured before its final currentness check."""
    import json
    projected=_routed_projection(record,context,source_root=source_root)
    for name,value in (('geometry-projection.json',projected['projection']),('geometry-binding.json',projected['binding'])):
        target=Path(destination)/name
        with target.open('x',encoding='utf-8',newline='\n') as stream:
            stream.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
        context.batch.inputs.add(target)
    context.check()


def _admit_common_bias_metal3_projection(cases,*,readback,selected_rule_result,pdk_source,cancelled=None):
    """Author current v5 source after exact four-case retained admission.

    The current four-case DB observations are read from retained files, not
    queried again. The existing ancestry admission still replays its saved
    source/native dependencies under a fresh witness; no solver is dispatched.
    """
    from . import driver_common_bias_return as common,extraction_request
    from . import process_evidence_export as author
    from metaclaw_core.rfdesign import extraction_evidence
    rows=common._escape_rows(cases,new=False,existing_phase=True,metal3=True)
    first=common._escape_record(rows[0]['source'],existing_phase=True,metal3=True)
    ctx=common.legacy._Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],
        selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=[],cancelled=cancelled)
    inputs=ctx.batch.inputs;readback=inputs.plain(readback);inputs.tree(readback);inputs.rules(selected_rule_result)
    for row in rows:inputs.tree(row['source']);inputs.native(row['native'])
    ctx.check();receipt=inputs.read(readback/'batch-receipt.yaml');summary=inputs.read(readback/'summary.yaml')
    stage=author._selector_stage(common.SCHEMA,common.METAL3_VERSION)
    if (receipt.get('status')!='COMPLETED' or receipt.get('operation')!=stage['operation'] or receipt.get('error') is not None
        or summary!=dict(version=common.METAL3_VERSION,cases=receipt.get('completed_cases'),**common._claims())):
        raise ValueError('Complete exact v5 four-case readback required')
    if (receipt.get('schema')!='metahz.rfic-driver-output-batch/1'
        or any(receipt.get(k) is not False for k in ('physical_qualified','rf_qualified','parent_adopted'))):
        raise ValueError('Unqualified retained batch receipt required')
    done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')};positive=None
    for row in rows:
        root=Path(row['source']);native=Path(row['native'])
        record=common._escape_verify(root,ctx,pdk_source,existing_phase=True,metal3=True)
        if record['control']!=row['control'] or record['artifact_id']!=row['artifact_id']:raise ValueError('Exact independent v5 source case required')
        request=inputs.read(native/'request.yaml');plan=inputs.read(native/'extraction-plan.yaml')
        result=inputs.read(native/'result.yaml');observation=inputs.read(readback/(row['name']+'-native-observation.json'))
        if (plan['request']!=request or plan['profile']!=ctx.profile or request['context']!=common._native_context(record)
            or request['geometry_artifact_id']!=record['artifact_id'] or request['source_binding']!=record['source_binding']
            or inputs.plain(observation['source_root'])!=root or inputs.plain(observation['source_database'])!=native/'native/result.l2n'
            or observation['request_binding']!={k:request[k] for k in common.database.IDENTITY}
            or observation['normalized_diagnostics']!=result['diagnostics']):raise ValueError('Exact v5 source/native report identity required')
        outputs._request_identity(request,seen);extraction_request.validate_staged(request,native)
        extraction_evidence.inspect_result(result,request=request,artifact_root=native)
        if result['execution']!={'status':'completed','exit_code':0,'producer':'klayout_official_ihp'} or result['recognition']!={'status':'complete'}:
            raise ValueError('Actual completed v5 extraction required')
        author._selector_case(observation['assessment'],observation,record,stage,row['control'],ctx.original)
        local=deepcopy(observation['assessment'])
        if row['control'] is None:
            positive=record
            local['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=root/'parent.gds',top_cell=record['top_cell'],
                source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
        if not same(local,inputs.read(readback/(row['name']+'-summary.yaml'))):raise ValueError('Retained v5 summary differs from current full record')
        done.append(dict(name=row['name'],request_binding=observation['request_binding'],assessment=local));ctx.check()
    if not same(done,receipt['completed_cases']):raise ValueError('Complete v5 case receipt differs')
    projected=_routed_projection(positive,ctx,source_root=Path(rows[0]['source']))
    ctx.check();return projected,ctx.check


@contextmanager
def _common_bias_metal3_projection(cases,*,readback,selected_rule_result,pdk_source,cancelled=None):
    """One operation-private admission, kept alive through caller publication.

    The callable is local currentness, not serialized admission. It expires on
    context exit; a new operation always performs fresh complete admission.
    """
    projected,check=_admit_common_bias_metal3_projection(cases,readback=readback,
        selected_rule_result=selected_rule_result,pdk_source=pdk_source,cancelled=cancelled)
    active=True
    def current():
        if not active:raise ValueError('Projection publication scope is closed')
        check()
    try:
        current()
        yield projected,current
        current()
    finally:
        active=False


def project_common_bias_metal3(cases,*,readback,selected_rule_result,pdk_source,cancelled=None):
    """Return a freshly admitted projection; authors use the private scope."""
    with _common_bias_metal3_projection(cases,readback=readback,selected_rule_result=selected_rule_result,
            pdk_source=pdk_source,cancelled=cancelled) as (projected,current):
        current();return projected


def project_parent(parent_root,*,native_job,readback,rule_result,pdk_source,cancelled=None):
    """One fresh complete parent admission, then exact existing workspace data."""
    profile=parent._yaml(Path(native_job)/'extraction-plan.yaml')['profile']
    batch=outputs._Batch(parent_root,native_job,readback,rule_result,pdk_source,profile,cancelled,outputs=[])
    record,_=batch.admission;batch.check()
    result=_source_projection(record,record,parent_root)
    batch.check()
    return result


def project_output_access(cases,*,readback,selected_rule_result,pdk_source,cancelled=None):
    """Reopen all three actual20 cases; project only the positive source masks."""
    rows=outputs._cases(cases,new=False);first=parent._yaml(Path(rows[0]['source'])/'output-access.yaml')
    profile=parent._yaml(Path(rows[0]['native'])/'extraction-plan.yaml')['profile']
    batch=outputs._Batch(first['source_parent'],first['source_native_job'],first['source_readback'],first['source_rules'],
        pdk_source,profile,cancelled,outputs=[],existing_cases=rows,selected_result=selected_rule_result)
    batch.inputs.tree(readback);batch.check();positive=None
    for row in rows:
        batch.check();verified=batch.source(row['source']);outputs._case_identity(row,verified[0])
        observed=outputs._inspect_native(row['native'],row['source'],pdk_source=batch.pdk,verified=verified)
        retained=channel_layout._read(Path(readback)/(row['name']+'-native-observation.json'))
        if not same(observed,retained) or observed['assessment']['expected_topology_observed'] is not True:
            raise ValueError('Current parent output/control readback differs or fails')
        if row['omit_via1'] is None:
            positive=verified[0]
            parent._collect_rule_result(selected_rule_result,source_layout=Path(row['source'])/'parent.gds',
                top_cell=positive['top_cell'],source_binding=dict(positive['source_binding'],artifact_id=positive['artifact_id'],component_id='ch_00'))
        batch.check()
    result=_source_projection(positive,batch.admission[0],first['source_parent'],additions=positive['installed'])
    batch.check()
    return result



def _input_supply_projection_current(record,ctx,source_root):
    """Exact25b masks: replace owned SEL wire, never append over stale24 masks."""
    import pya
    from . import driver_input_access as access
    if record['schema']!=access.SCHEMA or record['version']!=access.REROUTE_VERSION or record['control'] is not None:
        raise ValueError('Only exact positive25b reroute source may be displayed')
    w=ctx.batch.inputs;source_root=w.plain(source_root);ctx.check()
    if not same(w.read(source_root/'input-access.yaml'),record):raise ValueError('Captured25b source changed')
    old=_routed_projection(ctx.record,ctx.base,source_root=ctx.source)
    projection=old['projection'];route=projection['masters']['ch_00.interconnect']
    owned=access.reroute_wire_objects(ctx.base.record)
    if not same(owned,{k:record['sel_reroute'][k] for k in ('removed','retained','identity_map')}):
        raise ValueError('Exact independently admitted SEL wire ownership required')
    masks=route['mask_polygons_2d'];remove={r['id']:r for r in owned['removed']}
    if len(remove)!=len(owned['removed']):raise ValueError('Unique old route identities required')
    for key,shape in remove.items():
        found=[p for p in masks if p['id']==key]
        if len(found)!=1:raise ValueError('Exact old SEL wire absent from source projection')
        row=found[0];_,layer,datatype=shape['layer_id'].split(':')
        expected=dict(outer_dbu=[[channel_layout._units(v,.001) for v in xy] for xy in shape['outer_um']],
            holes_dbu=[[[channel_layout._units(v,.001) for v in xy] for xy in ring] for ring in shape.get('holes_um',[])])
        actual=dict(outer_dbu=[[channel_layout._units(v*1e6,.001) for v in xy] for xy in row['outer_m']],
            holes_dbu=[[[channel_layout._units(v*1e6,.001) for v in xy] for xy in ring] for ring in row['holes_m']])
        if row['layer_id']!=f'mask:{layer}:{datatype}' or not same(actual,expected) or not row['source_cell_path'].endswith('/'+access.common.selector.SEL_CELL):
            raise ValueError('Old SEL projection ownership/contours differ')
    route['mask_polygons_2d']=[p for p in masks if p['id'] not in remove]
    layers={r['id']:r for r in projection['source_layers']}
    seen={p['id'] for p in route['mask_polygons_2d']}
    for shape in record['installed']:
        if shape['id'] in seen:raise ValueError('New access route collides with retained identity')
        seen.add(shape['id']);_,layer,datatype=shape['layer_id'].split(':');lid=f'mask:{layer}:{datatype}'
        if lid not in layers:
            layers[lid]=dict(id=lid,name=f'GDS {layer}/{datatype}',role='source_mask_2d',material=None,color='#5f93a8',gds_layer=int(layer),datatype=int(datatype),z_min_m=None,thickness_m=None)
        route['mask_polygons_2d'].append(dict(id=shape['id'],source_shape_id=shape['id'],layer_id=lid,
            outer_m=[[v*1e-6 for v in xy] for xy in shape['outer_um']],holes_m=[[[v*1e-6 for v in xy] for xy in ring] for ring in shape.get('holes_um',[])],
            source_cell_path=record['top_cell']+'/'+access.CELL,source_instance_id='ch_00.interconnect',ownership='external_access_partition_pending',
            z_min_m=None,thickness_m=None,external_em_included=False,render_scope='top_view_only'))
    projection['source_layers']=list(layers.values());projection['artifact_id']=record['artifact_id']
    projection['compound']['source_parent'].update(schema=access.SCHEMA,version=access.REROUTE_VERSION,artifact_id=record['artifact_id'],top_cell=record['top_cell'])
    # Whole source mask union in its original global1nm frame. No disappearing
    # inherited unknown mask or hole can be hidden by a route-only comparison.
    origin=projection['compound']['source_parent']['display_origin_dbu'];expected={}
    for instance in projection['instances']:
        if instance['rotation_rad']!=0 or instance['scale']!=1:raise ValueError('Exact original translations required')
        offset=[channel_layout._units(instance['translation_m'][i]*1e6,.001)+origin[i] for i in (0,1)]
        for row in projection['masters'][instance['master_id']]['mask_polygons_2d']:
            layer=layers[row['layer_id']];region=pya.Polygon([pya.Point(*[channel_layout._units(v*1e6,.001)+offset[i] for i,v in enumerate(xy)]) for xy in row['outer_m']])
            for hole in row['holes_m']:region.insert_hole([pya.Point(*[channel_layout._units(v*1e6,.001)+offset[i] for i,v in enumerate(xy)]) for xy in hole])
            expected.setdefault((layer['gds_layer'],layer['datatype']),pya.Region()).insert(region)
    kl=pya.Layout();kl.read_bytes(w.files[source_root/'parent.gds']);top=kl.cell(record['top_cell'])
    if kl.dbu!=.001 or top is None:raise ValueError('Exact current25b GDS grid/top required')
    actual=channel_layout._observed(kl,top,pya.Trans())[0]
    channel_layout._equal((expected,{}),(actual,{}))
    project=w.read(source_root/'project.json');binding=process_geometry.make_binding(project,record['artifact_id'],['ch_00'],compound=projection['compound'])
    process_geometry.validate_projection(projection,binding=binding);ctx.check()
    return dict(projection=projection,binding=binding)


@contextmanager
def _input_supply_projection(cases,*,readback,selected_rule_result,pdk_source,cancelled=None):
    """One complete retained25b admission held through author publication."""
    from . import driver_input_access as access,process_evidence_export as author
    rows=access._rows(cases,new=False);first=access._record(rows[0]['source'])
    if first['version']!=access.REROUTE_VERSION:raise ValueError('Exact25b reroute version required')
    ctx=access._Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],selected_rule_result=first['source_rule_result'],pdk_source=pdk_source,outputs=[],cancelled=cancelled)
    active=True
    def current():
        if not active:raise ValueError('Input projection publication scope closed')
        ctx.check()
    try:
        admitted=author._admit_input_supply_files(ctx,rows,readback,selected_rule_result,pdk_source)
        projected=_input_supply_projection_current(admitted['sources'][0],ctx,Path(rows[0]['source']))
        current();yield projected,admitted,current;current()
    finally:active=False
