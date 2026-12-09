"""Neutral binding of separately retained native process geometry candidates.

Only an immutable reference and its input projection belong in the revision
journal. Native polygons and source files are owned artifacts, not duplicated
inside each history entry. Binding is not stack, netlist or EM qualification.
"""
from copy import deepcopy
import re
from .records import RfDesignError, closed, identifier, same
import math

SCHEMA = 'metahz.rfdesign-process-binding/v1'

COMPOUND_MEMBERS = ('pc_ch_00', 'control_driver_ch_00')
COMPOUND_ROUTE = 'ch_00.interconnect'
COMPOUND_PRODUCERS = {
    'metahz.rfic-private-phase-driver-parent/1': 'phase-driver-unrouted-parent-20261004-v1',
    'metahz.rfic-driver-output-access/1': 'ihp-driver-output-via1-20261004-v1',
    'metahz.rfic-driver-selector-route/1': 'ihp-driver-sel-n-metal2-20261005-v2',
    'metahz.rfic-driver-selector-access-route/1': 'ihp-driver-sel-pin1-access-metal2-20261005-v1',
    'metahz.rfic-driver-common-return/1': 'ihp-driver-vss-phase-gnd-metal1-20261005-v1',
    'metahz.rfic-driver-common-bias-finite-return/1': 'ihp-driver-common-bias-finite-m1-return-v1',
}
INPUT_SUPPLY_SCHEMA='metahz.rfic-driver-input-supply-access/1'
INPUT_SUPPLY_VERSION='ihp-common-bias-v5-input-reservation-sel-wire-reroute-v2'
COMPOUND_PRODUCERS[INPUT_SUPPLY_SCHEMA]=INPUT_SUPPLY_VERSION
COMMON_BIAS_METAL3_VERSION='ihp-driver-common-bias-existing-phase-metal3-return-v5'

COMMON_RETURN_INTENT = {
    'kind':'private_common_return',
    'source_ports':['RF_IN','RF_OUT','CTRL_SEL','CTRL_SEL_N','VDD_DRIVER','VSS_DRIVER','GND','SUBSTRATE'],
    'parent_ports':['RF_IN','RF_OUT','CTRL_SEL','CTRL_SEL_N','VDD_DRIVER','GND','SUBSTRATE'],
    'port_mapping':{'VSS_DRIVER':'GND','GND':'GND','SUBSTRATE':'SUBSTRATE'},
    'original_circuit_member':'source-intended-parent.cir','current_circuit_member':'intended-parent.cir',
    'original_bytes_retained':True,'phase_substrate_separate':True,
    'external_ground_connected':False,'body_access_verified':False,'physical_qualified':False,
}

COMMON_BIAS_INTENT = {
    'kind':'private_common_bias_finite_return',
    'source_ports':['RF_IN','RF_OUT','CTRL_SEL','CTRL_SEL_N','VDD_DRIVER','VSS_DRIVER','GND','SUBSTRATE'],
    'parent_ports':['RF_IN','RF_OUT','CTRL_SEL','CTRL_SEL_N','VDD_DRIVER','VSS_DRIVER','GND','SUBSTRATE'],
    'port_mapping':{'VSS_DRIVER':'VSS_DRIVER','GND':'GND','SUBSTRATE':'SUBSTRATE'},
    'original_circuit_member':'source-intended-parent.cir','current_circuit_member':'intended-parent.cir',
    'original_bytes_retained':True,'intended_circuit_changed':False,
    'dc_bias_intent':'explicit_development_common_bias',
    'circuit_lowering_status':'blocked_missing_finite_substrate_network','finite_substrate_network':'not_extracted',
    'external_ground_connected':False,'body_access_verified':False,'body_domain_qualified':False,
    'physical_qualified':False,'rf_qualified':False,'parent_adopted':False,
}


def validate_compound(compound, artifact_id):
    """Display frame for one existing channel; never a die placement/adoption."""
    path='process_geometry.compound'
    def require(ok, message):
        if not ok:raise RfDesignError('PROCESS_PROJECTION_INVALID',message,path)
    closed(compound,path,('owner_component_id','coordinate_frame','parent_transform','canonical_project_adopted',
                         'fit_source','source_parent','occurrences'),('circuit_change','circuit_intent'))
    require(compound['owner_component_id']=='ch_00' and compound['coordinate_frame']=='CHANNEL_BLOCK_LOCAL_M'
            and compound['parent_transform'] is None and compound['canonical_project_adopted'] is False,
            'compound must remain a channel-local inspection')
    fit=compound['fit_source'];closed(fit,path+'.fit_source',('component_id','reservation_bounds_um'))
    box=fit['reservation_bounds_um']
    require(fit['component_id']=='pc_ch_00' and isinstance(box,list) and len(box)==4
            and all(type(v) in (int,float) and math.isfinite(v) for v in box)
            and box[2]>box[0] and box[3]>box[1],'finite source phase reservation required')
    source=compound['source_parent'];closed(source,path+'.source_parent',('schema','version','artifact_id','top_cell','dbu_um','display_origin_dbu'))
    require(isinstance(source['schema'],str) and source['schema'] in COMPOUND_PRODUCERS and (source['version']==COMPOUND_PRODUCERS[source['schema']]
            or source['schema']=='metahz.rfic-driver-common-bias-finite-return/1' and source['version']==COMMON_BIAS_METAL3_VERSION)
            and source['artifact_id']==artifact_id and source['dbu_um']==.001,'reviewed actual parent source required')
    identifier(source['top_cell'],path+'.top_cell')
    if source['schema']=='metahz.rfic-driver-common-return/1':
        require(same(compound.get('circuit_change'),COMMON_RETURN_INTENT),
                'exact unqualified common-return circuit intent required')
    else:
        require('circuit_change' not in compound,'circuit change requires the explicit common-return producer')
    if source['schema'] in ('metahz.rfic-driver-common-bias-finite-return/1',INPUT_SUPPLY_SCHEMA):
        require(same(compound.get('circuit_intent'),COMMON_BIAS_INTENT),'exact unchanged-port finite-return intent required')
    else:
        require('circuit_intent' not in compound,'finite-return intent requires its explicit source producer')
    def point(value):return isinstance(value,list) and len(value)==2 and all(type(n) is int and abs(n)<=2147483647 for n in value)
    require(point(source['display_origin_dbu']),'exact source display origin required')
    members=compound['occurrences'];require(isinstance(members,list) and len(members) in (2,3),'two source members and optional parent interconnect only')
    require([r.get('component_id') for r in members if isinstance(r,dict)]==list(COMPOUND_MEMBERS)+([COMPOUND_ROUTE] if len(members)==3 else []),'compound occurrence identities/order differ')
    for member in members:
        closed(member,path+'.occurrence',('component_id','source_translation_dbu'))
        require(point(member['source_translation_dbu']),'integer original parent transform required')
    require(members[0]['source_translation_dbu']==source['display_origin_dbu'],'display origin must be the original phase placement')
    if source['schema']=='metahz.rfic-private-phase-driver-parent/1':require(len(members)==2,'unrouted parent cannot invent interconnect')
    else:require(len(members)==3,'driver-access parent must retain its own new masks')
    return compound


def validate_source_devices(devices, source_component_id):
    """Check recorded PCell inputs, not native extraction or model validity."""
    def require(ok, message):
        if not ok:
            raise RfDesignError('PROCESS_PROJECTION_INVALID', message, 'process_geometry.source_devices')
    require(isinstance(source_component_id, str) and re.fullmatch(r'(pa|pc)_ch_(0[0-9]|1[0-5])', source_component_id),
            'source device owner required')
    require(isinstance(devices, list) and len(devices) <= 128, 'bounded source devices required')
    seen = set()
    for device in devices:
        require(isinstance(device, dict) and set(device) in (
            {'id', 'model', 'cell_name', 'parameters'}, {'id', 'model', 'cell_name', 'parameters', 'generator'}),
            'closed source device record required')
        did = device['id']
        require(isinstance(did, str) and did.startswith(source_component_id + '.')
                and re.fullmatch(r'[A-Za-z0-9_.-]{1,200}', did) and len(did) > len(source_component_id) + 1
                and did not in seen, 'unique source-scoped device ID required')
        seen.add(did)
        for key in ('model', 'cell_name', 'generator'):
            if key in device:
                value = device[key]
                require((value is None and key != 'generator') or
                        (isinstance(value, str) and 0 < len(value) <= 1000), 'invalid source device reference')
        parameters = device['parameters']
        require(isinstance(parameters, dict) and len(parameters) <= 128, 'bounded source parameters required')
        for key, value in parameters.items():
            require(isinstance(key, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,79}', key), 'invalid source parameter name')
            require(type(value) is bool or (type(value) in (int, float) and math.isfinite(value))
                    or (isinstance(value, str) and len(value) <= 1000), 'finite scalar source parameter required')
            if key in ('w', 'ws', 'l'):
                match = re.fullmatch(r'([+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:[munpf])?', value) if isinstance(value, str) else None
                numeric = float(match[1]) if match else value if type(value) in (int, float) else None
                require(numeric is not None and type(numeric) in (int, float) and math.isfinite(numeric) and numeric > 0,
                        'positive recorded source dimension required')
            if key == 'ng':
                require(type(value) is int and 0 < value <= 9007199254740991, 'positive integer source finger count required')
        if 'model' in parameters:
            require(parameters['model'] == device['model'], 'source model fields disagree')
    return devices


def source_input(project):
    design = project['design']
    return {'architecture':project['architecture'], 'technology':deepcopy(project['technology']),
            'masters':{key:deepcopy(master['parameters']) for key,master in design['masters'].items()},
            'overrides':{row['id']:deepcopy(row['overrides']) for row in design['instances'] if row['overrides']}}


def validate_binding(binding):
    path = 'project.process_geometry_binding'
    compound=binding.get('compound') if isinstance(binding,dict) else None
    closed(binding,path,('schema','artifact_id','source_revision_id','architecture','technology_ref',
        'component_ids','source_input','fit_passed','status','physical_qualified','fabrication_ready'),('compound',))
    if (binding['schema'] != SCHEMA or binding['technology_ref'] != 'ihp_sg13g2_open_preview'
            or binding['architecture'] not in ('monolithic_on_die','single_die_aip')
            or binding['status'] != ('block_local_candidate_geometry_only' if compound is not None else 'candidate_geometry_only') or binding['fit_passed'] is not True
            or binding['physical_qualified'] is not False or binding['fabrication_ready'] is not False):
        raise RfDesignError('PROCESS_BINDING_INVALID','only an explicitly unqualified, fitted process candidate may be bound',path)
    identifier(binding['artifact_id'],path+'.artifact_id')
    if not isinstance(binding['source_revision_id'],str) or not re.fullmatch(r'rev_[0-9]{4,}',binding['source_revision_id']):
        raise RfDesignError('PROCESS_BINDING_INVALID','source revision is required',path)
    ids=binding['component_ids']
    if compound is not None:
        validate_compound(compound,binding['artifact_id'])
        if ids!=['ch_00'] or binding['architecture']!='monolithic_on_die':
            raise RfDesignError('PROCESS_BINDING_INVALID','compound owner must be the on-die ch_00 assembly',path)
    elif 'compound' in binding:
        raise RfDesignError('PROCESS_BINDING_INVALID','null compound scope is not admitted',path)
    elif (not isinstance(ids,list) or not 1 <= len(ids) <=32 or any(not isinstance(cid,str) or
        not re.fullmatch(r'(pa|pc)_ch_(0[0-9]|1[0-5])',cid) for cid in ids) or len(ids)!=len(set(ids))):
        raise RfDesignError('PROCESS_BINDING_INVALID','unique canonical component IDs required',path)
    closed(binding['source_input'],path+'.source_input',('architecture','technology','masters','overrides'))
    if binding['source_input']['architecture'] != binding['architecture']:
        raise RfDesignError('ARCHITECTURE_MISMATCH','process candidate and its captured input differ',path)
    same(binding,binding)
    return binding


def make_binding(project, artifact_id, component_ids, *, compound=None):
    binding={'schema':SCHEMA,'artifact_id':artifact_id,
        'source_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture'],
        'technology_ref':'ihp_sg13g2_open_preview','component_ids':list(component_ids),
        'source_input':source_input(project),'fit_passed':True,'status':'candidate_geometry_only',
        'physical_qualified':False,'fabrication_ready':False}
    if compound is not None:
        binding.update(compound=deepcopy(compound),status='block_local_candidate_geometry_only')
    return validate_binding(binding)


def current(project,binding):
    validate_binding(binding)
    return same(binding['source_input'],source_input(project))


def bind(project,operation,path):
    closed(operation,path,('op','binding'))
    binding=validate_binding(operation['binding'])
    if not current(project,binding):
        raise RfDesignError('PROCESS_GEOMETRY_STALE','regenerate geometry from the current canonical revision',path)
    if binding['source_revision_id'] != project['revision']['design_revision_id']:
        # Continue the already bound source after inspection-only revisions.
        # A different historical source must be regenerated/recovered first.
        # Full history replay at delivery verifies where the original binding
        # entered; doing another full replay here would recurse during replay.
        previous=project.get('process_geometry_binding')
        if (previous is None or previous['source_revision_id']!=binding['source_revision_id']
                or not same(previous['source_input'],binding['source_input'])):
            raise RfDesignError('PROCESS_GEOMETRY_STALE','historical source is not the current recorded inspection source',path)
    if project.get('process_geometry_binding') == binding:
        return None
    project['process_geometry_binding']=deepcopy(binding)
    return 'process_geometry_binding', ['ch_00'] if binding.get('compound') else sorted({cid[3:] for cid in binding['component_ids']})


def validate_projection(projection, *, binding=None):
    """Validate display geometry and source association; never admit it for EM."""
    def require(condition,message):
        if not condition:
            raise RfDesignError('PROCESS_PROJECTION_INVALID',message,'process_geometry')
    def finite(value):
        return type(value) in (int,float) and math.isfinite(value)
    require(isinstance(projection,dict),'projection must be a record')
    require(projection.get('schema')=='metahz.rfic-array-process-projection/1'
        and projection.get('units')=='m' and projection.get('physical_qualified') is False
        and projection.get('fabrication_ready') is False and projection.get('solver_admission')=='blocked',
        'an unqualified SI display projection is required')
    identifier(projection.get('artifact_id'),'process_geometry.artifact_id')
    compound=validate_compound(projection['compound'],projection['artifact_id']) if 'compound' in projection else None
    if compound:
        require(projection.get('architecture')=='monolithic_on_die' and projection.get('z_translation_m')==0
                and 'whitebox' not in projection,'compound must retain an unplaced XY-only source frame')
    layers=projection.get('source_layers',[])
    require(isinstance(layers,list) and 1<=len(layers)<=128,'bounded source layers required')
    layer_ids=set()
    for layer in layers:
        require(isinstance(layer,dict) and isinstance(layer.get('id'),str) and layer['id'] not in layer_ids,'unique layer IDs required')
        if layer.get('role')=='source_mask_2d':
            require(layer.get('z_min_m') is None and layer.get('thickness_m') is None and layer.get('material') is None,
                    '2D source masks must not invent elevation, thickness or material')
        else:
            require(finite(layer.get('z_min_m')) and finite(layer.get('thickness_m')) and layer['thickness_m']>0,'positive source layer thickness required')
        layer_ids.add(layer['id'])
    masters=projection.get('masters',{})
    require(isinstance(masters,dict) and 1<=len(masters)<=32,'bounded geometry masters required')
    total=0
    for mid,master in masters.items():
        require(master.get('id')==mid,'master ID mismatch')
        if 'source_devices' in master:
            validate_source_devices(master['source_devices'], master.get('source_component_id'))
        polygons=master.get('polygons',[])
        require(isinstance(polygons,list) and (bool(polygons) if compound is None else not polygons),'generated polygons or exact compound source masks required')
        ids=set()
        masks=master.get('mask_polygons_2d',[])
        require(isinstance(masks,list),'2D masks must be an explicit list')
        if compound is not None:require(bool(masks),'compound masters must retain actual 2D source masks')
        if 'source_devices' in master:
            owners = {p.get('source_instance_id') for p in polygons + masks if isinstance(p, dict)}
            require(all(device['id'] in owners for device in master['source_devices']),
                    'source device has no exact polygon ownership')
        mask_objects={id(p) for p in masks}
        for polygon in polygons+masks:
            require(isinstance(polygon.get('id'),str) and polygon['id'] not in ids,'unique polygon IDs required')
            ids.add(polygon['id'])
            require(polygon.get('layer_id') in layer_ids and polygon.get('external_em_included') is False,'polygon must retain its source layer and blocked EM ownership')
            layer=next(l for l in layers if l['id']==polygon['layer_id'])
            if id(polygon) in mask_objects:
                require(layer.get('role')=='source_mask_2d' and polygon.get('z_min_m') is None
                    and polygon.get('thickness_m') is None and polygon.get('render_scope')=='top_view_only',
                    '2D masks must remain nonextruded source polygons')
            else:
                require(layer.get('role')!='source_mask_2d' and finite(polygon.get('z_min_m'))
                    and finite(polygon.get('thickness_m')) and polygon['thickness_m']>0,'invalid polygon elevation')
            holes=polygon.get('holes_m')
            require(isinstance(holes,list),'polygon holes must be explicit')
            for ring in [polygon.get('outer_m')]+holes:
                require(isinstance(ring,list) and 3<=len(ring)<=10000,'bounded polygon ring required')
                total+=len(ring)
                require(total<=1_000_000,'display vertex ceiling exceeded')
                require(all(isinstance(p,list) and len(p)==2 and all(finite(v) for v in p) for p in ring),'finite SI vertices required')
    instances=projection.get('instances',[])
    require(isinstance(instances,list) and 1<=len(instances)<=32,'bounded instances required')
    ids=set()
    for instance in instances:
        cid=instance.get('component_id')
        require(isinstance(cid,str) and (cid in COMPOUND_MEMBERS+(COMPOUND_ROUTE,) if compound else re.fullmatch(r'(pa|pc)_ch_(0[0-9]|1[0-5])',cid)) and cid not in ids,'unique source component IDs required')
        ids.add(cid)
        require(instance.get('channel_id')==('ch_00' if compound else cid[3:]) and instance.get('body_id')==(None if compound else 'die')
            and instance.get('master_id') in masters,'component, channel or host binding mismatch')
        require(instance.get('rotation_rad')==0 and instance.get('scale')==1,'only unscaled source geometry is admitted')
        shift=instance.get('translation_m')
        require(isinstance(shift,list) and len(shift)==3 and all(finite(v) for v in shift),'finite SI placement required')
        if compound:
            source=compound['source_parent'];member=next(r for r in compound['occurrences'] if r['component_id']==cid)
            expected=[(n-source['display_origin_dbu'][axis])*source['dbu_um']*1e-6 for axis,n in enumerate(member['source_translation_dbu'])]+[0.]
            require(shift==expected and instance.get('replaces_shape_id') is None,'compound cannot replace a die footprint or change its source translation')
            require(masters[instance['master_id']].get('source_component_id')==cid,'compound master must keep its source owner')
            box=compound['fit_source']['reservation_bounds_um']
            for polygon in masters[instance['master_id']]['mask_polygons_2d']:
                for point in [point for ring in [polygon['outer_m']]+polygon['holes_m'] for point in ring]:
                    xy=[(point[j]+shift[j])*1e6 for j in (0,1)]
                    require(all(box[j]-1e-9<=xy[j]<=box[j+2]+1e-9 for j in (0,1)),'compound exceeds recorded source phase reservation')
            ports=instance.get('source_ports')
            require(isinstance(ports,list) and len(ports)<=256 and all(isinstance(p,dict) for p in ports),'bounded original source ports required')
            nodes=[0]
            def raw(value,depth=0):
                nodes[0]+=1
                require(depth<=32 and nodes[0]<=200000,'source port record bounds exceeded')
                if isinstance(value,dict):
                    require(all(isinstance(k,str) and 0<len(k)<=1000 for k in value),'source port keys')
                    for v in value.values():raw(v,depth+1)
                elif isinstance(value,list):
                    for v in value:raw(v,depth+1)
                else:require(value is None or type(value) is bool or finite(value) or isinstance(value,str) and len(value)<=16384,'source port finite JSON required')
            raw(ports)
            terminals=instance.get('terminals');require(isinstance(terminals,list) and len(terminals)<=2048,'bounded source terminals required')
            tids=set()
            for terminal in terminals:
                require(isinstance(terminal,dict) and isinstance(terminal.get('id'),str) and 0<len(terminal['id'])<=1000 and terminal['id'] not in tids
                        and terminal.get('component_id')==cid,'unique compound terminal owner required')
                tids.add(terminal['id'])
                position=terminal.get('position_m');polygon=terminal.get('polygon_um')
                require(isinstance(position,list) and len(position)==2 and all(finite(v) for v in position)
                        and isinstance(polygon,list) and 3<=len(polygon)<=10000
                        and all(isinstance(p,list) and len(p)==2 and all(finite(v) for v in p) for p in polygon),'finite source terminal contour required')
                total+=len(polygon)
                require(total<=1_000_000,'display vertex ceiling exceeded')
                require(all(box[j]-1e-9<=p[j]<=box[j+2]+1e-9 for p in polygon for j in (0,1)),'source terminal outside phase reservation')
                require(all(box[j]-1e-9<=position[j]*1e6<=box[j+2]+1e-9 for j in (0,1)),'source display anchor outside phase reservation')
                circuit=terminal.get('circuit_binding')
                require(all(isinstance(terminal.get(k),str) and 0<len(terminal[k])<=1000 for k in ('terminal','layer','external_routing'))
                        and isinstance(circuit,dict) and all(isinstance(circuit.get(k),str) and 0<len(circuit[k])<=1000 for k in ('device','pin','net')),'source terminal intent annotation required')
                require(circuit.get('physical_net_verified') is False and terminal.get('is_wave_port',False) is False
                        and 'position_3d_m' not in terminal,'compound source annotation cannot become verified or elevated port')
    if compound:
        require([i['component_id'] for i in instances]==[i['component_id'] for i in compound['occurrences']],'compound instances differ from source occurrence order')
        require(len(masters)==len(instances) and set(masters)=={i['master_id'] for i in instances},'compound must retain exactly its source occurrence masters')
        require(all(layer.get('role')=='source_mask_2d' for layer in layers),'compound layers must remain source XY masks')
    if 'routing_audit_summary' in projection:
        audit=projection['routing_audit_summary']
        require(isinstance(audit,dict) and audit.get('solver_dispatch_permitted') is False
            and audit.get('physical_qualified') is False,'routing audit must retain blocked physical qualification')
        require(audit.get('component_count')==len(instances) and audit.get('master_count')==len(masters),
                'routing summary component/master counts differ')
        counts=('terminal_contact_count','missing_contact_count','open_net_count','unexpected_join_count',
            'incomplete_via_count','unassigned_external_group_count','missing_device_terminal_count','blocked_component_count')
        require(all(type(audit.get(name)) is int and 0<=audit[name]<=1_000_000 for name in counts),
                'bounded nonnegative routing counts required')
        require(audit['blocked_component_count']<=len(instances) and audit['missing_contact_count']<=audit['terminal_contact_count'],
                'routing counts inconsistent')
        require(isinstance(audit.get('blocker_codes'),list) and len(audit['blocker_codes'])<=64
            and all(isinstance(code,str) and re.fullmatch(r'[A-Z][A-Z0-9_]{0,95}',code) for code in audit['blocker_codes']),
                'bounded routing blocker codes required')
        require(audit.get('counts_scope')=='instance_weighted; each repeated master counts once per canonical instance'
            and isinstance(audit.get('scope'),str) and 0<len(audit['scope'])<=2000,'routing scope must be explicit')
    if binding is not None:
        validate_binding(binding)
        require(all(projection.get(name)==binding[name] for name in ('artifact_id','source_revision_id','architecture','technology_ref')),
                'artifact identity differs from canonical binding')
        require(same(projection.get('compound'),binding.get('compound')),'compound binding differs')
        if compound:require(same(projection.get('source_input'),binding['source_input']),'compound source inputs differ')
        require((ids==set(binding['component_ids']) if compound is None else binding['component_ids']==['ch_00']) and projection.get('fit_passed') is True
                and not projection.get('fit_issues') and all(i.get('fits_reserved_footprint') is True for i in instances),
                'bound candidate has missing components or failed fit')
    return projection
