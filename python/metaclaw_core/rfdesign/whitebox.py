"""One-source device/circuit/layout identity compiler, without solver imports.

Primitive compact models are an admitted boundary. Cell-level behavioral gain,
ideal state multipliers, anonymous imported networks and opaque macros are not.
This compiler proves source consistency, never foundry or RF qualification.
"""
from copy import deepcopy
import math
import re
from .design import effective_parameters, instance_by_id
from .process_geometry import source_input, validate_projection
from .project import validate_project
from .records import closed, has_errors, same
from .units import validate_quantity

VERSION='1.0.0'
SCHEMA='metahz.rfdesign-whitebox/v1'
PASSIVE={'resistor','capacitor','inductor','transmission_line','interconnect','via'}
ACTIVE={'mos','hbt','bjt','diode','mos_transistor','bipolar_transistor'}
TOKEN=re.compile(r'[A-Za-z_][A-Za-z0-9_.]*\Z|0\Z')
ALLOWED_ORIGINS={'admitted_local_pdk','declared_fixture'}


def _token(value,label):
    if not isinstance(value,str) or len(value)>200 or not TOKEN.fullmatch(value):
        raise ValueError('Unsafe or missing '+label)
    return value


def _unique(rows,key,label):
    if not isinstance(rows,list) or len(rows)>4096:raise ValueError('Bounded '+label+' list required')
    result={};folded=set()
    for row in rows:
        if not isinstance(row,dict):raise ValueError('Record required in '+label)
        value=_token(row.get(key),label+' identity')
        if value.casefold() in folded:raise ValueError('Duplicate case-insensitive '+label+' identity '+value)
        folded.add(value.casefold())
        result[value]=row
    return result


def project_binding(project):
    return {'project_id':project['project_id'],'design_id':project['design_id'],
        'design_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture']}


def _pack_objects(record):
    """Intern repeated exact master-polygon ID lists, preserving their order."""
    table={};lookup={}
    def pack(value):
        if isinstance(value,list):return [pack(v) for v in value]
        if not isinstance(value,dict):return value
        result={k:pack(v) for k,v in value.items() if k!='object_ids'}
        if 'object_ids' in value:
            ids=value['object_ids'];key=tuple(ids)
            if key not in lookup:
                identity='objects_'+format(len(table),'04d');lookup[key]=identity;table[identity]=list(ids)
            result.update(object_set_id=lookup[key],object_count=len(ids))
        return result
    result=pack(record);result['physical_object_sets']=table
    return result


def _source_cells(artifact):
    table=artifact.get('physical_object_sets')
    if not isinstance(table,dict) or len(table)>4096:raise ValueError('Bounded physical object set table required')
    if any(not isinstance(v,list) or len(v)>100000 or any(not isinstance(i,str) for i in v) for v in table.values()):
        raise ValueError('Invalid physical object identity set')
    def unpack(value):
        if isinstance(value,list):return [unpack(v) for v in value]
        if not isinstance(value,dict):return value
        result={k:unpack(v) for k,v in value.items() if k not in ('object_set_id','object_count')}
        if 'object_set_id' in value:
            ids=table.get(value['object_set_id'])
            if ids is None or value.get('object_count')!=len(ids):raise ValueError('Physical object set reference/count differs')
            result['object_ids']=list(ids)
        return result
    return unpack(artifact.get('source_cells'))


def _primitive(record):
    closed(record,'primitive',('id','family','origin','process_ref','model_ref','model_terminal_order',
        'physical_terminal_names','pcell_ref','parameter_rules','owned_effects','domain','spice'))
    _token(record['id'],'primitive ID')
    if record['family'] not in PASSIVE|ACTIVE:raise ValueError('Opaque or behavioral primitive is prohibited: '+record['id'])
    if record['origin'] not in ALLOWED_ORIGINS:raise ValueError('External/copied primitive origin is not admitted')
    if record['origin']=='declared_fixture' and record['family'] not in PASSIVE:
        raise ValueError('Active devices cannot be declared fixtures')
    pins=record['model_terminal_order']
    if not isinstance(pins,list) or not 2<=len(pins)<=12 or len(set(pins))!=len(pins):
        raise ValueError('Complete ordered model pins required')
    for pin in pins:
        if not isinstance(pin,str) or not (TOKEN.fullmatch(pin) or re.fullmatch(r'[0-9]{1,3}',pin)):
            raise ValueError('Unsafe model pin')
    if not isinstance(record['physical_terminal_names'],list):raise ValueError('Physical terminal inventory required, including known omissions')
    if record['family'] in ACTIVE and (not record['process_ref'] or not record['model_ref']):
        raise ValueError('Active process/model binding is required')
    if not isinstance(record['parameter_rules'],dict) or not isinstance(record['owned_effects'],list) or not record['owned_effects']:
        raise ValueError('Explicit parameter rules and owned physical effects required')
    if len(set(record['owned_effects']))!=len(record['owned_effects']):raise ValueError('Duplicate required parasitic effect')
    for effect in record['owned_effects']:_token(effect,'owned effect')
    spice=closed(record['spice'],'spice',('prefix','model','parameters','value_parameter'))
    if spice['prefix'] not in ('X','M','Q','D','R','C','L','T'):
        raise ValueError('Cell-level sources or opaque behavioral cards are prohibited')
    expected={'mos':('X','M'),'hbt':('X','Q'),'bjt':('X','Q'),'diode':('X','D'),
        'mos_transistor':('X','M'),'bipolar_transistor':('X','Q'),
        'resistor':('X','R'),'capacitor':('X','C'),'inductor':('X','L'),'transmission_line':('X','T'),
        'interconnect':('X',),'via':('X',)}
    if spice['prefix'] not in expected[record['family']]:raise ValueError('Primitive family and executable card disagree')
    if spice['model'] is not None:_token(spice['model'],'model token')
    if spice['prefix'] in ('X','M','Q','D') and not spice['model']:raise ValueError('Model token required')
    if spice['model']!=record['model_ref']:raise ValueError('Executable model differs from declared primitive identity')
    if not isinstance(spice['parameters'],dict):raise ValueError('Typed parameter-to-model map required')
    for key,value in spice['parameters'].items():_token(key,'parameter');_token(value,'model parameter')
    if len(set(spice['parameters'].values()))!=len(spice['parameters']):raise ValueError('Duplicate model parameter mapping')
    return record


def _parameters(device,primitive):
    actual=device['parameters'];rules=primitive['parameter_rules']
    if not isinstance(actual,dict) or set(actual)!=set(rules):raise ValueError('Device parameters differ from declared primitive rules')
    result={};unbound=[]
    for name,rule in rules.items():
        _token(name,'parameter');closed(rule,'parameter_rule',('unit','quantity_kind','minimum','maximum','integer'))
        q=validate_quantity(actual[name])
        if q['unit']!=rule['unit'] or q['quantity_kind']!=rule['quantity_kind'] or q!=actual[name]:
            raise ValueError('Device parameter must retain canonical SI quantity: '+name)
        if type(rule['integer']) is not bool:raise ValueError('Parameter integer policy must be explicit')
        if rule['integer'] and (type(q['value']) is bool or q['value']!=int(q['value'])):
            raise ValueError('Discrete device parameter is nonintegral: '+name)
        low,high=rule['minimum'],rule['maximum']
        if low is None or high is None:unbound.append(name)
        for bound in (low,high):
            if bound is not None and (type(bound) not in (int,float) or not math.isfinite(bound)):
                raise ValueError('Invalid legal parameter bound')
        if low is not None and high is not None and low>high:raise ValueError('Reversed parameter domain')
        if low is not None and q['value']<low or high is not None and q['value']>high:
            raise ValueError('Device parameter outside declared legal domain: '+name)
        if (primitive['origin']=='declared_fixture' and primitive['family'] in ('resistor','capacitor','inductor')
                and name==primitive['spice']['value_parameter'] and q['value']<=0):
            raise ValueError('Passive diagnostic values must be positive')
        result[name]=deepcopy(q)
    mapped=set(primitive['spice']['parameters'])
    scalar=primitive['spice']['value_parameter']
    if scalar is not None:mapped.add(scalar)
    if mapped!=set(actual):raise ValueError('Every parameter must drive exactly one circuit value')
    if scalar is not None and scalar in primitive['spice']['parameters']:raise ValueError('Scalar parameter is counted twice')
    return result,unbound


def _scope(cid,name):return cid+'.'+_token(name,'local identity')


def _netlist(cid,pins,devices,primitives):
    external={p['net']:p['name'] for p in pins}
    if len(external)!=len(pins):raise ValueError('Distinct external pins must not silently alias')
    def net(name):return external.get(name,name)
    lines=['* Generated from the same inspected DeviceIR; diagnostic until physical gates pass.',
        '.subckt '+cid+' '+' '.join(p['name'] for p in pins)]
    for d in devices:
        primitive=primitives[d['primitive_id']];spice=primitive['spice']
        words=[spice['prefix']+d['local_id']]+[net(d['local_connections'][p]) for p in primitive['model_terminal_order']]
        scalar=spice['value_parameter']
        if scalar is not None:words.append(format(d['parameters'][scalar]['value'],'.17g'))
        if spice['model'] is not None:words.append(spice['model'])
        words.extend(name+'='+format(d['parameters'][key]['value'],'.17g') for key,name in spice['parameters'].items())
        lines.append(' '.join(words))
    lines.append('.ends '+cid)
    return '\n'.join(lines)+'\n'


def _layout_index(project,projection):
    if projection is None:return {},{},None
    binding=project.get('process_geometry_binding')
    candidate=(projection.get('source_revision_id')==project['revision']['design_revision_id']
        and same(projection.get('source_input'),source_input(project)))
    validate_projection(projection,binding=None if candidate else binding)
    if projection['architecture']!=project['architecture']:raise ValueError('Layout architecture differs')
    if not candidate and binding is None:raise ValueError('Layout needs exact candidate source or authoritative process binding')
    from .process_geometry import current
    if not candidate and not current(project,binding):raise ValueError('Layout binding is stale for source parameters')
    instances={i['component_id']:i for i in projection['instances']}
    terminals={}
    for instance in instances.values():
        for terminal in instance.get('terminals',[]):
            tid=terminal.get('id')
            if not isinstance(tid,str) or tid in terminals:raise ValueError('Duplicate or missing actual terminal identity')
            terminals[tid]=terminal
    return instances,terminals,projection['artifact_id']


def compile_whitebox(project,*,cells,primitive_bindings,layout_projection=None):
    """Compile canonical component source into inspectable circuit/device records.

    Inputs are data only. This does not execute source strings, open a PDK,
    start a solver, or assert that model/geometry provenance has been qualified.
    """
    if has_errors(validate_project(project)):raise ValueError('Valid canonical project required')
    same(cells,cells);same(primitive_bindings,primitive_bindings)
    if isinstance(primitive_bindings,dict):primitive_bindings=list(primitive_bindings.values())
    primitives={key:_primitive(row) for key,row in _unique(primitive_bindings,'id','primitive').items()}
    source_cells=_unique(cells,'component_id','component')
    if not source_cells or len(source_cells)>32:raise ValueError('One to32 canonical active component sources required')
    instances,physical_terminals,layout_id=_layout_index(project,layout_projection)
    diagnostics=[];compiled=[]
    def finding(code,cid,message,related=(),severity='error'):
        diagnostics.append({'code':code,'component_id':cid,'message':message,'related_ids':list(related),'severity':severity})
    for cid,cell in source_cells.items():
        closed(cell,'cell',('component_id','family','source','source_revision_id','architecture','source_parameters',
            'external_pins','devices','nets','ownership','unresolved'),('state_biases','ports','supplies','keepouts','validity_domain'))
        instance=instance_by_id(project['design'],cid)
        if not re.fullmatch(r'(pa|pc)_ch_(0[0-9]|1[0-5])',cid):raise ValueError('Canonical PA/phase component required')
        family='amplifier' if cid.startswith('pa_') else 'phase_cell'
        if cell['family']!=family or cell['architecture']!=project['architecture'] or cell['source_revision_id']!=project['revision']['design_revision_id']:
            raise ValueError('Cell source architecture/revision/family differs')
        parameters=effective_parameters(project['design'],instance['master_id'],cid)
        supplied=cell['source_parameters']
        if not same(supplied,parameters):raise ValueError('Cell source parameters differ from canonical master/instance')
        source=closed(cell['source'],'source',('origin','generator_id','generator_version','recipe_id','recipe_version'))
        if source['origin']!='local_generated':raise ValueError('Copied/external active cell is not local synthesis')
        for key,value in source.items():
            if not isinstance(value,str) or not value:raise ValueError('Complete source lineage required')
        nets=_unique(cell['nets'],'id','net');pins=_unique(cell['external_pins'],'name','external pin')
        for pin in pins.values():
            closed(pin,'external_pin',('name','role','net'))
            if pin['role'] not in ('rf_input','rf_output','supply','bias','return','control','body') or pin['net'] not in nets:
                raise ValueError('External pin has unbound role/net')
        for net in nets.values():closed(net,'net',('id','role'))
        devices=[];terminals=[];required_effects=[];unqualified=[]
        for local,d in _unique(cell['devices'],'id','device').items():
            closed(d,'device '+_scope(cid,local),('id','primitive_id','parameters','connections','layout_ref'))
            if d['primitive_id'] not in primitives:raise ValueError('Unresolved primitive '+_scope(cid,local))
            p=primitives[d['primitive_id']]
            if set(d['connections'])!=set(p['model_terminal_order']):raise ValueError('Missing/extra model terminal on '+_scope(cid,local))
            if any(net not in nets for net in d['connections'].values()):raise ValueError('Device terminal names an undeclared net')
            params,unbound=_parameters(d,p);did=_scope(cid,local)
            if p['origin']=='declared_fixture' or unbound:
                finding('FIXTURE_PRIMITIVE_UNQUALIFIED',cid,'Primitive lacks process-qualified circuit/geometry domain',[did]);unqualified.append(did)
            ref=d['layout_ref']
            if ref is not None:
                closed(ref,'layout_ref',('master_id','device_id','parameter_binding'),('terminal_map','status','object_ids'))
            physical_id=ref['device_id'] if ref else did
            if not physical_id.startswith(cid+'.'):physical_id=_scope(cid,physical_id)
            terminal_map={} if ref is None else ref.get('terminal_map',{})
            if (not isinstance(terminal_map,dict) or not set(terminal_map)<=set(p['model_terminal_order'])
                    or any(not isinstance(v,str) for v in terminal_map.values())):
                raise ValueError('Physical terminal map has unknown model pins')
            if p['physical_terminal_names'] and not set(terminal_map.values())<=set(p['physical_terminal_names']):
                raise ValueError('Physical terminal map invents an absent process terminal')
            links=[]
            for pin in p['model_terminal_order']:
                tid=did+'.'+pin;physical_name=terminal_map.get(pin)
                actual=physical_terminals.get(physical_id+'.'+physical_name) if physical_name else None
                row={'id':tid,'device_id':did,'component_id':cid,'model_pin':pin,'net_id':_scope(cid,d['connections'][pin]),
                    'physical_terminal_id':actual['id'] if actual else None,'physical_geometry':None,'physical_net_verified':False}
                if actual:
                    polygon=actual.get('polygon_um');layer=actual.get('physical_layer_id')
                    if (not isinstance(polygon,list) or not 3<=len(polygon)<=10000 or not layer
                        or any(not isinstance(point,list) or len(point)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in point) for point in polygon)):
                        raise ValueError('Finite physical pin polygon/layer required')
                    row['physical_geometry']={'polygon_m':[[v*1e-6 for v in point] for point in polygon],
                        'layer_id':layer,'position_3d_m':deepcopy(actual.get('position_3d_m')),
                        'contact_check':actual.get('contact_check')}
                    row['physical_net_binding']=deepcopy(actual.get('circuit_binding'))
                    if (actual.get('circuit_binding',{}).get('net')!=d['connections'][pin]
                            or actual.get('circuit_binding',{}).get('pin')!=pin):
                        finding('PHYSICAL_CIRCUIT_TERMINAL_MISMATCH',cid,
                            'Actual process pin circuit correspondence differs from generated primitive intent',[tid,actual['id']])
                    links.append(actual['id'])
                else:finding('PHYSICAL_TERMINAL_UNRESOLVED',cid,'Model terminal has no exact process pin polygon',[tid])
                terminals.append(row)
            if ref is None or not p['pcell_ref']:finding('DEVICE_LAYOUT_UNRESOLVED',cid,'Primitive has no complete layout binding',[did])
            if ref and cid in instances and ref['master_id']!=instances[cid]['master_id']:
                finding('LAYOUT_MASTER_MISMATCH',cid,'Source device references another process geometry master',[did])
            if ref and cid in instances and not same(ref['parameter_binding'],instances[cid].get('parameter_binding')):
                finding('LAYOUT_PARAMETER_BINDING_MISMATCH',cid,'Process parameters differ from generated device source binding',[did])
            devices.append({'id':did,'local_id':local,'component_id':cid,'primitive_id':p['id'],'family':p['family'],
                'parameters':params,'connections':{k:_scope(cid,v) for k,v in d['connections'].items()},
                'local_connections':deepcopy(d['connections']),'model_ref':p['model_ref'],'process_ref':p['process_ref'],
                'pcell_ref':p['pcell_ref'],'layout_ref':deepcopy(ref),'physical_terminal_ids':links,
                'model_terminal_order':list(p['model_terminal_order']),'declared_origin':p['origin']})
            required_effects.extend(did+'.'+effect for effect in p['owned_effects'])
        ownership=[];covered=set()
        device_lookup={d['id']:d for d in devices}
        terminal_ids={t['physical_terminal_id'] for t in terminals if t['physical_terminal_id']}
        object_effects=set()
        for row in cell['ownership']:
            closed(row,'ownership',('effect_id','owner_id','object_ids','boundary_terminal_ids','documentation_ref'),('device_id',))
            effect=row['effect_id'] if row['effect_id'].startswith(cid+'.') else _scope(cid,row['effect_id'])
            if effect in covered:raise ValueError('Duplicate parasitic ownership '+effect)
            if effect not in required_effects:raise ValueError('Unknown parasitic effect '+effect)
            owner=row['owner_id'] if row['owner_id'].startswith(cid+'.') else _scope(cid,row['owner_id'])
            if owner not in device_lookup or not effect.startswith(owner+'.'):raise ValueError('Effect ownership crosses primitive boundary '+effect)
            if not isinstance(row['object_ids'],list) or not isinstance(row['boundary_terminal_ids'],list):raise ValueError('Explicit physical ownership lists required')
            if len(set(row['object_ids']))!=len(row['object_ids']) or len(set(row['boundary_terminal_ids']))!=len(row['boundary_terminal_ids']):raise ValueError('Duplicate physical ownership identity')
            if not set(row['boundary_terminal_ids'])<=terminal_ids:raise ValueError('Ownership references unknown physical terminal')
            ref=device_lookup[owner]['layout_ref'] or {}
            if not set(row['object_ids'])<=set(ref.get('object_ids',[])):raise ValueError('Ownership references another primitive geometry')
            if layout_projection is not None and cid in instances:
                master=layout_projection['masters'][instances[cid]['master_id']]
                shapes={s['id']:s for s in master['polygons']+master.get('mask_polygons_2d',[])}
                for oid in row['object_ids']:
                    if oid not in shapes:raise ValueError('Unknown process ownership object '+oid)
                    shape_device=shapes[oid].get('source_instance_id','').replace(master['source_component_id'],cid,1)
                    if shape_device!=ref.get('device_id'):raise ValueError('Physical ownership object belongs to a different device')
                    pair=(oid,effect.rsplit('.',1)[-1])
                    if pair in object_effects:raise ValueError('Physical effect counted by two owners')
                    object_effects.add(pair)
            covered.add(effect)
            if not row['documentation_ref']:finding('PARASITIC_DOCUMENTATION_UNRESOLVED',cid,'Ownership boundary lacks source documentation',[effect])
            ownership.append(dict(deepcopy(row),effect_id=effect,owner_id=owner))
        for effect in sorted(set(required_effects)-covered):finding('PARASITIC_OWNER_MISSING',cid,'Required primitive effect has no unique owner',[effect])
        active=[d for d in devices if d['family'] in ACTIVE-{'diode'}]
        if not active:raise ValueError('Active cell contains no transistor path: '+cid)
        # Every active pin participates in the declared circuit; isolated dummy
        # devices cannot establish function or hide behavioral gain (prohibited above).
        used={net:0 for net in nets}
        for d in devices:
            for net in d['local_connections'].values():used[net]+=1
        external_nets={p['net'] for p in pins.values()}
        for d in active:
            if not any(used[n]>1 or n in external_nets for n in d['local_connections'].values()):
                raise ValueError('Disconnected dummy transistor '+d['id'])
            excluded={p['net'] for p in pins.values() if p['role'] in ('return','body','supply','bias','control')}
            signal_nodes={n for pin,n in d['local_connections'].items()
                if pin not in ('bn','b','g') or d['family'] in ('hbt','bjt','bipolar_transistor') and pin=='b'}-excluded
            if not signal_nodes:raise ValueError('Dummy transistor has no signal terminal '+d['id'])
        states=deepcopy(cell.get('state_biases',[]))
        if family=='phase_cell':
            if not isinstance(states,list) or len(states)!=2 or [s.get('bit') for s in states]!=[0,1]:raise ValueError('Two explicitly ordered switch bias states required')
            if set(states[0]['biases'])!=set(states[1]['biases']) or not states[0]['biases'] or same(states[0]['biases'],states[1]['biases']):raise ValueError('Both real switch-bias states must differ on the same controls')
            for state in states:
                closed(state,'state',('bit','biases'))
                for net,q in state['biases'].items():
                    if net not in nets or validate_quantity(q)['quantity_kind']!='voltage':raise ValueError('State bias needs bound net and voltage')
        supplies=deepcopy(cell.get('supplies',[]))
        if not isinstance(supplies,list):raise ValueError('Explicit external supply bindings required')
        supply_nets=set()
        for supply in supplies:
            closed(supply,'supply',('net','voltage','reference_net','source_role'))
            if (supply['net'] not in nets or supply['reference_net'] not in nets
                    or supply['net']==supply['reference_net'] or supply['net'] in supply_nets
                    or supply['source_role']!='external_dc'):
                raise ValueError('Supply must identify unique external DC signal and return nets')
            if validate_quantity(supply['voltage'])['quantity_kind']!='voltage':raise ValueError('Supply must carry a typed voltage')
            supply_nets.add(supply['net'])
        expected_supply_nets={p['net'] for p in pins.values() if p['role'] in ('supply','bias')}
        if supply_nets!=expected_supply_nets:
            finding('DC_SUPPLY_STIMULUS_UNDECLARED',cid,'Declared external DC supply/bias nets lack exact voltage/reference stimuli')
        for reason in cell['unresolved']:
            if isinstance(reason,dict):
                closed(reason,'unresolved',('code','detail'),('device_id','terminal'))
                if not all(isinstance(reason[k],str) and reason[k] for k in ('code','detail')):raise ValueError('Explicit unresolved code/detail required')
                finding(reason['code'],cid,reason['detail'],[reason['device_id']] if reason.get('device_id') else [])
            elif isinstance(reason,str) and reason:finding('SOURCE_DEPENDENCY_UNRESOLVED',cid,reason)
            else:raise ValueError('Explicit unresolved reason required')
        finding('MODEL_AUTHENTICITY_NOT_VERIFIED',cid,
            'Local PDK origin, generator identity and model pin declarations are inputs; no executable model source authenticity audit was performed',severity='warning')
        finding('PHYSICAL_CHECKS_REQUIRED',cid,'Actual device-aware extraction, routing, DRC/LVS and functional native cases remain required',severity='warning')
        interface={'external_pins':deepcopy(list(pins.values())),'terminals':deepcopy(terminals),
            'ports':deepcopy(cell.get('ports',[])),'supplies':supplies,
            'keepouts':deepcopy(cell.get('keepouts',[])),'validity_domain':deepcopy(cell.get('validity_domain'))}
        issues=[d for d in diagnostics if d['component_id']==cid]
        extraction={'status':'blocked','solver_dispatch_permitted':False,
            'device_boundaries':[{'device_id':d['id'],'model_terminal_order':d['model_terminal_order'],
                'physical_terminal_order':[next(t['physical_terminal_id'] for t in terminals if t['id']==d['id']+'.'+p)
                    for p in d['model_terminal_order']],
                'missing_model_pins':[p for p in d['model_terminal_order'] if next(t['physical_terminal_id'] for t in terminals if t['id']==d['id']+'.'+p) is None],
                'owned_effect_ids':[e for e in required_effects if e.startswith(d['id']+'.')],
                'missing_effect_ids':[e for e in required_effects if e.startswith(d['id']+'.') and e not in covered],
                'reference_planes':None,'wave_reference_impedances_ohm':None,
                'external_em_admitted_object_ids':[]}
                for d in devices],
            'reasons':['Physical compact-model access boundary and process extraction ownership need verification',
                'Device pins are not automatically wave ports; signal/return reference planes and normalization are not admitted',
                'Process connectivity, device recognition, DRC/LVS and shared stack remain unverified'],
            'declared_ownership':deepcopy(ownership)}
        circuit=_netlist(cid,list(pins.values()),devices,primitives)
        from .circuit_source import inspect_circuit_source
        inspection=inspect_circuit_source(circuit,top=cid,primitive_signatures={p['spice']['model']:p['model_terminal_order']
            for p in primitives.values() if p['spice']['model'] is not None})
        compiled.append({'component_id':cid,'channel_id':cid[3:],'family':family,'source':deepcopy(source),
            'source_parameters':deepcopy(parameters),
            'devices':devices,'nets':[dict(deepcopy(n),id=_scope(cid,n['id'])) for n in nets.values()],
            'external_pins':deepcopy(list(pins.values())),'terminals':terminals,'interface':interface,
            'ownership':ownership,'extraction_partition':extraction,'state_biases':states,'circuit_text':circuit,
            'circuit_inspection':inspection,
            'status':'source_valid' if not any(d['severity']=='error' for d in issues) else 'inspectable_incomplete',
            'physical_qualified':False,'adoption_ready':False,'model_authenticity_verified':False,'diagnostics':issues})
    return _pack_objects({'schema':SCHEMA,'compiler_version':VERSION,'binding':project_binding(project),'source_projection':source_input(project),
        'components':compiled,'source_cells':deepcopy(cells),'primitive_bindings':deepcopy(list(primitives.values())),
        'layout_artifact_id':layout_id,'diagnostics':diagnostics,'native_jobs_launched':0,
        'model_authenticity_verified':False,
        'status':'inspectable','physical_qualified':False,'fabrication_ready':False,
        'evidence_scope':'source and identity checks only; no compact model, device recognition, DRC/LVS or RF qualification'})


def current(project,artifact):
    """Exact revision plus canonical effective-source match; never authenticates a file."""
    return (isinstance(artifact,dict) and artifact.get('schema')==SCHEMA
        and artifact.get('binding')==project_binding(project)
        and same(artifact.get('source_projection'),source_input(project)))


def validate_whitebox(project,artifact,*,layout_projection=None):
    """Regenerate an immutable projection from its captured source recipe data.

    Artifact consistency is not model authentication. An artifact with physical
    links requires the exact layout projection; caller-supplied booleans cannot
    admit additional evidence or an external solver job.
    """
    if not current(project,artifact):raise ValueError('White-box artifact is stale or belongs to another canonical project')
    if artifact.get('layout_artifact_id') is not None and layout_projection is None:
        raise ValueError('Exact linked layout projection required to validate white-box physical identities')
    expected=compile_whitebox(project,cells=_source_cells(artifact),
        primitive_bindings=artifact.get('primitive_bindings'),layout_projection=layout_projection)
    if not same(expected,artifact):raise ValueError('White-box artifact differs from deterministic source/device/circuit compilation')
    return artifact
