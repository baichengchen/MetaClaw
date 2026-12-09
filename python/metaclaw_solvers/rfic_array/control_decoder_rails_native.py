"""Read actual routed-decoder native records; never dispatch or qualify RF.

Source transistor graphs, source/saved hard-Metal1 islands, semiconductor net
names and strict raw/saved replay are retained as separate evidence layers.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign.records import same
from . import control_decoder_rails as routes,control_decoder as decoder
from . import extraction_profile,extraction_request,extraction_backend,extraction_database as database
from .extraction_queries import _read

SCHEMA='metahz.rfic-decoder-local-rail-native-assessment/1'
SCOPE='Exact14 original base-MOS W/L and local cell graphs plus finite source/saved Metal1 rail partitions; no complete decoder signals, body-domain, diffusion, timing, RF or parent qualification'


def _expected_partition(record):
    rows=record['instances'];variant=record['rail_plan']['variant']
    expected=[[pin['id']] for pin in record['terminals'] if pin['terminal'] not in ('VDD','VSS')]
    expected.append([row['id']+'.VSS' for row in rows]);vdd=[row['id']+'.VDD' for row in rows]
    expected += [vdd] if variant=='positive' else [[vdd[0]],vdd[1:]]
    return sorted(sorted(group) for group in expected)


def _oracle(record):
    source_version=routes._source_version(record)
    if (record.get('schema')!=routes.SCHEMA
        or record.get('status')!='generated_local_rails_unqualified' or record.get('native_status')!='NOT_EXECUTED'
        or record.get('drc_status')!='NOT_EXECUTED' or record.get('parent_transform') is not None
        or any(record.get(k) is not False for k in ('signal_routes_connected','external_supply_connected','body_domain_qualified','parent_adopted','physical_qualified','rf_qualified'))
        or record.get('top_cell')!=decoder.TOP or record['rail_plan'].get('variant') not in routes.VARIANTS):
        raise ValueError('Exact original unqualified decoder-rail source required')
    # Independently reconstruct the full source pin interface, not a saved
    # result-derived expectation. Geometry build/verify remains the outer gate.
    routes._pins(dict(schema=decoder.SCHEMA,version=source_version,dbu_um=record['dbu_um'],
        instances=record['instances'],terminals=record['terminals']))
    expected=_expected_partition(record)
    if not same(expected,record['rail_plan']['expected_pin_partition']) or not same(expected,record['rail_plan']['source_geometry_partition']):
        raise ValueError('Frozen source rail partition differs from independent intent')
    if source_version==decoder.WELL_SPACING_VERSION and (record['rail_plan'].get('version')!=record['version'] or record['rail_plan'].get('source_decoder_version')!=source_version):raise ValueError('Exact rail plan/source version required')
    value=dict(schema='metahz.rfic-decoder-local-rail-oracle/1',version=record['version'],
        artifact_id=record['artifact_id'],source_artifact_id=record['source_artifact_id'],source_binding=record['source_binding'],
        variant=record['rail_plan']['variant'],expected_devices=[dict(occurrence_id=row['id'],source=decoder.oracle(row['cell_type'])) for row in record['instances']],
        expected_device_count=14,terminals=record['terminals'],expected_metal1_pin_partition=expected,
        intended_signal_graph_unrouted=True,scope=routes.SCOPE,physical_qualified=False,rf_qualified=False)
    if source_version==decoder.WELL_SPACING_VERSION:value['source_decoder_version']=source_version
    return value


def assess(record,devices,pin_support,saved_partition,*,stage):
    """Source-constrained14-device matching; synthetic inputs are tests only."""
    frozen=_oracle(record);issues=[];wanted=[];fixed={};groups=[]
    if (stage.get('policy')!='source-grid-base-mos-wl-graph/v1' or stage.get('status')!='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH'
        or stage.get('issues')!=[] or stage.get('strict_inventory_replay_promoted') is not False):issues.append('SCOPED_RAW_SAVED_STAGE_RELATION_UNAVAILABLE')
    pins={p['id']:p for p in record['terminals']}
    if set(pin_support)!=set(pins):issues.append('FINITE_PIN_INVENTORY_CHANGED')
    for key,pin in pins.items():
        support=pin_support.get(key,[])
        if not isinstance(support,list) or len(support)!=1 or not isinstance(support[0],str) or not support[0]:issues.append('FINITE_PIN_SUPPORT_UNAVAILABLE:'+key)
        else:fixed[key]=support[0]
    # Only same-kind power pins may share native semiconductor membership.
    # Signals remain unrouted; shared VDD labels never prove a rail bridge.
    by_net={}
    for key,net in fixed.items():by_net.setdefault(net,[]).append(key)
    for keys in by_net.values():
        roles={pins[key]['terminal'] for key in keys}
        if len(keys)>1 and roles not in ({'VDD'},{'VSS'}):issues.append('UNINTENDED_EXTERNAL_PIN_NATIVE_ALIAS')
    for occurrence in frozen['expected_devices']:
        for device in occurrence['source']['source_devices']:
            wanted.append(dict(id=occurrence['occurrence_id']+'.'+device['id'],occurrence_id=occurrence['occurrence_id'],
                family=device['family'],parameters=device['parameters'],terminals={role:occurrence['occurrence_id']+'.'+net for role,net in device['terminals'].items()}))
    units=extraction_profile.FAMILIES['sg13_lv_nmos']['parameter_units'];actual=[]
    if len(devices)!=14 or len({d.get('id') for d in devices})!=14:issues.append('EXACT14_DISTINCT_DEVICES_REQUIRED')
    for device in devices:
        params={p['name']:p['value'] for p in device['parameters']};terms={t['role']:t['net_id'] for t in device['terminals']}
        if (not isinstance(device.get('id'),str) or not device['id'] or device['family'] not in decoder.controls.FAMILIES
            or set(params)!=set(units) or len(params)!=len(device['parameters']) or set(terms)!=set('DGSB') or len(terms)!=len(device['terminals'])
            or any(p['unit']!=units.get(p['name']) or type(p['value']) not in (int,float) or not math.isfinite(p['value']) or p['value']<0 for p in device['parameters'])
            or any(not isinstance(n,str) or not n for n in terms.values())):issues.append('DEVICE_SCHEMA_OR_UNITS_INVALID')
        actual.append(dict(id=device['id'],family=device['family'],parameters=params,terminals=terms))
    partitions=set()
    def candidates(w,bound,remaining):
        for index in remaining:
            a=actual[index]
            if a['family']!=w['family']:continue
            for swap in (False,True):
                if not decoder.controls.parameter_match(w['parameters'],a['parameters'],swapped=swap):continue
                extended=dict(bound);valid=True
                for role,token in w['terminals'].items():
                    other={'S':'D','D':'S'}.get(role,role) if swap else role;net=a['terminals'][other]
                    if token in extended:
                        if extended[token]!=net:valid=False;break
                    elif net in extended.values():valid=False;break
                    else:extended[token]=net
                if valid:yield index,extended
    def visit(pending,remaining,bound,assigned):
        if len(partitions)>1:return
        if not pending:
            partitions.add(tuple((row['id'],tuple(sorted(actual[index]['id'] for token,index in assigned.items() if token.startswith(row['id']+'.')))) for row in record['instances']))
            return
        choices=[(list(candidates(w,bound,remaining)),w) for w in pending]
        choices.sort(key=lambda item:len(item[0]));options,w=choices[0]
        for index,extended in options:
            visit([p for p in pending if p['id']!=w['id']],[i for i in remaining if i!=index],extended,dict(assigned,**{w['id']:index}))
    if not issues:visit(wanted,list(range(len(actual))),fixed,{})
    if len(partitions)!=1:issues.append('SOURCE_CELL_GRAPHS_UNAVAILABLE_OR_AMBIGUOUS')
    else:groups=[dict(instance_id=key,device_ids=list(ids),source_graph_verified=True) for key,ids in next(iter(partitions))]
    if not same(saved_partition,frozen['expected_metal1_pin_partition']):issues.append('SAVED_METAL1_PIN_ISLAND_PARTITION_MISMATCH')
    rail_names={name:[pin_support.get(row['id']+'.'+name,[]) for row in record['instances']] for name in ('VDD','VSS')}
    return dict(schema='metahz.rfic-decoder-local-rail-assertion/1',assertion='FAIL' if issues else 'PASS',issues=sorted(set(issues)),
        occurrence_graphs=groups,device_count=len(devices),expected_pin_partition=frozen['expected_metal1_pin_partition'],saved_pin_partition=saved_partition,
        rail_saved_net_membership=rail_names,variant=frozen['variant'],gap_observed=not issues if frozen['variant']!='positive' else None,
        hard_rails_connected=not issues and frozen['variant']=='positive',strict_inventory_replay_promoted=False,
        complete_decoder_signal_graph_verified=False,body_access_qualified=False,body_domain_qualified=False,diffusion_parameters_qualified=False,
        driver_timing_qualified=False,external_supply_connected=False,physical_qualified=False,rf_qualified=False,parent_adopted=False,scope=SCOPE)


def _receipt(receipt,request):
    tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED'
        or receipt.get('process_release')!='owned context closed' or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Exact completed stopped owned extraction receipt required')


def _profile_witness(profile,witness):
    seen=set();current=profile
    while True:
        path=Path(current['profile_root']).absolute()
        for p in (path,*path.parents):witness._plain(p)
        if path in seen:raise ValueError('Cyclic native profile provenance')
        seen.add(path);witness.tree(path);witness.file(current['executable'])
        for row in current['files']:witness.file(Path(current['source_root'])/row['path'])
        if 'family_semantics_parent' not in current:break
        current=yaml_io.read_yaml(path/current['family_semantics_parent']['record'])


def _metal_pin_evidence(regions,pins,dbu,api):
    """Full finite pin unions and geometric islands, independent of net names."""
    all_metal=api.Region()
    for region in regions.values():
        if region is None:raise ValueError('Saved Metal1 region unavailable')
        all_metal+=region
    support={}
    for pin in pins:
        face=routes._pin(pin,dbu,api)
        support[pin['id']]=sorted(net for net,region in regions.items() if not face.is_empty() and (face-region).is_empty())
    try:partition=routes._partition(all_metal,pins,dbu,api)
    except ValueError:partition=[]
    return support,partition


def inspect(job,source,*,pdk_source,cancelled=None):
    """Reopen completed immutable native output, never import or dispatch."""
    import pya
    routes._cancel(cancelled);root=Path(job).absolute();source=Path(source).absolute()
    pointer=decoder._capture([source/'rails.json'])
    source_record=json.loads(decoder.driver._text(source/'rails.json'))
    _,_,_,witness=routes._inputs(Path(source_record['source_root']),pdk_source)
    for path in (root,source):
        for item in (path,*path.parents):witness._plain(item)
        witness.tree(path)
    pointer.current()
    record=routes.verify(source,pdk_source=pdk_source,cancelled=cancelled)
    if not same(record,source_record):raise ValueError('Routed source changed during admission')
    frozen=_oracle(record)
    if not same(frozen,json.loads(decoder.driver._text(root/'source-rail-oracle.json'))):raise ValueError('Independently frozen rail oracle changed')
    request=yaml_io.read_yaml(root/'request.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!=record['component_id']
        or request['source_binding']!=record['source_binding'] or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['top_cell']!=decoder.TOP or request['required_families']!=decoder.controls.FAMILIES
        or request['context']!={'mode':'process_fixture','parent_obligations':[]}
        or Path(request['inputs']['layout']['source_path']).resolve()!=source/'decoder.gds'
        or Path(request['inputs']['intended']['source_path']).resolve()!=source/'decoder.cir'):
        raise ValueError('Exact routed-decoder source/request identity required')
    plan=yaml_io.read_yaml(root/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES)
    profile=extraction_profile.validate_profile(plan['profile']);_profile_witness(profile,witness)
    if (not same(plan['request'],request) or request['profile_id']!=profile['profile_id']
        or profile.get('family_semantics_policy')!=extraction_profile.CONTROL_FAMILY_POLICY
        or Path(profile['source_root']).resolve()!=Path(pdk_source).resolve()/'ihp-sg13g2/libs.tech/klayout/tech/lvs'):
        raise ValueError('Original same-process control-family native profile required')
    receipt=yaml_io.read_yaml(root/'execution.yaml',max_bytes=database.MAX_JSON_BYTES)
    _receipt(receipt,request)
    if not same(receipt.get('command'),plan['command']):raise ValueError('Receipt command differs from frozen native plan')
    # Existing collector is read-only: revalidate instrumentation/command,
    # captured source closure and every mandatory native output. No reimport.
    extraction_backend.collect(plan,exit_code=receipt['exit_code'],cancelled=bool(cancelled and cancelled()))
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    if (result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']!=[]):raise ValueError('Complete unreduced recognition-only result required')
    if any(d['code'] not in ('REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE') for d in result['diagnostics']):raise ValueError('Unexpected native diagnostic')
    raw=json.loads(decoder.driver._text(root/'native/raw-extraction.json'))
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat saved-native observation required')
    bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist()
    db.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=decoder.TOP,dbu_um=request['dbu_um'],
        source_bindings=bindings,rule_locators=database.connection_rule_locators(root/'native/deck'),families=profile['families'])
    if 'metal1_con' not in bindings or sum(row['name']=='metal1_con' for row in saved['layers'])!=1:raise ValueError('Actual admitted semantic Metal1 unavailable')
    layer=_read(db,'polygons_by_name','metal1_con');regions={}
    for ci,circuit in enumerate(_read(_read(db,'netlist'),'each_circuit')):
        if _read(circuit,'name')!=decoder.TOP:raise ValueError('Only exact flattened decoder top admitted')
        for net in _read(circuit,'each_net'):
            region=_read(db,'shapes_of_net',net,layer,False)
            if region is None:raise ValueError('Saved Metal1 region unavailable')
            regions[f'saved.c{ci}.n{_read(net,"cluster_id")}']=region
    pin_support,partition=_metal_pin_evidence(regions,record['terminals'],request['dbu_um'],pya)
    expected=[device for occurrence in frozen['expected_devices'] for device in occurrence['source']['source_devices']]
    stage=decoder.controls.stage_relation(raw,saved,source_devices=[dict(family=d['family'],parameters=d['parameters']) for d in expected],source_dbu_um=record['dbu_um'],deck=root/'native/deck')
    assessment=assess(record,stage['projected_saved_devices'],pin_support,partition,stage=stage)
    extraction_request.validate_staged(request,root);pointer.current();witness.current();routes._cancel(cancelled)
    return dict(schema=SCHEMA,artifact_id=record['artifact_id'],source_binding=record['source_binding'],oracle=frozen,
        request_binding={k:request[k] for k in database.IDENTITY},assessment=assessment,external_pin_native_support=pin_support,
        saved_inventory=saved,source_wl_stage_relation=stage,raw_saved_comparison=database.compare(raw,saved),
        raw_diagnostics=deepcopy(raw.get('diagnostics',[])),normalized_diagnostics=deepcopy(result['diagnostics']),
        physical_qualified=False,rf_qualified=False,parent_adopted=False,scope=SCOPE)
