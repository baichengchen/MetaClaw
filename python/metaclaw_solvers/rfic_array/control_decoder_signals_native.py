"""Saved native readback for exact local decoder wires, never a dispatcher."""
from copy import deepcopy
import json
import math
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign.records import same
from . import control_decoder_signals as source, control_decoder_rails_native as rails
from . import extraction_database as database, extraction_request, extraction_backend, extraction_profile
from . import channel_observations as queries, physical_rf_access as support, phase_driver_parent as parent
from .phase_control_stem import CONDUCTIVE_SYMBOLS

SCHEMA='metahz.rfic-decoder-local-signal-native-assessment/1'
SCOPE='Exact14 unchanged local source graphs under three declared signal unions, full native conductor and finite-pin partitions; no sequencing, timing, supply/body-domain, DRC, parent or RF qualification'


def _claims():
    return dict(strict_inventory_replay_promoted=False,diffusion_parameters_qualified=False,body_access_qualified=False,
        body_domain_qualified=False,timing_qualified=False,external_supply_connected=False,parent_adopted=False,physical_qualified=False,rf_qualified=False)


def _expected(record,baseline):
    source_version=source._source_version(record)
    if (record.get('schema')!=source.SCHEMA
        or any(not same(record.get(k),v) for k,v in source._claims().items())
        or record.get('status')!='generated_local_signals_unqualified'
        or baseline.get('schema')!=rails.SCHEMA or baseline['assessment']['assertion']!='PASS'
        or baseline['assessment']['variant']!='positive' or baseline['artifact_id']!=record['source_artifact_id']
        or baseline['source_binding']!=record['source_binding']):raise ValueError('Exact admitted source and positive rail ancestry required')
    if source_version==source.decoder.WELL_SPACING_VERSION:
        if (baseline['oracle'].get('version')!=source.rails.WELL_SPACING_VERSION
            or baseline['oracle'].get('source_decoder_version')!=source_version
            or record['signal_plan'].get('version')!=source.WELL_SPACING_VERSION
            or record['signal_plan'].get('source_decoder_version')!=source_version):raise ValueError('Exact v2 rail/decoder/signal lineage required')
    variant=record['signal_plan']['control'];expected=source.expected_partition(record['terminals'],variant)
    if not same(record['terminals'],baseline['oracle']['terminals']):raise ValueError('All original finite source pins must remain unchanged')
    if not same(expected,record['signal_plan']['expected_pin_partition']) or not same(expected,record['signal_plan']['source_geometry_partition']):raise ValueError('Independent source signal partition changed')
    inventory=baseline['saved_inventory'];oldnets={n['id'] for n in inventory['nets']}
    if len(oldnets)!=len(inventory['nets']) or any(not isinstance(n,str) or not n for n in oldnets):raise ValueError('Distinct baseline native nets required')
    pinmap=baseline['external_pin_native_support'];ids={p['id'] for p in record['terminals']}
    if set(pinmap)!=ids or any(len(ns)!=1 or ns[0] not in oldnets for ns in pinmap.values()):raise ValueError('All14 original full pin supports required')
    body={t['net_id'] for d in inventory['devices'] for t in d['terminals'] if t['role']=='B'}
    allowed=[]
    for name,left,right in source.PAIRS:
        pair=[pinmap[left][0],pinmap[right][0]]
        if len(set(pair))!=2 or set(pair)&body:raise ValueError('Distinct nonbody source signal nets required')
        if variant=='positive' or name!='BIT_N':allowed.append(pair)
    flat=[n for pair in allowed for n in pair]
    if len(flat)!=len(set(flat)):raise ValueError('Declared signal pair identities must be independent')
    classes={n:n for n in oldnets}
    for pair in allowed:
        for n in pair:classes[n]=min(pair)
    return expected,allowed,classes


def _device_rows(record):
    units=extraction_profile.FAMILIES['sg13_lv_nmos']['parameter_units'];result={};nets={n['id'] for n in record['nets']}
    if (record.get('dbu_um')!=.001 or len(record['devices'])!=14 or len(nets)!=len(record['nets'])
        or any(not isinstance(n,str) or not n for n in nets)):raise ValueError('Exact14 source-grid devices and unique native nets required')
    for d in record['devices']:
        params={p['name']:(p['value'],p['unit']) for p in d['parameters']};terms={t['role']:t['net_id'] for t in d['terminals']}
        if (d['id'] in result or d['family'] not in source.decoder.controls.FAMILIES or set(params)!=set(units)|{'rfmode'} or len(params)!=len(d['parameters'])
            or set(terms)!=set('DGSB') or len(terms)!=len(d['terminals']) or any(n not in nets for n in terms.values())
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 or u!=('unknown' if k=='rfmode' else units[k]) for k,(v,u) in params.items())
            or params['rfmode']!=(0,'unknown')):raise ValueError('Exact saved-stage base-MOS parameter/role inventory required')
        result[d['id']]=dict(id=d['id'],family=d['family'],parameters=params,terminals=terms)
    observed={}
    for q in record['terminal_observations']:
        key=(q['device_id'],q['terminal_role'])
        if key in observed or key[0] not in result or key[1] not in 'DGSB' or q['query_status']!='OBSERVED':raise ValueError('Complete distinct observed terminal provenance required')
        if q['net_id']!=result[key[0]]['terminals'][key[1]]:raise ValueError('Device role query/net differs')
        geometry=[]
        for row in q['regions']:
            if not isinstance(row.get('native_layer_name'),str) or not row['native_layer_name']:raise ValueError('Named device support provenance required')
            geometry += [(row['native_layer_name'],database._polygon(p)) for p in row['polygons']]
        if not geometry:raise ValueError('Finite device role provenance required')
        observed[key]=tuple(sorted(geometry))
    if set(observed)!={(did,r) for did in result for r in 'DGSB'}:raise ValueError('All56 device role observations required')
    return result,observed


def _primitive_match(old,current,classes,fixed,*,cancelled=None):
    """Whole-role geometry anchors identity; only declared net unions allowed."""
    left,lq=_device_rows(old);right,rq=_device_rows(current);solutions={}
    def candidates(a,mapping,remaining):
        for did in remaining:
            b=right[did]
            if a['family']!=b['family']:continue
            for swapped in (False,True):
                roles={'S':'D','D':'S'} if swapped else {};parameters={'AS':'AD','AD':'AS','PS':'PD','PD':'PS'} if swapped else {}
                if any(value!=b['parameters'][parameters.get(k,k)] for k,value in a['parameters'].items()):continue
                if any(lq[(a['id'],r)]!=rq[(did,roles.get(r,r))] for r in 'DGSB'):continue
                bound=dict(mapping);valid=True
                for role,oldnet in a['terminals'].items():
                    token=classes[oldnet];newnet=b['terminals'][roles.get(role,role)]
                    if token in bound:
                        if bound[token]!=newnet:valid=False;break
                    elif newnet in bound.values():valid=False;break
                    else:bound[token]=newnet
                if valid:yield did,bound,swapped
    def visit(pending,remaining,mapping,pairs):
        source.rails._cancel(cancelled)
        if len(solutions)>1:return
        if not pending:
            key=tuple(sorted(mapping.items()));solutions[key]=pairs;return
        choices=[(list(candidates(left[did],mapping,remaining)),did) for did in pending];choices.sort(key=lambda x:len(x[0]))
        options,did=choices[0]
        for other,bound,swapped in options:visit([d for d in pending if d!=did],[d for d in remaining if d!=other],bound,pairs+[dict(source_device=did,current_device=other,sd_exchanged=swapped)])
    visit(list(left),list(right),dict(fixed),[])
    if len(solutions)!=1:raise ValueError('Unique source graph/net correspondence unavailable')
    mapped,pairs=next(iter(solutions.items()));mapping=dict(mapped)
    if set(mapping)!=set(classes.values()) or set(mapping.values())!={n['id'] for n in current['nets']}:raise ValueError('Complete native net partition correspondence unavailable')
    return dict(net_map={n:mapping[c] for n,c in classes.items()},device_correspondence=pairs,all14_primitive_roles_and_parameters_preserved=True,
        body_net_partition_preserved=True,device_role_scope='Saved role provenance only; not semiconductor-domain or finite body access',**_claims())


def assess(record,baseline,saved,*,old_regions,regions,pin_support,partition,shape_support,stage,cancelled=None):
    expected,allowed,classes=_expected(record,baseline);issues=[];fixed={}
    if (stage.get('status')!='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH' or stage.get('policy')!='source-grid-base-mos-wl-graph/v1'
        or stage.get('issues')!=[] or stage.get('strict_inventory_replay_promoted') is not False):issues.append('SCOPED_RAW_SAVED_RELATION_UNAVAILABLE')
    ids={p['id'] for p in record['terminals']}
    if set(pin_support)!=ids:issues.append('FULL_PIN_INVENTORY_CHANGED')
    for key in ids:
        target=pin_support.get(key,[]);old=baseline['external_pin_native_support'][key][0];token=classes[old]
        if len(target)!=1 or not isinstance(target[0],str) or not target[0]:issues.append('FULL_PIN_SUPPORT_UNAVAILABLE');continue
        if token in fixed and fixed[token]!=target[0]:issues.append('DECLARED_SIGNAL_OR_RAIL_UNION_MISSING')
        elif token not in fixed and target[0] in fixed.values():issues.append('UNDECLARED_PIN_UNION')
        else:fixed[token]=target[0]
    mapping=parent._map_conductors(old_regions,regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    accepted=[]
    for d in mapping['diagnostics']:
        if d['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and sorted(d['source_nets']) in [sorted(p) for p in allowed]:accepted.append(d)
        else:issues.append(d['code'])
    for old,new in mapping['net_map'].items():
        if old not in classes:issues.append('UNKNOWN_ORIGINAL_CONDUCTOR_NET');continue
        token=classes[old]
        if token in fixed and fixed[token]!=new:issues.append('CONDUCTOR_AND_PIN_CORRESPONDENCE_DIFFERS')
        elif token not in fixed and new in fixed.values():issues.append('UNDECLARED_CONDUCTOR_UNION')
        else:fixed[token]=new
    primitive=None
    try:primitive=_primitive_match(baseline['saved_inventory'],saved,classes,fixed,cancelled=cancelled)
    except (ValueError,KeyError,TypeError) as error:issues.append('PRIMITIVE_OR_PARTITION_CORRESPONDENCE_UNAVAILABLE:'+str(error))
    if not same(partition,expected):issues.append('SAVED_HARD_METAL_PIN_PARTITION_MISMATCH')
    shapes=record['signal_plan']['installed']
    owners={next((p[0] for p in source.PAIRS if s['id'].startswith(p[0]+'_')),None) for s in shapes}
    if owners!={p[0] for p in source.PAIRS}:issues.append('COMPLETE_NEW_SIGNAL_SHAPES_REQUIRED')
    if set(shape_support)!={s['id'] for s in shapes} or len(shapes)!=len(shape_support):issues.append('NEW_SHAPE_QUERY_INVENTORY_CHANGED')
    for s in shapes:
        q=shape_support.get(s['id'],{});pair=next((p for p in source.PAIRS if s['id'].startswith(p[0]+'_')),None)
        # Longest prefix first is essential: BIT_N is not BIT.
        if pair is None:issues.append('UNKNOWN_NEW_SHAPE_OWNER');continue
        allowed_current={n for key in pair[1:] for n in pin_support.get(key,[])}
        if q.get('status')!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(q.get('net_ids',[]))!=1 or q['net_ids'][0] not in allowed_current:issues.append('NEW_SHAPE_FULL_NATIVE_SUPPORT_UNAVAILABLE')
    return dict(schema='metahz.rfic-decoder-signal-assertion/1',control=record['signal_plan']['control'],assertion='FAIL' if issues else 'PASS',issues=sorted(set(issues)),
        expected_allowed_native_unions=allowed,accepted_declared_unions=accepted,original_conductor_support=mapping,primitive_correspondence=primitive,
        full_pin_native_support=pin_support,expected_pin_partition=expected,saved_pin_partition=partition,new_shape_support=shape_support,
        source_signal_graph_verified=not issues and record['signal_plan']['control']=='positive',causal_control_observed=not issues if record['signal_plan']['control']!='positive' else None,
        scope=SCOPE,**_claims())


def _recognition_result(result):
    execution=result['execution']
    if (execution['status']!='completed' or type(execution.get('exit_code')) is not int or execution['exit_code']!=0
        or result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']!=[]):raise ValueError('Completed unreduced recognition-only result required')
    if any(d['code'] not in ('REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE') for d in result['diagnostics']):raise ValueError('Unexpected native diagnostic')


def _open(job,profile):
    import pya
    job=Path(job);request=yaml_io.read_yaml(job/'request.yaml',max_bytes=database.MAX_JSON_BYTES)
    plan=yaml_io.read_yaml(job/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES)
    if not same(plan['request'],request) or not same(plan['profile'],profile):raise ValueError('Exact original native profile/request required')
    extraction_request.validate_staged(request,job)
    receipt=yaml_io.read_yaml(job/'execution.yaml',max_bytes=database.MAX_JSON_BYTES);rails._receipt(receipt,request)
    if not same(receipt.get('command'),plan['command']):raise ValueError('Exact native receipt command required')
    extraction_backend.collect(plan,exit_code=0)
    result=yaml_io.read_yaml(job/'result.yaml',max_bytes=database.MAX_JSON_BYTES);extraction_evidence.inspect_result(result,request=request,artifact_root=job)
    _recognition_result(result)
    raw=json.loads(source.decoder.driver._text(job/'native/raw-extraction.json'))
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Exact flat native decoder required')
    bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist();db.read_l2n(str(database._bounded(job/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=source.decoder.TOP,dbu_um=request['dbu_um'],source_bindings=bindings,
        rule_locators=database.connection_rule_locators(job/'native/deck'),families=profile['families'])
    return request,result,raw,bindings,db,saved


def _oracle(record):
    source_version=source._source_version(record)
    value=dict(schema='metahz.rfic-decoder-signal-oracle/1',version=record['version'],artifact_id=record['artifact_id'],source_binding=record['source_binding'],control=record['signal_plan']['control'],
        source_devices=[dict(occurrence_id=r['id'],source=source.decoder.oracle(r['cell_type'])) for r in record['instances']],declared_signal_pairs=[list(p) for p in source.PAIRS],
        terminals=record['terminals'],expected_pin_partition=record['signal_plan']['expected_pin_partition'],required_readback='Exact14 source graph under declared unions; complete old/new conductor support and causal finite pin partition',**source._claims(),scope=source.SCOPE)
    if source_version==source.decoder.WELL_SPACING_VERSION:value['source_decoder_version']=source_version
    return value


def inspect(job,geometry,*,pdk_source,cancelled=None):
    return _inspect_with_inputs(job,geometry,pdk_source=pdk_source,cancelled=cancelled)[0]


def _inspect_with_inputs(job,geometry,*,pdk_source,cancelled=None):
    import pya
    job=Path(job).absolute();geometry=Path(geometry).absolute();source.rails._cancel(cancelled)
    record,witness,reports=source._verify_with_inputs(geometry,pdk_source=pdk_source,cancelled=cancelled)
    for path in (job,*job.parents):witness._plain(path)
    witness.tree(job)
    baseline=reports[0];original_job=Path(record['rail_ancestry']['positive_job'])
    profile=yaml_io.read_yaml(original_job/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES)['profile'];rails._profile_witness(profile,witness)
    request,result,raw,bindings,db,saved=_open(job,profile)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!=record['component_id'] or request['source_binding']!=record['source_binding']
        or request['source_revision_id']!=record['source_binding']['design_revision_id'] or request['top_cell']!=source.decoder.TOP or request['dbu_um']!=.001
        or request['context']!={'mode':'process_fixture','parent_obligations':[]} or request['required_families']!=source.decoder.controls.FAMILIES
        or Path(request['inputs']['layout']['source_path']).resolve()!=geometry/'decoder.gds' or Path(request['inputs']['intended']['source_path']).resolve()!=geometry/'decoder.cir'):
        raise ValueError('Exact routed signal source/request binding required')
    oracle=json.loads(source.decoder.driver._text(job/'source-signal-oracle.json'))
    expected=_oracle(record)
    if not same(oracle,expected):raise ValueError('Independently frozen source signal oracle changed')
    oldrequest,_,_,oldbindings,olddb,old=_open(original_job,profile)
    if not same(old,baseline['saved_inventory']):raise ValueError('Current baseline native inventory changed')
    original=pya.Layout();original.read(str(Path(record['source_root'])/'decoder.gds'))
    _,source_shapes=source._source_shapes(original)
    masks=_source_metal_masks(source_shapes,oldrequest['native_layer_declarations'])
    symbols={r['name'] for r in old['layers'] if r['name'] in CONDUCTIVE_SYMBOLS}|set(masks)
    old_regions,missing_old=queries._regions(olddb,old,oldbindings,symbols)
    current_symbols=symbols|{'metal2_con','via1_drw'}
    regions,missing=queries._regions(db,saved,bindings,current_symbols)
    if missing or missing_old:raise ValueError('Complete source-bound native conductor/cut queries unavailable')
    source_support=_source_conductor_support(masks,old_regions)
    shape_rows=[];metal1={};rules=record['signal_plan']['rules']
    layers={'metal1_con':rules['lower']['masks']['metal1_drw'],'metal2_con':rules['upper']['source_masks']['metal2_drw'],'via1_drw':rules['lower']['masks']['via1_drw']}
    for row in regions:
        if row['native_layer_symbol'] not in ('metal1_con','metal2_con','via1_drw'):continue
        lid=layers[row['native_layer_symbol']]
        for polygon in row['polygons']:
            # Exact source DBU is required above; serialize without geometry
            # snapping, then use the same finite connected-component kernel.
            s=dict(id='saved_'+str(len(shape_rows)),layer_id=lid,outer_um=[[v*.001 for v in p] for p in polygon['outer_dbu']],holes_um=[[[v*.001 for v in p] for p in h] for h in polygon['holes_dbu']])
            shape_rows.append(s)
            if row['native_layer_symbol']=='metal1_con':metal1.setdefault(row['net_id'],pya.Region()).insert(source.metal._region(s,.001))
    pins,_=rails._metal_pin_evidence(metal1,record['terminals'],.001,pya)
    try:partition=source._partition(shape_rows,record['terminals'],.001,record['signal_plan']['rules'])
    except ValueError:partition=[]
    shape_support={}
    symbols_by_layer={lid:symbol for symbol,lid in layers.items()}
    for s in record['signal_plan']['installed']:
        shape_support[s['id']]=support.full_polygon_support(source.metal._poly(s,.001),regions,symbol=symbols_by_layer[s['layer_id']])
    independent=[d for row in record['instances'] for d in source.decoder.oracle(row['cell_type'])['source_devices']]
    stage=source.decoder.controls.stage_relation(raw,saved,source_devices=[dict(family=d['family'],parameters=d['parameters']) for d in independent],source_dbu_um=record['dbu_um'],deck=job/'native/deck')
    assessment=assess(record,baseline,saved,old_regions=old_regions,regions=[r for r in regions if r['native_layer_symbol'] in CONDUCTIVE_SYMBOLS],pin_support=pins,
        partition=partition,shape_support=shape_support,stage=stage,cancelled=cancelled)
    witness.current();source.rails._cancel(cancelled)
    return dict(schema=SCHEMA,artifact_id=record['artifact_id'],source_binding=record['source_binding'],source_artifact_id=record['source_artifact_id'],
        request_binding={k:request[k] for k in database.IDENTITY},source_signal_oracle=oracle,assessment=assessment,saved_inventory=saved,native_regions=regions,
        original_source_metal_support=source_support,source_wl_stage_relation=stage,raw_saved_comparison=database.compare(raw,saved),raw_diagnostics=deepcopy(raw.get('diagnostics',[])),normalized_diagnostics=deepcopy(result['diagnostics']),scope=SCOPE,**_claims()),witness,record


def _source_metal_masks(shapes,declarations):
    """Actual source drawing masks determine mandatory semantic query scope."""
    masks={}
    for symbol in sorted(CONDUCTIVE_SYMBOLS):
        rows=[d for d in declarations if d['symbol']==symbol.removesuffix('_con')+'_drw']
        if len(rows)!=1 or not isinstance(rows[0].get('original_gds'),dict):raise ValueError('Exact original metal mask declarations required')
        lid=rows[0]['original_gds'];layer=f"gds:{lid['layer']}:{lid['datatype']}"
        selected=[s for s in shapes if s['layer_id']==layer]
        if selected:masks[symbol]=selected
    if not masks:raise ValueError('Original source metal masks unavailable')
    return masks


def _source_conductor_support(masks,regions):
    records=[]
    for symbol,shapes in masks.items():
        for shape in shapes:
            value=support.full_polygon_support(source.metal._poly(shape,.001),regions,symbol=symbol)
            if value['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(value['net_ids'])!=1:raise ValueError('Whole original source metal support unavailable')
            records.append(dict(source_shape_id=shape['id'],symbol=symbol,support=value))
    return records


def inspect_cases(cases,*,pdk_source,cancelled=None):
    """Fresh three-case replay; complete witnesses stay current through return.

    Cases are ordered (geometry, native-job) pairs. There is no caller-supplied
    admission token, cached result or mutable output directory in this API.
    """
    if type(cases) not in (list,tuple) or len(cases)!=3:raise ValueError('Exact positive and two independent controls required')
    reports=[];witnesses=[];records=[]
    for pair,control in zip(cases,source.CONTROLS,strict=True):
        if type(pair) not in (list,tuple) or len(pair)!=2:raise ValueError('Exact source/native case pair required')
        for witness in witnesses:witness.current()
        source.rails._cancel(cancelled)
        report,witness,record=_inspect_with_inputs(pair[1],pair[0],pdk_source=pdk_source,cancelled=cancelled)
        if record['signal_plan']['control']!=control or report['assessment']['control']!=control:raise ValueError('Frozen control order/identity changed')
        reports.append(report);witnesses.append(witness);records.append(record)
    _case_identity(records,reports)
    for witness in witnesses:witness.current()
    source.rails._cancel(cancelled)
    return dict(schema='metahz.rfic-decoder-local-signal-native-cases/1',cases=reports,
        all_expected_assertions=all(r['assessment']['assertion']=='PASS' for r in reports),scope=SCOPE,**_claims())


def _case_identity(records,reports):
    first=records[0]
    for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        if len({r['request_binding'][key] for r in reports})!=3:raise ValueError('Distinct native case identities required')
    for record,report in zip(records,reports,strict=True):
        if any(not same(record[k],first[k]) for k in ('source_root','source_artifact_id','source_binding','rail_ancestry','instances','terminals')):raise ValueError('Exact shared original rail ancestry required')
        if report['artifact_id']!=record['artifact_id'] or report['request_binding']['geometry_artifact_id']!=record['artifact_id']:raise ValueError('Exact case artifact/request identity required')
        if report['request_binding']['profile_id']!=reports[0]['request_binding']['profile_id']:raise ValueError('Exact shared native profile required')
