"""Source-frozen filter topology readback. No RF, DRC or body-access claim."""
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign.records import same
from . import extraction_database as database
from . import extraction_request,extraction_results,extraction_backend,extraction_profile
from . import learning_filter
from .learning_native import (validate_execution,_rule_evidence,
    source_area_expectation,area_serialization_relation)
from .extraction_queries import _read
from .extraction_reconciliation import (observe_anchor,_admitted_profile,
    inductor_port_support,observe_inductor_port)

SCHEMA='metahz.learning-filter-native-assessment/1'


def assess(source,saved,observations,comparison,area_relation=None):
    """Pure assertions over source expectations and observed saved DB only."""
    issues=[];devices=saved['devices'];terminals=source['scene']['terminals']
    if len(devices)!=3:issues.append('DEVICE_COUNT_MISMATCH')
    by_terminal={};seen=set()
    for row in observations:
        if row['terminal_id'] in seen:raise ValueError('Duplicate source terminal observation')
        seen.add(row['terminal_id'])
        if row['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(row['net_ids'])!=1:
            issues.append('PIN_ASSOCIATION:'+row['terminal_id'])
        else:by_terminal[row['terminal_id']]=row['net_ids'][0]
    if seen!={p['id'] for p in terminals}:issues.append('SOURCE_PIN_COVERAGE_MISMATCH')
    intent={}
    for pin in terminals:
        if pin['id'] in by_terminal:intent.setdefault(pin['circuit_binding']['net'],set()).add(by_terminal[pin['id']])
    required={'n0','n1','n2','RETURN'}
    if len(by_terminal)!=len(terminals) or set(intent)!=required:
        issues.append('INTENDED_NET_PARTITION_UNAVAILABLE')
    elif any(len(nets)!=1 for nets in intent.values()):issues.append('INTENDED_NET_OPEN')
    elif len(set.union(*intent.values()))!=4:issues.append('INTENDED_NET_SHORT')
    assigned=[];mapping=[]
    for expected in source['source_expectation']['devices']:
        pins=[p for p in terminals if p['id'] in expected['source_terminal_ids']]
        ends={p['circuit_binding']['model_terminal']:by_terminal.get(p['id']) for p in pins}
        candidates=[]
        for device in devices:
            if device['family']!=expected['family']:continue
            roles={t['role']:t['net_id'] for t in device['terminals']}
            wanted_roles={'mim_top','mim_btm'} if device['family']=='cap_cmim' else {'inductor_1','inductor_2','inductor_sub'}
            if len(roles)!=len(device['terminals']) or set(roles)!=wanted_roles:continue
            if device['family']=='cap_cmim':
                match=roles['mim_top']==ends.get('PLUS') and roles['mim_btm']==ends.get('MINUS')
                signal=[roles['mim_top'],roles['mim_btm']]
            else:
                signal=[roles['inductor_1'],roles['inductor_2']]
                match=set(signal)=={ends.get('LA'),ends.get('LB')}
                if roles['inductor_sub'] is not None and roles['inductor_sub'] in set().union(*intent.values()):
                    issues.append('SUBSTRATE_SIGNAL_OR_RETURN_MERGE:'+expected['component_id'])
            if match and None not in signal and len(set(signal))==2:candidates.append(device)
        if len(candidates)!=1:
            issues.append('SOURCE_DEVICE_ASSOCIATION:'+expected['component_id']);continue
        device=candidates[0];assigned.append(device['id'])
        mapping.append({'source_component_id':expected['component_id'],'native_device_id':device['id']})
        params={p['name']:p for p in device['parameters']}
        if len(params)!=len(device['parameters']):raise ValueError('Duplicate native parameter')
        units=({'w':'um','l':'um','m':'1'} if expected['family']=='cap_cmim' else
               {'w':'um','s':'um','d':'um','nr_r':'1'})
        for name,value in expected['expected_native_parameters'].items():
            actual=params.get(name,{})
            valid=type(actual.get('value')) in (int,float) and actual.get('unit')==units[name]
            if valid:
                number=Decimal(str(actual['value']));wanted=Decimal(value)
                valid=number.is_finite() and abs(number-wanted)<=abs(wanted)*Decimal('1e-12')
            if not valid:issues.append('SOURCE_PARAMETER:'+expected['component_id']+':'+name)
    if len(assigned)!=len(set(assigned)):issues.append('SOURCE_DEVICES_REUSE_ONE_NATIVE_DEVICE')
    if (comparison.get('inventory_relation')!='EXACT_OBSERVED_INVENTORY_MATCH'
            and (area_relation or {}).get('status')!='AREA_SERIALIZATION_COMPATIBLE'):
        issues.append('RAW_SAVED_INVENTORY_NOT_ESTABLISHED')
    if comparison.get('terminal_support_relation')!='EXACT_NAMED_LAYER_DBU_POLYGONS':issues.append('RAW_SAVED_SUPPORT_NOT_ESTABLISHED')
    return {'assertion':'FAIL' if issues else 'PASS','issues':sorted(set(issues)),
        'source_to_native_devices':mapping,'intended_net_observations':{k:sorted(v) for k,v in intent.items()},
        'scope':'Source dimensions, exact three-device inventory, semantic inductor ports and intended four-net partition',
        'physical_qualified':False,'rf_qualified':False,'drc_passed':False,'full_lvs_passed':False,
        'body_access_qualified':False,'wave_ports_qualified':False}


def inspect(job_dir,filter_root,*,validated_seed):
    root=Path(job_dir).resolve(strict=True);folder=Path(filter_root).resolve(strict=True)
    request=yaml_io.read_yaml(root/'request.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_request.validate_staged(request,root)
    profile=_admitted_profile(root,request)
    source=learning_filter.validate_source(filter_root,validated_seed=validated_seed,
        pdk_source=Path(profile['source_root']).parent.parent/'python/sg13g2_pycell_lib')
    caps=[part for part in source['components'] if part['pcell']=='cmim']
    if len(caps)!=1:raise ValueError('Exactly one source CMIM required')
    area_oracle=source_area_expectation(source['scene'],caps[0]['sizing'])
    # Source regeneration and the oracle precede every observed native value.
    binding={k:source['design_binding'][k] for k in ('project_id','design_id','design_revision_id','architecture')}
    if (not same(request['source_binding'],binding)
            or request['geometry_artifact_id']!=source['design_binding']['artifact_id']
            or request['component_id']!='learning_'+source['design_binding']['component_id']
            or request['top_cell']!=source['top_cell'] or request['required_families']!=['cap_cmim','inductor']
            or request['context']!={'mode':'component_local_with_parent_obligations',
                'parent_obligations':['filter_external_source_load','inductor_substrate_access','coupled_passive_extraction']}
            or Path(request['inputs']['layout']['source_path']).resolve()!=folder/'geometry.gds'
            or Path(request['inputs']['intended']['source_path']).resolve()!=folder/'intended.cir'):
        raise ValueError('Native request differs from exact source filter')
    rules=_rule_evidence(root/'native/deck')+extraction_profile.inductor_authority(root/'native/deck')
    if profile['families'].get('inductor')!=extraction_profile.INDUCTOR_FAMILY:
        raise ValueError('Reviewed inductor family semantics required')
    receipt=yaml_io.read_yaml(root/'execution.yaml',max_bytes=database.MAX_JSON_BYTES)
    validate_execution(receipt,root)
    if any(receipt.get(k)!=request[k] for k in database.IDENTITY):raise ValueError('Native receipt source identity changed')
    if (root/'result.yaml').exists():
        result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
        extraction_evidence.inspect_result(result,request=request,artifact_root=root)
        extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES),exit_code=0)
    else:result=extraction_results.import_result(root,profile=profile)
    if (result.get('recognition',{}).get('status')!='complete' or result.get('comparison')!={'status':'not_requested'}
            or result.get('process_rules')!={'status':'not_requested'} or result.get('reduction_map')!=[]):
        raise ValueError('Complete unreduced recognition-only filter result required')
    raw=yaml_io.read_yaml(root/'native/raw-extraction.json',max_bytes=database.MAX_JSON_BYTES)
    bindings=database.source_layer_bindings(request,raw)
    import pya
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    for symbol in (*support['symbols'],'topmetal1_con','metal5_con'):
        if symbol not in bindings or sum(r['name']==symbol for r in saved['layers'])!=1:
            raise ValueError('Persisted source-bound native layer unavailable: '+symbol)
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Only flat filter readback is reviewed')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append({'id':'region_'+str(len(regions)),
                    'net_id':f'saved.c{ci}.n{_read(net,"cluster_id")}','native_layer_symbol':symbol,
                    'source_binding':deepcopy(bindings[symbol]),'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL',
                    'dbu_um':request['dbu_um'],'polygons':polygons})
    observations=[]
    for terminal in source['scene']['terminals']:
        if terminal['terminal'] in ('LA','LB'):
            plan={**deepcopy(support),'source_device_id':terminal['device_id'],
                'scope':'Source-validated filter inductor2 semantic port; no body or RF qualification'}
            observations.append(observe_inductor_port(terminal,regions,plan,dbu_um=request['dbu_um']))
        else:
            observations.append(observe_anchor(terminal,regions,dbu_um=request['dbu_um']))
    comparison=database.compare(raw,saved)
    area_relation=area_serialization_relation(area_oracle,raw,saved,comparison,allow_other_devices=True)
    return {'schema':SCHEMA,'design_binding':source['design_binding'],'expectation':source['source_expectation'],
        'assessment':assess(source,saved,observations,comparison,area_relation),
        'source_area_expectation':area_oracle,'area_serialization':area_relation,
        'request_binding':{k:request[k] for k in database.IDENTITY},
        'saved_inventory':saved,'replay_comparison':comparison,'terminal_observations':observations,
        'native_contact_regions':regions,'inductor_port_support':support,
        'rule_evidence':rules,'native_database':str(root/'native/result.l2n'),
        'source_filter':str(folder),'physical_qualified':False,'rf_qualified':False,
        'remaining':['DRC','Inductor substrate/tap access','Coupled passive PEX/EM','RF loss/Q/SRF model validity',
                     'Finite external wave-port lowering and source/load-referenced response']}
