"""Exact LQ1 structural fixtures; no solver dispatch, RF or body qualification.

Oracles are frozen independently of native outputs. Explicit preparation invokes
the existing local source calculator/PCell in the caller's owned software worker.
"""
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import json
import re

from metaclaw_core import yaml_io
from . import extraction_profile

SCHEMA='metahz.rfic-inductor-fixture-oracle/1'
REVISION='ihp-lq1-inductor-fixtures-20261004-v2'
TOP='channel_inductor_fixture'
DIMENSIONS={'w':'2u','s':'2.1u','d':'37.12u','nr_r':1}
NATIVE_PARAMETERS={'w':'2','s':'2.1','d':'37.12','nr_r':'1'}
MARKER_LAYER=(27,0)
SOURCE_SIZING_TARGET_H=100e-12


def fixture_id(negative=False):
    if type(negative) is not bool:raise ValueError('Explicit boolean fixture variant required')
    return 'ihp_lq1_inductor_'+('missing_marker_v2' if negative else 'positive_v2')


def frozen_oracle(identity):
    if identity not in (fixture_id(),fixture_id(True)):
        raise ValueError('Unknown exact LQ1 fixture identity')
    negative=identity==fixture_id(True)
    return {'schema':SCHEMA,'revision':REVISION,'fixture_id':identity,'top_cell':TOP,
        'family':'inductor','pcell':'inductor2','pcell_dimensions':deepcopy(DIMENSIONS),
        'source_sizing_target_H':SOURCE_SIZING_TARGET_H,'source_sizing_scope':'retained quasistatic dimension recipe only',
        'source_component_reference':{'artifact_id':'process_body_binding_channel00_v5',
            'design_revision_id':'rev_0008','component_id':'pa_ch_00','device_id':'pa_ch_00.LQ1',
            'source_parameter':'lq_ph','source_value':100,'source_unit':'pH',
            'binding_scope':'frozen source dimensions; not a native inductance measurement'},
        'expected_device_count':0 if negative else 1,'intended_device_count':1,
        'expected_parameters_native':deepcopy(NATIVE_PARAMETERS),
        'parameter_units':deepcopy(extraction_profile.INDUCTOR_FAMILY['parameter_units']),
        'terminal_order':['inductor_1','inductor_2','inductor_sub'],
        'named_terminal_anchors':{'inductor_1':'LA','inductor_2':'LB'},
        'interchangeable_roles':[['inductor_1','inductor_2']],
        'body_terminal':'inductor_sub','body_anchor_present':False,
        'expected_defect':'ind_recognition_marker_removed' if negative else None,
        'defect_layer':[27,0] if negative else None,'relative_tolerance':'1e-12',
        'intended_reference_lines':['XLQ1 LA LB SUBSTRATE inductor w=2u s=2.1u d=37.12u nr_r=1'],
        'comparison':'not_requested','family_semantics_policy':extraction_profile.INDUCTOR_FAMILY_POLICY,
        'physical_qualified':False,'extractor_qualified':False,'body_access_qualified':False,
        'rf_qualified':False,'limitations':[
            'Recognition and named terminal partition only; no DRC, LVS or RF result.',
            '100 pH is the actual retained LQ1 source sizing target, not extracted inductance.',
            'Native substrate membership is not a body/tap/contact/return witness.',
            'Terminal 1/2 permutation is allowed; no terminal merging or missing terminal is allowed.',
            'Negative removes only the IND drawing marker and requires completed native observation.']}


def validate_oracle(value):
    if not isinstance(value,dict):raise ValueError('Independent inductor oracle required')
    expected=frozen_oracle(value.get('fixture_id'))
    if json.dumps(value,sort_keys=True,allow_nan=False)!=json.dumps(expected,sort_keys=True,allow_nan=False):
        raise ValueError('Independent LQ1 expectations changed')
    return expected


def _authority(pdk_root):
    pdk=Path(pdk_root).resolve();deck=pdk/'libs.tech/klayout/tech/lvs'
    source=pdk/'libs.tech/klayout/python/sg13g2_pycell_lib'
    rows=extraction_profile.inductor_authority(deck)
    required={
        'rule_decks/layers_definitions.lvs':['ind_drw  = get_polygons(27, 0)',
            'ind_pin  = get_polygons(27, 2)','ind_text = labels(27, 25)'],
        'rule_decks/ind_derivations.lvs':['ind_core_ = ind_wind.join(ind_cross).and(ind_drw)',
            'ind_ports_ = ind_pin.and(ind_core_).interacting(ind_edges)',
            'ind2_patt = glob_to_case_insensitive_glob("inductor2*")',
            'ind2_ports = ind_port_la.join(ind_port_lb)'],
        'rule_decks/ind_connections.lvs':['connect(ind2_ports, ind_pin)',
            'connect(ind_pin, ind_text)','connect(ind2_sub, pwell)'],
    }
    for relative,phrases in required.items():
        lines=(deck/relative).read_text(encoding='utf-8').splitlines()
        for phrase in phrases:
            found=[i+1 for i,line in enumerate(lines) if phrase in line]
            if not found:raise ValueError('Reviewed LQ1 recognition authority changed: '+relative)
            rows.append({'path':relative,'lines':found,'declaration':phrase})
    for relative in ('ihp/inductor2_code.py','ihp/inductors_code.py','callbacks/inductor_cb.tcl'):
        if not (source/relative).is_file():raise FileNotFoundError('Exact local LQ1 source absent: '+relative)
    return source,rows


def _generate(pdk_root):
    import pya
    from . import physical_components,process_stack,process_terminals
    from metaclaw_solvers.rfic_amplifier import layout as amplifier_layout
    source,authority=_authority(pdk_root)
    sizing=amplifier_layout.source_estimated_inductor_parameters(source,SOURCE_SIZING_TARGET_H)
    validate_sizing_dimensions(sizing['parameters'])
    package=physical_components._pdk(source)
    stack=process_stack.manifest(source)
    geometry=pya.Layout();geometry.dbu=.005
    cell,parameters,pins=process_terminals.generate_pcell(geometry,source,package,
        'inductor2',TOP,sizing['parameters'],stack)
    if {pin['terminal'] for pin in pins}!={'LA','LB'}:
        raise ValueError('Exact LQ1 PCell terminal set differs')
    marker=geometry.layer(*MARKER_LAYER)
    if cell.shapes(marker).is_empty():raise ValueError('Generated LQ1 has no IND recognition marker')
    metadata={'parameters':parameters,'sizing':sizing,'pins':pins,'authority':authority,
              'source_generator':str(source/'ihp/inductor2_code.py')}
    return geometry,cell,metadata


def _length_m(value):
    """Exact finite SI conversion for source PCell lengths; no tolerance or eval."""
    if isinstance(value,bool) or not isinstance(value,(str,int,float,Decimal)):
        raise ValueError('Explicit source length required')
    match=re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(u|um|µm|nm|m)?',str(value).strip())
    if match is None:raise ValueError('Unsupported source length format')
    number=Decimal(match[1])*{'u':Decimal('1e-6'),'um':Decimal('1e-6'),
        'µm':Decimal('1e-6'),'nm':Decimal('1e-9'),'m':Decimal(1),None:Decimal(1)}[match[2]]
    if not number.is_finite() or number<=0:raise ValueError('Finite positive source length required')
    return number


def validate_sizing_dimensions(parameters):
    """Formatting may differ, but the frozen physical geometry must be exact."""
    try:
        same=all(_length_m(parameters[name])==_length_m(DIMENSIONS[name]) for name in ('w','s','d'))
        turns=parameters['nr_r']
        if isinstance(turns,bool) or not isinstance(turns,(str,int,float,Decimal)):raise ValueError()
        same=same and Decimal(str(turns))==Decimal(DIMENSIONS['nr_r'])
    except (KeyError,ValueError,ArithmeticError,TypeError) as exc:
        raise ValueError('Invalid source LQ1 dimensions') from exc
    if not same:raise ValueError('Current source sizing no longer equals the frozen LQ1 dimensions')


def _remove_marker(geometry,cell):
    """The meaningful negative never removes metal, pin annotations or labels."""
    marker=geometry.layer(*MARKER_LAYER)
    shapes=list(cell.shapes(marker).each())
    if not shapes or any(shape.is_text() for shape in shapes):
        raise ValueError('Expected nonempty polygon-only IND drawing marker')
    cell.shapes(marker).clear()
    return {'layer':list(MARKER_LAYER),'removed_shapes':len(shapes),
            'winding_contacts_pins_and_labels_modified':False}


def _reference(oracle):
    return '.SUBCKT '+TOP+'\n'+'\n'.join(oracle['intended_reference_lines'])+'\n.ENDS '+TOP+'\n'


def _write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def prepare(pdk_root,destination):
    import pya
    from .extraction_device_fixtures import _compare_geometry
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    records=[]
    # Freeze both expectations before any PCell evaluation.
    for negative in (False,True):
        folder=root/fixture_id(negative);folder.mkdir()
        _write(folder/'oracle.json',frozen_oracle(folder.name))
    for negative in (False,True):
        folder=root/fixture_id(negative);oracle=validate_oracle(yaml_io.read_yaml(folder/'oracle.json'))
        geometry,cell,metadata=_generate(pdk_root)
        geometry.write(str(folder/'original-layout.gds'))
        defect=_remove_marker(geometry,cell) if negative else None
        geometry.write(str(folder/'layout.gds'))
        actual=pya.Layout();actual.read(str(folder/'layout.gds'))
        if _compare_geometry(geometry,actual):raise ValueError('LQ1 fixture GDS readback differs')
        (folder/'reference.cdl').write_text(_reference(oracle),encoding='ascii')
        record={'fixture_id':folder.name,'fixture_revision':REVISION,'top_cell':TOP,'dbu_um':.005,
            'layout':str(folder/'layout.gds'),'original_layout':str(folder/'original-layout.gds'),
            'reference_netlist':str(folder/'reference.cdl'),'oracle':str(folder/'oracle.json'),
            'pdk_root':str(Path(pdk_root).resolve()),'source_generation':metadata,
            'expected_defect':oracle['expected_defect'],'defect':defect,'required_families':['inductor'],
            'family_semantics_policy':extraction_profile.INDUCTOR_FAMILY_POLICY,
            'status':'PREPARED_NOT_EXECUTED','native_dispatch_allowed':False,
            'physical_qualified':False,'body_access_ready':False,'limitations':oracle['limitations']}
        _write(folder/'fixture.json',record);records.append(record)
    _write(root/'fixtures.json',records)
    return records


def validate_prepared(fixture_path):
    import pya
    from .extraction_device_fixtures import _compare_geometry
    path=Path(fixture_path).resolve();record=yaml_io.read_yaml(path)
    oracle=validate_oracle(yaml_io.read_yaml(path.parent/'oracle.json'))
    checks={'fixture_id':oracle['fixture_id'],'fixture_revision':REVISION,'top_cell':TOP,
        'dbu_um':.005,'required_families':['inductor'],'status':'PREPARED_NOT_EXECUTED',
        'family_semantics_policy':extraction_profile.INDUCTOR_FAMILY_POLICY,
        'expected_defect':oracle['expected_defect'],'native_dispatch_allowed':False,
        'physical_qualified':False,'body_access_ready':False,'limitations':oracle['limitations']}
    if any(json.dumps(record.get(key),sort_keys=True)!=json.dumps(value,sort_keys=True) for key,value in checks.items()):
        raise ValueError('Prepared LQ1 fixture source identity differs')
    for key,name in [('layout','layout.gds'),('original_layout','original-layout.gds'),
                     ('oracle','oracle.json'),('reference_netlist','reference.cdl')]:
        if Path(record[key]).resolve()!=path.parent/name:raise ValueError('LQ1 fixture member path differs')
    if (path.parent/'reference.cdl').read_text(encoding='ascii')!=_reference(oracle):
        raise ValueError('Intended inductor reference changed')
    geometry,cell,metadata=_generate(record['pdk_root'])
    if metadata!=record.get('source_generation'):raise ValueError('LQ1 source parameters or pins changed')
    original=pya.Layout();original.read(str(path.parent/'original-layout.gds'))
    if _compare_geometry(geometry,original):raise ValueError('Original LQ1 source masks differ')
    defect=_remove_marker(geometry,cell) if oracle['expected_defect'] else None
    if defect!=record.get('defect'):raise ValueError('LQ1 controlled defect recipe differs')
    actual=pya.Layout();actual.read(str(path.parent/'layout.gds'))
    if _compare_geometry(geometry,actual):raise ValueError('Prepared LQ1 mask delta differs')
    return record,oracle


def evaluate_observation(oracle,*,devices,net_names,execution,comparison):
    expected=validate_oracle(oracle)
    result={'physical_qualified':False,'extractor_qualified':False,'body_access_qualified':False,
            'rf_qualified':False,'scope':'exact LQ1 recognition and named terminal partition only'}
    if execution!='completed':return dict(result,assertion='NOT_EVALUATED',issues=['EXECUTION_INCOMPLETE'])
    if not isinstance(devices,list) or not isinstance(net_names,dict):
        raise ValueError('Actual device and net inventories required')
    issues=[]
    if comparison!='not_requested':issues.append('COMPARISON_SCOPE_MISMATCH')
    if len(devices)!=expected['expected_device_count']:issues.append('DEVICE_INVENTORY_MISMATCH')
    if expected['expected_defect']:
        if not net_names:issues.append('NATIVE_NET_INVENTORY_ABSENT')
        return dict(result,assertion='FAIL' if issues else 'PASS',issues=issues,
                    intended_circuit_verdict='FAIL',defect_observed=not issues)
    anchors={name:[net for net,names in net_names.items() if net and isinstance(names,list) and name in names]
             for name in ('LA','LB')}
    if any(len(nets)!=1 for nets in anchors.values()):issues.append('GLOBAL_ANCHOR_NET_NOT_UNIQUE')
    for device in devices:
        if device.get('family')!='inductor':issues.append('DEVICE_FAMILY_MISMATCH')
        params=device.get('parameters',{});terms=device.get('terminals',{})
        if set(params)!=set(NATIVE_PARAMETERS):issues.append('PARAMETER_INVENTORY_MISMATCH')
        for name,value in NATIVE_PARAMETERS.items():
            try:
                raw=params[name]
                if isinstance(raw,bool) or not isinstance(raw,(str,int,float)):raise ValueError()
                actual=Decimal(str(raw));wanted=Decimal(value)
                if not actual.is_finite() or abs(actual-wanted)>abs(wanted)*Decimal('1e-12'):
                    issues.append('PARAMETER_MISMATCH:'+name)
            except (KeyError,ValueError,ArithmeticError):issues.append('PARAMETER_INVALID:'+name)
        if set(terms)!=set(expected['terminal_order']):
            issues.append('TERMINAL_INVENTORY_MISMATCH');continue
        if any(not isinstance(net,str) or not net or net not in net_names for net in terms.values()):
            issues.append('TERMINAL_NET_UNAVAILABLE');continue
        ends=[terms['inductor_1'],terms['inductor_2']]
        if len(set(ends))!=2:issues.append('UNINTENDED_TERMINAL_MERGE')
        if all(len(nets)==1 for nets in anchors.values()) and set(ends)!={anchors['LA'][0],anchors['LB'][0]}:
            issues.append('TERMINAL_ANCHOR_MISMATCH')
        if terms['inductor_sub'] in ends:issues.append('SUBSTRATE_TERMINAL_MERGED')
    return dict(result,assertion='FAIL' if issues else 'PASS',issues=sorted(set(issues)))


def evaluate_imported_result(oracle,result,*,request):
    from metaclaw_core.rfdesign import extraction_evidence
    from .extraction_fixtures import validate_observation_schema
    expected=validate_oracle(oracle);validate_observation_schema(result,request)
    for key in extraction_evidence.BINDING_FIELDS:
        if json.dumps(result.get(key),sort_keys=True)!=json.dumps(request.get(key),sort_keys=True):
            raise ValueError('Imported LQ1 binding differs: '+key)
    identity=expected['fixture_id'];binding=request['source_binding'];representation=request.get('layout_representation')
    grid=(request['dbu_um']==.005 and representation is None) or (
        request['dbu_um']==.001 and isinstance(representation,dict)
        and representation.get('schema')=='metahz.rfic-extraction-grid-view/1'
        and representation.get('source_dbu_um')==.005 and representation.get('target_dbu_um')==.001
        and type(representation.get('integer_scale')) is int and representation['integer_scale']==5
        and representation.get('original_geometry_modified') is False)
    if (request['component_id']!=identity or request['geometry_artifact_id']!=identity
        or binding['design_id']!=identity or binding['design_revision_id']!=REVISION
        or binding['architecture']!='process_fixture' or request['top_cell']!=TOP
        or request['context']!={'mode':'process_fixture','parent_obligations':[]}
        or request['required_families']!=['inductor'] or not grid):
        raise ValueError('Outside exact LQ1 fixture scope')
    if result.get('reduction_map')!=[] or result.get('process_rules')!={'status':'not_requested'}:
        raise ValueError('Unreduced recognition-only inductor result required')
    devices=[]
    for device in result['devices']:
        params={};terms={}
        for row in device['parameters']:
            if row['name'] in params:raise ValueError('Duplicate native parameter')
            if row['unit']!=expected['parameter_units'].get(row['name']) or not row.get('unit_authority'):
                raise ValueError('Unadmitted native inductor parameter unit')
            params[row['name']]=row['value']
        for row in device['terminals']:
            if row['role'] in terms:raise ValueError('Duplicate native terminal')
            terms[row['role']]=row['net_id']
        devices.append({'family':device['family'],'parameters':params,'terminals':terms})
    names={}
    for net in result['nets']:
        if net['id'] in names:raise ValueError('Duplicate native net')
        names[net['id']]=([net['name']] if net.get('name') else [])+net.get('aliases',[])
    verdict=evaluate_observation(expected,devices=devices,net_names=names,
        execution=result['execution']['status'],comparison=result['comparison']['status'])
    allowed={'REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'}
    bad=[]
    for row in result.get('diagnostics',[]):
        code=row.get('code','UNCLASSIFIED')
        if code in allowed:continue
        if expected['expected_defect'] and code=='MANDATORY_FAMILY_NOT_RECOGNIZED' and row.get('families')==['inductor']:
            continue
        bad.append(code)
    required_status='incomplete' if expected['expected_defect'] else 'complete'
    if result.get('recognition',{}).get('status')!=required_status:bad.append('RECOGNITION_STATUS_MISMATCH')
    if bad:verdict.update(assertion='FAIL',issues=sorted(set(verdict['issues']+bad)),defect_observed=False)
    verdict['retained_scope_limitations']=sorted({row['code'] for row in result.get('diagnostics',[]) if row.get('code') in allowed})
    return verdict


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdk-root',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();prepare(args.pdk_root,args.out)
