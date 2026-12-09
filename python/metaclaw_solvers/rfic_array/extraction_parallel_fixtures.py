"""Independent intended parallel circuit vs opt-in physical access specimens."""
from copy import deepcopy
from pathlib import Path
import json

from metaclaw_core import yaml_io
from . import extraction_channel_fixtures as base
from . import physical_parallel_access as access

SCHEMA='metahz.rfic-parallel-access-oracle/1'
REVISION='ihp-parallel-access-fixtures-20261003-v1'
CASES=('rfnmos_ng8_w40','rfnmos_ng2_w10')


def fixture_id(case,negative=False):
    if case not in CASES:raise ValueError('Unsupported parallel access case')
    return 'ihp_parallel_'+case+('_missing_via_v1' if negative else '_positive_v1')


def frozen_oracle(identity):
    choices=[(case,negative) for case in CASES for negative in (False,True)
             if fixture_id(case,negative)==identity]
    if len(choices)!=1:raise ValueError('Unknown parallel fixture identity')
    case,negative=choices[0]
    original=base.frozen_oracle(base.fixture_id(case))
    result=deepcopy(original)
    result.update(schema=SCHEMA,revision=REVISION,fixture_id=identity,
        base_intended_oracle=original,access_variant=access.VARIANT,
        expected_defect='last_strip_via2_removed' if negative else None)
    return result


def validate_oracle(oracle):
    expected=frozen_oracle(oracle.get('fixture_id'))
    if json.dumps(oracle,sort_keys=True,allow_nan=False)!=json.dumps(expected,sort_keys=True,allow_nan=False):
        raise ValueError('Frozen parallel intended circuit or defect differs')
    return expected


def _apply(layout,cell,metadata,case,negative,pdk_root):
    source=Path(pdk_root)/'libs.tech/klayout/python/sg13g2_pycell_lib'
    # The base generator already admitted exact PCell pins before adding native
    # 8/25 fixture anchors. Re-discovery would see both source 63/0 labels and
    # those deliberate annotation copies, correctly triggering its uniqueness
    # guard. Reuse the bound integer source coordinates instead.
    pins=[{'terminal':entry['pin_name'],
           'anchor_um':[coordinate*layout.dbu for coordinate in entry['point_dbu']],
           'polygon_um':deepcopy(entry['polygon_um']),
           'evidence':deepcopy(entry['authority'])}
          for entry in metadata['anchors'].values()]
    record=access.apply(layout,cell,pdk_source=source,fingers=base.CASES[case]['count'],
                        pins=pins,omit_last_via=negative)
    return {'base_source_generation':metadata,'parallel_access':record}


def prepare(pdk_root,destination,*,cases=None):
    import pya
    from .extraction_device_fixtures import _compare_geometry
    selected=list(CASES) if cases is None else list(cases)
    if not selected or len(set(selected))!=len(selected) or any(c not in CASES for c in selected):
        raise ValueError('Unique reviewed parallel fixture cases required')
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False);records=[]
    for case in selected:
        for negative in (False,True):
            folder=root/fixture_id(case,negative);folder.mkdir()
            oracle=frozen_oracle(folder.name);base._write(folder/'oracle.json',oracle)
            layout,cell,_,metadata=base._generate(pdk_root,case)
            layout.write(str(folder/'original-layout.gds'))
            generated=_apply(layout,cell,metadata,case,negative,pdk_root)
            layout.write(str(folder/'layout.gds'))
            actual=pya.Layout();actual.read(str(folder/'layout.gds'))
            if _compare_geometry(layout,actual):raise ValueError('Parallel access GDS readback differs')
            (folder/'reference.cdl').write_text(base._reference(oracle),encoding='ascii')
            record={'fixture_id':folder.name,'fixture_revision':REVISION,
                'layout':str(folder/'layout.gds'),'original_layout':str(folder/'original-layout.gds'),
                'reference_netlist':str(folder/'reference.cdl'),'oracle':str(folder/'oracle.json'),
                'top_cell':oracle['top_cell'],'dbu_um':.005,'required_families':['rfnmos'],
                'pdk_root':str(Path(pdk_root).resolve()),'source_generation':generated,
                'expected_defect':oracle['expected_defect'],'access_variant':access.VARIANT,
                'status':'PREPARED_NOT_EXECUTED','native_dispatch_allowed':False,
                'physical_qualified':False,'body_access_ready':False,
                'limitations':['Local routing rule subset only; no complete DRC or RF qualification.',
                               'Original intended parallel circuit is unchanged; original specimen files preserved.']}
            base._write(folder/'fixture.json',record);records.append(record)
    base._write(root/'fixtures.json',records)
    return records


def validate_prepared(fixture_path):
    import pya
    from .extraction_device_fixtures import _compare_geometry
    path=Path(fixture_path).resolve();record=yaml_io.read_yaml(path)
    oracle=validate_oracle(yaml_io.read_yaml(path.parent/'oracle.json'))
    if (record.get('fixture_id')!=oracle['fixture_id'] or record.get('fixture_revision')!=REVISION
        or record.get('top_cell')!=oracle['top_cell'] or record.get('dbu_um')!=.005
        or record.get('required_families')!=['rfnmos'] or record.get('access_variant')!=access.VARIANT
        or record.get('expected_defect')!=oracle['expected_defect']
        or record.get('status')!='PREPARED_NOT_EXECUTED'):
        raise ValueError('Parallel fixture source identity differs')
    for key,filename in [('layout','layout.gds'),('original_layout','original-layout.gds'),
                         ('oracle','oracle.json'),('reference_netlist','reference.cdl')]:
        if Path(record[key]).resolve()!=path.parent/filename:raise ValueError('Fixture member differs')
    if (path.parent/'reference.cdl').read_text(encoding='ascii')!=base._reference(oracle):
        raise ValueError('Independent parallel reference circuit changed')
    expected,cell,_,metadata=base._generate(record['pdk_root'],oracle['case'])
    original=pya.Layout();original.read(str(path.parent/'original-layout.gds'))
    if _compare_geometry(expected,original):raise ValueError('Retained original PCell masks differ')
    generated=_apply(expected,cell,metadata,oracle['case'],oracle['expected_defect'] is not None,record['pdk_root'])
    if generated!=record.get('source_generation'):raise ValueError('Access recipe or rules changed')
    actual=pya.Layout();actual.read(str(path.parent/'layout.gds'))
    if _compare_geometry(expected,actual):raise ValueError('Exact approved access mask delta differs')
    return record,oracle


def evaluate_observation(oracle,*,devices,net_names,execution,comparison):
    expected=validate_oracle(oracle)
    intended=base.evaluate_observation(expected['base_intended_oracle'],devices=devices,
        net_names=net_names,execution=execution,comparison=comparison)
    result={**intended,'intended_circuit_verdict':intended['assertion'],
        'defect_observed':False,'fixture_revision':REVISION,'access_variant':access.VARIANT}
    if expected['expected_defect'] is None or execution!='completed':return result
    unexpected=[issue for issue in intended['issues'] if issue not in (
        'TERMINAL_ANCHOR_MISMATCH:S','TERMINAL_ANCHOR_MISMATCH:D')]
    disconnected=[]
    for device in devices:
        terms=device.get('terminals',{})
        for role in ('S','D'):
            net=terms.get(role)
            if net and not {'S','D'}.intersection(net_names.get(net,[])):
                disconnected.append(net)
    # Removing the last endpoint cut isolates exactly one terminal of the final
    # finger. All other fixed model/parameter/G/body/partition checks still apply.
    observed=(not unexpected and len(disconnected)==1
        and sum(net==disconnected[0] for dev in devices for net in dev['terminals'].values())==1)
    result.update(assertion='PASS' if observed else 'FAIL',defect_observed=observed,
        issues=[] if observed else sorted(set(unexpected+['EXPECTED_ENDPOINT_OPEN_NOT_OBSERVED'])),
        intended_circuit_issues=intended['issues'],scope='controlled missing endpoint Via2 detection; intended parallel circuit remains failed')
    return result


def evaluate_imported_result(oracle,result,*,request):
    from metaclaw_core.rfdesign import extraction_evidence
    from .extraction_fixtures import validate_observation_schema
    expected=validate_oracle(oracle);validate_observation_schema(result,request)
    for key in extraction_evidence.BINDING_FIELDS:
        if json.dumps(result.get(key),sort_keys=True)!=json.dumps(request.get(key),sort_keys=True):
            raise ValueError('Imported parallel fixture binding differs: '+key)
    identity=expected['fixture_id'];binding=request['source_binding'];representation=request.get('layout_representation')
    grid=(request['dbu_um']==.005 and representation is None) or (
        request['dbu_um']==.001 and isinstance(representation,dict)
        and representation.get('schema')=='metahz.rfic-extraction-grid-view/1'
        and representation.get('source_dbu_um')==.005 and representation.get('target_dbu_um')==.001
        and type(representation.get('integer_scale')) is int and representation['integer_scale']==5
        and representation.get('original_geometry_modified') is False)
    if (request['component_id']!=identity or request['geometry_artifact_id']!=identity
        or binding['design_id']!=identity or binding['design_revision_id']!=REVISION
        or binding['architecture']!='process_fixture' or request['top_cell']!=expected['top_cell']
        or request['context']!={'mode':'process_fixture','parent_obligations':[]}
        or request['required_families']!=['rfnmos'] or not grid):
        raise ValueError('Outside exact parallel fixture scope')
    if result.get('reduction_map')!=[] or result.get('process_rules')!={'status':'not_requested'}:
        raise ValueError('Unreduced recognition-only result required')
    devices=[]
    for device in result['devices']:
        params={};terms={}
        for row in device['parameters']:
            if row['name'] in params:raise ValueError('Duplicate parameter')
            if row['name'] in expected['parameter_units'] and row['unit']!=expected['parameter_units'][row['name']]:
                raise ValueError('Wrong parameter unit')
            params[row['name']]=row['value']
        for row in device['terminals']:
            if row['role'] in terms:raise ValueError('Duplicate terminal')
            terms[row['role']]=row['net_id']
        devices.append({'family':device['family'],'parameters':params,'terminals':terms})
    names={}
    for net in result['nets']:
        if net['id'] in names:raise ValueError('Duplicate net')
        names[net['id']]=([net['name']] if net.get('name') else [])+net.get('aliases',[])
    verdict=evaluate_observation(expected,devices=devices,net_names=names,
        execution=result['execution']['status'],comparison=result['comparison']['status'])
    allowed={'REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'}
    bad=[row.get('code','UNCLASSIFIED') for row in result.get('diagnostics',[]) if row.get('code') not in allowed]
    if bad:verdict.update(assertion='FAIL',issues=sorted(set(verdict['issues']+bad)))
    verdict['retained_scope_limitations']=sorted({row['code'] for row in result.get('diagnostics',[]) if row.get('code') in allowed})
    return verdict


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdk-root',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--case',action='append',choices=CASES)
    args=parser.parse_args();prepare(args.pdk_root,args.out,cases=args.case)
