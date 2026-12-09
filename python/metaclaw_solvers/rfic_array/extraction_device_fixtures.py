"""Source-bound primitive specimens, independent of native extracted results.

Only GDS layout manipulation occurs here. No LayoutToNetlist, LVS database,
recognizer, PCell construction, engine invocation, or scientific admission.
"""
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path
import json
from metaclaw_core import yaml_io
from .extraction_fixtures import _region_snapshot, _write_json

REVISION = 'ihp-independent-device-fixtures-20261003-v1'
RECIPES = {
 'npn13G2': {'group': 'bjt_devices', 'reference': 'Q1 C1 B1 E1 sub! npn13G2 le=900.0n we=70.00n m=1',
  'box': [-3350,-3330,3350,3780], 'remove': [33,0], 'area': 63000,
  'counts': {'10/0':1,'8/0':3,'19/0':8,'6/0':2,'1/0':2,'51/0':1,'33/0':2,'1/20':1,'7/21':1,'14/0':1,'8/2':2,'10/2':1,'26/0':1},
  'roles': ['C','B','E','S'], 'hard': ['C','B','E'], 'body': 'S',
  'params': {'we':'0.00000007','le':'0.0000009','Nx':'1','m':'1'},
  'authority': {'bjt_derivations.lvs': 'npn13G2_e_ = emwind_drw.and(activ_mask)',
                'layers_definitions.lvs': 'emwind_drw = get_polygons(33, 0)',
                'bjt_extraction.lvs': "'tS' => npn_sub"},
  'gap': 'One drawn emitter only; Nx=10 channel aggregation, effective model dimensions and substrate access are unqualified.'},
 'rfnmos': {'group':'rfmos_devices','reference':'MN1 D1 G1 S1 sub rfnmos w=1.0u l=0.72u ng=1 m=1',
  'box':[0,0,3280,3900], 'remove':[5,0], 'area': 1663200,
  'counts':{'8/0':6,'6/0':46,'1/0':2,'14/0':1,'19/0':4,'10/0':2,'5/0':1,'8/2':4},
  'roles':['S','G','D','B'], 'hard':['S','G','D'], 'body':'B',
  'params':{'W':'0.000001','L':'0.00000072'},
  'authority':{'rfmos_derivations.lvs':'rfngate_lv = ngate_lv_base.and(rfnmos_mk)',
               'layers_definitions.lvs':'gatpoly_drw = get_polygons(5, 0)',
               'rfmos_extraction.lvs':"extract_devices(mos4('rfnmos')"},
  'gap':'Single finger only, no source/drain equivalence granted. Channel ng=2/8 and drawn-to-model dimensions require separate fixtures.'},
 'rhigh': {'group':'res_devices','reference':'Rh1 net1 net2 2611.2 $SUB=sub $[rhigh] m=1 l=0.96u w=0.5u',
  'box':[2000,-1000,4000,2000], 'remove':[128,0], 'area':480000,
  'counts':{'5/0':2,'8/0':2,'6/0':2,'14/0':4,'8/2':2,'28/0':1,'7/0':5,'111/0':3,'128/0':1,'52/0':1},
  'roles':['rhigh_1','rhigh_2','rhigh_sub'], 'hard':['rhigh_1','rhigh_2'], 'body':'rhigh_sub',
  'params':{'w':'0.0000005','l':'0.00000096','ps':'0','b':'0','m':'1'},
  'authority':{'res_derivations.lvs':'polyres_mk = polyres_drw.and(extblock_drw)',
               'layers_definitions.lvs':'polyres_drw = get_polygons(128, 0)',
               'res_extraction.lvs':"GeneralNTerminalExtractor.new('rhigh', 2)"},
  'gap':'Substrate recognition annotation is not a tap/contact; no resistor body-bias closure or bent-resistor qualification.'},
}


def fixture_id(family, negative=False):
    if family not in RECIPES: raise ValueError('Unsupported reviewed fixture family')
    return 'ihp_'+family+('_missing_recognition_v1' if negative else '_single_complete_v1')


def frozen_oracle(identity):
    found=[(f,n) for f in RECIPES for n in (False,True) if fixture_id(f,n)==identity]
    if len(found)!=1: raise ValueError('Unknown independent device oracle')
    family,negative=found[0]; r=RECIPES[family]
    return {'schema':'metahz.rfic-independent-device-oracle/1','revision':REVISION,
      'fixture_id':identity,'family':family,'top_cell':'ihp_'+family+'_single_fixture',
      'expected_device_count':0 if negative else 1,'terminal_order':r['roles'],
      'hard_terminal_distinct':r['hard'],'body_terminal':r['body'],
      'body_observation_policy':'Role required; explicit null net is retained as disconnected, never omitted. No body-access claim.',
      'expected_parameters_si':r['params'],'parameter_relative_tolerance':'1e-12',
      'parameter_tolerance_scope':'binary exporter roundoff only; no process/model tolerance',
      'independent_reference_line':r['reference'],'source_selection_bbox_dbu':r['box'],
      'expected_mutation':{'operation':'delete_required_recognition_layer','layer':r['remove'],'xor_area_dbu2':r['area']} if negative else None,
      'expected_backend_comparison':'not_requested','expected_reference_inventory':'missing_required_device' if negative else 'present_required_device',
      'required_observations':['raw_unreduced_device_inventory','complete_class_terminal_inventory','declared_parameters'],
      'excluded_claims':['terminal_to_external_anchor_assignment','body_tap_contact_access','DRC','LVS','RF','channel_domain'],
      'limitations':[r['gap'],'No native run. Positive is a retained process testcase specimen, not a claim of DRC legality.'],
      'authority':deepcopy(r['authority']),'physical_qualified':False,'extractor_qualified':False}


def validate_oracle(value):
    if not isinstance(value,dict) or json.dumps(value,sort_keys=True,allow_nan=False)!=json.dumps(frozen_oracle(value.get('fixture_id')),sort_keys=True,allow_nan=False):
        raise ValueError('Frozen independent oracle changed')
    return deepcopy(value)


def _source(pdk_root,family):
    import pya
    r=RECIPES[family]; deck=Path(pdk_root).resolve()/'libs.tech/klayout/tech/lvs'
    base=deck/'testing/testcases/unit'/r['group']; source=base/'layout'/f'{family}.gds'; cdl=base/'netlist'/f'{family}.cdl'
    if cdl.read_text(encoding='utf-8').splitlines().count(r['reference'])!=1: raise ValueError('Independent source reference changed')
    for file,phrase in r['authority'].items():
        if phrase not in (deck/'rule_decks'/file).read_text(encoding='utf-8'): raise ValueError('Recognition source authority changed: '+file)
    layout=pya.Layout(); layout.read(str(source)); top=layout.top_cell()
    if top is None or top.name!=family or layout.dbu!=.001 or top.child_instances(): raise ValueError('Reviewed flat source/DBU required')
    selected=pya.Layout(); selected.dbu=.001; cell=selected.create_cell('ihp_'+family+'_single_fixture'); box=pya.Box(*r['box']); counts={}
    for index in layout.layer_indexes():
        info=layout.get_info(index); out=selected.layer(info)
        for shape in top.shapes(index).each():
            bounds=shape.bbox()
            if not box.overlaps(bounds): continue
            if not box.contains(bounds.p1) or not box.contains(bounds.p2): raise ValueError('Source support/context would be clipped')
            cell.shapes(out).insert(shape)
            if not shape.is_text():
                key=f'{info.layer}/{info.datatype}'; counts[key]=counts.get(key,0)+1
    if counts!=r['counts']: raise ValueError('Reviewed source shape inventory changed: '+str(counts))
    return selected,cell,source,cdl


def _texts(layout,cell):
    return sorted((layout.get_info(i).layer,layout.get_info(i).datatype,s.text.string,str(s.text.trans))
                  for i in layout.layer_indexes() for s in cell.shapes(i).each() if s.is_text())


def _compare_geometry(expected,actual):
    import pya
    if actual.dbu!=expected.dbu or actual.top_cell() is None or actual.top_cell().name!=expected.top_cell().name or actual.top_cell().child_instances(): raise ValueError('Fixture coordinate/top-cell identity changed')
    a=_region_snapshot(expected,expected.top_cell()); b=_region_snapshot(actual,actual.top_cell())
    differences=[{'layer':list(k),'xor_area_dbu2':(a.get(k,pya.Region())^b.get(k,pya.Region())).area()}
       for k in sorted(set(a)|set(b)) if not (a.get(k,pya.Region())^b.get(k,pya.Region())).is_empty()]
    if _texts(expected,expected.top_cell())!=_texts(actual,actual.top_cell()): raise ValueError('Fixture labels/annotation changed')
    return differences


def prepare_family_pair(pdk_root,destination,family):
    """Copy complete original masks; remove exactly one necessary mask layer."""
    import pya
    if family not in RECIPES: raise ValueError('Unreviewed family')
    layout,cell,source,cdl=_source(pdk_root,family)
    root=Path(destination).resolve(); root.mkdir(parents=True,exist_ok=False); records=[]
    for negative in (False,True):
        identity=fixture_id(family,negative); folder=root/identity; folder.mkdir()
        # Freeze the expectation before writing the candidate geometry.
        oracle=frozen_oracle(identity); _write_json(folder/'oracle.json',oracle)
        if negative: layout.clear_layer(layout.find_layer(*RECIPES[family]['remove']))
        layout.write(str(folder/'layout.gds'))
        reference='.SUBCKT '+cell.name+'\n'+RECIPES[family]['reference']+'\n.ENDS '+cell.name+'\n'
        (folder/'reference.cdl').write_text(reference,encoding='ascii')
        original,_,_,_=_source(pdk_root,family); reopened=pya.Layout(); reopened.read(str(folder/'layout.gds'))
        diff=_compare_geometry(original,reopened)
        expected=[] if not negative else [{'layer':RECIPES[family]['remove'],'xor_area_dbu2':RECIPES[family]['area']}]
        if diff!=expected: raise ValueError('Mutation is outside independent frozen scope: '+str(diff))
        record={'fixture_id':identity,'fixture_revision':REVISION,'layout':str(folder/'layout.gds'),
          'reference_netlist':str(folder/'reference.cdl'),'oracle':str(folder/'oracle.json'),
          'top_cell':cell.name,'dbu_um':.001,'required_families':[family],
          'source_layout':str(source),'source_reference':str(cdl),'pdk_root':str(Path(pdk_root).resolve()),
          'source_selection_bbox_dbu':RECIPES[family]['box'],'source_shape_counts':RECIPES[family]['counts'],
          'reopened_xor_against_positive':diff,'reference_circuit_changed':False,
          'status':'PREPARED_NOT_EXECUTED','assertion_scope':'primitive_recognition_only',
          'body_access_ready':False,'channel_qualification_ready':False,'native_dispatch_allowed':False,
          'physical_qualified':False,'limitations':oracle['limitations']}
        _write_json(folder/'fixture.json',record); records.append(record)
    _write_json(root/'fixtures.json',records); return records


def validate_prepared(fixture_path):
    """Bind actual GDS and CDL to the frozen oracle and original source masks."""
    import pya
    path=Path(fixture_path).resolve(); value=yaml_io.read_yaml(path)
    expected=validate_oracle(yaml_io.read_yaml(path.parent/'oracle.json')); family=expected['family']
    if value.get('fixture_id')!=expected['fixture_id'] or value.get('fixture_revision')!=REVISION or value.get('top_cell')!=expected['top_cell'] or value.get('dbu_um')!=.001 or value.get('required_families')!=[family] or value.get('status')!='PREPARED_NOT_EXECUTED': raise ValueError('Fixture/oracle identity mismatch')
    original,cell,source,cdl=_source(value['pdk_root'],family)
    for key,actual in [('layout',path.parent/'layout.gds'),('reference_netlist',path.parent/'reference.cdl'),('oracle',path.parent/'oracle.json'),('source_layout',source),('source_reference',cdl)]:
        if Path(value[key]).resolve()!=actual: raise ValueError('Fixture source/member path mismatch')
    reference='.SUBCKT '+cell.name+'\n'+RECIPES[family]['reference']+'\n.ENDS '+cell.name+'\n'
    if (path.parent/'reference.cdl').read_text(encoding='ascii')!=reference: raise ValueError('Independent reference changed')
    actual=pya.Layout(); actual.read(str(path.parent/'layout.gds')); diff=_compare_geometry(original,actual)
    mutation=expected['expected_mutation']; wanted=[] if mutation is None else [{'layer':mutation['layer'],'xor_area_dbu2':mutation['xor_area_dbu2']}]
    if diff!=wanted or value.get('reopened_xor_against_positive')!=wanted: raise ValueError('Actual source/mutation geometry differs')
    # Equal XOR area alone must not accept a different negative geometry.
    if mutation is not None:
        original.clear_layer(original.find_layer(*mutation['layer']))
        if _compare_geometry(original,actual): raise ValueError('Negative geometry differs from exact removal')
    return value,expected


def evaluate_observation(oracle,*,devices,execution,comparison):
    expected=validate_oracle(oracle); issues=[]
    base={'physical_qualified':False,'extractor_qualified':False,'body_access_qualified':False,'backend_comparison':comparison}
    if execution!='completed': return dict(base,assertion='NOT_EVALUATED',issues=['EXECUTION_INCOMPLETE'])
    if not isinstance(devices,list): raise ValueError('Missing observation is not empty inventory')
    if comparison!='not_requested': issues.append('BACKEND_COMPARISON_SCOPE_MISMATCH')
    if len(devices)!=expected['expected_device_count']: issues.append('DEVICE_INVENTORY_MISMATCH')
    if len(devices)==1 and expected['expected_device_count']==1:
        device=devices[0]
        if device.get('family')!=expected['family']: issues.append('DEVICE_FAMILY_MISMATCH')
        terms=device.get('terminals',{})
        if set(terms)!=set(expected['terminal_order']): issues.append('TERMINAL_INVENTORY_MISMATCH')
        else:
            hard=[terms[n] for n in expected['hard_terminal_distinct']]
            if any(not isinstance(v,str) or not v for v in hard) or len(set(hard))!=len(hard): issues.append('HARD_TERMINAL_PARTITION_MISMATCH')
            body=terms[expected['body_terminal']]
            if body is not None and (not isinstance(body,str) or not body): issues.append('BODY_OBSERVATION_INVALID')
        for name,wanted in expected['expected_parameters_si'].items():
            try:
                value=device['parameters_si'][name]
                if isinstance(value,bool) or not isinstance(value,(str,int,float)) or len(str(value))>128: raise ValueError()
                observed=Decimal(str(value)); target=Decimal(wanted)
                if not observed.is_finite() or abs(observed-target)>abs(target)*Decimal('1e-12'): issues.append('PARAMETER_MISMATCH:'+name)
            except (KeyError,ValueError,InvalidOperation): issues.append('PARAMETER_INVALID:'+name)
    return dict(base,assertion='FAIL' if issues else 'PASS',issues=issues,
                scope='primitive inventory and hard partition distinctness only; no anchored role or body-access qualification')


def channel_inventory(whitebox):
    """Recover declared family instances; never present this as native inventory."""
    if whitebox.get('schema')!='metahz.rfdesign-whitebox/v1': raise ValueError('Actual whitebox source required')
    bindings={x['id']:x for x in whitebox['primitive_bindings']}
    if len(bindings)!=len(whitebox['primitive_bindings']): raise ValueError('Duplicate primitive binding')
    rows=[]; seen=set()
    for cell in whitebox['source_cells']:
        for d in cell['devices']:
            identity=cell['component_id']+'.'+d['id']
            if identity in seen: raise ValueError('Duplicate source device')
            seen.add(identity); b=bindings[d['primitive_id']]
            pcell=str(b['pcell_ref']).replace('\\','/').rsplit('/',1)[-1] if b.get('pcell_ref') else None
            family={'npn13G2_code.py':'npn13G2','rfnmos_code.py':'rfnmos','rhigh_code.py':'rhigh','cmim_code.py':'cap_cmim'}.get(pcell)
            rows.append({'id':identity,'primitive_id':d['primitive_id'],'source_family':b['family'],
              'native_family_candidate':family,'model_ref':b['model_ref'],'pcell_ref':b['pcell_ref'],
              'model_terminal_order':b['model_terminal_order'],'parameters':deepcopy(d['parameters']),
              'connections':deepcopy(d['connections']),'layout_status':d['layout_ref']['status'],
              'limitation':None if family else 'No reviewed device-family extractor mapping for this declared fixture primitive'})
    return {'schema':'metahz.rfic-source-family-inventory/1','binding':deepcopy(whitebox['binding']),
      'geometry_artifact_id':whitebox['layout_artifact_id'],'origin':'declared_whitebox_source_not_native',
      'devices':rows,'required_native_families':sorted({x['native_family_candidate'] for x in rows if x['native_family_candidate']}),
      'unmapped_device_ids':[x['id'] for x in rows if not x['native_family_candidate']],
      'native_executed':False,'physical_qualified':False}


def evaluate_imported_result(oracle,result,*,request):
    """Evaluate authenticated-importer output; caller must authenticate raw run.

    Like the original MIM bridge, this pure function is not a provenance gate.
    It neither launches nor promotes the supplied record as actual execution.
    """
    from metaclaw_core.rfdesign import extraction_evidence
    expected=validate_oracle(oracle)
    from .extraction_fixtures import validate_observation_schema
    validate_observation_schema(result,request)
    for key in extraction_evidence.BINDING_FIELDS:
        if key not in result or key not in request or json.dumps(result[key],sort_keys=True,allow_nan=False)!=json.dumps(request[key],sort_keys=True,allow_nan=False): raise ValueError('Fixture request/result binding differs: '+key)
    identity=expected['fixture_id']
    if (request['component_id']!=identity or request['geometry_artifact_id']!=identity or
        request['source_binding']['design_id']!=identity or request['source_binding']['design_revision_id']!=REVISION or
        request['context']!={'mode':'process_fixture','parent_obligations':[]} or request['required_families']!=[expected['family']] or
        request['top_cell']!=expected['top_cell'] or request['dbu_um']!=.001): raise ValueError('Outside frozen fixture context')
    if result.get('reduction_map')!=[] or result.get('process_rules')!={'status':'not_requested'}: raise ValueError('Unreduced recognition scope required')
    diagnostics=result.get('diagnostics')
    if not isinstance(diagnostics,list): raise ValueError('Observed diagnostics required')
    unexpected=[]
    for d in diagnostics:
        if d.get('code')=='REGION_LOCATORS_UNAVAILABLE': continue
        if d.get('code')=='MANDATORY_FAMILY_NOT_RECOGNIZED' and expected['expected_device_count']==0 and d.get('families')==[expected['family']]: continue
        if (d.get('code')=='UNCONNECTED_RECOGNIZED_TERMINAL' and expected['expected_device_count']==1
                and d.get('role')==expected['body_terminal']
                and set(d)=={'code','device_id','role'}):
            matching=[x for x in result.get('devices',[]) if x.get('id')==d.get('device_id') and x.get('family')==expected['family']]
            if (len(matching)==1 and any(t.get('role')==expected['body_terminal'] and 'net_id' in t and t['net_id'] is None
                    for t in matching[0].get('terminals',[]))):
                continue  # Frozen primitive-only oracle expressly excludes body-access claims.
        unexpected.append(d.get('code','UNCLASSIFIED_DIAGNOSTIC'))
    devices=result.get('devices')
    if not isinstance(devices,list): raise ValueError('Missing native inventory is not empty')
    units={'we':'um','le':'um','Nx':'1','m':'1'} if expected['family']=='npn13G2' else (
        {'W':'um','L':'um','AS':'um^2','AD':'um^2','PS':'um','PD':'um'} if expected['family']=='rfnmos' else {'w':'um','l':'um','ps':'um','b':'1','m':'1'})
    scale={'um':Decimal('1e-6'),'um^2':Decimal('1e-12'),'1':Decimal(1)}; converted=[]
    for device in devices:
        parameters={}; terminals={}
        for p in device['parameters']:
            name=p['name']; v=p['value']
            if name in parameters or name not in units or p['unit']!=units[name] or isinstance(v,bool) or not isinstance(v,(int,float)) or not Decimal(str(v)).is_finite(): raise ValueError('Native parameter/unit invalid')
            parameters[name]=str(Decimal(str(v))*scale[p['unit']])
        for t in device['terminals']:
            if t['role'] in terminals: raise ValueError('Duplicate native terminal role')
            terminals[t['role']]=t['net_id']
        converted.append({'family':device['family'],'parameters_si':parameters,'terminals':terminals})
    evaluation=evaluate_observation(expected,devices=converted,execution=result['execution']['status'],comparison=result['comparison']['status'])
    if unexpected:
        evaluation['assertion']='FAIL'; evaluation['issues'].extend('UNEXPECTED_NATIVE_DIAGNOSTIC:'+str(x) for x in unexpected)
    evaluation.update(request_id=request['request_id'],fixture_id=identity)
    return evaluation


CATALOGUE_IDS = tuple([f'CAP{i:02}' for i in range(1,5)]+[f'DEV{i:02}' for i in range(1,7)]+
    [f'BODY{i:02}' for i in range(1,12)]+[f'VIA{i:02}' for i in range(1,8)]+
    [f'REG{i:02}' for i in range(1,4)]+[f'MODE{i:02}' for i in range(1,5)]+
    [f'IO{i:02}' for i in range(1,3)]+[f'RUN{i:02}' for i in range(1,4)])


def readiness_matrix(catalogue,inventory,fixtures):
    """Project supplied forty requirements onto actual declared family scope.

    These are preparation statuses, not fixture/native qualification. Software
    coverage from other lanes is attached separately by the integrating owner.
    """
    from .extraction_fixtures import POSITIVE,NEGATIVE
    from .extraction_cap_variants import BASE as CAP_BASE, ROTATED as CAP_ROTATED
    cases=catalogue.get('fixtures',[])
    if len(cases)!=40 or {x['id'] for x in cases}!=set(CATALOGUE_IDS): raise ValueError('Exact supplied 40-case catalogue required')
    if inventory.get('schema')!='metahz.rfic-source-family-inventory/1': raise ValueError('Source family inventory required')
    records={x['fixture_id']:x for x in fixtures}
    if len(records)!=len(fixtures): raise ValueError('Duplicate fixture identity')
    bindings={'CAP01':[POSITIVE],'CAP03':[NEGATIVE],'CAP04':[CAP_BASE,CAP_ROTATED],
              'DEV01':[fixture_id('rfnmos')],'DEV02':[fixture_id('rfnmos',True)],
              'DEV06':[fixture_id('npn13G2'),fixture_id('npn13G2',True)]}
    family_for={'CAP01':'cap_cmim','CAP02':'cap_cmim','CAP03':'cap_cmim','CAP04':'cap_cmim',
        **{f'DEV{i:02}':'rfnmos' for i in range(1,6)},'DEV06':'npn13G2'}
    rows=[]
    for case in cases:
        identity=case['id']; family=family_for.get(identity); wanted=bindings.get(identity,[])
        present=[records[x] for x in wanted if x in records and records[x].get('status')=='PREPARED_NOT_EXECUTED']
        applicable='APPLICABLE' if family in inventory['required_native_families'] else 'CONDITIONAL_LOCAL_RULE_OR_CONTEXT'
        if family and family not in inventory['required_native_families']: applicable='NOT_APPLICABLE_SOURCE_FAMILY_ABSENT'
        status='PREPARED_PARTIAL_SCOPE' if wanted and len(present)==len(wanted) else 'BLOCKED_NOT_PREPARED'
        if applicable.startswith('NOT_APPLICABLE'): status='NOT_APPLICABLE'
        if identity.startswith('BODY'):
            blocker='No independently frozen complete native body/tap/contact/bias or parent-context positive/negative witness fixture; recognition annotations do not close access.'
        elif identity.startswith('VIA'):
            blocker='Native process-bound contact and separate enclosure/DRC fixtures are not prepared. Existing conservative route tests do not qualify native connectivity or legality.'
        elif identity.startswith(('MODE','REG','IO','RUN')):
            blocker='Owned by mode/importer/region/runtime integration lane; this matrix grants no coverage without its exact executed test/native receipt.'
        elif identity=='CAP04' and len(present)==len(wanted):
            blocker='Rigid transform, existing plate anchors and exact expected native support masks are prepared; complete routed parent and native qualification remain absent.'
        elif identity in ('DEV04','DEV05','CAP04'):
            blocker='Parameter-domain or transformed anchored-terminal fixture not prepared; one original orientation/single finger cannot cover it.'
        elif identity=='CAP02': blocker='No source-bound legal interlayer plate-short mutation prepared.'
        else: blocker='Only independent primitive recognition is prepared; anchored roles, legal body access and actual native execution remain unqualified.'
        rows.append({'id':identity,'title':case['title'],'applicability':applicable,'preparation':status,
          'fixture_ids':[x['fixture_id'] for x in present],
          'fixture_paths':[str(Path(x['layout']).parent/'fixture.json') for x in present],
          'blocking_requirement':blocker,'native_execution':'NOT_EXECUTED_LOCAL',
          'catalogue_acceptance_complete':False,'physical_qualified':False})
    return {'schema':'metahz.rfic-extraction-fixture-readiness/1','source_binding':deepcopy(inventory['binding']),
      'inventory_origin':inventory['origin'],'cases':rows,'count':40,
      'additional_required_family_fixtures':{family:[x for x in records if x in (fixture_id(family),fixture_id(family,True))]
          for family in ('rhigh',)},'unmapped_source_devices':inventory['unmapped_device_ids'],
      'native_attempts_approved':0,'approval_event':None,'dispatch_allowed':False,
      'native_extractor_qualified':False,'all_channel_scope_ready':False}
