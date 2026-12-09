"""Assess generated CMIM recognition and finite pin support from actual saved L2N.

Expectations come only from the generated source capsule and captured rule text.
Invoke inside a parent-owned software worker; this module launches no extractor.
"""
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign.records import same
from . import extraction_database as database
from . import extraction_request, extraction_results, extraction_backend
from .extraction_queries import _read
from .extraction_reconciliation import observe_anchor, _admitted_profile, _scene_source_path
from .learning_circuit import _component

SCHEMA='metahz.learning-cmim-native-assessment/1'
ROLES={'PLUS':('mim_top','TopMetal1','topmetal1_con'),
       'MINUS':('mim_btm','Metal5','metal5_con')}
RULES={
    'rule_decks/cap_derivations.lvs':[
        'mim_top = mim_drw.overlapping(topmetal1_con)',
        'cmim_top = mim_top.not(mimcap_exclude)',
        'cmim_btm = mim_btm.covering(cmim_top)'],
    'rule_decks/cap_extraction.lvs':["extract_devices(MIMCAPExtractor.new('cap_cmim'), {", "'core' => cmim_top,"],
    'rule_decks/cap_connections.lvs':['connect(cmim_btm, metal5_con)',
        'connect(cmim_top, mim_via)','connect(mim_via, topmetal1_con)'],
    'rule_decks/custom_mim_extractor.lvs':["device.set_parameter('w', width * $unit)",
        "device.set_parameter('l', length * $unit)",
        'width_edges = dev_edges.with_angle(0, false)',
        'width = get_uniq_length(width_edges)','length = get_uniq_length(len_edges)']}


def expected(component_root):
    """No extracted values/files are read while constructing this oracle."""
    component=_component(component_root);sizing=component['sizing']
    pins=[]
    for pin in component['terminals']:
        role,layer,symbol=ROLES[pin['terminal']]
        if pin['layer']!=layer:raise ValueError('Generated CMIM pin layer differs from reviewed process role')
        if (not isinstance(pin.get('polygon_um'),list) or len(pin['polygon_um'])<3
                or any(len(point)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in point)
                    for point in pin['polygon_um'])):
            raise ValueError('Finite generated process pin polygon required')
        pins.append({'terminal':deepcopy(pin),'native_role':role,'native_symbol':symbol})
    geometry=source_area_expectation(component['scene'],sizing)
    return {'schema':'metahz.learning-cmim-source-expectation/1',
        'design_binding':deepcopy(component['design_binding']),'component_id':component['component_id'],
        'artifact_id':component['artifact_id'],'top_cell':component['top_cell'],**geometry,
        'parameters':{'w':{'value':sizing['width_m']*1e6,'unit':'um'},
            'l':{'value':sizing['length_m']*1e6,'unit':'um'},'m':{'value':1,'unit':'1'}},
        'pins':pins,'expected_device_count':1,'family':'cap_cmim',
        'distinct_terminal_roles':['mim_top','mim_btm'],'physical_qualified':False}


def source_area_expectation(scene,sizing):
    """Rational area of the unique validated source MIM rectangle, before native data."""
    for value in (sizing['width_m'],sizing['length_m'],scene['source']['precision_m']):
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError('Positive finite source dimensions and precision required')
    # This generator intentionally sizes square CMIMs. Do not imply an admitted
    # width/length rotation convention for a future rectangular generator.
    if sizing['width_m']!=sizing['length_m']:raise ValueError('Only the current square CMIM generator is reviewed')
    step=scene['source']['precision_m']*1e6
    layers=[r for r in scene['process_stack']['layers'] if r['name']=='MIM']
    if len(layers)!=1:raise ValueError('Unique authoritative MIM source mask required')
    lid=f'gds:{layers[0]["gds_layer"]}:{layers[0]["datatype"]}'
    shapes=[r for r in scene['flattened_shapes'] if r['layer_id']==lid]
    if len(shapes)!=1 or shapes[0]['holes_um']:raise ValueError('Single unperforated source MIM core required')
    core=database.source_polygon_dbu(shapes[0]['outer_um'],[],source_dbu_um=step,native_dbu_um=step)
    points=core['outer_dbu'];xs={p[0] for p in points};ys={p[1] for p in points}
    if len(points)!=4 or len(xs)!=2 or len(ys)!=2 or set(map(tuple,points))!={(x,y) for x in xs for y in ys}:
        raise ValueError('Reviewed source MIM core must be an exact rectangle')
    width=Fraction(max(xs)-min(xs))*Fraction(str(step));length=Fraction(max(ys)-min(ys))*Fraction(str(step))
    if not math.isclose(float(width),sizing['width_m']*1e6,rel_tol=1e-12) or not math.isclose(float(length),sizing['length_m']*1e6,rel_tol=1e-12):
        raise ValueError('Source mask rectangle differs from declared generated dimensions')
    area=width*length
    return {'source_dbu_um':step,'source_core_polygon_dbu':core,'source_core_layer':deepcopy(layers[0]),
        'exact_core_area_um2':{'numerator':area.numerator,'denominator':area.denominator}}


def _rule_evidence(deck):
    result=[]
    for relative,statements in RULES.items():
        lines=(deck/relative).read_text(encoding='utf-8').splitlines()
        for statement in statements:
            matches=[i for i,line in enumerate(lines,1) if line.strip()==statement]
            if not matches:raise ValueError('Reviewed CMIM rule changed: '+statement)
            result.append({'path':relative,'lines':matches,'statement':statement})
    return result


def area_serialization_relation(oracle,raw,saved,comparison,*,allow_other_devices=False):
    """Only a derived A scalar may undergo at most two binary64 ULPs rounding.

    Raw/saved exact replay stays unchanged. The area reference is rational
    integer source geometry, not a fitted tolerance or an observed result.
    """
    result={'status':'NOT_ESTABLISHED','policy':'source-grid-derived-area-two-binary64-ulps/v1',
        'exact_replay_preserved':deepcopy(comparison),'physical_qualified':False}
    if type(allow_other_devices) is not bool:raise ValueError('Explicit boolean device scope required')
    if not allow_other_devices and (len(raw.get('devices',[]))!=1 or len(saved.get('devices',[]))!=1):return result
    pair=(deepcopy(raw),deepcopy(saved));observed=[]
    exact=Fraction(oracle['exact_core_area_um2']['numerator'],oracle['exact_core_area_um2']['denominator'])
    rounded=float(exact);bound=2*Fraction.from_float(math.ulp(rounded))
    for record in pair:
        for item in record['devices']:
            parameters=item.get('parameters',[])
            if len({p['name'] for p in parameters})!=len(parameters):return result
            if any(type(p['value']) not in (int,float) or not math.isfinite(p['value']) for p in parameters):return result
        capacitors=[device for device in record['devices'] if device['family']=='cap_cmim']
        if len(capacitors)!=1:return result
        device=capacitors[0]
        rows=[p for p in device['parameters'] if p['name']=='A']
        if len(rows)!=1 or rows[0]['unit']!='um^2' or type(rows[0]['value']) not in (int,float):return result
        value=rows[0]['value']
        if not math.isfinite(value) or abs(Fraction.from_float(float(value))-exact)>bound:return result
        observed.append(value);rows[0]['value']=rounded
    if database._graph(pair[0])[:3]!=database._graph(pair[1])[:3]:return result
    if raw['top_cell']!=saved['top_cell'] or raw['dbu_um']!=saved['dbu_um']:return result
    if comparison['terminal_support_relation']!='EXACT_NAMED_LAYER_DBU_POLYGONS':return result
    result.update(status='AREA_SERIALIZATION_COMPATIBLE',raw_area_um2=observed[0],saved_area_um2=observed[1],
        exact_source_area_um2=deepcopy(oracle['exact_core_area_um2']),maximum_error_um2=float(bound),
        scope='Derived area only; all other parameters, terminal roles, net partitions and support remain exact')
    return result


def assess(oracle,saved,anchors,coverage,comparison,area_relation=None):
    """Pure assertion boundary; supplied dictionaries alone are not native proof."""
    issues=[];devices=saved.get('devices',[])
    if len(devices)!=1 or devices[0].get('family')!='cap_cmim':issues.append('ONE_CMIM_REQUIRED')
    else:
        device=devices[0];parameters=device.get('parameters',[])
        if len({p.get('name') for p in parameters})!=len(parameters):raise ValueError('Duplicate native parameter')
        params={p['name']:p for p in parameters}
        for name,wanted in oracle['parameters'].items():
            actual=params.get(name,{})
            if (actual.get('unit')!=wanted['unit'] or type(actual.get('value')) not in (int,float)
                    or not math.isfinite(actual['value'])
                    or (actual['value']!=wanted['value'] if name=='m' else
                        not math.isclose(actual['value'],wanted['value'],rel_tol=1e-12,abs_tol=1e-9))):
                issues.append('PARAMETER_MISMATCH:'+name)
        terminals=device.get('terminals',[]);roles={t['role']:t['net_id'] for t in terminals}
        if len(terminals)!=2 or set(roles)!=set(oracle['distinct_terminal_roles']):issues.append('TERMINAL_ROLE_MISMATCH')
        elif None in roles.values() or len(set(roles.values()))!=2:issues.append('TERMINAL_PARTITION_MISMATCH')
        for pin in oracle['pins']:
            tid=pin['terminal']['id'];rows=[a for a in anchors if a['terminal_id']==tid]
            covers=[c for c in coverage if c['terminal_id']==tid]
            wanted=roles.get(pin['native_role'])
            if (len(rows)!=1 or rows[0]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET'
                    or rows[0]['net_ids']!=[wanted]):issues.append('PIN_ANCHOR_ASSOCIATION:'+tid)
            if (len(covers)!=1 or covers[0]['covered_net_ids']!=[wanted]):issues.append('PIN_POLYGON_COVERAGE:'+tid)
    if (comparison.get('inventory_relation')!='EXACT_OBSERVED_INVENTORY_MATCH'
            and (area_relation or {}).get('status')!='AREA_SERIALIZATION_COMPATIBLE'):
        issues.append('RAW_SAVED_INVENTORY_NOT_ESTABLISHED')
    if comparison.get('terminal_support_relation')!='EXACT_NAMED_LAYER_DBU_POLYGONS':issues.append('RAW_SAVED_SUPPORT_NOT_ESTABLISHED')
    return {'assertion':'FAIL' if issues else 'PASS','issues':issues,
        'scope':'One generated CMIM dimensions, distinct native terminals and finite pin association only',
        'physical_qualified':False,'rf_qualified':False,'full_lvs_passed':False,'drc_passed':False,
        'parent_access_qualified':False,'substrate_parasitics_qualified':False}


def validate_execution(receipt,root):
    tree=receipt.get('process_tree',{});charge=receipt.get('ledger_receipt',{})
    resources=charge.get('resources',{})
    if (receipt.get('status')!='COLLECTED' or receipt.get('process_release')!='owned context closed'
            or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
            or charge.get('family')!='static_device_extraction' or charge.get('status')!='process_completed'
            or charge.get('worker_completion_status')!='stopped'
            or resources.get('operation')!='static_device_extraction' or resources.get('subject')!='learning_component'
            or resources.get('job_dir')!=str(root) or resources.get('command')!=receipt.get('command')
            or not isinstance(receipt.get('command'),list) or not receipt['command']
            or receipt.get('memory',{}).get('scope')!='windows_job_committed_memory_including_descendants'
            or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Actual stopped owned Learning native extraction completion required')


def inspect(job_dir,component_root):
    root=Path(job_dir).resolve(strict=True);source=Path(component_root).resolve(strict=True)
    oracle=expected(source)  # Freeze intent before reading observed native values.
    component=_component(source)
    request=yaml_io.read_yaml(root/'request.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_request.validate_staged(request,root)
    binding={k:oracle['design_binding'][k] for k in ('project_id','design_id','design_revision_id','architecture')}
    if (not same(request['source_binding'],binding) or request['geometry_artifact_id']!=oracle['artifact_id']
            or request['component_id']!='learning_'+oracle['component_id']
            or request['top_cell']!=oracle['top_cell'] or request['required_families']!=['cap_cmim']
            or request['context']!={'mode':'component_local_with_parent_obligations',
                'parent_obligations':['parent_access_return_unextracted','plate_substrate_parasitics_unextracted']}
            or Path(request['inputs']['layout']['source_path']).resolve()!=source/'geometry.gds'
            or Path(request['inputs']['intended']['source_path']).resolve()!=source/'component.cir'
            or _scene_source_path(component['scene']['source']['path'])!=source/'geometry.gds'):
        raise ValueError('Native extraction belongs to another generated component/source context')
    profile=_admitted_profile(root,request);rules=_rule_evidence(root/'native/deck')
    receipt=yaml_io.read_yaml(root/'execution.yaml',max_bytes=database.MAX_JSON_BYTES)
    validate_execution(receipt,root)
    if (root/'result.yaml').exists():
        result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
        extraction_evidence.inspect_result(result,request=request,artifact_root=root)
        # Recollect source-bound native outputs even if normalization was already
        # retained by the parent; filenames alone do not authenticate completion.
        plan=yaml_io.read_yaml(root/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES)
        extraction_backend.collect(plan,exit_code=0)
    else:result=extraction_results.import_result(root,profile=profile)
    if (result.get('recognition',{}).get('status')!='complete'
            or result.get('comparison')!={'status':'not_requested'}
            or result.get('process_rules')!={'status':'not_requested'} or result.get('reduction_map')!=[]):
        raise ValueError('Complete unreduced recognition-only result required')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw)
    mask=oracle['source_core_layer']
    if bindings.get('mim_drw',{}).get('original_gds')!={'layer':mask['gds_layer'],'datatype':mask['datatype']}:
        raise ValueError('Source core mask differs from captured native MIM layer authority')
    import pya
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',
        top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    regions=[];region_objects={};budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    for symbol in sorted({p['native_symbol'] for p in oracle['pins']}):
        if symbol not in bindings or sum(r['name']==symbol for r in saved['layers'])!=1:
            raise ValueError('Required exact persisted process conductor unavailable: '+symbol)
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Only flat source-local CMIM readback is admitted')
            for net in _read(circuit,'each_net'):
                nid=f'saved.c{ci}.n{_read(net,"cluster_id")}'
                region=_read(native,'shapes_of_net',net,layer,False)
                polygons=database._region_polygons(region,budget)
                if polygons:
                    region_objects[(nid,symbol)]=region
                    regions.append({'id':f'contact_region_{len(regions)}','net_id':nid,
                        'native_layer_symbol':symbol,'source_binding':deepcopy(bindings[symbol]),
                        'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','dbu_um':request['dbu_um'],'polygons':polygons})
    anchors=[];coverage=[]
    for row in oracle['pins']:
        terminal=row['terminal'];anchors.append(observe_anchor(terminal,regions,dbu_um=request['dbu_um']))
        coordinates=database.source_polygon_dbu(terminal['polygon_um'],[],
            source_dbu_um=oracle['source_dbu_um'],native_dbu_um=request['dbu_um'])
        pin=pya.Region(pya.Polygon([pya.Point(*p) for p in coordinates['outer_dbu']]))
        if pin.is_empty():raise ValueError('Source pin cannot be empty')
        matches=[nid for (nid,symbol),region in region_objects.items()
                 if symbol==row['native_symbol'] and (pin-region).is_empty()]
        coverage.append({'terminal_id':terminal['id'],'covered_net_ids':sorted(matches),
            'source_polygon_dbu':coordinates,'scope':'Full finite pin polygon covered by actual native net conductor',
            'physical_qualified':False})
    comparison=database.compare(raw,saved)
    area_relation=area_serialization_relation(oracle,raw,saved,comparison)
    return {'schema':SCHEMA,'expectation':oracle,'assessment':assess(oracle,saved,anchors,coverage,comparison,area_relation),
        'request_binding':{k:request[k] for k in database.IDENTITY},'source_component':str(source),
        'native_database':str(root/'native/result.l2n'),'normalized_result':str(root/'result.yaml'),
        'saved_inventory':saved,'replay_comparison':comparison,'area_serialization':area_relation,'anchor_observations':anchors,
        'pin_polygon_coverage':coverage,'native_contact_regions':regions,'rule_evidence':rules,
        'physical_qualified':False,'rf_qualified':False,'comparison':'not_requested','process_rules':'not_requested',
        'remaining':['parent access/return extraction','plate/substrate parasitics','DRC','RF model validity']}
