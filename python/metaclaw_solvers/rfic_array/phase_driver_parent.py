"""Private, unrouted current-phase/actual-buffer parent; no native dispatch.

Reuses the existing parent integer-DBU and driver source/native verifiers.
This is a geometry/context baseline for later routing, never an adopted driver.
"""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from . import channel_layout as parent,control_driver as driver,phase_control_complement as complement
from . import extraction_request,extraction_backend,process_repair,physical_rf_access

SCHEMA='metahz.rfic-private-phase-driver-parent/1'
VERSION='phase-driver-unrouted-parent-20261004-v1'
TOP='METACLAW_PHASE_DRIVER_CH00'
OBLIGATIONS=['DRIVER_X_TO_PHASE_SEL_AND_SEL_N_UNROUTED','CONTROLLER_TO_DRIVER_A_UNROUTED',
    'DRIVER_EXTERNAL_VDD_VSS_UNROUTED','PHASE_GND_AND_SUBSTRATE_DISTINCT_UNQUALIFIED',
    'SHARED_PARENT_BODY_RELATIONS_UNOBSERVED','LOADED_DRIVER_TIMING_STRESS_UNQUALIFIED',
    'PARENT_DRC_LVS_PEX_RF_UNQUALIFIED']
NATIVE_EXPECTATIONS={'device_count':56,'phase_devices':48,'driver_devices':8,
    'original_finite_conductors_preserved':True,'within_occurrence_conductor_partition_preserved':True,
    'nonbody_primitive_graph_preserved':True,'driver_x_to_phase_selectors':'distinct',
    'driver_a_and_x_to_phase_sel_sel_n_gnd':'distinct',
    'shared_body_relation':'observe_without_presuming_same_or_distinct',
    'external_ground_connected':False,'body_access_verified':False,'rf_qualified':False}


def _yaml(path):return yaml_io.read_yaml(path,max_bytes=parent.LIMIT)


def _witness(paths):
    """Call-local exact bytes only; no stored cache or derived identity gate."""
    result={};size=0
    for path in paths:
        path=Path(path).resolve(strict=True)
        if not path.is_file() or path.stat().st_size>256*1024**2:raise ValueError('Bounded immutable input required')
        size+=path.stat().st_size
        if size>512*1024**2:raise ValueError('Operation-local input witness exceeds memory bound')
        result[path]=path.read_bytes()
    return result


def _current(witness):
    if any(not p.is_file() or p.read_bytes()!=value for p,value in witness.items()):
        raise ValueError('An operation-local verified source/native input changed')


def _case_witness(source,native,readback,name):
    candidate=parent._read(source/'process-geometry.json')
    return _witness([source/file for file in ('process-geometry.json','geometry-projection.json','project.json','pc_ch_00.sp')]
        +[source/m['gds_path'] for m in candidate['masters'].values()]
        +[native/file for file in ('request.yaml','extraction-plan.yaml','execution.yaml','native/result.l2n','native/raw-extraction.json')]
        +[readback/(name+'-native-observation.json'),readback/(name+'-summary.yaml')])


def _same_native_observation(left,right):
    """One declared audit runtime differs on replay; all evidence stays exact.

    Original/fresh records retain their actual measured timing. Do not extend
    this exception to unknown fields, native data, source metadata or metrics.
    """
    def semantic(value):
        try:elapsed=value['phase']['current_candidate_audit']['elapsed_seconds']
        except (KeyError,TypeError) as error:raise ValueError('Declared current audit timing is required') from error
        if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0:
            raise ValueError('Current audit timing must be finite nonnegative and nonboolean')
        result=deepcopy(value);del result['phase']['current_candidate_audit']['elapsed_seconds']
        return result
    return same(semantic(left),semantic(right))


def _collect_rule_result(rule_result,*,source_layout,top_cell,source_binding):
    """Recollect actual selected rules from immutable staged bytes and receipts."""
    from . import process_rule_check
    path=Path(rule_result).resolve(strict=True);layout=Path(source_layout).resolve(strict=True)
    if path.name!='process-rule-result.yaml':raise ValueError('Actual selected process result member required')
    plan=_yaml(path.parent/'process-rule-plan.yaml')
    if (Path(plan['job_dir']).resolve(strict=True)!=path.parent
        or Path(plan['source_layout']).resolve(strict=True)!=layout
        or plan['top_cell']!=top_cell or plan['source_binding']!=source_binding
        or plan['scope']!='ch_00' or plan['rule_set']!='main_core'):
        raise ValueError('Exact current source/top/project and main_core plan required')
    # collect validates the retained official deck and source bytes, owned
    # version/run receipts, zero remaining children, log and native markers.
    observed=process_rule_check.collect(plan);retained=_yaml(path)
    if not same(observed,retained):raise ValueError('Retained process result differs from actual native recollection')
    if (observed.get('execution_status')!='PROCESS_COMPLETED'
        or observed.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
        or type(observed.get('violation_count')) is not int or observed['violation_count']!=0):
        raise ValueError('Exact current positive main_core result required')
    return observed


def _replay_phase_matrix(row,readback,pdk_source):
    """One operation-local17 replay, then independent18c source/control replay."""
    campaign=row['root'].parent;readback=Path(readback).resolve(strict=True)
    if row['root']!=campaign/'phase-sel-complement-positive-18c' or readback!=campaign/'phase-sel-complement-readback-18c':
        raise ValueError('Exact reviewed18c source/readback namespaces required')
    matrix=_yaml(campaign/'phase-sel-complement-cases-18c.yaml')
    retained=_yaml(readback/'summary.yaml')
    record=row['master']['manifest'][complement.KEY]
    expected=[('positive',None)]+[(f'missing-via1-{i}',{'kind':'via1','index':i}) for i in range(4)]
    expected += [(f'edge-open-{i}',{'kind':'edge','index':i}) for i in range(3)]
    expected += [(f'missing-via2-{i}',{'kind':'via2','index':i}) for i in record['plan']['via2_endpoint_indices']]
    if ([(c['case'],c['control']) for c in matrix['cases']]!=expected
        or [(c['case'],c['control']) for c in retained['cases']]!=expected
        or retained.get('physical_qualified') is not False or retained.get('external_ground_connected') is not False):
        raise ValueError('Exact full source/control matrix sequence required')
    # Reuse only this freshly read and independently replayed baseline object
    # inside this call. No persistent acceptance or stat-keyed cache exists.
    baseline_witness=_case_witness(campaign/'phase-sel-stem-positive-17',campaign/'native-phase-sel-stem-positive-17',
        campaign/'phase-sel-stem-readback-17','positive')
    baseline=physical_rf_access.inspect(campaign/'native-phase-sel-stem-positive-17',
        campaign/'phase-sel-stem-positive-17',pdk_source=pdk_source)
    if (not _same_native_observation(baseline,parent._read(campaign/'phase-sel-stem-readback-17/positive-native-observation.json'))
        or baseline['request_binding']!=record['source_observation_binding']):
        raise ValueError('Actual17 baseline source/native observation changed')
    cases=[];requests=set();artifacts=set()
    for entry,(name,control),retained_case in zip(matrix['cases'],expected,retained['cases']):
        source=campaign/f'phase-sel-complement-{name}-18c';native=campaign/f'native-phase-sel-complement-{name}-18c'
        if (Path(entry['source']).resolve(strict=True)!=source or Path(entry['native']).resolve(strict=True)!=native
            or entry.get('dispatch') is not False):raise ValueError('Complementary case source/native identity differs')
        if name=='positive' and Path(entry['main_core']).resolve(strict=True)!=campaign/'process-phase-sel-complement-main_core-18c':
            raise ValueError('Positive matrix process-rule identity differs')
        witness=_case_witness(source,native,readback,name)
        candidate=parent._read(source/'process-geometry.json')
        if len(candidate['masters'])!=1:raise ValueError('One exact complementary master required')
        master=next(iter(candidate['masters'].values()));mf=master['manifest'];actual=mf[complement.KEY]
        if (actual['control']!=control or actual['source_observation_binding']!=baseline['request_binding']
            or actual['status']!='generated_sel_complement_tree' or mf['component_id']!='pc_ch_00'
            or not same(parent._read(source/'project.json'),row['project'])
            or (source/'pc_ch_00.sp').read_bytes()!=(row['root']/'pc_ch_00.sp').read_bytes()):
            raise ValueError('Actual complementary source/control or intended circuit differs')
        observed=physical_rf_access.inspect(native,source,pdk_source=pdk_source)
        if not _same_native_observation(observed,parent._read(readback/(name+'-native-observation.json'))):
            raise ValueError('Actual saved complementary case differs from retained observation')
        request=observed['request_binding']
        if request['request_id'] in requests or request['geometry_artifact_id'] in artifacts:
            raise ValueError('Duplicate actual complementary case identity')
        requests.add(request['request_id']);artifacts.add(request['geometry_artifact_id'])
        result=complement.assess(observed,mf,master['scene'],baseline_observation=baseline,pdk_source=pdk_source)
        if (result['control']!=control or result['expected_topology_observed'] is not True or result['device_count']!=48
            or not same(result,_yaml(readback/(name+'-summary.yaml')))
            or not same({'case':name,**result},retained_case)):
            raise ValueError('Recomputed complementary case/control assessment differs')
        _current(witness)
        cases.append(result)
    _current(baseline_witness)
    if not same(matrix,_yaml(campaign/'phase-sel-complement-cases-18c.yaml')) or not same(retained,_yaml(readback/'summary.yaml')):
        raise ValueError('Complementary source/control matrix changed during replay')
    return cases


def _admit_phase(root,readback,rule_result,pdk_source):
    row=parent._load(root,'pc_ch_00');mf=row['master']['manifest'];record=mf[complement.KEY]
    if record['control'] is not None or record['status']!='generated_sel_complement_tree':
        raise ValueError('Current positive complementary source required')
    readback=Path(readback).resolve(strict=True)
    if Path(rule_result).resolve(strict=True)!=row['root'].parent/'process-phase-sel-complement-main_core-18c/process-rule-result.yaml':
        raise ValueError('Exact positive18c matrix process result required')
    cases=_replay_phase_matrix(row,readback,pdk_source)
    positive=cases[0];binding=positive['request_binding']
    if (binding['geometry_artifact_id']!=row['projection']['artifact_id'] or binding['component_id']!='pc_ch_00'
        or binding['source_revision_id']!=row['project']['revision']['design_revision_id']):
        raise ValueError('Admitted complementary observation differs from source')
    rule_binding={k:row['project'][k] for k in ('project_id','design_id','architecture')}
    rule_binding.update(design_revision_id=binding['source_revision_id'],artifact_id=binding['geometry_artifact_id'],component_id='pc_ch_00')
    _collect_rule_result(rule_result,source_layout=row['gds'],top_cell=row['master']['scene']['source']['top_cell'],source_binding=rule_binding)
    return row,{'readback':str(readback),'positive_request_binding':binding,'control_count':len(cases)-1,
                'main_core_result':str(Path(rule_result).resolve()),'native_expected_device_count':48}


def place_west(*,phase_bounds,reservation,driver_bounds,site,clearance,dbu):
    """One deterministic site-aligned empty west strip; never relocate phase."""
    if (len(phase_bounds)!=4 or len(reservation)!=4 or len(driver_bounds)!=4 or len(site)!=2
        or any(type(v) not in (int,float) or not math.isfinite(v) for v in [*phase_bounds,*reservation,*driver_bounds,*site,clearance])
        or min(*site,clearance)<=0):raise ValueError('Finite source placement inputs required')
    if type(dbu) not in (int,float) or not math.isfinite(dbu) or dbu<=0:
        raise ValueError('Positive finite parent DBU required')
    # An accidentally on-grid origin does not make the unchanged source masks
    # or legal placement lattice representable. Reservations/clearance remain
    # continuous inequalities; they are not material vertices to be snapped.
    try:
        for value in (*phase_bounds,*driver_bounds,*site):parent._units(value,dbu)
    except ValueError as error:
        raise ValueError('Source bounds and placement site must lie exactly on parent DBU') from error
    x=math.floor((phase_bounds[0]-clearance-driver_bounds[2])/site[0])*site[0]
    y=math.ceil((reservation[1]+clearance-driver_bounds[1])/site[1])*site[1]
    origin=[parent._units(x,dbu)*dbu,parent._units(y,dbu)*dbu]
    placed=[driver_bounds[i]+origin[i%2] for i in range(4)]
    if (placed[0]<reservation[0] or placed[1]<reservation[1] or placed[2]>reservation[2]
        or placed[3]>reservation[3] or placed[2]>phase_bounds[0]-clearance+1e-9):
        raise ValueError('No source-bounded west strip for unchanged driver pair')
    return origin,placed


def wrapper(phase_text,driver_text):
    if not phase_text.lstrip().startswith('* Generated') or '.subckt pc_ch_00 RF_IN RF_OUT SEL SEL_N GND SUBSTRATE' not in phase_text:
        raise ValueError('Exact phase external body/ground interface required')
    if f'.subckt {driver.TOP} SEL SEL_N VDD VSS OUT_SEL OUT_SEL_N' not in driver_text:
        raise ValueError('Exact independent-buffer interface required')
    return phase_text+'\n'+driver_text+f'''\n* Intended future signal routes only; this parent has NO added interconnect.
.subckt {TOP} RF_IN RF_OUT CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER GND SUBSTRATE
XDRIVER CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER SEL SEL_N {driver.TOP}
XPHASE RF_IN RF_OUT SEL SEL_N GND SUBSTRATE pc_ch_00
.ends {TOP}
'''


def _driver_rule_gate(rule_result,observed,*,source_layout):
    binding=dict(observed['source_binding'],artifact_id=observed['artifact_id'],component_id='control_driver_ch_00')
    return _collect_rule_result(rule_result,source_layout=source_layout,top_cell=driver.TOP,source_binding=binding)


def _admit_driver(preparation,rule_result):
    """Repeat current native topology/rail gates on both creation and replay.

    Source/native information about unclosed parent or body domains is retained
    by inspect_extraction. It does not replace these finite rail predicates.
    """
    observed=driver.inspect_extraction(preparation)
    assessment=observed.get('assessment',{});rail=observed.get('rail_repair_assertion') or {}
    if (type(assessment.get('observed_device_count')) is not int or assessment['observed_device_count']!=8
        or assessment.get('occurrence_graphs_verified') is not True or assessment.get('issues')!=[]
        or rail.get('assertion')!='PASS' or rail.get('negative_control') is not False
        or rail.get('expected_connected')!={'VDD':True,'VSS':True}
        or rail.get('local_rail_conductivity_observed') is not True):
        raise ValueError('Actual eight-device shared-local-rail driver evidence required')
    for key,predicate in [('source_rail_geometry','single_source_metal1_island_covers_both_pins'),
                          ('saved_metal1_island_support','single_island_covers_both_full_pins')]:
        rows=observed.get(key,[])
        if len(rows)!=2 or {r.get('intended_net') for r in rows}!={'VDD','VSS'} or any(r.get(predicate) is not True for r in rows):
            raise ValueError('Both full finite source and native rail islands required')
    preparation=parent._read(Path(preparation)/'preparation.json')
    _driver_rule_gate(rule_result,observed,source_layout=Path(preparation['driver_root'])/'driver.gds')
    return observed


def _phase_circuit(row,pdk_source):
    from . import whitebox_sources
    from metaclaw_core.rfdesign.whitebox import compile_whitebox
    sources=whitebox_sources.build_sources(row['project'],pdk_source=pdk_source,component_ids=['pc_ch_00'],
        layout_projection=row['projection'],recipe_variant='process_common_substrate')
    whitebox_sources.validate_source_agreement(row['project'],sources,pdk_source=pdk_source)
    text=compile_whitebox(row['project'],**sources,layout_projection=row['projection'])['components'][0]['circuit_text']
    if text!=(row['root']/'pc_ch_00.sp').read_text():raise ValueError('Current canonical phase circuit differs')
    return text


def assemble(phase_root,driver_preparation,destination,*,phase_readback,phase_rules,driver_rules,pdk_source,artifact_id):
    """Build a separate parent after actual phase and driver source admissions."""
    import pya
    identifier(artifact_id,'private parent artifact')
    row,phase_evidence=_admit_phase(phase_root,phase_readback,phase_rules,pdk_source)
    observed=_admit_driver(driver_preparation,driver_rules)
    prep=parent._read(Path(driver_preparation)/'preparation.json');driver_root=Path(prep['driver_root']).resolve(strict=True)
    dr=driver._verified_candidate_record(driver_root,pdk_source=prep['pdk_source'])
    project=parent._read(driver_root/'source-project.json')
    if not same(project,row['project']):raise ValueError('Driver and phase canonical project differ')
    ds=parent._read(driver_root/'scene.json');ps=row['master']['scene'];dbu=.001
    # Source-backed BEOL clearance is a conservative collision screen, not DRC.
    clearance=process_repair.gate_metal2_rules(pdk_source)['wide_clearance_um']
    phase_shift=row['entry']['translation_um'];reservation=[v-phase_shift[i%2] for i,v in enumerate(row['entry']['reserved_bounds_um'])]
    local_origin,placed=place_west(phase_bounds=ps['bounds_um'],reservation=reservation,driver_bounds=ds['bounds_um'],
        site=dr['source_site_um'],clearance=clearance,dbu=dbu)
    driver_shift=[phase_shift[i]+local_origin[i] for i in range(2)]
    kl=pya.Layout();kl.dbu=dbu;top=kl.create_cell(TOP);expected={};texts=Counter();occurrences=[];owned=[]
    sources=[('pc_ch_00',row['gds'],ps['source']['top_cell'],phase_shift,row['master']['manifest'].get('ports',[])),
             (dr['component_id'],driver_root/'driver.gds',driver.TOP,driver_shift,[])]
    unions=[]
    for cid,gds,source_top,shift,ports in sources:
        source=pya.Layout();source.read(str(gds));original=source.cell(source_top)
        if original is None:raise ValueError('Source parent member top missing')
        conversion=parent.regrid_layout_exact(source,dbu);transform=pya.Trans(*[parent._units(v,dbu) for v in shift])
        masks,labels=parent._observed(source,original,transform);texts.update(labels);union=pya.Region()
        for layer,r in masks.items():expected.setdefault(layer,pya.Region()).insert(r);union+=r
        unions.append(union.merged())
        hierarchy=[]
        for i,cell in enumerate(source.each_cell()):
            name=cell.name;cell.name=f'{cid}__s{i:05d}';hierarchy.append({'source_cell':name,'parent_cell':cell.name})
        child=kl.create_cell(cid);child.copy_tree(original);top.insert(pya.CellInstArray(child.cell_index(),transform))
        local=parent._observed(source,original,pya.Trans());parent._equal(parent._observed(kl,child,pya.Trans()),local)
        owned.append(source)
        occurrences.append({'component_id':cid,'source_gds':str(gds),'source_top_cell':source_top,'hierarchy':hierarchy,
            'translation_um':shift,'translation_dbu':[parent._units(v,dbu) for v in shift],
            'dbu_conversion':conversion,'source_ports':deepcopy(ports),'parent_ports':parent._placed_ports(ports,shift,dbu)})
    if not (unions[0].sized(math.ceil(clearance/dbu))&unions[1]).is_empty():
        raise ValueError('Private placement collides with complete source mask union')
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False);kl.write(str(root/'parent.gds'))
    check=pya.Layout();check.read(str(root/'parent.gds'));parent._equal(parent._observed(check,check.cell(TOP),pya.Trans()),(expected,texts))
    if check.dbu!=dbu or len(list(check.cell(TOP).each_inst()))!=2:raise ValueError('Parent occurrence/DBU roundtrip changed')
    phase_text=_phase_circuit(row,pdk_source);driver_text=(driver_root/'driver.cir').read_text()
    (root/'intended-parent.cir').write_text(wrapper(phase_text,driver_text),encoding='ascii')
    report={'schema':SCHEMA,'generator_version':VERSION,'artifact_id':artifact_id,'source_binding':deepcopy(dr['source_binding']),
        'top_cell':TOP,'dbu_um':dbu,'occurrences':occurrences,'phase_evidence':phase_evidence,
        'source_phase_root':str(row['root']),'source_driver_root':str(driver_root),
        'driver_evidence':{'preparation':str(Path(driver_preparation).resolve()),'request_binding':observed['request_binding'],
            'main_core_result':str(Path(driver_rules).resolve())},
        'private_placement':{'phase_unchanged':True,'driver_origin_in_phase_um':local_origin,'driver_bounds_in_phase_um':placed,
            'phase_reservation_local_um':reservation,'complete_masks_collision_checked':True,'screen_clearance_um':clearance},
        'expected_native_device_count':56,'added_routes':[],'added_labels':[],'obligations':OBLIGATIONS,
        'native_expectations':deepcopy(NATIVE_EXPECTATIONS),
        'native_baseline':'not_run','body_relation':'unobserved_in_shared_parent','physical_qualified':False,
        'rf_qualified':False,'parent_adopted':False,'live_project_modified':False}
    yaml_io.write_yaml(root/'phase-driver-parent.yaml',report,max_bytes=parent.LIMIT)
    (root/'project.json').write_text(json.dumps(project,indent=2))
    return report


def _reject_changed_parent_geometry(root,record):
    """Rejection-only check; does not admit provenance, models or native results.

    Uses the recorded source references only to reject an already inconsistent
    parent before expensive admission. A matching result is not acceptance:
    _verify_context still replays all actual sources/results and repeats its
    independent geometry/port/circuit checks using the admitted inputs.
    """
    import pya
    native=pya.Layout();native.read(str(root/'parent.gds'));top=native.cell(TOP)
    if top is None or native.dbu!=.001:raise ValueError('Actual parent top/DBU changed')
    occurrences=record['occurrences']
    if [o['component_id'] for o in occurrences]!=['pc_ch_00','control_driver_ch_00']:
        raise ValueError('Parent occurrence inventory changed')
    masks={};labels=Counter();owned=[]
    for occurrence in occurrences:
        source_path=Path(occurrence['source_gds']).resolve(strict=True)
        source_root=Path(record['source_phase_root'] if occurrence['component_id']=='pc_ch_00'
                         else record['source_driver_root']).resolve(strict=True)
        if not source_path.is_relative_to(source_root):
            raise ValueError('Recorded source mask lies outside its source component')
        source=pya.Layout();source.read(str(source_path));owned.append(source)
        original=source.cell(occurrence['source_top_cell'])
        if original is None:raise ValueError('Recorded source top missing')
        conversion=parent.regrid_layout_exact(source,.001)
        xy=[parent._units(v,.001) for v in occurrence['translation_um']]
        if conversion!=occurrence['dbu_conversion'] or xy!=occurrence['translation_dbu']:
            raise ValueError('Recorded exact source conversion/placement changed')
        fields,text=parent._observed(source,original,pya.Trans(*xy));labels.update(text)
        for layer,region in fields.items():masks.setdefault(layer,pya.Region()).insert(region)
    parent._equal(parent._observed(native,top,pya.Trans()),(masks,labels))


def _verify_context(root,*,pdk_source):
    """Reopen all actual source masks, private transforms, full ports and circuit."""
    import pya
    root=Path(root).resolve(strict=True);record=_yaml(root/'phase-driver-parent.yaml')
    if (record['schema']!=SCHEMA or record['generator_version']!=VERSION or record['added_routes']!=[]
        or record['added_labels']!=[] or record['obligations']!=OBLIGATIONS or record['dbu_um']!=.001
        or record['expected_native_device_count']!=56 or any(record[k] is not False for k in
            ('parent_adopted','live_project_modified','physical_qualified','rf_qualified'))):
        raise ValueError('Exact unadopted unrouted parent scope required')
    if record.get('native_expectations')!=NATIVE_EXPECTATIONS:raise ValueError('Frozen parent native expectations changed')
    _reject_changed_parent_geometry(root,record)
    pe=record['phase_evidence'];row,evidence=_admit_phase(record['source_phase_root'],pe['readback'],pe['main_core_result'],pdk_source)
    if evidence!=pe:raise ValueError('Current phase admission changed')
    de=record['driver_evidence'];observed=_admit_driver(de['preparation'],de['main_core_result'])
    if observed['request_binding']!=de['request_binding'] or observed['source_binding']!=record['source_binding']:
        raise ValueError('Current driver admission changed')
    prep=parent._read(Path(de['preparation'])/'preparation.json');drroot=Path(prep['driver_root']).resolve(strict=True)
    if str(drroot)!=record['source_driver_root']:raise ValueError('Driver source root changed')
    dr=driver._verified_candidate_record(drroot,pdk_source=prep['pdk_source']);ds=parent._read(drroot/'scene.json')
    if not same(parent._read(drroot/'source-project.json'),row['project']) or not same(parent._read(root/'project.json'),row['project']):
        raise ValueError('Parent canonical source project changed')
    shift=row['entry']['translation_um'];reservation=[v-shift[i%2] for i,v in enumerate(row['entry']['reserved_bounds_um'])]
    clearance=process_repair.gate_metal2_rules(pdk_source)['wide_clearance_um']
    origin,placed=place_west(phase_bounds=row['master']['scene']['bounds_um'],reservation=reservation,
        driver_bounds=ds['bounds_um'],site=dr['source_site_um'],clearance=clearance,dbu=.001)
    expected_placement={'phase_unchanged':True,'driver_origin_in_phase_um':origin,'driver_bounds_in_phase_um':placed,
        'phase_reservation_local_um':reservation,'complete_masks_collision_checked':True,'screen_clearance_um':clearance}
    if record['private_placement']!=expected_placement:raise ValueError('Private source placement changed')
    sources=[('pc_ch_00',row['gds'],row['master']['scene']['source']['top_cell'],shift,row['master']['manifest'].get('ports',[])),
        (dr['component_id'],drroot/'driver.gds',driver.TOP,[shift[i]+origin[i] for i in range(2)],[])]
    native=pya.Layout();native.read(str(root/'parent.gds'));top=native.cell(TOP)
    if top is None or native.dbu!=.001:raise ValueError('Actual parent top/DBU changed')
    instances=list(top.each_inst());masks={};labels=Counter();owned=[]
    if len(instances)!=2 or [o['component_id'] for o in record['occurrences']]!=[s[0] for s in sources]:raise ValueError('Parent occurrence inventory changed')
    for occurrence,(cid,gds,source_top,translation,ports) in zip(record['occurrences'],sources):
        source=pya.Layout();source.read(str(gds));conversion=parent.regrid_layout_exact(source,.001);owned.append(source)
        if (occurrence['source_gds']!=str(gds) or occurrence['source_top_cell']!=source_top or occurrence['dbu_conversion']!=conversion
            or occurrence['translation_um']!=translation or not same(occurrence['source_ports'],ports)
            or not same(occurrence['parent_ports'],parent._placed_ports(ports,translation,.001))):raise ValueError('Parent source occurrence binding changed')
        xy=[parent._units(v,.001) for v in translation];transform=pya.Trans(*xy)
        hits=[i for i in instances if native.cell(i.cell_index).name==cid]
        if len(hits)!=1 or hits[0].trans!=transform or occurrence['translation_dbu']!=xy:raise ValueError('Actual private occurrence transform changed')
        original=source.cell(source_top)
        parent._equal(parent._observed(native,native.cell(cid),pya.Trans()),parent._observed(source,original,pya.Trans()))
        fields,text=parent._observed(source,original,transform);labels.update(text)
        for layer,r in fields.items():masks.setdefault(layer,pya.Region()).insert(r)
    parent._equal(parent._observed(native,top,pya.Trans()),(masks,labels))
    if (root/'intended-parent.cir').read_text()!=wrapper(_phase_circuit(row,pdk_source),(drroot/'driver.cir').read_text()):
        raise ValueError('Parent intended source changed')
    return record,row,observed,dr


def verify(root,*,pdk_source):
    """Independent file-level replay; no retained acceptance cache."""
    return _verify_context(root,pdk_source=pdk_source)[0]


def prepare_native(root,*,profile,destination,pdk_source):
    """Only recognition of the actual unrouted56-device baseline, no dispatch."""
    root=Path(root).resolve(strict=True);record=verify(root,pdk_source=pdk_source)
    request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=TOP,profile=profile,
        destination=destination,source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],
        component_id='ch_00',required_families=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos'],
        context={'mode':'component_local_with_parent_obligations','parent_obligations':deepcopy(OBLIGATIONS),
            'scope':'Actual private phase and buffer parent; no inter-instance metal routes',
            'source_occurrences':deepcopy(record['occurrences']),'expected_device_count':56})
    return extraction_backend.prepare(request,destination,profile=profile)


def _placed_polygon(polygon,*,source_dbu,parent_dbu,translation):
    """Convert integer source observation polygons once; never snap a query."""
    from . import extraction_database as database
    database._polygon(polygon)
    factor=parent.conversion_factor(source_dbu,parent_dbu)
    shift=[parent._units(v,parent_dbu) for v in translation]
    def ring(points):
        return [[v*factor+shift[i] for i,v in enumerate(point)] for point in points]
    return {'outer_dbu':ring(polygon['outer_dbu']),
            'holes_dbu':[ring(h) for h in polygon['holes_dbu']]}


def _map_conductors(rows,target,*,source_dbu,parent_dbu,translation):
    """Every complete original native polygon, not a centroid/net label."""
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    supports=[];mapping={};issues=[]
    for ri,row in enumerate(rows):
        symbol=row['native_layer_symbol'];old=row['net_id']
        if symbol not in CONDUCTIVE_SYMBOLS or not isinstance(old,str) or not old:
            raise ValueError('Explicit known source conductor/net required')
        for pi,polygon in enumerate(row['polygons']):
            placed=_placed_polygon(polygon,source_dbu=source_dbu,parent_dbu=parent_dbu,translation=translation)
            support=physical_rf_access.full_polygon_support(placed,target,symbol=symbol)
            ids=support['net_ids'];net=ids[0] if support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(ids)==1 else None
            supports.append({'source_region_index':ri,'source_polygon_index':pi,'symbol':symbol,
                'source_native_net':old,'parent_polygon':placed,'support':support})
            if net is None:issues.append({'code':'ORIGINAL_FINITE_CONDUCTOR_SUPPORT_UNAVAILABLE','region':ri,'polygon':pi})
            elif old in mapping and mapping[old]!=net:
                issues.append({'code':'ORIGINAL_NATIVE_CONDUCTOR_NET_SPLIT','source_net':old})
            else:mapping[old]=net
    if not supports:issues.append({'code':'ORIGINAL_CONDUCTOR_INVENTORY_EMPTY'})
    reverse={}
    for old,new in mapping.items():reverse.setdefault(new,[]).append(old)
    for new,old in reverse.items():
        if len(old)>1:issues.append({'code':'ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED','parent_net':new,'source_nets':sorted(old)})
    return {'net_map':mapping,'polygon_support':supports,'diagnostics':issues,
            'full_polygons_and_partition_preserved':not issues}


def _primitive_correspondence(sources,saved,*,expected_count=56):
    """Exact saved parameters + nonbody graph; body changes remain observations.

    Parallel fingers can be indistinguishable. Preserve their multiplicity and
    report candidate device sets, never manufacture one-to-one device IDs.
    """
    if type(expected_count) is not int or expected_count not in (56,70):
        raise ValueError('Only reviewed private56 or private70 populations admitted')
    bodies={'rfnmos':'B','sg13_lv_nmos':'B','sg13_lv_pmos':'B','rhigh':'rhigh_sub'}
    def signature(device,mapping=None):
        family=device['family']
        if family not in bodies:raise ValueError('Unreviewed parent primitive family')
        params=tuple(sorted((p['name'],p['value'],p['unit']) for p in device['parameters']))
        if len({p[0] for p in params})!=len(params):raise ValueError('Duplicate native parameter')
        terms=[];seen=set();body=[]
        for t in device['terminals']:
            role=t['role'];net=t['net_id']
            if role in seen:raise ValueError('Duplicate native terminal role')
            seen.add(role)
            if role==bodies[family]:body.append(net);continue
            if not isinstance(net,str) or not net:raise ValueError('Nonbody native terminal unavailable')
            if mapping is not None:
                if net not in mapping:raise ValueError('Nonbody primitive terminal lacks full conductor correspondence')
                net=mapping[net]
            terms.append((role,net))
        if len(body)!=1:raise ValueError('Unique native body role required')
        return (family,params,tuple(sorted(terms))),body[0]
    expected={};actual={};issues=[];ids=set()
    for device in saved['devices']:
        if device['id'] in ids:raise ValueError('Duplicate parent device identity')
        ids.add(device['id']);key,body=signature(device)
        actual.setdefault(key,[]).append({'device_id':device['id'],'body_native_net':body})
    for cid,source in sources.items():
        for device in source['devices']:
            try:key,body=signature(device,source['net_map'])
            except ValueError as error:
                issues.append({'code':'SOURCE_PRIMITIVE_CORRESPONDENCE_UNAVAILABLE','component_id':cid,
                    'device_id':device['id'],'detail':str(error)});continue
            expected.setdefault(key,[]).append({'component_id':cid,'device_id':device['id'],'body_native_net':body})
    groups=[]
    for key in expected.keys()|actual.keys():
        old=expected.get(key,[]);new=actual.get(key,[])
        if len(old)!=len(new):issues.append({'code':'PARENT_PRIMITIVE_GRAPH_OR_PARAMETERS_CHANGED','family':key[0],
            'source_count':len(old),'parent_count':len(new)})
        groups.append({'family':key[0],'parameters':[{'name':p[0],'value':p[1],'unit':p[2]} for p in key[1]],
            'parent_nonbody_terminals':[{'role':t[0],'net_id':t[1]} for t in key[2]],
            'source_devices':old,'parent_devices':new,'multiplicity_preserved':len(old)==len(new),
            'individual_finger_identity_assigned':False})
    groups.sort(key=lambda g:(g['family'],repr(g['parameters']),repr(g['parent_nonbody_terminals'])))
    count=sum(len(s['devices']) for s in sources.values())
    if count!=expected_count or len(saved['devices'])!=expected_count:
        issues.append({'code':f'EXACT_{expected_count}_DEVICE_POPULATION_REQUIRED'})
    return {'groups':groups,'diagnostics':issues,'nonbody_graph_and_parameters_preserved':not issues,
            'body_terminals_in_graph_comparison':False,'body_relation':'explicit_per_group_observation_only'}


def _relation(a,b):
    if not isinstance(a,str) or not a or not isinstance(b,str) or not b:return 'NOT_ESTABLISHED'
    return 'SAME_SAVED_NATIVE_NET' if a==b else 'DISTINCT_SAVED_NATIVE_NETS'


class _InspectionInputs:
    """Private, bounded, exact-byte witness lasting one inspection only.

    This is not admission and is never returned/serialized or accepted from
    callers. Existing source/native/rule checks still execute in full.
    """
    # Complete actual19 discovery316 is565,054,841bytes across2,284 files.
    # Bound this witness at640MiB; worker2GiB supervision remains unchanged.
    MAX_BYTES=640*1024**2
    COMPARE_CHUNK=1024*1024
    MAX_FILE=256*1024**2
    MAX_FILES=8192
    MAX_MEMBERS=32768
    MAX_TREES=256
    MAX_TOTAL_MEMBERS=131072

    def __init__(self):
        self.files={};self.trees={};self.size=0;self.profiles={};self.active_profiles=set()
        self.retained_size=0;self._payloads={}

    @staticmethod
    def plain(path):
        import os,stat
        raw=Path(path)
        if '..' in raw.parts:raise ValueError('Inspection input parent traversal refused')
        raw=Path(os.path.abspath(raw))
        # Check lexical path and ancestors BEFORE resolve can erase a link.
        for member in reversed((raw,*raw.parents)):
            info=member.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:
                raise ValueError('Inspection input symlink/reparse point refused')
        return raw.resolve(strict=True)

    @classmethod
    def reference(cls,root,relative):
        from pathlib import PurePosixPath
        name=str(relative).replace('\\','/')
        rel=PurePosixPath(name)
        if not name or rel.is_absolute() or ':' in name or '..' in rel.parts:
            raise ValueError('Inspection reference must be contained and relative')
        base=cls.plain(root);path=cls.plain(base/name)
        if not path.is_relative_to(base):raise ValueError('Inspection reference escapes its root')
        return path

    @classmethod
    def _members(cls,root):
        import os
        root=cls.plain(root);result=[];pending=[root];seen=0
        while pending:
            directory=cls.plain(pending.pop())
            with os.scandir(directory) as entries:
                for entry in entries:
                    seen+=1
                    if seen>cls.MAX_MEMBERS:raise ValueError('Inspection input tree exceeds member limit')
                    # Refuse every link/reparse member, even an excluded pyc,
                    # before any directory descent or payload read.
                    path=cls.plain(entry.path)
                    if path.name=='__pycache__' or path.suffix in ('.pyc','.pyo'):continue
                    kind='directory' if path.is_dir() else 'file'
                    result.append((str(path.relative_to(root)),str(path),kind))
                    if kind=='directory':pending.append(path)
        return tuple(sorted(result))

    def _bytes(self,path,limit):
        # A changed/growing file cannot allocate beyond the declared bound.
        path=self.plain(path)
        size=path.stat().st_size
        if not path.is_file() or size>limit:
            raise ValueError('Bounded immutable inspection input required')
        with path.open('rb') as stream:payload=stream.read(size+1)
        if len(payload)!=size:raise ValueError('Inspection input changed size during capture')
        return payload

    def _equal_payload(self,path,payload):
        """Compare every byte with bounded temporary storage; never size-only admission."""
        path=self.plain(path)
        if not path.is_file() or path.stat().st_size!=len(payload):
            raise ValueError('Inspection input changed size during capture')
        view=memoryview(payload)
        with path.open('rb') as stream:
            offset=0
            while offset<len(payload):
                chunk=stream.read(min(self.COMPARE_CHUNK,len(payload)-offset))
                if not chunk:raise ValueError('Inspection input changed size during capture')
                if chunk!=view[offset:offset+len(chunk)]:return False
                offset+=len(chunk)
            if stream.read(1):raise ValueError('Inspection input changed size during capture')
        self.plain(path)
        if path.stat().st_size!=len(payload):raise ValueError('Inspection input changed size during capture')
        return True

    def add(self,path):
        path=self.plain(path)
        if path in self.files:
            if not self._equal_payload(path,self.files[path]):
                raise ValueError('Inspection input changed during capture')
            return
        if len(self.files)>=self.MAX_FILES:raise ValueError('Inspection witness exceeds file limit')
        size=path.stat().st_size
        if not path.is_file() or size>self.MAX_FILE:
            raise ValueError('Bounded immutable inspection input required')
        # Length selects comparison candidates only. Distinct paths are never
        # conflated; every file remains in files and every tree is still watched.
        for payload in self._payloads.get(size,()):
            if self._equal_payload(path,payload):
                self.files[path]=payload;self.size+=size
                return
        limit=min(self.MAX_FILE,self.MAX_BYTES-self.retained_size)
        payload=self._bytes(path,limit)
        self._payloads.setdefault(len(payload),[]).append(payload)
        self.files[path]=payload;self.size+=len(payload);self.retained_size+=len(payload)


    def tree(self,root,*,payloads=True):
        root=self.plain(root)
        if not root.is_dir():raise ValueError('Explicit inspection input directory required')
        members=self._members(root)
        if root in self.trees and members!=self.trees[root]:
            raise ValueError('Inspection input directory changed during capture')
        if root not in self.trees and (len(self.trees)>=self.MAX_TREES
            or sum(len(m) for m in self.trees.values())+len(members)>self.MAX_TOTAL_MEMBERS):
            raise ValueError('Inspection directory witness exceeds aggregate bound')
        self.trees[root]=members
        if payloads:
            for _,resolved,kind in members:
                if kind=='file':self.add(resolved)

    def read(self,path):
        path=self.plain(path)
        self.add(path)
        # Parse the captured state, never a second disk state that could be
        # replaced and restored before the final currentness comparison.
        payload=self.files[path]
        if len(payload)>parent.LIMIT:raise ValueError('Bounded retained source file required')
        return json.loads(payload.decode('utf-8')) if path.suffix=='.json' else yaml_io.loads(payload,max_bytes=parent.LIMIT)

    def current(self):
        for root,members in self.trees.items():
            if not root.is_dir() or self._members(root)!=members:
                raise ValueError('Inspection input directory membership changed')
        for path,payload in self.files.items():
            if self._bytes(path,len(payload))!=payload:
                raise ValueError('An operation-local inspection input changed')

    def profile(self,profile):
        from . import extraction_profile
        root=self.plain(profile['profile_root'])
        if root in self.active_profiles:raise ValueError('Cyclic inspection profile ancestry')
        if root in self.profiles:
            if not same(profile,self.profiles[root]):raise ValueError('Conflicting profile at captured root')
            return
        self.active_profiles.add(root)
        try:
            self.tree(root);self.tree(profile['source_root'])
            if 'family_semantics_parent' in profile:
                path=self.reference(root,profile['family_semantics_parent']['record'])
                self.profile(self.read(path))
            # validate_profile recursively reads its parent. First capture and
            # refuse reparse/cycles for that complete ancestry, then validate.
            extraction_profile.validate_profile(profile)
            self.profiles[root]=deepcopy(profile)
        finally:self.active_profiles.remove(root)

    def native(self,root):
        root=self.plain(root);self.tree(root)
        plan=self.read(root/'extraction-plan.yaml');self.profile(plan['profile'])
        request=self.read(root/'request.yaml')
        for key in ('layout','intended'):self.add(request['inputs'][key]['source_path'])

    def phase(self,root):
        root=self.plain(root)
        # Watch membership, but retain bytes only for canonical consumed files.
        # Embedded scene/manifest is authoritative; duplicate display YAML is not.
        self.tree(root,payloads=False)
        candidate=self.read(root/'process-geometry.json')
        for name in ('geometry-projection.json','project.json','pc_ch_00.sp'):self.add(root/name)
        for master in candidate['masters'].values():
            self.add(self.reference(root,master['gds_path']))

    def rules(self,path):
        path=self.plain(path);self.tree(path.parent)
        plan=self.read(path.parent/'process-rule-plan.yaml');self.profile(plan['profile'])
        self.tree(plan['source_deck'])
        for key in ('source_layout','source_technology','source_versions'):self.add(plan[key])


def _inspection_inputs(source,native,pdk_source):
    """Capture only actual consumed parent/phase/driver dependencies, not campaign."""
    inputs=_InspectionInputs();source=inputs.plain(source)
    inputs.tree(source);inputs.native(native)
    record=inputs.read(source/'phase-driver-parent.yaml')
    phase=inputs.plain(record['source_phase_root']);campaign=phase.parent
    if phase!=campaign/'phase-sel-complement-positive-18c':
        raise ValueError('Exact admitted complementary source namespace required')
    matrix=inputs.read(campaign/'phase-sel-complement-cases-18c.yaml')
    readback=inputs.plain(record['phase_evidence']['readback'])
    if readback!=campaign/'phase-sel-complement-readback-18c':
        raise ValueError('Exact admitted complementary readback namespace required')
    inputs.tree(readback);inputs.rules(record['phase_evidence']['main_core_result'])
    inputs.phase(campaign/'phase-sel-stem-positive-17')
    inputs.native(campaign/'native-phase-sel-stem-positive-17')
    inputs.tree(campaign/'phase-sel-stem-readback-17')
    # Shape/control sequence is still checked by _replay_phase_matrix. Restrict
    # discovery namespaces before reading any case's transitive files.
    names={'positive',*[f'missing-via1-{i}' for i in range(4)],
           *[f'edge-open-{i}' for i in range(3)],*[f'missing-via2-{i}' for i in range(4)]}
    for case in matrix['cases']:
        name=case['case']
        if (name not in names or inputs.plain(case['source'])!=campaign/f'phase-sel-complement-{name}-18c'
            or inputs.plain(case['native'])!=campaign/f'native-phase-sel-complement-{name}-18c'):
            raise ValueError('Exact complementary case namespace required')
        inputs.phase(case['source']);inputs.native(case['native'])
    prep=inputs.plain(record['driver_evidence']['preparation'])
    inputs.tree(prep);preparation=inputs.read(prep/'preparation.json')
    inputs.native(prep/'job');inputs.rules(record['driver_evidence']['main_core_result'])
    for capability in preparation['capability'].values():
        fixture=inputs.plain(capability['fixture'])
        if fixture.name!='fixture.json' or not fixture.is_file():
            raise ValueError('Exact driver capability fixture record required')
        inputs.tree(fixture.parent);inputs.native(capability['job'])
    driver_root=inputs.plain(record['source_driver_root']);seen=set()
    while driver_root not in seen:
        seen.add(driver_root);inputs.tree(driver_root)
        driver_record=inputs.read(driver_root/'driver.json')
        for relative in driver_record['source_files'].values():
            inputs.add(inputs.reference(preparation['pdk_source'],relative))
        previous=driver_record.get('rail_repair',{}).get('source_driver_root')
        if previous is None:break
        driver_root=inputs.plain(previous)
    else:raise ValueError('Cyclic driver source chain')
    pdk=inputs.plain(pdk_source)
    inputs.tree(pdk);inputs.tree(pdk.parents[2]/'ngspice/models')
    from metaclaw_solvers.rfic_amplifier import layout as layout_io
    inputs.add(layout_io.ASSETS/'SG13G2.xml')
    inputs.current()
    return inputs


def inspect_native(job_dir,parent_root,*,pdk_source):
    """Recompute read-only evidence under one fresh complete input witness."""
    source=_InspectionInputs.plain(parent_root);native=_InspectionInputs.plain(job_dir)
    inputs=_inspection_inputs(source,native,pdk_source)
    # There is no public bypass token: this wrapper always captures and the
    # private implementation still performs every existing admission/replay.
    result=_inspect_native_current(native,source,pdk_source=pdk_source)
    inputs.current()
    return result


def _inspect_native_current(job_dir,parent_root,*,pdk_source):
    """Read/import-admit an already completed parent baseline; never dispatch.

    The caller retains this report separately. No source/native files are
    modified, and this function does not create a missing normalized result.
    """
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_database as database,extraction_reconciliation as reconciliation
    from . import channel_observations as queries,phase_control_stem as stem
    from .extraction_regions import _polygon_region
    root=Path(job_dir).resolve(strict=True);source=Path(parent_root).resolve(strict=True)
    retained=_yaml(source/'phase-driver-parent.yaml')
    if not (Path(retained['driver_evidence']['preparation'])/'job/result.yaml').is_file():
        raise ValueError('Read-only parent inspection requires existing driver import')
    record,phase_row,driver_ob,driver_record=_verify_context(source,pdk_source=pdk_source)
    request=_yaml(root/'request.yaml');extraction_request.validate_staged(request,root)
    expected_context={'mode':'component_local_with_parent_obligations','parent_obligations':deepcopy(OBLIGATIONS),
        'scope':'Actual private phase and buffer parent; no inter-instance metal routes',
        'source_occurrences':deepcopy(record['occurrences']),'expected_device_count':56}
    if (request['component_id']!='ch_00' or request['geometry_artifact_id']!=record['artifact_id']
        or request['source_binding']!=record['source_binding'] or request['top_cell']!=TOP or request['dbu_um']!=.001
        or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['required_families']!=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos']
        or request['context']!=expected_context
        or Path(request['inputs']['layout']['source_path']).resolve(strict=True)!=source/'parent.gds'
        or Path(request['inputs']['intended']['source_path']).resolve(strict=True)!=source/'intended-parent.cir'):
        raise ValueError('Actual parent request/source/placement context differs')
    receipt=_yaml(root/'execution.yaml');tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED'
        or receipt.get('process_release')!='owned context closed' or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Actually completed and released parent extraction required')
    result=_yaml(root/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    if (result['recognition']['status']!='complete' or result['reduction_map']!=[]
        or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}):
        raise ValueError('Complete unreduced recognition-only parent result required')
    profile=reconciliation._admitted_profile(root,request)
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text())
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat native parent required')
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=TOP,dbu_um=.001,
        source_bindings=bindings,rule_locators=database.connection_rule_locators(root/'native/deck'),families=profile['families'])
    occurrences={o['component_id']:o for o in record['occurrences']}
    phase=parent._read(Path(record['phase_evidence']['readback'])/'positive-native-observation.json')
    phase_saved=phase['phase']['observation']['saved_inventory']
    phase_rows=phase['native_regions']+phase['phase']['observation']['contact_regions']
    prep=Path(record['driver_evidence']['preparation'])
    driver_saved=driver_ob['saved_inventory'];driver_id=driver_record['component_id']
    driver_request=_yaml(prep/'job/request.yaml');driver_raw=parent._read(prep/'job/native/raw-extraction.json')
    driver_bindings=database.source_layer_bindings(driver_request,driver_raw)
    driver_native=pya.LayoutToNetlist();driver_native.read_l2n(str(database._bounded(prep/'job/native/result.l2n',database.MAX_DB_BYTES)))
    driver_rows,driver_unavailable=queries._regions(driver_native,driver_saved,driver_bindings,{'metal1_con'})
    symbols={r['native_layer_symbol'] for r in phase_rows+driver_rows}
    if not symbols<=stem.CONDUCTIVE_SYMBOLS:raise ValueError('Unknown source conductor observation')
    regions,unavailable=queries._regions(native,saved,bindings,symbols)
    sources={};support={}
    for cid,inventory,rows in [('pc_ch_00',phase_saved,phase_rows),(driver_id,driver_saved,driver_rows)]:
        occurrence=occurrences[cid]
        mapping=_map_conductors(rows,regions,source_dbu=inventory['dbu_um'],parent_dbu=.001,translation=occurrence['translation_um'])
        support[cid]=mapping;sources[cid]={'devices':inventory['devices'],'net_map':mapping['net_map']}
    primitives=_primitive_correspondence(sources,saved)
    # The exact source pin unions are queried again in the parent frame. A
    # shared net number does not itself establish a metal-only rail island.
    placed_driver=deepcopy(driver_record);shift=occurrences[driver_id]['translation_um']
    for terminal in placed_driver['terminals']:
        for polygon in terminal['polygons']:
            for key in ('outer_um','holes_um'):
                if key not in polygon:continue
                rings=[polygon[key]] if key=='outer_um' else polygon[key]
                for ring in rings:
                    for point in ring:
                        for i in range(2):point[i]=round(point[i]+shift[i],12)
    metal1={}
    for row in regions:
        if row['native_layer_symbol']!='metal1_con':continue
        metal1.setdefault(row['net_id'],pya.Region())
        metal1[row['net_id']]+=_polygon_region(row['polygons'])
    driver_pins=driver._finite_pin_support(placed_driver,metal1,.001,pya)
    driver_rails=driver._rail_island_support(placed_driver,metal1,.001,pya)
    phase_pins={t['terminal_id']:t for t in phase['phase']['observation']['terminal_observations']}
    phase_nets={}
    for name,role in [('SEL',stem.ROLES[0]),('SEL_N',complement.ROLES[0]),('GND','m_in_ref_sh.S')]:
        pin=phase_pins['pc_ch_00.'+role];old=pin['net_ids'][0] if len(pin['net_ids'])==1 else None
        phase_nets[name]=sources['pc_ch_00']['net_map'].get(old)
    connections=[]
    for instance in driver_record['instances']:
        pin_id=instance['id']+'.X';ids=driver_pins[pin_id]
        # Existing driver instances record the actual intended selector name.
        name=instance['id'].split('.')[-1]
        if name not in ('SEL','SEL_N'):raise ValueError('Explicit existing selector driver occurrence required')
        x=ids[0] if len(ids)==1 else None
        connections.append({'driver_terminal_id':pin_id,'phase_selector':name,'driver_native_net':x,
            'phase_native_net':phase_nets[name],'relation':_relation(x,phase_nets[name])})
    signal_relations=[]
    for terminal in driver_record['terminals']:
        if terminal['terminal'] not in ('A','X'):continue
        ids=driver_pins[terminal['id']];net=ids[0] if len(ids)==1 else None
        for phase_name,phase_net in phase_nets.items():
            signal_relations.append({'driver_terminal_id':terminal['id'],'phase_terminal_role':phase_name,
                'driver_native_net':net,'phase_native_net':phase_net,'relation':_relation(net,phase_net)})
    cross=[]
    for old_phase,new_phase in sources['pc_ch_00']['net_map'].items():
        for old_driver,new_driver in sources[driver_id]['net_map'].items():
            if new_phase==new_driver:cross.append({'phase_original_net':old_phase,'driver_original_net':old_driver,
                'parent_native_net':new_phase,'metal_route_inferred':False,'body_domain_inferred':False})
    vss=[driver_pins[t['id']] for t in driver_record['terminals'] if t['terminal']=='VSS']
    vssnet=vss[0][0] if len(vss)==2 and all(len(n)==1 for n in vss) and vss[0]==vss[1] else None
    diagnostics=[]
    for cid,m in support.items():diagnostics += [dict(d,component_id=cid) for d in m['diagnostics']]
    diagnostics+=primitives['diagnostics']
    if unavailable or driver_unavailable:diagnostics.append({'code':'NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'})
    if any(c['relation']!='DISTINCT_SAVED_NATIVE_NETS' for c in connections):diagnostics.append({'code':'UNROUTED_X_SELECTOR_RELATION_NOT_DISTINCT'})
    if any(c['relation']!='DISTINCT_SAVED_NATIVE_NETS' for c in signal_relations):
        diagnostics.append({'code':'UNROUTED_DRIVER_SIGNAL_PARENT_RELATION_NOT_DISTINCT'})
    if len(driver_rails)!=2 or any(r['single_island_covers_both_full_pins'] is not True for r in driver_rails):
        diagnostics.append({'code':'ORIGINAL_DRIVER_FINITE_RAIL_ISLAND_NOT_PRESERVED'})
    good=not diagnostics and len(saved['devices'])==56 and len(phase_saved['devices'])==48 and len(driver_saved['devices'])==8
    extraction_request.validate_staged(request,root)
    return {'schema':'metahz.rfic-private-phase-driver-native-observation/1','request_binding':{k:request[k] for k in database.IDENTITY},
        'source_parent':str(source),'source_database':str(root/'native/result.l2n'),'source_occurrences':deepcopy(record['occurrences']),
        'frozen_expectations':deepcopy(NATIVE_EXPECTATIONS),'saved_inventory':saved,'raw_saved_replay':database.compare(raw,saved),
        'raw_diagnostics':deepcopy(raw.get('diagnostics',[])),'normalized_diagnostics':deepcopy(result['diagnostics']),
        'original_conductor_support':support,'primitive_correspondence':primitives,
        'driver_pin_support':driver_pins,'driver_rail_island_support':driver_rails,'phase_named_terminal_nets':phase_nets,
        'unrouted_driver_selector_relations':connections,'cross_occurrence_saved_net_relations':cross,
        'unrouted_driver_signal_relations':signal_relations,
        'driver_vss_to_phase_gnd_relation':_relation(vssnet,phase_nets['GND']),
        'body_net_relations':queries.body_relations(saved),'native_regions':regions,'unavailable_queries':unavailable,
        'source_query_unavailable':driver_unavailable,'device_count':len(saved['devices']),
        'expected_unrouted_baseline_observed':good,'diagnostics':diagnostics,'native_domain_id':None,
        'body_access_verified':False,'external_ground_connected':False,'physical_qualified':False,'rf_qualified':False,'parent_adopted':False,
        'scope':'Actual placed parent finite conductors/nonbody graph; body and cross-occurrence net relations observed only'}


# Additive, geometry-only decoder parent. The historical56-device entrypoints
# and projection producer remain unchanged and do not admit this source.
DECODER_SCHEMA='metahz.rfic-private-phase-driver-decoder-parent/1'
DECODER_VERSION='current-input25-decoder04-unrouted-parent-v1'
DECODER_TOP='METACLAW_PHASE_DRIVER_DECODER_CH00'
DECODER_PORTS=['RF_IN','RF_OUT','CTRL_SEL','CTRL_SEL_N','VDD_DRIVER','VSS_DRIVER','GND','SUBSTRATE',
              'BIT','ENABLE','VDD_DECODER','VSS_DECODER','DECODED_SEL','DECODED_SEL_N']
DECODER_SCOPE='Unchanged current56-device parent and14-device decoder; no new inter-occurrence metal, aliases or RF lowering'


def _decoder_claims():
    return dict(physical_qualified=False,rf_qualified=False,parent_adopted=False,body_access_verified=False,
        body_domain_qualified=False,external_ground_connected=False,external_supply_connected=False,
        controller_connected=False,circuit_lowering_status='blocked_missing_finite_substrate_network',
        projection_status='blocked_pending_separate_compound_contract',new_routes=[])


def decoder_wrapper(parent_bytes,decoder_bytes):
    """Preserve both original subcircuits; fourteen independent external nets."""
    from . import driver_common_bias_return as common,control_decoder as decoder
    common._intent(parent_bytes)
    if decoder_bytes!=decoder.circuit_text().encode('ascii'):
        raise ValueError('Unchanged exact six-port decoder circuit required')
    if DECODER_TOP.encode() in parent_bytes+decoder_bytes:
        raise ValueError('Source already contains decoder parent wrapper')
    new=('\n* Unrouted14-port development assembly; no net aliases or substrate lowering.\n'
         f'.subckt {DECODER_TOP} '+' '.join(DECODER_PORTS)+'\n'
         f'XEXISTING '+' '.join(DECODER_PORTS[:8])+f' {TOP}\n'
         f'XDECODER '+' '.join(DECODER_PORTS[8:])+f' {decoder.TOP}\n'
         f'.ends {DECODER_TOP}\n').encode('ascii')
    return parent_bytes+b'\n'+decoder_bytes+new


def _decoder_rules_result(path,record,source):
    from . import process_rule_check
    path=Path(path).resolve(strict=True);plan=_yaml(path.parent/'process-rule-plan.yaml')
    binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id=record['component_id'])
    if (path.name!='process-rule-result.yaml' or Path(plan['job_dir']).resolve(strict=True)!=path.parent
        or Path(plan['source_layout']).resolve(strict=True)!=source/'decoder.gds' or plan['top_cell']!=record['top_cell']
        or not same(plan['source_binding'],binding) or plan['scope']!='rfic_component' or plan['rule_set']!='main_core'):
        raise ValueError('Exact decoder component source/main_core scope required')
    result=process_rule_check.collect(plan)
    if (not same(result,_yaml(path)) or result.get('execution_status')!='PROCESS_COMPLETED'
        or result.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
        or type(result.get('violation_count')) is not int or result['violation_count']!=0):
        raise ValueError('Actual unchanged decoder main_core must pass')
    return result


class _DecoderParentContext:
    """Fresh operation-local admissions; never a serialized acceptance token."""
    def __init__(self,admission,*,outputs=(),cancelled=None):
        from . import driver_input_access as access,control_decoder_signals_native as reader
        self.access=access;self.reader=reader;self.cancelled=cancelled;self.decoder_witnesses=[];self.outputs=tuple(outputs)
        keys={'input_cases','input_readback','input_rules','decoder_cases','decoder_readback','decoder_rules','pdk_source'}
        if not isinstance(admission,dict) or set(admission)!=keys:raise ValueError('Exact current parent/decoder admission inputs required')
        self.admission=deepcopy(admission);self.pdk=access.access._Inputs.plain(admission['pdk_source'])
        self.pycell=self.pdk/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
        self.rows=access._rows(admission['input_cases'],new=False);self.source=Path(self.rows[0]['source'])
        first=access._record(self.source)
        input_version=access._version(first['version'])
        self.base=access._Context(first['source_root'],cases=first['source_cases'],readback=first['source_readback'],
            selected_rule_result=first['source_rule_result'],pdk_source=self.pycell,outputs=outputs,cancelled=cancelled)
        self.inputs=self.base.batch.inputs;self.profile=self.base.profile
        self.inputs.tree(admission['input_readback']);self.inputs.rules(admission['input_rules'])
        for row in self.rows:self.inputs.tree(row['source']);self.inputs.native(row['native'])
        access.access._safe_outputs(self.inputs,outputs);self.check()
        done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
        for row in self.rows:
            self.check();record=access._verify(row['source'],self.base,self.pycell)
            if (record['artifact_id']!=row['artifact_id'] or record['control']!=row['control']
                or record['version']!=input_version):raise ValueError('Input25 case source/version differs')
            report=access._inspect(Path(row['native']),Path(row['source']),record,self.base)
            access.access._request_identity(report['request_binding'],seen)
            if not same(report,self.inputs.read(Path(admission['input_readback'])/(row['name']+'-native-observation.json'))):
                raise ValueError('Current input25 native report differs')
            summary=deepcopy(report['assessment'])
            if (summary['version']!=input_version or summary['control']!=row['control']
                or summary['expected_topology_observed'] is not True or summary['all_original_native_partitions_preserved'] is not True or summary['device_count']!=56):
                raise ValueError('All four actual input25 assertions required')
            if row['control'] is None:
                summary['selected_process_result']=_collect_rule_result(admission['input_rules'],source_layout=self.source/'parent.gds',
                    top_cell=record['top_cell'],source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
                self.input_record=record;self.input_report=report
            if not same(summary,self.inputs.read(Path(admission['input_readback'])/(row['name']+'-summary.yaml'))):raise ValueError('Input25 retained summary differs')
            done.append(dict(name=row['name'],request_binding=report['request_binding'],assessment=summary))
        if not same(self.inputs.read(Path(admission['input_readback'])/'summary.yaml'),dict(version=input_version,cases=done,**access._claims(input_version))):
            raise ValueError('Full input25 control matrix differs')
        self.inputs.tree(admission['decoder_readback']);self.inputs.rules(admission['decoder_rules'])
        cases=admission['decoder_cases']
        if not isinstance(cases,list) or len(cases)!=3:raise ValueError('Three actual decoder04 signal cases required')
        reports=[];records=[];paths=[]
        for row,control in zip(cases,reader.source.CONTROLS,strict=True):
            if set(row)!={'control','source','native'} or row['control']!=control:raise ValueError('Exact decoder control order required')
            source=access.access._Inputs.plain(row['source']);native=access.access._Inputs.plain(row['native'])
            for path in (source,native):
                if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):raise ValueError('Disjoint decoder cases required')
                paths.append(path)
            self.inputs.tree(source);self.inputs.native(native);access.access._safe_outputs(self.inputs,outputs);self.check()
            report,witness,record=reader._inspect_with_inputs(native,source,pdk_source=self.pdk,cancelled=cancelled)
            self.decoder_witnesses.append(witness);access.access._safe_outputs(witness,outputs)
            if (record['version']!=reader.source.WELL_SPACING_VERSION or record.get('source_decoder_version')!=reader.source.decoder.WELL_SPACING_VERSION
                or record['signal_plan']['control']!=control or report['assessment']['assertion']!='PASS'
                or len(report['saved_inventory']['devices'])!=14 or record['source_binding']!=self.input_record['source_binding']
                or not same(self.inputs.read(native/'extraction-plan.yaml')['profile'],self.profile)):
                raise ValueError('Exact admitted14-device decoder04 lineage/profile required')
            if not same(report,self.inputs.read(Path(admission['decoder_readback'])/(control+'.yaml'))):raise ValueError('Current decoder native report differs')
            reports.append(report);records.append(record)
            if control=='positive':self.decoder_source=source;self.decoder_record=record;self.decoder_report=report
            self.check()
        reader._case_identity(records,reports)
        retained=self.inputs.read(Path(admission['decoder_readback'])/'summary.yaml')
        expected=dict(cases=[dict(control=r['assessment']['control'],assessment=r['assessment'],strict_raw_saved=r['raw_saved_comparison']) for r in reports],
            all_expected_assertions=True,scope=reader.SCOPE,**reader._claims())
        if not isinstance(retained.get('recorded_at'),str) or not same({k:v for k,v in retained.items() if k!='recorded_at'},expected):
            raise ValueError('Complete retained decoder matrix differs')
        _decoder_rules_result(admission['decoder_rules'],self.decoder_record,self.decoder_source)
        self.project=self.inputs.read(self.source/'project.json')
        if not same(self.project,self.inputs.read(self.decoder_source/'source-project.json')):raise ValueError('Canonical parent/decoder project differs')
        self.check()

    def check(self):
        self.access.access._cancel(self.cancelled);self.base.check()
        self.access.access._safe_outputs(self.inputs,self.outputs)
        for witness in self.decoder_witnesses:
            self.access.access._safe_outputs(witness,self.outputs);witness.current()


def place_decoder_geometry(existing,decoder_region,*,reservation,origin,site,clearance,dbu=.001,cancelled=None):
    """Site search with complete source-mask exclusion; no guessed free strip."""
    import pya
    if (dbu!=.001 or len(reservation)!=4 or len(origin)!=2 or len(site)!=2
        or any(type(v) not in (int,float) or not math.isfinite(v) for v in [*reservation,*origin,*site,clearance])
        or min(*site,clearance)<=0 or existing.is_empty() or decoder_region.is_empty()):
        raise ValueError('Finite source masks/reservation/site required')
    pitch=[parent._units(v,dbu) for v in site];anchor=[parent._units(v,dbu) for v in origin]
    box=decoder_region.bbox();lo=[box.left,box.bottom];hi=[box.right,box.top]
    low=[math.ceil(v/dbu-1e-8) for v in reservation[:2]];high=[math.floor(v/dbu+1e-8) for v in reservation[2:]]
    axes=[range(math.ceil((low[i]-anchor[i]-lo[i])/pitch[i]),math.floor((high[i]-anchor[i]-hi[i])/pitch[i])+1) for i in range(2)]
    if len(axes[0])*len(axes[1])>1000000:raise ValueError('Source-site placement catalogue exceeds explicit local bound')
    forbidden=existing.sized(math.ceil(clearance/dbu-1e-8));searched=0
    for y in axes[1]:
        if cancelled is not None and cancelled():raise InterruptedError('Decoder placement cancelled')
        for x in axes[0]:
            shift=[anchor[0]+x*pitch[0],anchor[1]+y*pitch[1]];searched+=1
            placed=decoder_region.transformed(pya.Trans(*shift))
            if (placed&forbidden).is_empty():
                return dict(translation_dbu=shift,translation_um=[round(v*dbu,12) for v in shift],orientation='N',
                    source_site_um=list(site),clearance_um=clearance,reservation_bounds_um=list(reservation),
                    examined_sites=searched,all_source_masks_screened=True)
    raise ValueError(f'NO_SOURCE_BOUNDED_DECODER_SITE: examined{searched} sites; original masks and reservation unchanged')


def _decoder_geometry(ctx,artifact_id):
    import pya
    from . import control_decoder as decoder
    identifier(artifact_id,'decoder parent artifact')
    old=pya.Layout();old.read(str(ctx.source/'parent.gds'));dec=pya.Layout();dec.read(str(ctx.decoder_source/'decoder.gds'))
    if old.dbu!=.001 or dec.dbu!=.001:raise ValueError('Exact current source parent and decoder DBU required')
    oldtop=old.cell(ctx.input_record['top_cell']);dectop=dec.cell(ctx.decoder_record['top_cell'])
    if oldtop is None or dectop is None:raise ValueError('Actual source tops required')
    ancestor=ctx.base.batch.admission[0];origin=ancestor['occurrences'][0]['translation_um']
    reservation=[v+origin[i%2] for i,v in enumerate(ancestor['private_placement']['phase_reservation_local_um'])]
    policy=ctx.decoder_record.get('source_decoder_version')
    if policy!=decoder.WELL_SPACING_VERSION:raise ValueError('Explicit well-spaced decoder version required')
    # Read/revalidate the same local source spacing policy; no well-net inference.
    w=decoder._capture([]);_,spacing=decoder._placement_policy(ctx.pdk,w);ctx.decoder_witnesses.append(w)
    _,paths,_,view_witness=decoder._views(ctx.pdk);ctx.decoder_witnesses.append(view_witness)
    site=decoder._reviewed_site(Path(paths['lef']).read_text())
    clearance=max(spacing['whole_master_gap_um'],process_repair.gate_metal2_rules(ctx.pycell)['wide_clearance_um'])
    om,ot=parent._observed(old,oldtop,pya.Trans());dm,dt=parent._observed(dec,dectop,pya.Trans())
    def union(masks):
        region=pya.Region()
        for item in masks.values():region.insert(item)
        region.merge();region.flatten();return region
    placement=place_decoder_geometry(union(om),union(dm),reservation=reservation,origin=origin,site=site,clearance=clearance,cancelled=ctx.cancelled)
    kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(DECODER_TOP);expected={};texts=Counter();occurrences=[]
    for cid,source,source_top,path,shift in [('current_parent',old,oldtop,ctx.source/'parent.gds',[0,0]),
         ('control_decoder_ch_00',dec,dectop,ctx.decoder_source/'decoder.gds',placement['translation_dbu'])]:
        original_name=source_top.name;hierarchy=[]
        for i,cell in enumerate(source.each_cell()):
            original=cell.name;cell.name=f'{cid}__s{i:05d}';hierarchy.append(dict(source_cell=original,parent_cell=cell.name))
        child=kl.create_cell(cid);child.copy_tree(source_top);transform=pya.Trans(*shift)
        top.insert(pya.CellInstArray(child.cell_index(),transform));masks,labels=parent._observed(source,source_top,transform)
        for layer,r in masks.items():expected.setdefault(layer,pya.Region()).insert(r)
        texts.update(labels);parent._equal(parent._observed(kl,child,pya.Trans()),parent._observed(source,source_top,pya.Trans()))
        occurrences.append(dict(component_id=cid,source_gds=str(path),source_top_cell=original_name,
            translation_dbu=list(shift),translation_um=[round(v*.001,12) for v in shift],hierarchy=hierarchy))
    circuit=decoder_wrapper((ctx.source/'intended-parent.cir').read_bytes(),(ctx.decoder_source/'decoder.cir').read_bytes())
    record=dict(schema=DECODER_SCHEMA,version=DECODER_VERSION,artifact_id=artifact_id,top_cell=DECODER_TOP,dbu_um=.001,
        source_binding=deepcopy(ctx.input_record['source_binding']),admission=deepcopy(ctx.admission),occurrences=occurrences,
        placement=placement,spacing_policy=spacing,ports=list(DECODER_PORTS),expected_device_count=70,
        source_request_bindings=[deepcopy(ctx.input_report['request_binding']),deepcopy(ctx.decoder_report['request_binding'])],
        scope=DECODER_SCOPE,native_baseline='not_run',**_decoder_claims())
    # Iterative Regions can refer to their original Layout even after merge.
    # Own every expected polygon before source Layouts leave this operation.
    for region in expected.values():region.flatten()
    record['hierarchy_inventory']=_decoder_hierarchy(kl)
    ctx.check();return kl,record,(expected,texts),circuit


def _decoder_hierarchy(layout):
    """Exact cell occurrence/array inventory, independent of cell indices."""
    result=[]
    for cell in layout.each_cell():
        instances=[]
        for item in cell.each_inst():
            instances.append(dict(cell=layout.cell(item.cell_index).name,transform=str(item.cplx_trans),
                regular=item.is_regular_array(),na=item.na,nb=item.nb,a=[item.a.x,item.a.y],b=[item.b.x,item.b.y]))
        result.append(dict(cell=cell.name,instances=sorted(instances,key=lambda v:json.dumps(v,sort_keys=True))))
    return sorted(result,key=lambda v:v['cell'])


def assemble_decoder_parent(destination,*,admission,artifact_id,cancelled=None):
    """Unchanged admitted56+14 geometry; preparation never dispatches native."""
    from . import driver_output_access as access
    out=access._output_path(destination)
    if out.exists():raise FileExistsError('Decoder parent candidate is immutable')
    ctx=_DecoderParentContext(admission,outputs=[out],cancelled=cancelled)
    kl,record,expected,circuit=_decoder_geometry(ctx,artifact_id);ctx.check();out.mkdir(parents=True,exist_ok=False)
    kl.write(str(out/'parent.gds'));(out/'intended-parent.cir').write_bytes(circuit)
    (out/'source-intended-parent.cir').write_bytes((ctx.source/'intended-parent.cir').read_bytes())
    (out/'source-decoder.cir').write_bytes((ctx.decoder_source/'decoder.cir').read_bytes())
    (out/'project.json').write_bytes((ctx.source/'project.json').read_bytes())
    yaml_io.write_yaml(out/'decoder-parent.yaml',record,max_bytes=parent.LIMIT)
    _decoder_exact_files(out,ctx,record,expected,circuit);ctx.check();return record


def _decoder_exact_files(root,ctx,record,expected,circuit):
    import pya
    actual=pya.Layout();actual.read(str(root/'parent.gds'));top=actual.cell(DECODER_TOP)
    if actual.dbu!=.001 or top is None:raise ValueError('Exact decoder parent DBU/top required')
    if not same(_decoder_hierarchy(actual),record['hierarchy_inventory']):raise ValueError('Original complete source hierarchy changed')
    parent._equal(parent._observed(actual,top,pya.Trans()),expected)
    instances=[(actual.cell(i.cell_index).name,str(i.cplx_trans),i.is_regular_array()) for i in top.each_inst()]
    wanted=[(o['component_id'],str(pya.ICplxTrans(pya.Trans(*o['translation_dbu']))),False) for o in record['occurrences']]
    if instances!=wanted:raise ValueError('Exact source occurrence roster/transforms required')
    for occurrence in record['occurrences']:
        original=pya.Layout();original.read(occurrence['source_gds']);child=actual.cell(occurrence['component_id'])
        parent._equal(parent._observed(actual,child,pya.Trans()),parent._observed(original,original.cell(occurrence['source_top_cell']),pya.Trans()))
    if ((root/'intended-parent.cir').read_bytes()!=circuit
        or (root/'source-intended-parent.cir').read_bytes()!=(ctx.source/'intended-parent.cir').read_bytes()
        or (root/'source-decoder.cir').read_bytes()!=(ctx.decoder_source/'decoder.cir').read_bytes()
        or (root/'project.json').read_bytes()!=(ctx.source/'project.json').read_bytes()):raise ValueError('Original circuits/project or independent14-port wrapper changed')


def _verify_decoder_parent(root,*,cancelled=None,outputs=()):
    from . import driver_output_access as access
    root=access._Inputs.plain(root);record=_yaml(root/'decoder-parent.yaml')
    if record.get('schema')!=DECODER_SCHEMA or record.get('version')!=DECODER_VERSION:raise ValueError('Exact private70 source version required')
    ctx=_DecoderParentContext(record['admission'],outputs=outputs,cancelled=cancelled);ctx.inputs.tree(root)
    access._safe_outputs(ctx.inputs,outputs);ctx.check()
    if not same(record,ctx.inputs.read(root/'decoder-parent.yaml')):raise ValueError('Decoder parent admission changed during capture')
    _,expected,masks,circuit=_decoder_geometry(ctx,record['artifact_id'])
    if not same(record,expected):raise ValueError('Exact regenerated decoder-parent source differs')
    _decoder_exact_files(root,ctx,record,masks,circuit);ctx.check();return record,ctx


def verify_decoder_parent(root,*,cancelled=None):
    return _verify_decoder_parent(root,cancelled=cancelled)[0]


def _decoder_native_context(record):
    return dict(mode='component_local_with_parent_obligations',parent_obligations=[
        'DECODER_OUTPUTS_TO_DRIVER_INPUTS_UNROUTED','DECODER_SUPPLIES_AND_CONTROLLER_UNROUTED',
        'SHARED_SUBSTRATE_RELATIONS_OBSERVATION_ONLY','FINITE_SUBSTRATE_RF_AND_CHANNEL_RF_UNQUALIFIED'],
        scope=DECODER_SCOPE,source_occurrences=deepcopy(record['occurrences']),expected_device_count=70)


def prepare_decoder_parent_native(root,*,profile,destination,cancelled=None):
    record,ctx=_verify_decoder_parent(root,cancelled=cancelled,outputs=[destination])
    if not same(profile,ctx.profile):raise ValueError('Exact common source/native profile required')
    request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=DECODER_TOP,profile=profile,
        destination=destination,source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='ch_00',
        required_families=ctx.access.FAMILIES,context=_decoder_native_context(record))
    result=extraction_backend.prepare(request,destination,profile=profile);ctx.check();return result


def assess_decoder_parent(record,input_report,decoder_report,saved,regions,*,unavailable=()):
    """Finite full-source correspondence; shared semiconductor is observation only."""
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    if (record.get('schema')!=DECODER_SCHEMA or record.get('version')!=DECODER_VERSION
        or record.get('ports')!=DECODER_PORTS or record.get('expected_device_count')!=70
        or any(not same(record.get(k),v) for k,v in _decoder_claims().items())):
        raise ValueError('Exact unqualified private70 source contract required')
    occurrences={o['component_id']:o for o in record['occurrences']}
    if len(record['occurrences'])!=2 or set(occurrences)!={'current_parent','control_decoder_ch_00'}:
        raise ValueError('Exact unchanged source occurrence roster required')
    if saved['dbu_um']!=.001:raise ValueError('Exact parent native DBU required')
    reports={'current_parent':input_report,'control_decoder_ch_00':decoder_report}
    support={};sources={};diagnostics=[]
    for cid,report in reports.items():
        inventory=report['saved_inventory']
        if inventory['dbu_um']!=.001:raise ValueError('Exact original source native DBU required')
        rows=report['native_regions']
        symbols={r['native_layer_symbol'] for r in rows}
        # Decoder records also retain explicit Via1 cut queries. They are not
        # conductors; their unchanged geometry is checked by source replay.
        allowed=CONDUCTIVE_SYMBOLS|({'via1_drw'} if cid=='control_decoder_ch_00' else set())
        if not symbols<=allowed:raise ValueError('Unknown source observation layer')
        rows=[r for r in rows if r['native_layer_symbol'] in CONDUCTIVE_SYMBOLS]
        if not rows:diagnostics.append(dict(code='SOURCE_CONDUCTOR_INVENTORY_EMPTY',component_id=cid))
        mapping=_map_conductors(rows,regions,source_dbu=.001,parent_dbu=.001,translation=occurrences[cid]['translation_um'])
        support[cid]=mapping;sources[cid]=dict(devices=inventory['devices'],net_map=mapping['net_map'])
        diagnostics.extend(dict(d,component_id=cid) for d in mapping['diagnostics'])
    if not {r['native_layer_symbol'] for r in regions}<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown current conductor layer')
    try:primitives=_primitive_correspondence(sources,saved,expected_count=70)
    except (ValueError,KeyError,TypeError) as error:
        primitives=dict(groups=[],diagnostics=[dict(code='PRIMITIVE_CORRESPONDENCE_INVALID',detail=str(error))],
            nonbody_graph_and_parameters_preserved=False,body_terminals_in_graph_comparison=False)
    diagnostics.extend(deepcopy(primitives['diagnostics']))
    if (len(input_report['saved_inventory']['devices'])!=56 or len(decoder_report['saved_inventory']['devices'])!=14
        or len(saved['devices'])!=70):diagnostics.append(dict(code='EXACT_56_PLUS_14_SOURCE_POPULATION_REQUIRED'))
    if unavailable:diagnostics.append(dict(code='NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'))
    cross=[]
    for left,new_left in support['current_parent']['net_map'].items():
        for right,new_right in support['control_decoder_ch_00']['net_map'].items():
            if new_left==new_right:cross.append(dict(parent_source_net=left,decoder_source_net=right,parent_native_net=new_left,
                finite_inter_occurrence_route_inferred=False,body_domain_qualified=False))
    # No connection is inferred from the labels: use the original complete
    # pin/landing support, then the independently observed whole-net mapping.
    input_pins={r['key']:r for r in input_report['assessment']['landings']}
    decoder_pins=decoder_report['assessment']['full_pin_native_support'];relations=[];interfaces=[]
    from .control_decoder_signals import EXTERNAL
    for port,pin in EXTERNAL.items():
        ids=decoder_pins.get(pin,[])
        net=support['control_decoder_ch_00']['net_map'].get(ids[0]) if len(ids)==1 else None
        if net is None:diagnostics.append(dict(code='DECODER_EXTERNAL_FINITE_SUPPORT_UNAVAILABLE',port=port))
        if port not in ('VDD','VSS') and net is not None and net in support['current_parent']['net_map'].values():
            diagnostics.append(dict(code='UNROUTED_DECODER_SIGNAL_TOUCHES_ORIGINAL_PARENT',port=port))
        interfaces.append(dict(source_port=port,source_terminal=pin,parent_native_net=net,
            external_connection_qualified=False))
    for label,pin,key in [('SEL','AND_SEL.X','sel_a'),('SEL_N','AND_SEL_N.X','sel_n_a')]:
        old_decoder=decoder_pins.get(pin,[]);landing=input_pins.get(key,{})
        old_driver=landing.get('upper_support',{}).get('net_ids',[])
        d=support['control_decoder_ch_00']['net_map'].get(old_decoder[0]) if len(old_decoder)==1 else None
        a=support['current_parent']['net_map'].get(old_driver[0]) if len(old_driver)==1 else None
        relation=_relation(d,a)
        if relation!='DISTINCT_SAVED_NATIVE_NETS':diagnostics.append(dict(code='UNROUTED_DECODER_DRIVER_SIGNAL_NOT_DISTINCT',signal=label))
        relations.append(dict(signal=label,decoder_source_terminal=pin,driver_access=key,
            decoder_native_net=d,driver_native_net=a,relation=relation,finite_route_present=False))
    return dict(schema='metahz.rfic-private-phase-driver-decoder-assessment/1',device_count=len(saved['devices']),
        original_conductor_support=support,primitive_correspondence=primitives,
        cross_occurrence_saved_net_relations=cross,unrouted_decoder_driver_relations=relations,decoder_interfaces=interfaces,
        expected_unrouted_baseline_observed=not diagnostics,diagnostics=diagnostics,
        scope=DECODER_SCOPE,body_relation_scope='Per-primitive native observations; no finite inter-occurrence body/return proof',**_decoder_claims())


def _decoder_parent_recognition(result, context):
    """Retain exactly the prepared unresolved obligations; waive no failure."""
    from .control_decoder_signals_native import _recognition_result
    obligations=context.get('parent_obligations')
    rows=result.get('diagnostics')
    if (context.get('mode')!='component_local_with_parent_obligations'
        or type(obligations) is not list or not obligations
        or type(rows) is not list
        or result.get('physical_qualified') is not False or result.get('rf_qualified') is not False):
        raise ValueError('Exact unresolved unqualified current70 context required')
    parent_rows=[row for row in rows if isinstance(row,dict) and row.get('code')=='PARENT_CONTEXT_UNCLOSED']
    if not same(parent_rows,[dict(code='PARENT_CONTEXT_UNCLOSED',obligations=obligations)]):
        raise ValueError('Exactly one unchanged current70 parent-obligation diagnostic required')
    # The original result is returned with all diagnostics intact. Delegation
    # preserves the standalone gate for every other diagnostic/status/reduction.
    delegated=deepcopy(result)
    delegated['diagnostics']=[row for row in delegated['diagnostics'] if row.get('code')!='PARENT_CONTEXT_UNCLOSED']
    _recognition_result(delegated)


def inspect_decoder_parent(job_dir,parent_root,*,cancelled=None):
    """Independently reopen actual70-device L2N after all current source gates."""
    import pya
    from . import driver_output_access as access,control_decoder_rails_native as rails
    from . import extraction_database as database,extraction_reconciliation,channel_observations as queries
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    from metaclaw_core.rfdesign import extraction_evidence
    source=access._Inputs.plain(parent_root);job=access._Inputs.plain(job_dir)
    record,ctx=_verify_decoder_parent(source,cancelled=cancelled)
    ctx.inputs.native(job);ctx.check();request=ctx.inputs.read(job/'request.yaml')
    if (request['component_id']!='ch_00' or request['geometry_artifact_id']!=record['artifact_id']
        or not same(request['source_binding'],record['source_binding']) or request['top_cell']!=DECODER_TOP or request['dbu_um']!=.001
        or request['source_revision_id']!=record['source_binding']['design_revision_id'] or request['required_families']!=ctx.access.FAMILIES
        or not same(request['context'],_decoder_native_context(record))
        or access._Inputs.plain(request['inputs']['layout']['source_path'])!=source/'parent.gds'
        or access._Inputs.plain(request['inputs']['intended']['source_path'])!=source/'intended-parent.cir'):
        raise ValueError('Exact current70 parent/source/placement request required')
    extraction_request.validate_staged(request,job)
    plan=ctx.inputs.read(job/'extraction-plan.yaml');receipt=ctx.inputs.read(job/'execution.yaml')
    if (not same(plan['request'],request) or not same(plan['profile'],ctx.profile)
        or access._Inputs.plain(plan['job_dir'])!=job or not same(receipt.get('command'),plan['command'])):
        raise ValueError('Exact prepared current70 profile/job/command required')
    rails._receipt(receipt,request);extraction_backend.collect(plan,exit_code=0)
    result=ctx.inputs.read(job/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=job)
    _decoder_parent_recognition(result,_decoder_native_context(record))
    profile=extraction_reconciliation._admitted_profile(job,request)
    if not same(profile,ctx.profile):raise ValueError('Complete native source profile differs')
    raw=ctx.inputs.read(job/'native/raw-extraction.json')
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Flat70-device native baseline required')
    bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist()
    db.read_l2n(str(database._bounded(job/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=DECODER_TOP,dbu_um=.001,
        source_bindings=bindings,rule_locators=database.connection_rule_locators(job/'native/deck'),families=profile['families'])
    symbols={r['native_layer_symbol'] for r in ctx.input_report['native_regions']+ctx.decoder_report['native_regions']}
    if not symbols<=CONDUCTIVE_SYMBOLS|{'via1_drw'}:raise ValueError('Unreviewed original source query layer')
    regions,unavailable=queries._regions(db,saved,bindings,symbols&CONDUCTIVE_SYMBOLS)
    assessment=assess_decoder_parent(record,ctx.input_report,ctx.decoder_report,saved,regions,unavailable=unavailable)
    report=dict(schema='metahz.rfic-private-phase-driver-decoder-observation/1',
        request_binding={k:request[k] for k in database.IDENTITY},source_parent=str(source),source_database=str(job/'native/result.l2n'),
        source_occurrences=deepcopy(record['occurrences']),saved_inventory=saved,native_regions=regions,unavailable_queries=unavailable,
        assessment=assessment,raw_saved_replay=database.compare(raw,saved),body_net_relations=queries.body_relations(saved),
        raw_diagnostics=deepcopy(raw.get('diagnostics',[])),normalized_diagnostics=deepcopy(result['diagnostics']),
        scope=DECODER_SCOPE,**_decoder_claims())
    extraction_request.validate_staged(request,job);ctx.check();return report


# Additive continuation of the admitted private70 parent. Historical entrypoints
# above remain the independent fourteen-port, unrouted baseline.
DECODER_SELECT_VERSION='private70-decoder-selector-pair-finite-routes-v1'
DECODER_SELECT_SCHEMA='metahz.rfic-private-decoder-select-pair/1'
DECODER_SELECT_CELL='decoder_selector_pair_driver_a_routes_v1'
DECODER_SELECT_TOP='METACLAW_PHASE_DRIVER_DECODER_SELECTORS_CH00'
DECODER_SELECT_CASES=('positive','missing_sel_via1','missing_sel_n_via1')
DECODER_SELECT_FILE='decoder-select-pair.yaml'
DECODER_SELECT_PORTS=[p for p in DECODER_PORTS if p not in ('CTRL_SEL','CTRL_SEL_N')]
DECODER_SELECT_SCOPE='Two finite decoder X to driver A paths; power, external controls, body-domain, loaded timing and RF remain unqualified'


def _decoder_select_claims():
    return dict(physical_qualified=False,rf_qualified=False,parent_adopted=False,
        controller_connected=False,body_access_verified=False,body_domain_qualified=False,
        external_ground_connected=False,external_supply_connected=False,
        circuit_lowering_status='blocked_missing_finite_substrate_network')


def decoder_select_wrapper(original):
    """Keep the complete old circuit; declare only the two tested selector edges."""
    if (type(original) is not bytes or DECODER_SELECT_TOP.encode() in original
        or original.count(('.subckt '+DECODER_TOP+' '+' '.join(DECODER_PORTS)).encode())!=1
        or not original.endswith(('.ends '+DECODER_TOP+'\n').encode())):
        raise ValueError('Exact original independent fourteen-port parent required')
    nodes=[{'CTRL_SEL':'DECODED_SEL','CTRL_SEL_N':'DECODED_SEL_N'}.get(p,p) for p in DECODER_PORTS]
    return original+('\n* Two new finite selector routes; source intent is not native verification.\n'
        f'.subckt {DECODER_SELECT_TOP} '+' '.join(DECODER_SELECT_PORTS)+'\n'
        'XPRIVATE70 '+' '.join(nodes)+' '+DECODER_TOP+'\n'
        '.ends '+DECODER_SELECT_TOP+'\n').encode('ascii')


class _DecoderSelectContext:
    """Fresh path-owned70 admission; no supplied success record is an input."""
    def __init__(self,source,native,readback,rules,*,outputs=(),cancelled=None):
        from . import driver_output_access as access
        self.closed=False;self.publications={};self.cancelled=cancelled
        self.source=access._Inputs.plain(source);self.native=access._Inputs.plain(native)
        self.readback=access._Inputs.plain(readback);self.rule_path=access._Inputs.plain(rules)
        self.record,self.ctx=_verify_decoder_parent(self.source,outputs=(),cancelled=cancelled)
        self.inputs=self.ctx.inputs;self.profile=self.ctx.profile
        self.inputs.native(self.native);self.inputs.tree(self.readback);self.inputs.rules(self.rule_path)
        access._safe_outputs(self.inputs,outputs);self.check()
        self.original=inspect_decoder_parent(self.native,self.source,cancelled=cancelled)
        if not same(self.original,self.inputs.read(self.readback/'native-observation.json')):
            raise ValueError('Actual freshly reread70 observation differs from saved readback')
        assessment=self.original['assessment']
        if (assessment.get('expected_unrouted_baseline_observed') is not True
            or type(assessment.get('device_count')) is not int or assessment['device_count']!=70
            or assessment.get('diagnostics')!=[]):raise ValueError('Actual unchanged70 baseline required before routing')
        selected=_collect_rule_result(self.rule_path,source_layout=self.source/'parent.gds',top_cell=DECODER_TOP,
            source_binding=dict(self.record['source_binding'],artifact_id=self.record['artifact_id'],component_id='ch_00'))
        if not same(self.inputs.read(self.readback/'summary.yaml'),dict(assessment,selected_process_result=selected)):
            raise ValueError('Exact saved70 assessment and actual selected rules required')
        self.check()

    def check(self):
        from . import driver_output_access as access
        if self.closed:raise ValueError('Decoder SEL operation closed')
        try:
            access._cancel(self.cancelled);self.ctx.check()
            for root,expected in self.publications.items():_decoder_select_outputs(self,root,expected)
        except BaseException:
            self.closed=True
            raise


def _decoder_select_outputs(ctx,root,expected):
    from . import driver_output_access as access
    root=access._Inputs.plain(root)
    members=list(root.iterdir())
    if {p.name for p in members}!=set(expected):raise ValueError('Exact flat SEL publication roster required')
    for path in members:
        path=access._Inputs.plain(path)
        if not path.is_file():raise ValueError('Regular SEL publication member required')
        ctx.inputs.add(path)
        if ctx.inputs.files[path]!=expected[path.name]:raise ValueError('Authored SEL publication changed')


def _decoder_select_route_bounds(ctx):
    """The actual canonical parent reservation, independently bound three ways."""
    from metaclaw_core import rfdesign
    ancestor=ctx.ctx.base.batch.admission[0]
    occurrences=[r for r in ancestor['occurrences'] if r['component_id']=='pc_ch_00']
    if len(occurrences)!=1:raise ValueError('One exact original phase placement required')
    shift=occurrences[0]['translation_um'];local=ancestor['private_placement']['phase_reservation_local_um']
    if len(shift)!=2 or len(local)!=4:raise ValueError('Complete parent reservation and origin required')
    inherited=[parent._units(v+shift[i%2],.001) for i,v in enumerate(local)]
    placement=[parent._units(v,.001) for v in ctx.record['placement']['reservation_bounds_um']]
    project=ctx.inputs.read(ctx.source/'project.json');rfdesign.validate_project(project)
    physical=rfdesign.generate_physical(project)
    footprints=[r for r in physical['shapes'] if r['kind']=='device_placeholder_footprint']
    selected=[r for r in footprints if r['component_id']=='pc_ch_00']
    if len(selected)!=1:raise ValueError('One canonical current-channel reservation required')
    def box(row):return [parent._units(row['bbox_m'][i]*1e6,.001) for i in (0,1,3,4)]
    canonical=box(selected[0]);die=[parent._units(v*1e6,.001) for v in physical['derived']['die_outline_m']]
    if (len(die)!=4 or inherited!=placement or inherited!=canonical
        or not canonical[0]<canonical[2] or not canonical[1]<canonical[3]
        or any(canonical[i]<die[i] or canonical[i+2]>die[i+2] for i in (0,1))):
        raise ValueError('Exact admitted parent/ancestor/canonical reservation inside die required')
    # Staying entirely in this exclusive reservation avoids silently routing
    # across the canonical PA/other-channel reservations. Reject an overlapping
    # reservation; do not turn its missing physical masks into free space.
    for row in footprints:
        if row is selected[0]:continue
        other=box(row)
        if all(max(canonical[i],other[i])<min(canonical[i+2],other[i+2]) for i in (0,1)):
            raise ValueError('Canonical foreign component reservation overlaps selector corridor')
    return [round(v*.001,12) for v in canonical]


def _decoder_select_geometry(ctx):
    import pya
    from . import driver_output_access as access,driver_selector_route as selector
    kl=pya.Layout();kl.read_bytes(ctx.inputs.files[ctx.source/'parent.gds']);top=kl.cell(DECODER_TOP)
    if kl.dbu!=.001 or top is None or kl.cell(DECODER_SELECT_CELL) is not None or kl.cell(DECODER_SELECT_TOP) is not None:
        raise ValueError('Exact original70 top/grid and fresh route cell required')
    shapes=[]
    for (layer,datatype),region in sorted(parent._observed(kl,top,pya.Trans())[0].items()):
        for poly in region.merged().each():
            shapes.append(access._shape('old_'+str(len(shapes)),f'gds:{layer}:{datatype}',pya.Region(poly),.001))
    occurrences={o['component_id']:o for o in ctx.record['occurrences']}
    shift=occurrences['control_decoder_ch_00']['translation_dbu']
    if occurrences['current_parent']['translation_dbu']!=[0,0]:raise ValueError('Exact unshifted current parent required')
    rule=deepcopy(ctx.ctx.input_record['rules'])
    body={t['net_id'] for d in ctx.original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    for shape in shapes:access._poly(shape,.001)
    endpoints=[];all_nets=[]
    for signal,terminal,key in (('SEL','AND_SEL.X','sel_a'),('SEL_N','AND_SEL_N.X','sel_n_a')):
        terminals=[p for p in ctx.ctx.decoder_record['terminals'] if p['id']==terminal]
        if len(terminals)!=1 or terminals[0]['layer']!=[8,0] or terminals[0]['terminal']!='X':
            raise ValueError('Actual decoder X Metal1 pin required: '+terminal)
        pin=deepcopy(terminals[0])
        pin['polygons_um']=[[[round((parent._units(v,.001)+shift[i])*.001,12) for i,v in enumerate(p)] for p in ring] for ring in pin['polygons_um']]
        choices=[p for p in ctx.ctx.input_record['plan']['landings'] if p['key']==key]
        if len(choices)!=1 or choices[0]['pin_ids']!=['control_driver_ch_00.'+signal+'.A']:
            raise ValueError('Actual corresponding driver A finite input-access face required')
        landing=access._plain('driver_'+key,rule['upper']['source_masks']['metal2_drw'],choices[0]['proposal']['metal2'])
        relations=[r for r in ctx.original['assessment']['unrouted_decoder_driver_relations'] if r['signal']==signal]
        if (len(relations)!=1 or relations[0]['decoder_source_terminal']!=terminal
            or relations[0]['driver_access']!=key or relations[0]['finite_route_present'] is not False
            or relations[0]['relation']!='DISTINCT_SAVED_NATIVE_NETS'):
            raise ValueError('Independent full70 selector endpoint observations required')
        nets=[relations[0]['decoder_native_net'],relations[0]['driver_native_net']];all_nets+=nets
        if any(type(n) is not str or not n for n in nets) or body.intersection(nets):raise ValueError('Distinct nonbody observed selector nets required')
        face=pya.Region()
        for polygon in pin['polygons_um']:face+=access._region(access._plain('pin','gds:8:0',polygon),.001)
        source=[s for s in shapes if s['layer_id']==rule['lower']['masks']['metal1_drw'] and (face-access._region(s,.001)).is_empty()]
        target=[s for s in shapes if s['layer_id']==landing['layer_id'] and (access._region(landing,.001)-access._region(s,.001)).is_empty()]
        if len(source)!=1 or len(target)!=1:raise ValueError('Unique full source islands required at selector ends')
        supports=[]
        for shape,symbol,net in ((source[0],'metal1_con',nets[0]),(target[0],'metal2_con',nets[1])):
            support=physical_rf_access.full_polygon_support(access._poly(shape,.001),ctx.original['native_regions'],symbol=symbol)
            if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=[net]:raise ValueError('Complete original endpoint island lacks actual70 support')
            supports.append(support)
        endpoints.append(dict(signal=signal,decoder_pin=pin,decoder_island=source[0],driver_face=landing,driver_island=target[0],
            driver_anchor_um=deepcopy(choices[0]['proposal']['center_um']),native_net_ids=nets,native_support=supports))
    if len(set(all_nets))!=4:raise ValueError('All four original selector endpoint nets must be distinct')
    return kl,top,shapes,endpoints,rule,_decoder_select_route_bounds(ctx)


def plan_decoder_select_link(shapes,endpoints,*,rule,bounds,case='positive',cancelled=None):
    """Full finite M1/Via1/M2 path, with fixed-route single-cut control."""
    import pya
    from . import driver_output_access as access,driver_selector_route as selector,control_decoder_signals as signals
    if type(case) is not str or case not in ('positive','missing_via1'):raise ValueError('Explicit positive or missing-Via1 control required')
    dbu=.001;source=endpoints['decoder_island'];driver=endpoints['driver_island']
    if len({s['id'] for s in shapes})!=len(shapes) or source not in shapes or driver not in shapes:raise ValueError('Exact existing source island objects required')
    if any(rule[k]['grid_um']!=.005 for k in ('lower','upper','escape')):raise ValueError('Existing exact five-nanometre drawing rules required')
    rejected=[];masks=rule['upper']['source_masks'];lower=rule['lower']['masks']
    for proposal in signals._landing_candidates(endpoints['decoder_pin'],rule['escape'],dbu):
        access._cancel(cancelled)
        errors=access._screen(proposal,source,shapes,rule=rule,dbu=dbu,bounds=bounds)
        if errors:rejected.append(dict(center=proposal['center_um'],errors=errors));continue
        pads=[access._plain('decoder_sel_'+kind,lid,proposal[kind]) for kind,lid in
            (('metal1',lower['metal1_drw']),('via1',lower['via1_drw']),('metal2',masks['metal2_drw']))]
        groups=[access._region(pads[2],dbu),access._region(driver,dbu)]
        allowed={driver['id']};cuts=set();foreign=[]
        for shape in shapes:
            region=access._region(shape,dbu)
            if shape['id'] in allowed:continue
            if shape['layer_id'] in (masks['via1_drw'],masks['via2_drw']) and (region-groups[1]).is_empty():
                cuts.add(shape['id']);continue
            foreign.append((shape,region))
        forbidden=process_repair.metal2_route_obstacles(foreign,allowed_shape_ids=set(),allowed_via_ids=set(),rules=rule['upper'],dbu=dbu)
        wire=selector._wire_plan([proposal['center_um'],endpoints['driver_anchor_um']],groups,forbidden,
            rule=rule['upper'],dbu=dbu,bounds=bounds,wire_gap=False,nets=endpoints['native_net_ids'],
            supports=endpoints['native_support'],allowed=allowed,allowed_cuts=cuts)
        if wire['status']!='proposed':rejected.append(dict(center=proposal['center_um'],wire=wire));continue
        positive=pads+[dict(s,id='decoder_sel_wire_'+str(i)) for i,s in enumerate(wire['installed'])]
        installed=[s for s in positive if case!='missing_via1' or s['id']!='decoder_sel_via1']
        # Finite pin overlap, complete cut support and endpoint contact are
        # independent geometric requirements, not inferred from intended names.
        m1=(access._region(source,dbu)+access._region(pads[0],dbu)).merged()
        m2=(groups[0]+groups[1]).merged()
        for s in wire['installed']:m2+=access._region(s,dbu)
        cut=access._region(pads[1],dbu)
        if not (cut-m1).is_empty() or not (cut-m2).is_empty() or m2.merged().count()!=1:
            raise ValueError('Full new Via1 and connected complete upper source path required')
        return dict(status='proposed',case=case,decoder_landing=proposal,wire=wire,
            positive_polygons=positive,installed=installed,omitted=[] if case=='positive' else [pads[1]],
            rejected_candidates=rejected,**_decoder_select_claims())
    return dict(status='blocked',case=case,installed=[],rejected_candidates=rejected,**_decoder_select_claims())


def plan_decoder_select_pair(shapes,endpoints,*,rule,bounds,case='positive',cancelled=None):
    """Plan both intact routes once; derive each control from those exact masks."""
    if type(case) is not str or case not in DECODER_SELECT_CASES:raise ValueError('Explicit selector pair/control required')
    if len(endpoints)!=2 or [p['signal'] for p in endpoints]!=['SEL','SEL_N']:
        raise ValueError('Both ordered finite selector endpoints required')
    nets=[n for p in endpoints for n in p['native_net_ids']]
    if len(nets)!=4 or len(set(nets))!=4:raise ValueError('Four independent old selector nets required')
    active=deepcopy(shapes);parts=[];positive=[]
    for endpoint in endpoints:
        candidate=plan_decoder_select_link(active,endpoint,rule=rule,bounds=bounds,cancelled=cancelled)
        if candidate['status']!='proposed':
            return dict(status='blocked',case=case,parts=parts,blocked_signal=endpoint['signal'],
                blocked_plan=candidate,installed=[],positive_polygons=[],omitted=[],**_decoder_select_claims())
        prefix='decoder_'+endpoint['signal'].lower()+'_'
        polygons=[dict(s,id=s['id'].replace('decoder_sel_',prefix,1)) for s in candidate['positive_polygons']]
        candidate=dict(candidate,positive_polygons=deepcopy(polygons),installed=deepcopy(polygons))
        parts.append(dict(signal=endpoint['signal'],plan=candidate));positive+=polygons;active+=deepcopy(polygons)
    omitted_id={'missing_sel_via1':'decoder_sel_via1','missing_sel_n_via1':'decoder_sel_n_via1'}.get(case)
    omitted=[s for s in positive if s['id']==omitted_id]
    if len({s['id'] for s in positive})!=len(positive) or len(omitted)!=(0 if case=='positive' else 1):
        raise ValueError('Exact unique positive routes and single named cut required')
    return dict(status='proposed',case=case,parts=parts,positive_polygons=positive,
        installed=[s for s in positive if s['id']!=omitted_id],omitted=omitted,**_decoder_select_claims())


def _decoder_select_render(ctx,artifact_id,case):
    import pya
    from . import driver_output_access as access
    identifier(artifact_id,'decoder SEL artifact')
    reserved={ctx.record['artifact_id']}
    for path in ctx.inputs.files:
        if path.name=='request.yaml':reserved.add(ctx.inputs.read(path)['geometry_artifact_id'])
    if artifact_id in reserved:raise ValueError('Fresh linked-source identity required')
    kl,top,shapes,endpoints,rule,bounds=_decoder_select_geometry(ctx)
    plan=plan_decoder_select_pair(shapes,endpoints,rule=rule,bounds=bounds,case=case,cancelled=ctx.cancelled)
    top.name=DECODER_SELECT_TOP
    record=dict(schema=DECODER_SELECT_SCHEMA,version=DECODER_SELECT_VERSION,artifact_id=artifact_id,case=case,
        parent=deepcopy(ctx.record),source_parent=str(ctx.source),source_native=str(ctx.native),
        source_readback=str(ctx.readback),source_rules=str(ctx.rule_path),source_binding=deepcopy(ctx.record['source_binding']),
        baseline_request_binding=deepcopy(ctx.original['request_binding']),top_cell=DECODER_SELECT_TOP,dbu_um=.001,
        ports=list(DECODER_SELECT_PORTS),endpoints=endpoints,rules=rule,bounds_um=bounds,plan=plan,
        expected_device_count=70,scope=DECODER_SELECT_SCOPE,**_decoder_select_claims())
    if plan['status']=='proposed':
        cell=kl.create_cell(DECODER_SELECT_CELL)
        for shape in plan['installed']:
            _,layer,datatype=shape['layer_id'].split(':')
            for polygon in access._region(shape,.001).each():cell.shapes(kl.layer(int(layer),int(datatype))).insert(polygon)
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    original=ctx.inputs.files[ctx.source/'intended-parent.cir'];ctx.check()
    return record,kl,top,decoder_select_wrapper(original)


def _decoder_select_compare(expected,actual_bytes):
    import pya
    from .driver_input_access import _same_hierarchy
    current=pya.Layout();current.read_bytes(actual_bytes);_same_hierarchy(expected,current)


def assemble_decoder_select_pair(source_parent,source_native,source_readback,source_rules,destination,*,artifact_id,case='positive',cancelled=None):
    """Build the real positive/control source only after actual70 admission."""
    from . import driver_output_access as access
    out=access._output_path(destination)
    if out.exists():raise FileExistsError('Preserve existing SEL source')
    ctx=_DecoderSelectContext(source_parent,source_native,source_readback,source_rules,outputs=[out],cancelled=cancelled)
    try:
        record,kl,top,circuit=_decoder_select_render(ctx,artifact_id,case);out.mkdir(parents=True,exist_ok=False)
        expected={DECODER_SELECT_FILE:yaml_io.dumps(record,max_bytes=parent.LIMIT).encode('utf-8'),
            'intended-parent.cir':circuit,'source-intended-parent.cir':ctx.inputs.files[ctx.source/'intended-parent.cir'],
            'project.json':ctx.inputs.files[ctx.source/'project.json']}
        for name,payload in expected.items():
            with (out/name).open('xb') as stream:stream.write(payload)
        if record['plan']['status']=='proposed':
            kl.write(str(out/'parent.gds'));ctx.inputs.add(out/'parent.gds')
            _decoder_select_compare(kl,ctx.inputs.files[out/'parent.gds']);expected['parent.gds']=ctx.inputs.files[out/'parent.gds']
        _decoder_select_outputs(ctx,out,expected);ctx.publications[out]=expected;ctx.check();return deepcopy(record)
    finally:ctx.closed=True


def assess_decoder_select_pair(record,original,saved,regions,*,unavailable=()):
    """Independent saved70 partition boundary; no body-role exemption."""
    from . import driver_output_access as access
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    if (record.get('schema')!=DECODER_SELECT_SCHEMA or record.get('version')!=DECODER_SELECT_VERSION
        or record.get('case') not in DECODER_SELECT_CASES or record['plan']['status']!='proposed'
        or saved['dbu_um']!=.001 or original['saved_inventory']['dbu_um']!=.001
        or not same(record['baseline_request_binding'],original['request_binding'])):
        raise ValueError('Exact generated SEL link and original70 observation required')
    if (record.get('ports')!=DECODER_SELECT_PORTS or record.get('expected_device_count')!=70
        or any(not same(record.get(k),v) for k,v in _decoder_select_claims().items())
        or not {r['native_layer_symbol'] for r in original['native_regions']+regions}<=CONDUCTIVE_SYMBOLS):
        raise ValueError('Exact unqualified finite SEL source and reviewed conductor scope required')
    endpoints=record['endpoints']
    if len(endpoints)!=2 or [p['signal'] for p in endpoints]!=['SEL','SEL_N']:raise ValueError('Both ordered selector source pairs required')
    nets=[n for p in endpoints for n in p['native_net_ids']]
    body={t['net_id'] for d in original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if len(nets)!=4 or len(set(nets))!=4 or body.intersection(nets):raise ValueError('Distinct nonbody selector endpoints required')
    intact={p['signal']:record['case']!='missing_'+p['signal'].lower()+'_via1' for p in endpoints}
    allowed=[set(p['native_net_ids']) for p in endpoints if intact[p['signal']]]
    mapping=_map_conductors(original['native_regions'],regions,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    issues=[deepcopy(i) for i in mapping['diagnostics'] if not (i['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and set(i['source_nets']) in allowed)]
    try:
        primitives=_primitive_correspondence({'parent':dict(devices=original['saved_inventory']['devices'],net_map=mapping['net_map'])},saved,expected_count=70)
        issues+=deepcopy(primitives['diagnostics'])+access._body_partition(primitives,mapping['net_map'])
    except (ValueError,KeyError,TypeError) as error:
        primitives=dict(diagnostics=[dict(code='PRIMITIVE_CORRESPONDENCE_INVALID',detail=str(error))]);issues+=primitives['diagnostics']
    relations={};targets={};supports=[]
    for endpoint in endpoints:
        signal=endpoint['signal'];targets[signal]=[mapping['net_map'].get(n) for n in endpoint['native_net_ids']]
        relations[signal]=_relation(*targets[signal])
        wanted='SAME_SAVED_NATIVE_NET' if intact[signal] else 'DISTINCT_SAVED_NATIVE_NETS'
        if relations[signal]!=wanted:issues.append(dict(code='DECODER_SELECTOR_RELATION_FAILED',signal=signal,observed=relations[signal],expected=wanted))
    for shape in record['plan']['installed']:
        if shape['layer_id']==record['rules']['lower']['masks']['via1_drw']:continue
        if shape['id'].startswith('decoder_sel_n_'):signal='SEL_N'
        elif shape['id'].startswith('decoder_sel_'):signal='SEL'
        else:raise ValueError('Each new conductor must belong to its exact fixed selector branch')
        lower=shape['layer_id']==record['rules']['lower']['masks']['metal1_drw']
        net=targets[signal][0] if lower or intact[signal] else targets[signal][1]
        support=physical_rf_access.full_polygon_support(access._poly(shape,.001),regions,symbol='metal1_con' if lower else 'metal2_con')
        supports.append(support)
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=[net]:issues.append(dict(code='DECODER_SEL_NEW_MATERIAL_SUPPORT_FAILED',shape=shape['id']))
    if not supports:issues.append(dict(code='DECODER_SEL_NEW_MATERIAL_EMPTY'))
    if unavailable:issues.append(dict(code='NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'))
    return dict(schema='metahz.rfic-private-decoder-select-pair-assessment/1',case=record['case'],device_count=len(saved['devices']),
        expected_topology_observed=not issues,endpoint_relations=relations,original_conductor_support=mapping,
        primitive_correspondence=primitives,new_material_support=supports,diagnostics=issues,
        scope=DECODER_SELECT_SCOPE,**_decoder_select_claims())


def _verify_decoder_select_link(root,*,cancelled=None,outputs=()):
    from . import driver_output_access as access
    root=access._Inputs.plain(root);discovered=_yaml(root/DECODER_SELECT_FILE)
    if discovered.get('schema')!=DECODER_SELECT_SCHEMA or discovered.get('version')!=DECODER_SELECT_VERSION:
        raise ValueError('Exact routed SEL continuation source required')
    ctx=_DecoderSelectContext(discovered['source_parent'],discovered['source_native'],
        discovered['source_readback'],discovered['source_rules'],outputs=outputs,cancelled=cancelled)
    try:
        ctx.inputs.tree(root);access._safe_outputs(ctx.inputs,outputs);ctx.check()
        if not same(discovered,ctx.inputs.read(root/DECODER_SELECT_FILE)):
            raise ValueError('SEL continuation changed during first capture')
        record,kl,top,circuit=_decoder_select_render(ctx,discovered['artifact_id'],discovered['case'])
        if not same(record,discovered):raise ValueError('Exact regenerated SEL source differs')
        expected={DECODER_SELECT_FILE:yaml_io.dumps(record,max_bytes=parent.LIMIT).encode('utf-8'),
            'intended-parent.cir':circuit,'source-intended-parent.cir':ctx.inputs.files[ctx.source/'intended-parent.cir'],
            'project.json':ctx.inputs.files[ctx.source/'project.json']}
        if record['plan']['status']=='proposed':
            ctx.inputs.add(root/'parent.gds');payload=ctx.inputs.files[root/'parent.gds']
            _decoder_select_compare(kl,payload);expected['parent.gds']=payload
        _decoder_select_outputs(ctx,root,expected);ctx.publications[root]=expected;ctx.check()
        return record,ctx
    except BaseException:
        ctx.closed=True
        raise


def verify_decoder_select_pair(root,*,cancelled=None):
    record,ctx=_verify_decoder_select_link(root,cancelled=cancelled)
    try:return deepcopy(record)
    finally:ctx.closed=True


def _decoder_select_native_context(record):
    return dict(mode='component_local_with_parent_obligations',parent_obligations=[
        'SELECTOR_PAIR_LOADED_TIMING_STRESS_UNQUALIFIED','DECODER_SUPPLIES_AND_CONTROLLER_UNROUTED',
        'SHARED_SUBSTRATE_RELATIONS_OBSERVATION_ONLY','FINITE_SUBSTRATE_RF_AND_CHANNEL_RF_UNQUALIFIED'],
        scope=DECODER_SELECT_SCOPE,case=record['case'],expected_device_count=70,
        baseline_request_binding=deepcopy(record['baseline_request_binding']))


def prepare_decoder_select_pair_native(root,*,profile,destination,cancelled=None):
    """Prepare only; dispatch remains owned by the existing campaign worker."""
    from . import driver_output_access as access
    out=access._output_path(destination)
    if out.exists():raise FileExistsError('Fresh native SEL destination required')
    record,ctx=_verify_decoder_select_link(root,cancelled=cancelled,outputs=[out])
    try:
        if record['plan']['status']!='proposed' or not same(profile,ctx.profile):
            raise ValueError('Screened current SEL source and exact admitted profile required')
        request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=DECODER_SELECT_TOP,
            profile=profile,destination=out,source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],
            component_id='ch_00',required_families=ctx.ctx.access.FAMILIES,context=_decoder_select_native_context(record))
        if any(request[k]==record['baseline_request_binding'][k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id')):
            raise ValueError('Fresh routed source/native identity required')
        result=extraction_backend.prepare(request,out,profile=profile);ctx.inputs.native(out);ctx.check()
        return deepcopy(result)
    finally:ctx.closed=True


def inspect_decoder_select_pair_native(job_dir,root,*,cancelled=None):
    """Reopen the actual stopped case; saved topology is independent of count."""
    import pya
    from . import driver_output_access as access,control_decoder_rails_native as rails
    from . import extraction_database as database,extraction_reconciliation,channel_observations as queries
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    from metaclaw_core.rfdesign import extraction_evidence
    source=access._Inputs.plain(root);job=access._Inputs.plain(job_dir)
    record,ctx=_verify_decoder_select_link(source,cancelled=cancelled)
    try:
        if record['plan']['status']!='proposed':raise ValueError('Blocked geometry cannot have admitted native evidence')
        ctx.inputs.native(job);ctx.check();request=ctx.inputs.read(job/'request.yaml')
        if (request['component_id']!='ch_00' or request['geometry_artifact_id']!=record['artifact_id']
            or not same(request['source_binding'],record['source_binding']) or request['top_cell']!=DECODER_SELECT_TOP
            or request['dbu_um']!=.001 or request['source_revision_id']!=record['source_binding']['design_revision_id']
            or request['required_families']!=ctx.ctx.access.FAMILIES or not same(request['context'],_decoder_select_native_context(record))
            or request['profile_id']!=record['baseline_request_binding']['profile_id']
            or any(request[k]==record['baseline_request_binding'][k] for k in ('request_id','attempt_id','nonce','geometry_artifact_id'))
            or access._Inputs.plain(request['inputs']['layout']['source_path'])!=source/'parent.gds'
            or access._Inputs.plain(request['inputs']['intended']['source_path'])!=source/'intended-parent.cir'):
            raise ValueError('Exact new routed70 source/case/native identity required')
        extraction_request.validate_staged(request,job)
        plan=ctx.inputs.read(job/'extraction-plan.yaml');receipt=ctx.inputs.read(job/'execution.yaml')
        if (not same(plan['request'],request) or not same(plan['profile'],ctx.profile)
            or access._Inputs.plain(plan['job_dir'])!=job or not same(receipt.get('command'),plan['command'])):
            raise ValueError('Exact prepared routed70 profile/job/command required')
        rails._receipt(receipt,request);collected=extraction_backend.collect(plan,exit_code=0)
        raw=ctx.inputs.read(job/'native/raw-extraction.json')
        if not same(collected['raw_result'],raw):raise ValueError('Collected raw result differs from captured native bytes')
        result=ctx.inputs.read(job/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=job)
        _decoder_parent_recognition(result,_decoder_select_native_context(record))
        profile=extraction_reconciliation._admitted_profile(job,request)
        if not same(profile,ctx.profile):raise ValueError('Complete native profile changed')
        if raw['observation_scope']['run_mode']!='flat':raise ValueError('Flat unreduced70 native required')
        bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist()
        db.read_l2n(str(database._bounded(job/'native/result.l2n',database.MAX_DB_BYTES)))
        saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=DECODER_SELECT_TOP,dbu_um=.001,
            source_bindings=bindings,rule_locators=database.connection_rule_locators(job/'native/deck'),families=profile['families'])
        symbols={r['native_layer_symbol'] for r in ctx.original['native_regions']}|{'metal1_con','metal2_con'}
        if not symbols<=CONDUCTIVE_SYMBOLS:raise ValueError('Unreviewed original conductor layer')
        regions,unavailable=queries._regions(db,saved,bindings,symbols)
        assessment=assess_decoder_select_pair(record,ctx.original,saved,regions,unavailable=unavailable)
        report=dict(schema='metahz.rfic-private-decoder-select-pair-observation/1',
            request_binding={k:request[k] for k in database.IDENTITY},source_root=str(source),source_database=str(job/'native/result.l2n'),
            saved_inventory=saved,native_regions=regions,unavailable_queries=unavailable,assessment=assessment,
            raw_saved_replay=database.compare(raw,saved),body_net_relations=queries.body_relations(saved),
            raw_diagnostics=deepcopy(raw.get('diagnostics',[])),normalized_diagnostics=deepcopy(result['diagnostics']),
            scope=DECODER_SELECT_SCOPE,**_decoder_select_claims())
        extraction_request.validate_staged(request,job);ctx.check();return report
    finally:ctx.closed=True
