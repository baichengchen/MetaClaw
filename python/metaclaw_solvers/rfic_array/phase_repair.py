"""Evidence-bound phase repair preparation in the existing engineering campaign.

The selector chooses one existing deterministic geometry operator. It cannot
provide coordinates, substitute verdicts, dispatch native tools or adopt a cell.
Registered research sources remain campaign artifacts, never runtime jobs.
"""
from copy import deepcopy
import json
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from metaclaw_core.rfdesign import extraction_evidence,process_geometry
from . import engineering_campaign as campaign,physical_design,physical_rf_access as access
from . import phase_delay_branch as branch,phase_return_join as returns,phase_rf_bus as inputs,phase_rf_output as outputs
from . import phase_control_bus as selectors
from . import phase_control_stem as stem
from . import phase_control_complement as complement
from . import extraction_request,extraction_backend,process_rule_check,process_routing,whitebox_sources

SCHEMA='metahz.phase-repair-source/1'
OPERATIONS={'return_join':(returns.KEY,returns.join_local_return_sheets),
            'input_bus':(inputs.KEY,inputs.join_input_bus),'output_bus':(outputs.KEY,outputs.join_output_bus),
            'selector_input_pair':(selectors.KEY,selectors.join_sel_pair),
            'selector_output_pair':(selectors.OUTPUT_KEY,selectors.join_sel_output_pair),
            'selector_stem':(stem.KEY,stem.join_sel_stem),
            'selector_complement':(complement.KEY,complement.join_sel_complement)}
NEXT_OPERATIONS={'delay_branch':'return_join','return_join':'input_bus','input_bus':'output_bus',
    'output_bus':'selector_input_pair','selector_input_pair':'selector_output_pair','selector_output_pair':'selector_stem',
    'selector_stem':'selector_complement'}
CONTROLLED_OPERATIONS=frozenset(('selector_input_pair','selector_output_pair','selector_stem','selector_complement'))
REFS=('geometry_root','native_job','baseline_geometry_root','baseline_native_job','process_rule_plan')
CONTROL_REFS=('control_geometry_root','control_native_job')
COMPLEMENT_CONTROLS=tuple([('via1',i) for i in range(4)]+[('edge',i) for i in range(3)])
LIMIT=64*1024**2


def _read(path):return yaml_io.read_yaml(path,max_bytes=LIMIT)


def _require(test,message):
    if not test:raise ValueError(message)


def _scope(ledger,authority_ref):
    authority=campaign.effective_authority(ledger,authority_ref)
    _require(authority.get('scope')==campaign.CO_DESIGN_SCOPE,'Existing full co-design campaign required')
    campaign._check_scope(authority,family='software',operation='preparation',subject='rfic_component')
    root=Path(campaign.authority_record(ledger,authority_ref)['execution_root']).resolve(strict=True)
    return root


def _contained(root,value,*,exists=True):
    import stat
    _require(isinstance(value,(str,Path)),'Explicit campaign source path required')
    path=Path(value);_require(path.is_absolute(),'Absolute registered campaign path required')
    _require(not path.is_symlink(),'Symlink campaign source rejected')
    for part in (path,*path.parents):
        if part==root:break
        if part.exists():
            _require(not getattr(part.lstat(),'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400),
                     'Reparse campaign source rejected')
    path=path.resolve(strict=exists)
    _require(path!=root and path.is_relative_to(root),'Source/preparation path escapes original campaign root')
    return path


def _owned(ledger,job):
    receipt=_read(job/'execution.yaml');row=receipt.get('ledger_receipt',{})
    matches=[r for r in ledger.snapshot()['executions'] if r['id']==row.get('id')]
    _require(len(matches)==1 and same(matches[0],row),'Native/process receipt is not the original campaign execution')
    _require(row.get('status')=='process_completed' and row.get('worker_completion_status')=='stopped',
             'Original owned worker completion unresolved')
    stop=_read(job/'owned-process-stop.yaml');campaign._validate_stop_record(stop,row,job)
    _require(stop['root_exit_code']==0 and stop['process_tree']['terminated_by_limit']==0,'Native worker failed or hit resource limit')
    return row['id']


def _source(ledger,root,geometry,native):
    geometry=_contained(root,geometry);native=_contained(root,native)
    execution_id=_owned(ledger,native)
    request=_read(native/'request.yaml');extraction_request.validate_staged(request,native)
    extraction_evidence.inspect_result(_read(native/'result.yaml'),request=request,artifact_root=native)
    plan=_read(native/'extraction-plan.yaml');extraction_backend.collect(plan,exit_code=0)
    candidate=_read(geometry/'process-geometry.json');projection=_read(geometry/'geometry-projection.json');project=_read(geometry/'project.json')
    from metaclaw_core.rfdesign.delivery import source_at_revision
    source_at_revision(project,project['revision']['design_revision_id'])
    _require(request['component_id']=='pc_ch_00','Current qualified repair scope is pc_ch_00 only')
    _require(request['source_binding']==dict(project_id=project['project_id'],design_id=project['design_id'],
        design_revision_id=project['revision']['design_revision_id'],architecture=project['architecture']),
        'Native source binding differs from actual project')
    _require(request['geometry_artifact_id']==projection['artifact_id'] and same(candidate['source_input'],process_geometry.source_input(project)),
        'Source artifact/input differs')
    expected=physical_design.geometry_projection(candidate,artifact_id=projection['artifact_id'],z_translation_m=projection['z_translation_m'])
    # Routing/whitebox can be independently attached; generated mask projection
    # fields must match the current source compiler exactly.
    _require(all(same(projection.get(k),v) for k,v in expected.items()),'Generated source projection changed')
    rows=[r for r in candidate['components'] if r['component_id']=='pc_ch_00']
    _require(len(rows)==1 and len(candidate['components'])==1,'One exact owned phase candidate required')
    master=candidate['masters'][rows[0]['master_id']]
    _require(Path(request['inputs']['layout']['source_path']).resolve(strict=True)==(geometry/master['gds_path']).resolve(strict=True),
        'Native attempt does not use this exact generated master file')
    extraction_request.verify_master_geometry(geometry,projection,master['id'])
    return dict(root=geometry,native=native,request=request,profile=plan['profile'],project=project,candidate=candidate,
        projection=projection,master=master,execution_id=execution_id)


def _inspect(ledger,authority_ref,refs,*,pdk_source):
    root=_scope(ledger,authority_ref)
    _require(isinstance(refs,dict) and set(refs) in (set(REFS),set(REFS+CONTROL_REFS),set(REFS+('complement_controls',))),
        'Closed registered phase source references required; both control references are required together')
    current=_source(ledger,root,refs['geometry_root'],refs['native_job'])
    baseline=_source(ledger,root,refs['baseline_geometry_root'],refs['baseline_native_job'])
    _require(same(current['project'],baseline['project']),'Prior/current native project changed')
    _require(same(current['profile'],baseline['profile']),'Prior/current extraction profile changed')
    observed=access.inspect(current['native'],current['root'],pdk_source=pdk_source)
    before=access.inspect(baseline['native'],baseline['root'],pdk_source=pdk_source)
    manifest=current['master']['manifest'];scene=current['master']['scene']
    if complement.KEY in manifest:
        stage='selector_complement';assessment=complement.assess(observed,manifest,scene,baseline_observation=before,pdk_source=pdk_source)
    elif stem.KEY in manifest:
        stage='selector_stem';assessment=stem.assess(observed,manifest,scene,baseline_observation=before,pdk_source=pdk_source)
    elif selectors.OUTPUT_KEY in manifest:
        stage='selector_output_pair';assessment=selectors.assess_output(observed,manifest,scene,baseline_observation=before,pdk_source=pdk_source)
    elif selectors.KEY in manifest:
        stage='selector_input_pair';assessment=selectors.assess(observed,manifest,scene,baseline_observation=before,pdk_source=pdk_source)
    elif outputs.KEY in manifest:
        stage='output_bus';assessment=outputs.assess(observed,manifest,scene,baseline_observation=before,pdk_source=pdk_source)
    elif inputs.KEY in manifest:
        stage='input_bus';assessment=inputs.assess(observed,manifest,scene,baseline_observation=before,pdk_source=pdk_source)
    elif returns.KEY in manifest:
        stage='return_join';assessment=returns.assess(observed,manifest,scene,baseline_observation=before,pdk_source=pdk_source)
    elif 'delay_branch_routes' in manifest:
        stage='delay_branch';assessment=branch.assess(observed,manifest,baseline_observation=before)
    else:raise ValueError('Completed positive branch11 or later source required')
    _require(assessment.get('control') is None and assessment.get('diagnostic_open',False) is False
        and assessment.get('expected_topology_observed') is True and assessment.get('device_count')==48,
        'Positive source native predicates failed; controls cannot seed repair')
    control_fields={}
    if stage=='selector_complement':
        control_fields=_complement_controls(ledger,root,refs.get('complement_controls'),current,baseline,
            observed,before,assessment,pdk_source=pdk_source)
    else:
        _require('complement_controls' not in refs,'Seven complement controls cannot qualify another stage')
    if set(CONTROL_REFS)<=set(refs):
        controls={
            'output_bus':(outputs.assess,'metahz.phase-common-rf-output-observation/1','output_sources_same_saved_net'),
            'selector_input_pair':(selectors.assess,'metahz.phase-sel-input-pair-observation/1','selector_pair_same_saved_net'),
            'selector_output_pair':(selectors.assess_output,'metahz.phase-sel-output-pair-observation/1','selector_pair_same_saved_net'),
            'selector_stem':(stem.assess,'metahz.phase-sel-stem-observation/1','selector_all_four_same_saved_net'),
        }
        _require(stage in controls,'Gap references require an explicitly supported bus or selector source')
        assessor,control_schema,joined_key=controls[stage]
        control=_source(ledger,root,refs['control_geometry_root'],refs['control_native_job'])
        _require(same(control['project'],current['project']) and same(control['profile'],current['profile']),
            'Output gap source project/profile changed')
        _require(control['projection']['artifact_id'] not in (current['projection']['artifact_id'],baseline['projection']['artifact_id'])
            and control['execution_id'] not in (current['execution_id'],baseline['execution_id']),
            'Independent output gap artifact and execution required')
        control_observed=access.inspect(control['native'],control['root'],pdk_source=pdk_source)
        control_assessment=assessor(control_observed,control['master']['manifest'],control['master']['scene'],
            baseline_observation=before,pdk_source=pdk_source)
        _require(assessment.get('schema')==control_schema and assessment.get(joined_key) is True
            and assessment.get('request_binding')==observed.get('request_binding')
            and control_assessment.get('schema')==control_schema
            and control_assessment.get('diagnostic_open') is True
            and control_assessment.get('expected_topology_observed') is True
            and type(control_assessment.get('device_count')) is int and control_assessment['device_count']==48
            and control_assessment.get(joined_key) is False
            and control_assessment.get('baseline_request_binding')==assessment.get('baseline_request_binding')
            and isinstance(assessment.get('baseline_request_binding'),dict)
            and control_assessment.get('request_binding')==control_observed.get('request_binding')
            and control['request']['source_binding']==current['request']['source_binding'],
            'Independent output gap native predicates failed')
        if stage in ('selector_input_pair','selector_output_pair','selector_stem'):
            inherited=('primitive_inventory_preserved','terminal_statuses_preserved','expected_partition_observed',
                'full_original_native_polygons_preserved','prior_common_input_bus_preserved','prior_common_output_bus_preserved',
                'prior_joined_local_return_preserved','separate_native_body_net_preserved',
                'prior_gate_body_finger_relations_preserved','inherited_distributed_classifications_current')
            if stage=='selector_output_pair':inherited+=('prior_selector_input_pair_preserved',)
            if stage=='selector_stem':inherited+=('source_selector_pairs_preserved','gate_outputs_separate_from_selector')
            _require(all(row.get(key) is True for row in (assessment,control_assessment) for key in inherited)
                and all(row.get('diagnostics')==[] for row in (assessment,control_assessment))
                and all(row.get(key) is False for row in (assessment,control_assessment)
                    for key in ('physical_qualified','body_access_verified','external_ground_connected','rf_node_merge')),
                'Selector positive/control inherited predicates or scope changed')
        control_fields=dict(control_assessment=control_assessment,control_execution_id=control['execution_id'])
    rule_path=_contained(root,refs['process_rule_plan']);rule_plan=_read(rule_path)
    if stage=='selector_complement':
        _require(same(rule_plan.get('profile'),current['profile']) and isinstance(rule_plan.get('source_layout'),str)
            and Path(rule_plan['source_layout']).resolve()==(current['root']/current['master']['gds_path']).resolve(),
            'Complement process rule profile/layout differs from source extraction')
    rule_job=Path(rule_plan['job_dir']).resolve(strict=True)
    _require(rule_job==rule_path.parent,'Rule plan belongs to another directory')
    rule_execution=_owned(ledger,rule_job);_owned(ledger,rule_job/'version-probe');rule=process_rule_check.collect(rule_plan)
    expected_binding=dict(current['request']['source_binding'],artifact_id=current['projection']['artifact_id'],component_id='pc_ch_00')
    _require(rule.get('source_binding')==expected_binding and rule.get('rule_set')=='main_core', 'Rule evidence does not bind selected source')
    if stage=='selector_complement':
        _require(rule.get('execution_status')=='PROCESS_COMPLETED' and rule.get('rule_status')=='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            and type(rule.get('violation_count')) is int and rule['violation_count']==0,
            'Completed complement registration requires actual positive main_core zero in selected scope')
    return current|dict(stage=stage,observed=observed,assessment=assessment,rule=rule,rule_execution_id=rule_execution,
        baseline_execution_id=baseline['execution_id'],**control_fields)


def _execution_ids(loaded):
    ids=[loaded['execution_id'],loaded['baseline_execution_id'],loaded['rule_execution_id']]
    return ids+([loaded['control_execution_id']] if 'control_execution_id' in loaded else [])+loaded.get('complement_control_execution_ids',[])


def _complement_controls(ledger,root,refs,current,baseline,observed,before,assessment,*,pdk_source):
    """Reopen all seven independent controls; a single gap cannot stand in for them."""
    _require(isinstance(refs,list) and len(refs)==7,'Four Via1 and three edge control references required')
    keys=[]
    for ref in refs:
        _require(isinstance(ref,dict) and set(ref)=={'kind','index','geometry_root','native_job'},'Closed complement control reference required')
        complement.control_spec({k:ref[k] for k in ('kind','index')});keys.append((ref['kind'],ref['index']))
    _require(set(keys)==set(COMPLEMENT_CONTROLS),'Every independent complement control required exactly once')
    _require(assessment.get('schema')=='metahz.phase-sel-complement-observation/1'
        and assessment.get('control') is None and assessment.get('selector_complement_all_four_same_saved_net') is True
        and assessment.get('request_binding')==observed.get('request_binding')
        and assessment.get('baseline_request_binding')==before.get('request_binding'), 'Exact positive complement observation required')
    required=('primitive_inventory_preserved','terminal_statuses_preserved','expected_partition_observed',
        'full_original_native_polygons_preserved','source_accesses_supported','new_landings_and_control_supported','new_wires_supported',
        'prior_sel_bus_preserved_and_separate','gate_outputs_separate_from_selector','separate_native_body_net_preserved',
        'prior_gate_body_finger_relations_preserved','inherited_distributed_classifications_current','expected_topology_observed')
    artifacts={current['projection']['artifact_id'],baseline['projection']['artifact_id']}
    executions={current['execution_id'],baseline['execution_id']}
    attempts={current['request']['attempt_id'],baseline['request']['attempt_id']}
    rows=[assessment];execution_ids=[]
    for key in COMPLEMENT_CONTROLS:
        ref=refs[keys.index(key)];control={'kind':key[0],'index':key[1]}
        loaded=_source(ledger,root,ref['geometry_root'],ref['native_job'])
        _require(same(loaded['project'],current['project']) and same(loaded['profile'],current['profile'])
            and loaded['request']['source_binding']==current['request']['source_binding'], 'Complement control source/profile changed')
        artifact=loaded['projection']['artifact_id'];execution=loaded['execution_id'];attempt=loaded['request']['attempt_id']
        _require(artifact not in artifacts and execution not in executions and attempt not in attempts,
            'Every complement control requires a distinct artifact, attempt and execution')
        artifacts.add(artifact);executions.add(execution);attempts.add(attempt)
        observation=access.inspect(loaded['native'],loaded['root'],pdk_source=pdk_source)
        result=complement.assess(observation,loaded['master']['manifest'],loaded['master']['scene'],baseline_observation=before,pdk_source=pdk_source)
        _require(result.get('schema')==assessment['schema'] and result.get('control')==control
            and result.get('diagnostic_open') is True and result.get('selector_complement_all_four_same_saved_net') is False
            and result.get('expected_endpoint_groups')==complement.expected_groups(control)
            and result.get('request_binding')==observation.get('request_binding')
            and isinstance(assessment.get('baseline_request_binding'),dict)
            and result.get('baseline_request_binding')==assessment['baseline_request_binding'],
            'Exact complementary control partition/baseline required')
        rows.append(result);execution_ids.append(execution)
    _require(assessment.get('expected_endpoint_groups')==[[0,1,2,3]]
        and all(type(row.get('device_count')) is int and row['device_count']==48 and row.get('diagnostics')==[] for row in rows)
        and all(row.get(k) is True for row in rows for k in required)
        and all(row.get(k) is False for row in rows for k in ('physical_qualified','body_access_verified','external_ground_connected','rf_node_merge')),
        'Complement source/control predicates or qualification changed')
    return dict(complement_control_execution_ids=execution_ids)


def _reference_record(refs):
    result={k:str(Path(refs[k]).resolve()) for k in REFS}
    if 'complement_controls' in refs:
        result['complement_controls']=[dict(kind=kind,index=index,**{k:str(Path(row[k]).resolve()) for k in ('geometry_root','native_job')})
            for kind,index in COMPLEMENT_CONTROLS for row in refs['complement_controls'] if (row['kind'],row['index'])==(kind,index)]
    else:result.update({k:str(Path(refs[k]).resolve()) for k in CONTROL_REFS if k in refs})
    return result


def register_source(ledger,authority_ref,source_id,*,refs,pdk_source):
    """Record references once; every later plan/prepare reopens actual evidence."""
    identifier(source_id,'source_id');loaded=_inspect(ledger,authority_ref,refs,pdk_source=pdk_source)
    value=dict(id=source_id,schema=SCHEMA,authority_ref=authority_ref,refs=_reference_record(refs),
        source_binding=loaded['request']['source_binding'],geometry_artifact_id=loaded['projection']['artifact_id'],
        source_input=process_geometry.source_input(loaded['project']),
        component_id='pc_ch_00',stage=loaded['stage'],execution_ids=_execution_ids(loaded),
        physical_qualified=False,runtime_job_id=None)
    try:existing=ledger.store.get(source_id)
    except KeyError:return ledger.store.save('phase_repair_source',value,None,'register_phase_repair_source')
    _require(existing.get('revision')==1 and all(same(existing.get(k),v) for k,v in value.items()),'Registered source is immutable')
    return existing


def _registered(ledger,authority_ref,source_id,pdk_source):
    row=ledger.store.get(source_id)
    _require(row.get('schema')==SCHEMA and row.get('revision')==1 and row.get('authority_ref')==authority_ref
        and row.get('runtime_job_id') is None and row.get('physical_qualified') is False,'Invalid immutable campaign source record')
    events=ledger.store.events(source_id)
    _require(len(events)==1 and events[0]['operation']=='register_phase_repair_source' and same(events[0]['state'],row),'Source registration journal changed')
    loaded=_inspect(ledger,authority_ref,row['refs'],pdk_source=pdk_source)
    _require(row['stage']==loaded['stage'] and row['source_binding']==loaded['request']['source_binding']
        and same(row['source_input'],process_geometry.source_input(loaded['project']))
        and row['geometry_artifact_id']==loaded['projection']['artifact_id']
        and row['execution_ids']==_execution_ids(loaded),
        'Registered source evidence changed')
    return row,loaded


def _plan(row,loaded,operation):
    _require(operation in OPERATIONS,'Unsupported phase repair operation')
    expected=NEXT_OPERATIONS.get(loaded['stage'])
    key=OPERATIONS[operation][0];rule=loaded['rule']
    status=('already_applied' if key in loaded['master']['manifest'] else 'blocked_wrong_stage' if operation!=expected
        else 'blocked_process_rules' if rule.get('execution_status')!='PROCESS_COMPLETED'
        or rule.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE' or type(rule.get('violation_count')) is not int or rule['violation_count']!=0
        else 'blocked_control_evidence' if operation in CONTROLLED_OPERATIONS and 'control_assessment' not in loaded
        else 'ready_for_geometry_preparation')
    return dict(schema='metahz.phase-repair-plan/1',source_id=row['id'],source_artifact_id=row['geometry_artifact_id'],
        source_binding=deepcopy(row['source_binding']),component_id='pc_ch_00',operation=operation,expected_next_operation=expected,
        status=status,process_rule_status=rule['rule_status'],process_violation_count=rule['violation_count'],
        source_native_predicates_verified=True,geometric_feasibility='not_evaluated',native_dispatch=False,
        physical_qualified=False,rf_qualified=False,adopted=False)


def plan(ledger,authority_ref,source_id,operation,*,pdk_source):
    row,loaded=_registered(ledger,authority_ref,source_id,pdk_source)
    return _plan(row,loaded,operation)


def prepare(ledger,authority_ref,source_id,operation,destination,artifact_id,*,pdk_source,project=None,conductor_open=False,z_translation_m=None,diagnostic_control=None):
    """Prepare a fresh candidate and native/rule plans; never dispatch or adopt."""
    _require(type(conductor_open) is bool,'Explicit diagnostic control flag required')
    if operation=='selector_complement':
        _require(conductor_open is False,'Complement controls require an explicit Via1/edge index')
        diagnostic_control=complement.control_spec(diagnostic_control)
    else:_require(diagnostic_control is None,'Indexed controls are limited to selector complement')
    identifier(artifact_id,'artifact_id');row,loaded=_registered(ledger,authority_ref,source_id,pdk_source)
    ready=_plan(row,loaded,operation)
    if project is not None:_require(same(project,loaded['project']),'Runtime project differs from actual native source revision')
    if z_translation_m is not None:_require(z_translation_m==loaded['projection']['z_translation_m'],'Repair must preserve source display alignment')
    root=_contained(_scope(ledger,authority_ref),destination,exists=False)
    _require(not root.exists(),'Repair attempt is immutable; fresh destination required')
    if ready['status']!='ready_for_geometry_preparation':return ready
    _require(artifact_id!=row['geometry_artifact_id'],'Distinct candidate artifact required')
    root.mkdir(parents=True);target=root/'geometry';target.mkdir()
    candidate=deepcopy(loaded['candidate']);old=loaded['master'];master=physical_design.copy_master(old,loaded['root'],target)
    candidate['masters'][master['id']]=master;gds=target/master['gds_path'];original=deepcopy(master['manifest'])
    key,operator=OPERATIONS[operation]
    extra={'control_assessment':loaded['control_assessment']} if operation in CONTROLLED_OPERATIONS else {}
    if operation=='selector_complement':extra['control']=diagnostic_control
    else:extra['conductor_open']=conductor_open
    scene,manifest=operator(master['scene'],master['manifest'],gds,pdk_source=pdk_source,
        source_observation=loaded['observed'],prior_assessment=loaded['assessment'],process_assessment=loaded['rule'],**extra)
    _require(all(same(manifest.get(k),v) for k,v in original.items()),'Repair changed prior manifest/source identity')
    result=ready|dict(schema='metahz.phase-repair-preparation/1',status='blocked_geometry',candidate_artifact_id=artifact_id,
        conductor_open=conductor_open or diagnostic_control is not None,geometry_root=str(target),prepared_extraction=None,prepared_process_rules=None,
        repair=deepcopy(manifest[key]),native_execution='not_dispatched')
    yaml_io.write_yaml(root/'source-registration.yaml',row);yaml_io.write_yaml(root/'preparation.yaml',result,max_bytes=LIMIT)
    if not manifest[key]['source_geometry_modified']:return result
    manifest['variant']+='_'+operation+('_negative' if result['conductor_open'] else '_positive')+'_v1'
    manifest['generator_revision']={'return_join':returns.VERSION,'input_bus':inputs.VERSION,'output_bus':outputs.VERSION,
        'selector_input_pair':selectors.VERSION,'selector_output_pair':selectors.OUTPUT_VERSION,'selector_stem':stem.VERSION,
        'selector_complement':complement.VERSION}[operation]
    master.update(scene=scene,manifest=manifest)
    (target/'project.json').write_bytes(json.dumps(loaded['project'],indent=2).encode())
    (target/'process-geometry.json').write_bytes(json.dumps(candidate,indent=2).encode())
    yaml_io.write_yaml(gds.parent/'phase-cell-scene.yaml',scene,max_bytes=LIMIT,overwrite=True)
    yaml_io.write_yaml(gds.parent/'phase-cell-manifest.yaml',manifest,max_bytes=LIMIT,overwrite=True)
    projection=physical_design.geometry_projection(candidate,artifact_id=artifact_id,z_translation_m=loaded['projection']['z_translation_m'])
    audit=process_routing.audit_candidate(candidate,artifact_id=artifact_id);projection['routing_audit_summary']=audit['summary']
    sources=whitebox_sources.build_sources(loaded['project'],pdk_source=pdk_source,component_ids=['pc_ch_00'],
        layout_projection=projection,recipe_variant='process_common_substrate')
    whitebox_sources.validate_source_agreement(loaded['project'],sources,pdk_source=pdk_source)
    from metaclaw_core.rfdesign.whitebox import compile_whitebox
    whitebox=compile_whitebox(loaded['project'],**sources,layout_projection=projection)
    circuit=whitebox['components'][0]['circuit_text']
    original_circuit=(loaded['root']/'pc_ch_00.sp').read_text()
    _require(circuit==original_circuit,'Repair changed intended circuit')
    (target/'pc_ch_00.sp').write_bytes(circuit.encode('ascii'));projection['whitebox']=whitebox
    (target/'geometry-projection.json').write_bytes(json.dumps(projection,separators=(',',':')).encode())
    (target/'routing-audit.json').write_bytes(json.dumps(audit,separators=(',',':')).encode())
    yaml_io.write_yaml(target/'whitebox.yaml',whitebox,max_bytes=LIMIT)
    request=extraction_request.prepare(master['gds_path'],'pc_ch_00.sp',input_root=target,top_cell=scene['source']['top_cell'],
        profile=loaded['profile'],destination=root/'native-prepared',context=loaded['request']['context'],
        source_binding=loaded['request']['source_binding'],geometry_artifact_id=artifact_id,component_id='pc_ch_00',required_families=['rfnmos','rhigh'])
    extraction_backend.prepare(request,root/'native-prepared',profile=loaded['profile'])
    process_rule_check.prepare(gds,root/'rules-prepared',top_cell=scene['source']['top_cell'],profile=loaded['profile'],rule_set='main_core',
        source_binding=dict(loaded['request']['source_binding'],artifact_id=artifact_id,component_id='pc_ch_00'),scope='ch_00')
    result.update(status='prepared_unverified',prepared_extraction=str(root/'native-prepared'),prepared_process_rules=str(root/'rules-prepared'))
    yaml_io.write_yaml(root/'preparation.yaml',result,max_bytes=LIMIT,overwrite=True)
    return result
