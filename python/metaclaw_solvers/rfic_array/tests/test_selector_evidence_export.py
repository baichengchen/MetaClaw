"""Synthetic file/graph boundary regressions; never native execution evidence."""
from copy import deepcopy
from pathlib import Path
import shutil
import pytest
from metaclaw_core import rfdesign,yaml_io
from metaclaw_core.rfdesign import process_evidence,process_geometry,delivery,extraction_evidence
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_process_selector_evidence import supplied_selector
from metaclaw_solvers.rfic_array import process_evidence_export as export
from metaclaw_solvers.rfic_array.tests.test_driver_evidence_export import fixture as driver_fixture,write


def sample(sel=False,control=False):
    request,observation=supplied_selector(sel);spec=process_evidence.ROUTED_OBSERVATIONS[observation['schema']]
    stage=export._SELECTOR_EXPORTS[spec['producer']];a=observation['assessment'];m=a['original_conductor_support']
    positive=control is None if sel else control is False
    a[stage['control']]=control;request['context'][stage['control']]=control
    if not positive:
        extra='saved.c0.n3';observation['saved_inventory']['nets'].append(dict(id=extra,name='SYNTHETIC_SPLIT',circuit_id='saved.c0'))
        m['net_map']['old.endpoint_b']=extra;m['diagnostics']=[];m['full_polygons_and_partition_preserved']=True
        m['polygon_support'][-1]['support']['net_ids']=[extra]
        a['accepted_declared_union']=[];a['endpoint_relation']='DISTINCT_SAVED_NATIVE_NETS'
    prior=[]
    for group in a['primitive_correspondence']['groups']:
        for old in group['source_devices']:
            current=next(d for d in observation['saved_inventory']['devices'] if d['id']==group['parent_devices'][0]['device_id'])
            d=deepcopy(current);d['id']=old['device_id']
            for t in d['terminals']:t['net_id']=t['net_id'].replace('saved.c0.n','old.n')
            prior.append(d)
    original=dict(request_binding=deepcopy(request['context']['baseline_request_binding']),saved_inventory={'devices':prior},native_regions=[])
    for row in m['polygon_support']:
        original['native_regions'].append(dict(net_id=row['source_native_net'],native_layer_symbol=row['symbol'],polygons=[deepcopy(row['parent_polygon'])]))
    nets=['old.n0','old.endpoint_b'];current=[m['net_map'][n] for n in nets]
    base=deepcopy(m['polygon_support'][0]['support'])
    def support(net,symbol='metal2_con'):
        s=deepcopy(base);s['net_ids']=[net];s['native_layer_symbol']=symbol
        # The native producer queries _poly(shape, .001) and retains that exact
        # canonical ring. Original-region hulls above intentionally stay in
        # their recorded order; they are not installed-wire query records.
        s['polygon_dbu']={'outer_dbu':[[0,0],[0,10],[10,10],[10,0]],'holes_dbu':[]}
        return s
    if sel:
        rows=[('sel_access_metal1','metal1_con',current[1]),('sel_access_metal2','metal2_con',current[0] if control=='missing_via1' else current[1]),
              ('sel_wire_0','metal2_con',current[0])]
        if control=='wire_gap':rows.append(('sel_wire_1','metal2_con',current[1]))
        a['access_and_wire_support']=[dict(shape_id=i,symbol=s,support=support(n,s)) for i,s,n in rows]
        supports=[(r['shape_id'],r['support']) for r in a['access_and_wire_support']]
    else:
        a['wire_support']=[support(current[0])]+([] if positive else [support(current[1])])
        supports=[('sel_n_wire_'+str(i),s) for i,s in enumerate(a['wire_support'])]
    shapes=[dict(id=i,layer_id='gds:8:0' if s['native_layer_symbol']=='metal1_con' else 'gds:10:0',
        outer_um=[[round(v*.001,12) for v in p] for p in s['polygon_dbu']['outer_dbu']],holes_um=[]) for i,s in supports]
    if sel and control!='missing_via1':shapes.insert(1,dict(deepcopy(shapes[0]),id='sel_access_via1',layer_id='gds:19:0'))
    source=dict(schema=spec['producer'],version=stage['version'],status=stage['status'],baseline_request_binding=original['request_binding'],
        endpoints=[dict(id='control_driver_ch_00.'+('SEL' if sel else 'SEL_N')+'.X',native_net_id=nets[0]),
            dict(id='pc_ch_00.'+('SEL' if sel else 'SEL_N'),native_net_id=nets[1])],
        plan=dict(status='proposed',expected_old_net_union=nets if positive else [],installed=shapes),
        rules={'lower':{'masks':{'via1_drw':'gds:19:0','metal1_drw':'gds:8:0'}},'upper':{'source_masks':{'metal2_drw':'gds:10:0'}}} if sel else {'source_masks':{'metal2_drw':'gds:10:0'}})
    source[stage['control']]=control
    return request,observation,source,stage,original


@pytest.mark.parametrize('sel,control',[(False,False),(False,True),(True,None),(True,'missing_via1'),(True,'wire_gap')])
def test_positive_and_independent_controls_use_exact_original_graph_and_source_polygons(sel,control):
    q,o,s,stage,original=sample(sel,control);before=deepcopy((o,s,original))
    export._selector_case(o['assessment'],o,s,stage,control,original)
    assert (o,s,original)==before
    assert o['raw_saved_replay']['inventory_relation']=='NOT_ESTABLISHED'


@pytest.mark.parametrize('sel',[False,True])
@pytest.mark.parametrize('ordering',['reversed','cyclic','closed'])
def test_equivalent_source_ring_order_keeps_exact_canonical_query(sel,ordering):
    _,observation,source,stage,original=sample(sel,None if sel else False)
    shape=source['plan']['installed'][0];ring=shape['outer_um']
    if ordering=='reversed':shape['outer_um']=list(reversed(ring))
    elif ordering=='cyclic':shape['outer_um']=ring[2:]+ring[:2]
    else:shape['outer_um']=ring+[ring[0]]
    before=deepcopy((observation,source,original))
    export._selector_case(observation['assessment'],observation,source,stage,None if sel else False,original)
    assert (observation,source,original)==before


@pytest.mark.parametrize('sel',[False,True])
@pytest.mark.parametrize('mutation',[None,'missing_hole','moved_hole','one_dbu','permuted_vertices','noncanonical_query'])
def test_full_source_query_preserves_hole_and_rejects_true_geometry_changes(sel,mutation):
    _,observation,source,stage,original=sample(sel,None if sel else False)
    assessment=observation['assessment'];shape=source['plan']['installed'][0]
    support=assessment['access_and_wire_support'][0]['support'] if sel else assessment['wire_support'][0]
    # Explicit synthetic integer polygon with a finite hole. No database query
    # or native physical claim is made by this file-consistency regression.
    support['polygon_dbu']['holes_dbu']=[[[2,2],[2,8],[8,8],[8,2]]]
    shape['holes_um']=[[[.002,.002],[.002,.008],[.008,.008],[.008,.002]]]
    if mutation=='missing_hole':shape['holes_um']=[]
    elif mutation=='moved_hole':shape['holes_um'][0][0][0]+=.001
    elif mutation=='one_dbu':shape['outer_um'][0][0]+=.001
    elif mutation=='permuted_vertices':shape['outer_um'][1],shape['outer_um'][2]=shape['outer_um'][2],shape['outer_um'][1]
    elif mutation=='noncanonical_query':support['polygon_dbu']['outer_dbu'].reverse()
    before=deepcopy((observation,source,original))
    if mutation is None:
        export._selector_case(assessment,observation,source,stage,None if sel else False,original)
    else:
        with pytest.raises(ValueError,match='finite source polygon support differs'):
            export._selector_case(assessment,observation,source,stage,None if sel else False,original)
    assert (observation,source,original)==before


@pytest.mark.parametrize('sel,control',[(False,False),(False,True),(True,None),(True,'missing_via1'),(True,'wire_gap')])
@pytest.mark.parametrize('mutation',['source_endpoint','source_plan','source_polygon','primitive','missing_old_polygon','body','false_relation'])
def test_recorded_pass_cannot_hide_changed_source_or_control(sel,control,mutation):
    q,o,s,stage,original=sample(sel,control);a=o['assessment']
    if mutation=='source_endpoint':s['endpoints'][1]['native_net_id']='other'
    if mutation=='source_plan':s['plan']['expected_old_net_union']=['other','nets']
    if mutation=='source_polygon':s['plan']['installed'][0]['outer_um'][0][0]+=.001
    if mutation=='primitive':original['saved_inventory']['devices'][0]['parameters'][0]['value']+=.001
    if mutation=='missing_old_polygon':original['native_regions'][0]['polygons']=[]
    if mutation=='body':a['primitive_correspondence']['groups'][0]['source_devices'][0]['body_native_net']='old.n0'
    if mutation=='false_relation':a['endpoint_relation']='NOT_ESTABLISHED'
    with pytest.raises(ValueError):export._selector_case(a,o,s,stage,control,original)


def selector_files(tmp_path,monkeypatch,sel=False):
    # Start from the existing complete synthetic native/raw file adapter fixture.
    bundle,args,cases=driver_fixture(tmp_path,monkeypatch)
    projection=deepcopy(bundle['process_geometry_artifacts']['synthetic_parent_with_routes']);project=bundle['project']
    projection['artifact_id']='synthetic_selector';projection['source_revision_id']=project['revision']['design_revision_id']
    producer='metahz.rfic-driver-selector-'+('access-route' if sel else 'route')+'/1'
    stage=export._SELECTOR_EXPORTS[producer]
    projection['compound']['source_parent'].update(schema=producer,version=stage['version'],artifact_id=projection['artifact_id'])
    binding=process_geometry.make_binding(project,projection['artifact_id'],['ch_00'],compound=projection['compound'])
    outcome=rfdesign.apply_transaction(project,dict(expected_revision_id=project['revision']['design_revision_id'],idempotency_key='selector-inspection',operations=[dict(op='bind_process_geometry',binding=binding)]))
    assert outcome['status']=='applied'
    bundle=delivery.export_bundle(outcome['project'],process_geometry_artifacts={**bundle['process_geometry_artifacts'],projection['artifact_id']:projection})
    baseline=tmp_path/'baseline';baseline.mkdir();prior_readback=tmp_path/'prior-readback';prior_readback.mkdir()
    baseline_native=tmp_path/'baseline-native';shutil.copytree(cases[2][1],baseline_native)
    done=[];controls=[]
    for index,name in enumerate(stage['names']):
        src,native,q,_=cases[index];control=stage['values'][index];_,local,source,_,original=sample(sel,control)
        q=deepcopy(q);q['geometry_artifact_id']=projection['artifact_id'] if index==0 else 'synthetic_selector_'+name
        q['source_binding']=process_evidence._source(delivery.source_at_revision(bundle['project'],projection['source_revision_id']))
        q['source_revision_id']=q['source_binding']['design_revision_id'];q['context']=sample(sel,control)[0]['context']
        q['context']['baseline_request_binding']['source_revision_id']=q['source_revision_id']
        local['request_binding']={k:q[k] for k in local['request_binding']};local['source_root']=str(src);local['source_database']=str(native/'native/result.l2n')
        local['saved_inventory']['database_id']=q['attempt_id']+'.saved_readback'
        for region in local['native_regions']:region['database_id']=local['saved_inventory']['database_id']
        original['request_binding']=deepcopy(q['context']['baseline_request_binding']);write(prior_readback/'positive-native-observation.json',original)
        source.update(artifact_id=q['geometry_artifact_id'],source_binding=q['source_binding'],top_cell=q['top_cell'],dbu_um=.001,
            baseline_request_binding=original['request_binding'],source_root=str(baseline),source_readback=str(prior_readback),source_cases=[],source_rule_result='SYNTHETIC',source_occurrences=[],phase_terminal_ids=[],intended_net='SEL_N',bounds_um=[0,0,1,1])
        if sel:source.update(phase_pins=[],operation_kind='sel_pin1_access')
        (src/'project.json').write_text('{}',encoding='utf-8');(baseline/'project.json').write_text('{}',encoding='utf-8')
        (baseline/'intended-parent.cir').write_bytes((src/'intended-parent.cir').read_bytes())
        record=yaml_io.read_yaml(native/'result.yaml');execution=yaml_io.read_yaml(native/'execution.yaml')
        for key in extraction_evidence.BINDING_FIELDS:record[key]=deepcopy(q[key]);execution[key]=deepcopy(q[key])
        record['nets']=deepcopy(local['saved_inventory']['nets'])
        execution.update(process_release='owned context closed',process_tree=dict(scope='windows_job_including_descendants',active_processes=0,terminated_by_limit=0,root_exit_code=0))
        write(native/'request.yaml',q);write(native/'result.yaml',record);write(native/'execution.yaml',execution)
        plan=yaml_io.read_yaml(native/'extraction-plan.yaml');plan['request']=q;write(native/'extraction-plan.yaml',plan)
        write(src/stage['record'],source);write(args['readback_root']/(name+'-native-observation.json'),local)
        summary=deepcopy(local['assessment'])
        if index==0:
            rules=deepcopy(export.process_rule_check.collect({}));rules['source_binding']=dict(q['source_binding'],artifact_id=q['geometry_artifact_id'],component_id='ch_00')
            monkeypatch.setattr(export.process_rule_check,'collect',lambda p:deepcopy(rules));summary['selected_process_result']=rules
        else:controls.append(dict(geometry_artifact_id=q['geometry_artifact_id'],component_id='ch_00',relationship='negative_control',reference=name+'-summary.yaml',included=False))
        write(args['readback_root']/(name+'-summary.yaml'),summary);done.append(dict(name=name,request_binding=local['request_binding'],assessment=summary))
    receipt=yaml_io.read_yaml(args['readback_root']/'batch-receipt.yaml');receipt.update(operation=stage['operation'],completed_cases=done)
    # A distinct retained synthetic original imported job; no database query.
    original=yaml_io.read_yaml(prior_readback/'positive-native-observation.json')
    baseline_q=yaml_io.read_yaml(baseline_native/'request.yaml')
    baseline_q.update(original['request_binding']);baseline_q['source_binding']=deepcopy(q['source_binding'])
    for kind,filename in [('layout','parent.gds'),('intended','intended-parent.cir')]:
        (baseline/filename).write_bytes((baseline_native/baseline_q['inputs'][kind]['path']).read_bytes())
        baseline_q['inputs'][kind]['source_path']=str(baseline/filename)
    baseline_record=yaml_io.read_yaml(baseline_native/'result.yaml');baseline_execution=yaml_io.read_yaml(baseline_native/'execution.yaml')
    for key in extraction_evidence.BINDING_FIELDS:
        baseline_record[key]=deepcopy(baseline_q[key]);baseline_execution[key]=deepcopy(baseline_q[key])
    baseline_execution.update(process_release='owned context closed',process_tree=dict(scope='windows_job_including_descendants',active_processes=0,terminated_by_limit=0,root_exit_code=0))
    write(baseline_native/'request.yaml',baseline_q);write(baseline_native/'result.yaml',baseline_record);write(baseline_native/'execution.yaml',baseline_execution)
    baseline_plan=yaml_io.read_yaml(baseline_native/'extraction-plan.yaml');baseline_plan['request']=baseline_q;write(baseline_native/'extraction-plan.yaml',baseline_plan)
    original.update(source_root=str(baseline),source_database=str(baseline_native/'native/result.l2n'),normalized_diagnostics=deepcopy(baseline_record['diagnostics']))
    write(prior_readback/'positive-native-observation.json',original)
    write(args['readback_root']/'batch-receipt.yaml',receipt);write(args['readback_root']/'summary.yaml',dict(cases=done,physical_qualified=False,rf_qualified=False,parent_adopted=False))
    write(args['readback_root']/'geometry-projection.json',projection);write(args['readback_root']/'geometry-binding.json',binding)
    args['controls']=controls
    return bundle,args,cases


@pytest.mark.parametrize('sel',[False,True])
def test_selector_author_preserves_prior_geometry_and_same_readback_bindings(tmp_path,monkeypatch,sel):
    bundle,args,_=selector_files(tmp_path,monkeypatch,sel);before=deepcopy(bundle)
    result=export.attach_driver_selector(bundle,**args)
    assert bundle==before and result['process_geometry_artifacts']==bundle['process_geometry_artifacts']
    assert result['process_geometry_evidence']['synthetic_selector']['verification']==process_evidence.VERIFICATION


@pytest.mark.parametrize('mutation',['receipt','duplicate','control_ref','source','projection','stopped','midread'])
@pytest.mark.parametrize('sel',[False,True])
def test_selector_file_author_rejects_changed_or_unowned_evidence(tmp_path,monkeypatch,mutation,sel):
    bundle,args,cases=selector_files(tmp_path,monkeypatch,sel);readback=args['readback_root']
    if mutation=='receipt':write(readback/'batch-receipt.yaml',dict(yaml_io.read_yaml(readback/'batch-receipt.yaml'),operation='inspect'))
    if mutation=='duplicate':
        path=cases[1][1]/'request.yaml';q=yaml_io.read_yaml(path);q['nonce']=yaml_io.read_yaml(cases[0][1]/'request.yaml')['nonce'];write(path,q)
    if mutation=='control_ref':args['controls'][0]['geometry_artifact_id']='wrong'
    if mutation=='source':(cases[1][0]/'intended-parent.cir').write_bytes(b'changed')
    if mutation=='projection':write(readback/'geometry-binding.json',dict(yaml_io.read_yaml(readback/'geometry-binding.json'),artifact_id='wrong'))
    if mutation=='stopped':
        path=cases[1][1]/'execution.yaml';r=yaml_io.read_yaml(path);r['process_tree']['active_processes']=1;write(path,r)
    if mutation=='midread':
        collect=export.process_rule_check.collect
        def changed(plan):
            result=collect(plan);path=cases[0][1]/'native/result.l2n';b=path.read_bytes();path.write_bytes(b'X'+b[1:]);return result
        monkeypatch.setattr(export.process_rule_check,'collect',changed)
    with pytest.raises(ValueError):export.attach_driver_selector(bundle,**args)


@pytest.mark.parametrize('sel',[False,True])
@pytest.mark.parametrize('mutation',['failed','timed_out','not_evaluated','exit1','exitfalse','incomplete','comparison','rules','reduction'])
def test_offline_positive_cannot_override_failed_or_incomplete_native_envelope(tmp_path,monkeypatch,sel,mutation):
    bundle,args,_=selector_files(tmp_path,monkeypatch,sel)
    result=export.attach_driver_selector(bundle,**args)
    row=result['process_geometry_evidence']['synthetic_selector']['components'][0]['extractions'][0]
    assert row['local_observation']['assessment']['expected_topology_observed'] is True
    record=row['record'];assert len(record['devices'])==56
    if mutation in ('failed','timed_out','not_evaluated'):record['execution']['status']=mutation
    elif mutation=='exit1':record['execution']['exit_code']=1
    elif mutation=='exitfalse':record['execution']['exit_code']=False
    elif mutation=='incomplete':record['recognition']['status']='incomplete'
    elif mutation=='comparison':record['comparison']={'status':'not_evaluated'}
    elif mutation=='rules':record['process_rules']={'status':'not_evaluated'}
    else:record['reduction_map']=[{'unqualified':'synthetic'}]
    assert has_errors(delivery.reopen_bundle(result)['issues'])
