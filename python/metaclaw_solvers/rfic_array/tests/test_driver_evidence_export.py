"""Synthetic file-consistency adapter tests; no engine, PDK or native database."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import rfdesign,yaml_io
from metaclaw_core.rfdesign import process_evidence,extraction_evidence,delivery
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_process_compound import supplied_history
from metaclaw_core.rfdesign.tests.test_process_driver_evidence import supplied_driver,supplied_raw_driver_devices
from metaclaw_core.rfdesign.tests.test_process_evidence import supplied as rule_fixture
from metaclaw_solvers.rfic_array import process_evidence_export as export
from metaclaw_solvers.rfic_array.tests.test_extraction_native_integration import supplied_case,normalized


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix=='.json':path.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
    else:yaml_io.write_yaml(path,value,overwrite=True)


def fixture(tmp_path,monkeypatch):
    bundle=supplied_history();projection=bundle['process_geometry_artifacts']['synthetic_parent_with_routes']
    binding=bundle['project']['process_geometry_binding'];source_binding=process_evidence._source(delivery.source_at_revision(bundle['project'],projection['source_revision_id']))
    readback=tmp_path/'readback';readback.mkdir();controls=[];done=[];cases=[]
    template=normalized(supplied_case())
    rules=deepcopy(rule_fixture()['process_geometry_evidence']['test_geometry']['components'][0]['process_rules'][0])
    rules['source_binding']=dict(source_binding,artifact_id=projection['artifact_id'],component_id='ch_00')
    for index,name in enumerate(('positive','missing_via1_sel','missing_via1_sel_n')):
        source=tmp_path/('source_'+name);source.mkdir();native=tmp_path/('native_'+name);native.mkdir()
        (native/'native').mkdir();(native/'native/result.l2n').write_bytes(b'SYNTHETIC NOT A NATIVE DATABASE')
        q,local=supplied_driver();q['source_binding']=deepcopy(source_binding);q['source_revision_id']=source_binding['design_revision_id']
        for key in ('request_id','attempt_id','nonce'):q[key]+='_'+name
        q['geometry_artifact_id']=projection['artifact_id'] if index==0 else 'synthetic_'+name
        q['context']['baseline_request_binding']['source_revision_id']=q['source_revision_id']
        q['context']['omit_via1']=None if index==0 else index-1
        q['native_policy']=deepcopy(template['mode_observation']['requested']);q['required_claims']=[]
        q['inputs']={}
        for kind,filename in (('layout','parent.gds'),('intended','intended-parent.cir')):
            (source/filename).write_bytes(b'SYNTHETIC INPUT '+kind.encode());(native/filename).write_bytes((source/filename).read_bytes())
            q['inputs'][kind]=dict(path=filename,source_path=str(source/filename),size_bytes=(native/filename).stat().st_size)
        local['request_binding']={key:q[key] for key in local['request_binding']}
        local['source_root']=str(source);local['source_database']=str(native/'native/result.l2n')
        local['saved_inventory']['database_id']=q['attempt_id']+'.saved_readback'
        for region in local['native_regions']:region['database_id']=local['saved_inventory']['database_id']
        a=local['assessment'];a['omit_via1']=q['context']['omit_via1']
        if index:
            landing=a['landings'][index-1];landing.update(missing_via1=True,relation='DISTINCT_SAVED_NATIVE_NETS')
            landing['upper_support']['net_ids']=['saved.c0.n2']
            controls.append(dict(geometry_artifact_id=q['geometry_artifact_id'],component_id='ch_00',relationship='negative_control',reference=name+'-native-observation.json',included=False))
        record=deepcopy(template)
        for key in extraction_evidence.BINDING_FIELDS:record[key]=deepcopy(q[key])
        record['devices']=supplied_raw_driver_devices(local['saved_inventory']);record['nets']=deepcopy(local['saved_inventory']['nets']);record['circuits']=deepcopy(local['saved_inventory']['circuits'])
        record['regions']=[];record['layer_registry']=[];record['terminal_observations']=[]
        for d in record['devices']:
            d['raw_locator']['circuit_id']='saved.c0'
            for p in d['parameters']:p['unit_authority']='SYNTHETIC ONLY'
            for t in d['terminals']:
                record['terminal_observations'].append(dict(id=d['id']+'.'+t['role'],device_id=d['id'],terminal_role=t['role'],net_id=t['net_id'],circuit_id='saved.c0',occurrence_path=q['top_cell'],coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001,query_status='EMPTY_NATIVE_QUERY',region_ids=[],physical_open_inferred=False,retrieval_method='LayoutToNetlist.shapes_of_terminal',additional_transform='IDENTITY'))
        record['observation_scope']['parent_obligations']=deepcopy(q['context']['parent_obligations'])
        record['geometry_interpretation']['associations']=[dict(status='UNAVAILABLE',policy_revision='rfic-region-policy-20261003-v1',scope='supplied_observations_only',physical_qualified=False,rf_qualified=False,physical_open_inferred=False,terminal_id=t['id'],candidates=[],witnesses=[],reasons=['EMPTY_NATIVE_QUERY']) for t in sorted(record['terminal_observations'],key=lambda t:t['id'])]
        record['diagnostics']=[dict(code='SYNTHETIC_ONLY')];local['normalized_diagnostics']=deepcopy(record['diagnostics'])
        record['raw_artifacts']=[dict(path='native/result.l2n',role='native_raw_output',media_type='application/octet-stream'),dict(path='execution.yaml',role='execution_receipt',media_type='application/yaml')]
        write(native/'execution.yaml',dict(**{key:deepcopy(q[key]) for key in extraction_evidence.BINDING_FIELDS},producer='SYNTHETIC_ADAPTER_TEST',status='COLLECTED',exit_code=0))
        write(native/'request.yaml',q);write(native/'extraction-plan.yaml',dict(request=q,profile={'profile_id':q['profile_id']}));write(native/'result.yaml',record)
        write(source/'output-access.yaml',dict(schema='metahz.rfic-driver-output-access/1',version='ihp-driver-output-via1-20261004-v1',status='generated_driver_output_access',artifact_id=q['geometry_artifact_id'],source_binding=source_binding,omit_via1=q['context']['omit_via1'],baseline_request_binding=q['context']['baseline_request_binding'],top_cell=q['top_cell'],dbu_um=.001))
        write(readback/(name+'-native-observation.json'),local)
        local_summary=deepcopy(a)
        if index==0:local_summary['selected_process_result']=rules
        write(readback/(name+'-summary.yaml'),local_summary)
        done.append(dict(name=name,request_binding=local['request_binding'],**{k:a[k] for k in ('device_count','expected_topology_observed','all_original_native_partitions_preserved','landings','diagnostics')}))
        cases.append((source,native,q,local))
    write(readback/'batch-receipt.yaml',dict(schema='metahz.rfic-driver-output-batch/1',operation='inspect',status='COMPLETED',completed_cases=done,error=None,input_witness=dict(captured_bytes=100,file_count=10,tree_count=3,maximum_bytes=1000),physical_qualified=False,rf_qualified=False,parent_adopted=False))
    write(readback/'summary.yaml',dict(cases=done,physical_qualified=False,rf_qualified=False,parent_adopted=False))
    write(readback/'geometry-projection.json',projection);write(readback/'geometry-binding.json',binding)
    rule_root=tmp_path/'rule';rule_root.mkdir()
    for name in ('input.gds','technology.json','versions.txt','execution.yaml','native.log','result.lyrdb','version-probe/execution.yaml','version-probe/stdout.log'):
        path=rule_root/name;path.parent.mkdir(exist_ok=True);path.write_bytes(b'SYNTHETIC RULE INPUT')
    plan=dict(job_dir=str(rule_root),source_layout=str(cases[0][0]/'parent.gds'),source_technology=str(rule_root/'technology.json'),source_versions=str(rule_root/'versions.txt'),rule_set='main_core',top_cell=cases[0][2]['top_cell'],profile={'profile_id':cases[0][2]['profile_id']},deck_files=[])
    write(rule_root/'process-rule-plan.yaml',plan)
    # Only engine/GDS and vendor-deck reinspection are stubbed. Actual portable
    # history, observation predicates, raw members and receipts are validated.
    def staged(q,root):assert yaml_io.read_yaml(Path(root)/'request.yaml')==q
    monkeypatch.setattr(export.extraction_request,'validate_staged',staged)
    monkeypatch.setattr(export._DriverExportInputs,'profile',lambda self,p:None)
    monkeypatch.setattr(export.process_rule_check,'collect',lambda p:deepcopy(rules))
    return bundle,dict(geometry_root=cases[0][0],extraction_job=cases[0][1],readback_root=readback,rule_plan_path=rule_root/'process-rule-plan.yaml',controls=controls),cases


def test_three_case_file_adapter_preserves_full_history_and_unqualified_evidence(tmp_path,monkeypatch):
    bundle,args,_=fixture(tmp_path,monkeypatch);before=deepcopy(bundle)
    result=export.attach_driver_output(bundle,**args)
    assert bundle==before and result['process_geometry_artifacts']==bundle['process_geometry_artifacts']
    assert result['evaluations']==bundle['evaluations']
    entry=result['process_geometry_evidence']['synthetic_parent_with_routes']
    assert len(entry['components'][0]['extractions'][0]['record']['devices'])==56
    assert entry['verification']==process_evidence.VERIFICATION and entry['controls']==args['controls']
    assert not has_errors(rfdesign.reopen_bundle(json.dumps(result))['issues'])


@pytest.mark.parametrize('change',[
    lambda args,cases:write(args['readback_root']/'batch-receipt.yaml',dict(yaml_io.read_yaml(args['readback_root']/'batch-receipt.yaml'),status='FAILED')),
    lambda args,cases:write(args['readback_root']/'missing_via1_sel-summary.yaml',dict(yaml_io.read_yaml(args['readback_root']/'missing_via1_sel-summary.yaml'),expected_topology_observed=False)),
    lambda args,cases:args['controls'][1].update(geometry_artifact_id=args['controls'][0]['geometry_artifact_id']),
    lambda args,cases:write(cases[2][1]/'request.yaml',dict(cases[2][2],nonce=cases[1][2]['nonce'])),
    lambda args,cases:(cases[1][1]/'execution.yaml').unlink(),
    lambda args,cases:write(args['readback_root']/'geometry-binding.json',dict(yaml_io.read_yaml(args['readback_root']/'geometry-binding.json'),artifact_id='foreign')),
])
def test_missing_control_changed_attempt_failed_receipt_and_wrong_geometry_reject(tmp_path,monkeypatch,change):
    bundle,args,cases=fixture(tmp_path,monkeypatch);change(args,cases)
    with pytest.raises((ValueError,FileNotFoundError)):export.attach_driver_output(bundle,**args)


def test_same_size_consumed_file_change_during_collection_rejects(tmp_path,monkeypatch):
    bundle,args,_=fixture(tmp_path,monkeypatch);original=export.process_rule_check.collect
    def changed(plan):
        value=original(plan);path=args['extraction_job']/'native/result.l2n';data=path.read_bytes();path.write_bytes(b'X'+data[1:]);return value
    monkeypatch.setattr(export.process_rule_check,'collect',changed)
    with pytest.raises(ValueError,match='input changed'):export.attach_driver_output(bundle,**args)


def test_existing_native_process_controller_and_circuit_attachments_are_preserved(tmp_path,monkeypatch):
    from metaclaw_core.rfdesign.tests.test_circuit_diagnostic import supplied as circuit_fixture
    from metaclaw_core.rfdesign.tests.test_controller_layout import supplied as controller_fixture
    bundle,args,_=fixture(tmp_path,monkeypatch);old=bundle['process_geometry_artifacts']['synthetic_parent_unrouted']
    source=delivery.source_at_revision(bundle['project'],old['source_revision_id'])
    _,diagnostic=circuit_fixture(source);_,controller=controller_fixture()
    rule=deepcopy(rule_fixture()['process_geometry_evidence']['test_geometry']['components'][0]['process_rules'][0])
    rule['source_binding']=dict(process_evidence._source(source),artifact_id=old['artifact_id'],component_id='pc_ch_00')
    evidence=process_evidence.make_entry(source,old,components=[dict(component_id='pc_ch_00',extractions=[],process_rules=[rule])])
    bundle=delivery.export_bundle(bundle['project'],process_geometry_artifacts=bundle['process_geometry_artifacts'],
        process_geometry_evidence={old['artifact_id']:evidence},controller_layout_artifacts={controller['artifact_id']:controller},
        circuit_diagnostics={diagnostic['id']:diagnostic})
    result=export.attach_driver_output(bundle,**args)
    for key in ('process_geometry_artifacts','controller_layout_artifacts','circuit_diagnostics'):
        assert result[key]==bundle[key]
    assert result['process_geometry_evidence'][old['artifact_id']]==evidence
    assert not has_errors(delivery.reopen_bundle(result)['issues'])
