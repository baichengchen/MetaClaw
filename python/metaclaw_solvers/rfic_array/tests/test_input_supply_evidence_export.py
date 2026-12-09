"""Author boundary uses real captured file reads; native geometry seams synthetic."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core.rfdesign import process_evidence as e
from metaclaw_core.rfdesign.tests.test_process_input_supply_evidence import supplied_input_supply
from metaclaw_solvers.rfic_array import driver_input_access as access,process_evidence_export as subject


def author_fixture(tmp_path,monkeypatch,mutate=None):
    q,positive=supplied_input_supply();controls=positive.pop('control_observations');positive.pop('source_queries')
    rows=[];sources={};reports={};done=[];profile={'profile_id':q['profile_id']};calls=[]
    read=tmp_path/'readback';read.mkdir();rule=tmp_path/'process-rule-result.yaml'
    rule_value={'synthetic_selected_scope_only':True};rule.write_text(json.dumps(rule_value))
    for i,name in enumerate(access.NAMES):
        request=deepcopy(q if i==0 else controls[i-1]['request']);record=deepcopy(positive)
        if i:
            c=controls[i-1]['observation'];record['request_binding']=deepcopy(c['request_binding'])
            record['assessment'].update(deepcopy(c['assessment']));record['assessment']['original_conductor_support']['net_map']=deepcopy(c['original_net_map'])
            record['saved_inventory']['database_id']=request['attempt_id']+'.saved_readback'
            record['saved_inventory']['nets']=[dict(id=n,name='SYNTHETIC',circuit_id='saved.c0') for n in c['saved_net_ids']]
            for region in record['native_regions']:region['database_id']=record['saved_inventory']['database_id']
        source=tmp_path/('source_'+name);job=tmp_path/('native_'+name);source.mkdir();job.mkdir();(job/'native').mkdir()
        for path in (source/'parent.gds',source/'intended-parent.cir',job/'native/result.l2n'):path.write_bytes(b'SYNTHETIC ADMISSION SEAM ONLY')
        row=dict(name=name,control=access.CONTROLS[i],source=str(source),native=str(job),artifact_id=request['geometry_artifact_id']);rows.append(row)
        source_record=dict(version=access.REROUTE_VERSION,artifact_id=row['artifact_id'],control=row['control'],source_binding=request['source_binding'],top_cell=request['top_cell'],context=request['context'])
        sources[source]=source_record
        request.update(source_revision_id=request['source_binding']['design_revision_id'],required_families=deepcopy(access.FAMILIES),inputs={'layout':{'source_path':str(source/'parent.gds')},'intended':{'source_path':str(source/'intended-parent.cir')}})
        command=['synthetic-no-executable'];plan=dict(request=request,profile=profile,job_dir=str(job),command=command)
        execution=dict(**{k:request[k] for k in access.database.IDENTITY},command=command,status='COLLECTED',process_release='owned context closed',exit_code=0,
            process_tree=dict(scope='windows_job_including_descendants',active_processes=0,terminated_by_limit=0,root_exit_code=0))
        normalized=dict(execution={'status':'completed','exit_code':0},recognition={'status':'complete'},comparison={'status':'not_requested'},process_rules={'status':'not_requested'},reduction_map=[],devices=record['saved_inventory']['devices'],diagnostics=record['normalized_diagnostics'])
        record.update(source_root=str(source),source_database=str(job/'native/result.l2n'))
        reports[source]=deepcopy(record['assessment'])
        summary=deepcopy(record['assessment'])
        if not i:summary['selected_process_result']=rule_value
        done.append(dict(name=name,request_binding=record['request_binding'],assessment=summary))
        payloads={job/'request.yaml':request,job/'extraction-plan.yaml':plan,job/'result.yaml':normalized,job/'execution.yaml':execution,
            job/'native/raw-extraction.json':dict(observation_scope={'run_mode':'flat'},diagnostics=record['raw_diagnostics'],synthetic_replay=record['raw_saved_replay']),
            read/(name+'-native-observation.json'):record,read/(name+'-summary.yaml'):summary,source/'input-access.yaml':source_record}
        for path,value in payloads.items():path.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
    summary=dict(version=access.REROUTE_VERSION,cases=done,**access._claims(access.REROUTE_VERSION))
    receipt=dict(schema='metahz.rfic-driver-output-batch/1',operation='inspect_driver_input_supply_access',status='COMPLETED',completed_cases=done,error=None,
        input_witness=dict(captured_bytes=200,retained_bytes=100,file_count=10,tree_count=4,maximum_bytes=1000),physical_qualified=False,rf_qualified=False,parent_adopted=False)
    (read/'summary.yaml').write_text(json.dumps(summary));(read/'batch-receipt.yaml').write_text(json.dumps(receipt))
    if mutate:mutate(rows,read)
    w=access.access._Inputs();monkeypatch.setattr(w,'native',lambda p:w.tree(p));monkeypatch.setattr(w,'rules',lambda p:w.add(p))
    ctx=SimpleNamespace(batch=SimpleNamespace(inputs=w),profile=profile,original={'synthetic_parent':True},check=w.current)
    monkeypatch.setattr(access,'_verify',lambda source,ctx,pdk:deepcopy(sources[Path(source)]))
    monkeypatch.setattr(access,'_native_context',lambda source:deepcopy(source['context']))
    monkeypatch.setattr(subject.extraction_request,'validate_staged',lambda *a,**k:None)
    monkeypatch.setattr(subject.extraction_evidence,'inspect_result',lambda *a,**k:{'raw_members':[]})
    monkeypatch.setattr(access.database,'compare',lambda raw,saved:deepcopy(raw['synthetic_replay']))
    def assess(source,*args,**kwargs):
        calls.append(source['artifact_id']);return deepcopy(next(reports[p] for p,s in sources.items() if s['artifact_id']==source['artifact_id']))
    monkeypatch.setattr(access,'assess',assess)
    monkeypatch.setattr(access.parent,'_collect_rule_result',lambda *a,**k:deepcopy(rule_value))
    return ctx,rows,read,rule,calls


def test_current_author_recomputes_all_four_complete_records_before_portable_projection(tmp_path,monkeypatch):
    c,rows,read,rule,calls=author_fixture(tmp_path,monkeypatch)
    result=subject._admit_input_supply_files(c,rows,read,rule,tmp_path/'pdk')
    assert calls==[r['artifact_id'] for r in rows] and len(result['cases'])==4
    assert all('saved_inventory' in r['observation'] and 'native_regions' in r['observation'] for r in result['cases'])


@pytest.mark.parametrize('bad',['schema','missing_schema','extra_field','failed_receipt','bool_exit','foreign_artifact','changed_contact','duplicate_identity','incomplete_matrix'])
def test_author_rejects_record_or_receipt_changes_after_successful_baseline(tmp_path,monkeypatch,bad):
    baseline=tmp_path/'baseline';baseline.mkdir();c,r,b,k,_=author_fixture(baseline,monkeypatch)
    subject._admit_input_supply_files(c,r,b,k,tmp_path/'pdk')
    def mutate(rows,read):
        path=read/'sel_a_via1-native-observation.json'
        if bad=='failed_receipt':path=read/'batch-receipt.yaml'
        elif bad=='bool_exit':path=Path(rows[1]['native'])/'execution.yaml'
        elif bad=='duplicate_identity':path=Path(rows[1]['native'])/'request.yaml'
        elif bad=='incomplete_matrix':path=read/'summary.yaml'
        data=json.loads(path.read_text())
        if bad=='schema':data['schema']='foreign'
        elif bad=='missing_schema':data.pop('schema')
        elif bad=='extra_field':data['trusted']=True
        elif bad=='failed_receipt':data['status']='FAILED'
        elif bad=='bool_exit':data['exit_code']=False
        elif bad=='foreign_artifact':data['request_binding']['geometry_artifact_id']='foreign'
        elif bad=='changed_contact':data['assessment']['landings'][0]['relation']='SAME_SAVED_NATIVE_NET'
        elif bad=='duplicate_identity':data['nonce']=json.loads((Path(rows[0]['native'])/'request.yaml').read_text())['nonce']
        elif bad=='incomplete_matrix':data['cases'].pop()
        path.write_text(json.dumps(data))
    badroot=tmp_path/'bad';badroot.mkdir();c,r,b,k,_=author_fixture(badroot,monkeypatch,mutate)
    with pytest.raises(ValueError):subject._admit_input_supply_files(c,r,b,k,tmp_path/'pdk')
