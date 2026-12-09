"""Synthetic orchestration only: no native execution or scientific fixture."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from metaclaw_solvers.rfic_array import driver_common_return as subject,parent_projection


@pytest.mark.parametrize('mode',['default','project','failed_control','failed_rules','mutated_output'])
def test_projection_is_inside_complete_two_case_and_rule_witness(tmp_path,monkeypatch,mode):
    rows=[];records={};events=[]
    for name,gap in [('positive',False),('wire_gap',True)]:
        source=tmp_path/(name+'-source');source.mkdir();native=tmp_path/(name+'-native');native.mkdir()
        row=dict(name=name,wire_gap=gap,source=str(source),native=str(native),artifact_id='synthetic_'+name);rows.append(row)
        records[str(source)]=dict(artifact_id=row['artifact_id'],wire_gap=gap,source_root='synthetic_original',
            source_cases=[],source_readback='synthetic_readback',source_rule_result='synthetic_rules',top_cell='SYNTHETIC',source_binding={})
        (source/'record.json').write_text(json.dumps(records[str(source)]),encoding='utf-8')
        (native/'request.yaml').write_text(json.dumps({k:name+'_'+k for k in ('request_id','attempt_id','nonce')}),encoding='utf-8')
    rule=tmp_path/'rule.json';rule.write_text('{}',encoding='utf-8')
    inputs=subject.parent._InspectionInputs()
    inputs.native=inputs.tree
    inputs.rules=inputs.add
    ctx=SimpleNamespace(batch=SimpleNamespace(inputs=inputs),check=inputs.current)
    monkeypatch.setattr(subject,'_Context',lambda *a,**kw:ctx)
    monkeypatch.setattr(subject,'_record',lambda p:deepcopy(records[str(p)]))
    monkeypatch.setattr(subject,'_verify',lambda p,*a:deepcopy(records[str(p)]))
    def inspect(native,source,record,context):
        events.append('control' if record['wire_gap'] else 'positive')
        return dict(request_binding={},assessment={'expected_topology_observed':not(mode=='failed_control' and record['wire_gap'])})
    monkeypatch.setattr(subject,'_inspect',inspect)
    def collect(*a,**kw):
        events.append('rules')
        if mode=='failed_rules':raise ValueError('Synthetic rule rejection')
        return {'synthetic_only':True}
    monkeypatch.setattr(subject.parent,'_collect_rule_result',collect)
    def project(record,context,destination,*,source_root):
        assert events==['positive','rules','control']
        assert record==records[rows[0]['source']] and source_root==Path(rows[0]['source'])
        assert context is ctx
        context.check();events.append('projection')
        path=destination/'geometry-projection.json';path.write_text('{}',encoding='utf-8');inputs.add(path)
        if mode=='mutated_output':path.write_text('[]',encoding='utf-8')
    monkeypatch.setattr(parent_projection,'_write_routed_projection',project)
    destination=tmp_path/'readback'
    kwargs=dict(pdk_source=None,destination=destination,selected_rule_result=rule)
    if mode!='default':kwargs['include_projection']=True
    if mode in ('failed_control','failed_rules','mutated_output'):
        with pytest.raises(ValueError):subject.inspect_pair(rows,**kwargs)
        assert not (destination/'summary.yaml').exists()
        assert subject.yaml_io.read_yaml(destination/'batch-receipt.yaml')['status']=='FAILED'
    else:
        result=subject.inspect_pair(rows,**kwargs)
        assert len(result['cases'])==2 and result['physical_qualified'] is False
    assert ('projection' in events)==(mode in ('project','mutated_output'))
    assert len([x for x in events if x=='positive'])==1
