"""Existing public reader boundary; synthetic IO is not native70 evidence.

The production normalizer and recognition gate execute. An explicit sentinel
stops immediately before saved database opening; no native query is dispatched.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_solvers.rfic_array import phase_driver_parent as subject
from metaclaw_solvers.rfic_array import extraction_results, extraction_profile
from metaclaw_solvers.rfic_array import extraction_reconciliation
from metaclaw_solvers.rfic_array import control_decoder_signals_native as standalone
from metaclaw_solvers.rfic_array import control_decoder_rails_native as rails


class ReachedSavedReadback(Exception):
    pass


def normalized(request):
    # One capacitor is a parser fixture, NOT an asserted70-device population.
    raw={key:deepcopy(request[key]) for key in extraction_results.extraction_backend.IDENTITY_FIELDS}
    raw.update(schema='metahz.rfic-native-device-extraction/1',
        producer=dict(engine='KLayout',version='0.30.5',scope='actual_geometry_derived_native_graph'),
        recognition_status='completed',comparison_status='not_run',process_rule_status='not_run',
        nets=[dict(id='n1',name='PLUS',circuit_id='c0'),dict(id='n2',name='MINUS',circuit_id='c0')],
        regions=[],reduction_map=[],diagnostics=[dict(code='REGION_LOCATORS_UNAVAILABLE')],
        devices=[dict(id='d1',family='cap_cmim',name='parser_fixture',
            terminals=[dict(role='mim_top',net_id='n1'),dict(role='mim_btm',net_id='n2')],
            parameters=[dict(name=k,value=v,unit=u,unit_authority='SYNTHETIC_PARSER_FIXTURE')
                for k,v,u in [('w',6.99,'um'),('l',6.99,'um'),('A',48.8601,'um^2'),('P',27.96,'um'),('m',1,'1')]],
            raw_locator=dict(circuit_id='c0',device_id=1))])
    return extraction_results.normalize(request,raw,profile=dict(families=deepcopy(extraction_profile.FAMILIES)),
        execution=dict(status='completed',exit_code=0,producer='SYNTHETIC_PARSER_FIXTURE'),raw_artifacts=[])


@pytest.fixture
def boundary(tmp_path,monkeypatch):
    source=tmp_path/'source';job=tmp_path/'native';source.mkdir();job.mkdir()
    for name in ('parent.gds','intended-parent.cir'):(source/name).write_bytes(b'synthetic unread boundary')
    binding=dict(project_id='fixture_project',design_id='fixture_design',design_revision_id='fixture_rev',architecture='monolithic_on_die')
    record=dict(artifact_id='fixture_parent70',source_binding=binding,occurrences=[])
    context=subject._decoder_native_context(record)
    request=dict(request_id='fixture_request',attempt_id='fixture_attempt',nonce='fixture_nonce',profile_id='fixture_profile',
        source_revision_id='fixture_rev',source_binding=binding,geometry_artifact_id=record['artifact_id'],component_id='ch_00',
        top_cell=subject.DECODER_TOP,dbu_um=.001,required_families=['cap_cmim'],context=context,
        inputs=dict(layout=dict(source_path=str(source/'parent.gds')),intended=dict(source_path=str(source/'intended-parent.cir'))))
    result=normalized(request);profile=dict(profile_id='fixture_profile');command=['synthetic-owned']
    records={'request.yaml':request,'extraction-plan.yaml':dict(request=request,profile=profile,job_dir=str(job),command=command),
             'execution.yaml':dict(command=command),'result.yaml':result}
    inputs=SimpleNamespace(native=lambda path:None,read=lambda path:deepcopy(records[Path(path).name]))
    ctx=SimpleNamespace(inputs=inputs,check=lambda:None,reader=standalone,profile=profile,access=SimpleNamespace(FAMILIES=['cap_cmim']))
    monkeypatch.setitem(sys.modules,'pya',SimpleNamespace())
    monkeypatch.setattr(subject,'_verify_decoder_parent',lambda *a,**k:(record,ctx))
    monkeypatch.setattr(subject.extraction_request,'validate_staged',lambda *a,**k:None)
    monkeypatch.setattr(rails,'_receipt',lambda *a:None)
    monkeypatch.setattr(subject.extraction_backend,'collect',lambda *a,**k:None)
    monkeypatch.setattr(extraction_evidence,'inspect_result',lambda *a,**k:None)
    def stop(*a,**k):raise ReachedSavedReadback()
    monkeypatch.setattr(extraction_reconciliation,'_admitted_profile',stop)
    return lambda:subject.inspect_decoder_parent(job,source),records,context


def test_existing_parent70_reader_accepts_exact_normalizer_obligation_diagnostic(boundary):
    call,records,context=boundary;original=deepcopy(records['result.yaml'])
    assert original['diagnostics'][-1]==dict(code='PARENT_CONTEXT_UNCLOSED',obligations=context['parent_obligations'])
    assert original['physical_qualified'] is False and original['rf_qualified'] is False
    with pytest.raises(ReachedSavedReadback):call()
    assert records['result.yaml']==original
    with pytest.raises(ValueError,match='Unexpected native diagnostic'):
        standalone._recognition_result(original)


@pytest.mark.parametrize('change',['missing','duplicate','changed','reordered','extra_field','unrelated_failure',
    'failed_execution','bool_exit','recognition','comparison','process_rules','reduction','physical','rf','request_context'])
def test_existing_parent70_reader_rejects_changed_obligations_and_native_failures(boundary,change):
    call,records,context=boundary
    with pytest.raises(ReachedSavedReadback):call()  # positive admission before each mutation
    result=records['result.yaml'];row=result['diagnostics'][-1]
    if change=='missing':result['diagnostics'].pop()
    elif change=='duplicate':result['diagnostics'].append(deepcopy(row))
    elif change=='changed':row['obligations'][0]='OTHER_PARENT'
    elif change=='reordered':row['obligations'].reverse()
    elif change=='extra_field':row['qualified']=False
    elif change=='unrelated_failure':result['diagnostics'].append(dict(code='UNCONNECTED_RECOGNIZED_TERMINAL'))
    elif change=='failed_execution':result['execution']['status']='failed'
    elif change=='bool_exit':result['execution']['exit_code']=False
    elif change=='recognition':result['recognition']['status']='incomplete'
    elif change=='comparison':result['comparison']['status']='match'
    elif change=='process_rules':result['process_rules']['status']='pass'
    elif change=='reduction':result['reduction_map']=[dict(id='hidden')]
    elif change=='physical':result['physical_qualified']=True
    elif change=='rf':result['rf_qualified']=True
    elif change=='request_context':records['request.yaml']['context']['parent_obligations']=['OTHER_PARENT']
    with pytest.raises(ValueError):call()
