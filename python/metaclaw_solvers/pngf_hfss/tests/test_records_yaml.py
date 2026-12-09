"""Synthetic storage and control-boundary fixtures; never launches a solver."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import os
import pytest
from metaclaw_core import yaml_io, external_json
from metaclaw_solvers.pngf_hfss import records, supervisor, runner, finalize
from metaclaw_solvers.pngf_hfss.compare import compare
from metaclaw_solvers.pngf_hfss.contract import POLICY
from metaclaw_solvers.pngf_gpu import planar_store


def synthetic_trace():
    values = [complex(.1,.2), complex(.2,-.1)]
    return {'frequencyHz':[2.4e9,2.5e9], 'referenceOhm':50, 'referencePlane':'feed',
            's11Complex':[[z.real,z.imag] for z in values],
            'impedanceOhm':[[z.real,z.imag] for z in [50*(1+s)/(1-s) for s in values]],
            'convergenceAccepted':True}


def test_current_storage_roundtrip_role_and_original_separation(tmp_path):
    value=compare(synthetic_trace(),synthetic_trace())
    records.write(tmp_path/'comparison.yaml',value,'comparison')
    assert records.read(tmp_path/'comparison.yaml','comparison')==value
    assert value['policy']==POLICY and not value['scientificValidation']
    with pytest.raises(ValueError,match='generation or role'):
        records.read(tmp_path/'comparison.yaml','run')
    with pytest.raises(FileExistsError):
        records.write(tmp_path/'comparison.yaml',value,'comparison')
    old=tmp_path/'original.json';old.write_text(external_json.dumps({'passed':True}),encoding='utf8')
    with pytest.raises(ValueError):records.read(old,'run')
    assert records.read(old,'run',original=True)=={'passed':True}
    wrong=tmp_path/'renamed.yaml';wrong.write_bytes(old.read_bytes())
    with pytest.raises(ValueError):records.read(wrong,'run')
    with pytest.raises(ValueError):records.write(tmp_path/'fresh.json',value,'comparison')


def test_current_inputs_share_producer_binding_without_legacy_execution(tmp_path):
    candidate={'schema':'metaclaw.antenna.live-candidate/1','inputs':{'value':2.4e9},
               'candidateId':'c000001'}
    candidate.update(planar_store.binding_fields(candidate['inputs']))
    raw=tmp_path/'candidate.yaml';yaml_io.write_yaml(raw,candidate)
    sealed=tmp_path/'sealed.yaml';planar_store.write(sealed,candidate)
    assert records.read_input(raw,'pngf-result')==candidate
    assert records.read_input(sealed,'pngf-result')==candidate
    records.write(tmp_path/'copy.yaml',candidate,'pngf-result')
    assert records.read_input(tmp_path/'copy.yaml','pngf-result')==candidate
    tampered=deepcopy(candidate);tampered['inputs']['value']=7
    yaml_io.write_yaml(raw,tampered,overwrite=True)
    with pytest.raises(ValueError,match='binding differs'):records.read_input(raw,'pngf-result')
    yaml_io.write_yaml(tmp_path/'job.yaml',{'inputBindingEncoding':'legacy-json-v1'})
    with pytest.raises(ValueError,match='Current PNGF job'):records.read_input(tmp_path/'job.yaml','source-job')


def test_original_input_rejected_before_any_preflight_or_worker(tmp_path,monkeypatch):
    def forbidden(*a,**kw):pytest.fail('resource action before input generation gate')
    monkeypatch.setattr(supervisor.subprocess,'Popen',forbidden)
    monkeypatch.setattr(runner,'preflight',forbidden)
    inputs=[tmp_path/name for name in ('model.json','candidate.json','job.json')]
    for p in inputs:p.write_bytes(b'{}')
    for invoke in (supervisor.run_supervised,runner.run):
        with pytest.raises(ValueError,match='current YAML inputs'):
            invoke(tmp_path/'fixture.aedt',*inputs,tmp_path/'run',execute=True)
    assert not (tmp_path/'run').exists() and not (tmp_path/'run-supervisor').exists()


def test_pending_failure_and_malformed_current_never_fall_back(tmp_path):
    path=tmp_path/'run.yaml';pending=tmp_path/'run.pending.yaml'
    records.write(path,{'passed':True},'run')
    records.write(pending,{'passed':False,'stage':'supervisor_timeout'},'run')
    os.utime(path,ns=(1_000_000_000,1_000_000_000));os.utime(pending,ns=(2_000_000_000,2_000_000_000))
    assert supervisor.read_latest_snapshot(path)['passed'] is False
    (tmp_path/'run.json').write_bytes(b'{"passed":true}')
    pending.write_text('partial: [',encoding='utf8')
    with pytest.raises(ValueError):supervisor.read_latest_snapshot(path)
    assert records.selected(tmp_path,'run',original=True)==path
    with pytest.raises(ValueError,match='authoritative'):
        records.read(tmp_path/'run.json','run',original=True)


def test_finalize_join_is_versioned_and_historical_is_explicit(tmp_path,monkeypatch):
    source={'jobId':'synthetic','candidateId':'c000001','revision':1}
    model={'source':source};candidate={};job={}
    monkeypatch.setattr(finalize,'validate_input',lambda *a:{'frequenciesHz':[2.4e9,2.5e9]})
    def artifacts(report,output):
        output.mkdir()
        records.write(output/'comparison.yaml',report,'comparison')
    monkeypatch.setattr(finalize,'write_artifacts',artifacts)
    for original in (False,True):
        root=tmp_path/('original' if original else 'current');root.mkdir()
        control=root.with_name(root.name+'-supervisor');control.mkdir()
        native={'schema':'metaclaw.pngf-hfss-native-run/'+('1' if original else '2'),
                'source':source,'policy':POLICY,'solveReturned':True,'ownedDesktopExited':True,
                'sourceBytesUnchanged':True,'passed':True,'convergence':{'accepted':True}}
        supervision={'schema':'metaclaw.pngf-hfss-supervisor/'+('1' if original else '2'),
                     'runRoot':str(root),'timedOut':False,'workerExitCode':0,'completedAt':'synthetic', 'passed':True}
        hfss={**synthetic_trace(),'source':source}
        def put(directory,role,value):
            if original:(directory/(role+'.json')).write_text(external_json.dumps(value),encoding='utf8')
            else:records.write(directory/(role+'.yaml'),value,role)
        for role,value in zip(records.INPUT_ROLES,(model,candidate,job)):put(root,role,value)
        put(root,'run',native);put(root,'hfss-s11',hfss);put(control,'supervisor',supervision)
        pngf={**synthetic_trace(),'source':source,'execution':{'fresh':True,'native':True,'cpuParityPassed':True},'schema':'metaclaw.pngf-fixed-trace/2'}
        proof={'schema':'metaclaw.pngf-fixed-candidate-verification/2','sourceJobId':'synthetic','candidateId':'c000001','sourceRevision':1,'passed':True}
        trace_path=root/'trace.yaml';verification=root/'verification.yaml'
        yaml_io.write_yaml(trace_path,pngf);yaml_io.write_yaml(verification,proof)
        if original:
            before=(root/'run.json').read_bytes()
            with pytest.raises(ValueError):finalize.finalize(root,trace_path,verification,tmp_path/'forbidden')
        report=finalize.finalize(root,trace_path,verification,tmp_path/('out-'+root.name),original_records=original)
        assert report['historicalEvidenceOnly'] is original
        assert report['newExecutionAuthorized'] is False
        assert report['freshPngfExecution'] is (not original)
        assert report['rows'][0]['complexError']==0
        assert not report['scientificValidation']
        if original:assert (root/'run.json').read_bytes()==before
