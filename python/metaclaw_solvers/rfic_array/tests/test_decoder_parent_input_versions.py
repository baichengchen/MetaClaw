"""Consumer orchestration for freshly serialized synthetic native readbacks.

Actual native execution/source admission are isolated dependencies here; the
production assessor computes the fixture, and the context reopens all cases.
No fixture is presented as actual campaign or process qualification evidence.
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_driver_parent as subject
from metaclaw_solvers.rfic_array import driver_input_access as access
from metaclaw_solvers.rfic_array.tests.test_driver_input_access import fixture,native_case
from metaclaw_solvers.rfic_array.tests.test_driver_input_access_reroute import replacement_native_case


class ReachedDecoderAdmission(Exception):pass


def setup_context(tmp_path,monkeypatch,fixture,version,change=None):
    pdk=tmp_path/'pdk';pdk.mkdir();prior=tmp_path/'common';prior.mkdir()
    readback=tmp_path/'input_readback';readback.mkdir();later=tmp_path/'decoder_readback';later.mkdir()
    paths=[];records={};reports={};done=[];read_order=[];rules={'synthetic_selected_rule_result':True}
    for index,(name,control) in enumerate(zip(access.NAMES,access.CONTROLS)):
        source=tmp_path/name;source.mkdir();native=tmp_path/(name+'_native');native.mkdir()
        paths.append(dict(name=name,control=control,source=str(source),native=str(native),artifact_id='input_'+name))
        args=(replacement_native_case if version==access.REROUTE_VERSION else native_case)(fixture,control)
        assessment=access.assess(*args)
        assert assessment['expected_topology_observed'] and assessment['all_original_native_partitions_preserved']
        record=dict(version=version,artifact_id='input_'+name,control=control,source_root=str(prior),source_cases=[],
            source_readback=str(prior),source_rule_result=str(prior/'rule'),top_cell='TOP',source_binding={'design_revision_id':'rev_0008'})
        identity={key:key+'_'+name for key in ('request_id','attempt_id','nonce')}
        report=dict(request_binding=identity,assessment=assessment)
        records[source]=record;reports[source]=report
        summary=deepcopy(assessment)
        if control is None:summary['selected_process_result']=rules
        (readback/(name+'-native-observation.json')).write_text(json.dumps(report),encoding='utf-8')
        yaml_io.write_yaml(readback/(name+'-summary.yaml'),summary)
        done.append(dict(name=name,request_binding=identity,assessment=summary))
    summary=dict(version=version,cases=done,**access._claims(version))
    if change=='mixed_source':records[Path(paths[1]['source'])]['version']=access.VERSION if version==access.REROUTE_VERSION else access.REROUTE_VERSION
    if change=='unknown_source':records[Path(paths[0]['source'])]['version']='unreviewed'
    if change=='wrong_report_version':reports[Path(paths[1]['source'])]['assessment']['version']='unreviewed'
    if change=='wrong_report_control':reports[Path(paths[1]['source'])]['assessment']['control']=None
    if change=='partition_failed':reports[Path(paths[1]['source'])]['assessment']['all_original_native_partitions_preserved']=False
    if change=='stale_summary':summary['version']=access.VERSION if version==access.REROUTE_VERSION else access.REROUTE_VERSION
    if change=='claim_promotion':summary['body_access_verified']=True
    if change in ('wrong_report_version','wrong_report_control','partition_failed'):
        # Even matching serialized false claims cannot skip actual-context gates.
        row=paths[1];report=reports[Path(row['source'])]
        (readback/(row['name']+'-native-observation.json')).write_text(json.dumps(report),encoding='utf-8')
        yaml_io.write_yaml(readback/(row['name']+'-summary.yaml'),report['assessment'],overwrite=True)
    yaml_io.write_yaml(readback/'summary.yaml',summary)
    class Inputs:
        def tree(self,path):
            if Path(path)==later:raise ReachedDecoderAdmission()
        def native(self,path):pass
        def rules(self,path):pass
        def read(self,path):
            read_order.append(Path(path))
            return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).suffix=='.json' else yaml_io.read_yaml(path)
    inputs=Inputs();base=SimpleNamespace(batch=SimpleNamespace(inputs=inputs),profile={'profile_id':'synthetic'},check=lambda:None)
    monkeypatch.setattr(access,'_record',lambda path:deepcopy(records[Path(path)]))
    monkeypatch.setattr(access,'_Context',lambda *a,**kw:base)
    verified=[]
    def verify(path,*a):verified.append(Path(path));return deepcopy(records[Path(path)])
    monkeypatch.setattr(access,'_verify',verify)
    monkeypatch.setattr(access,'_inspect',lambda native,source,*a:deepcopy(reports[Path(source)]))
    monkeypatch.setattr(access.access,'_safe_outputs',lambda *a:None)
    monkeypatch.setattr(subject,'_collect_rule_result',lambda *a,**kw:deepcopy(rules))
    admission=dict(input_cases=paths,input_readback=str(readback),input_rules=str(tmp_path/'rule'),
                   decoder_cases=[],decoder_readback=str(later),decoder_rules=str(tmp_path/'decoder_rule'),pdk_source=str(pdk))
    return admission,verified,read_order,readback


@pytest.mark.parametrize('version',[access.VERSION,access.REROUTE_VERSION])
def test_both_uniform_versions_require_all_four_fresh_bound_readbacks(tmp_path,monkeypatch,fixture,version):
    admission,verified,reads,readback=setup_context(tmp_path,monkeypatch,fixture,version)
    with pytest.raises(ReachedDecoderAdmission):subject._DecoderParentContext(admission)
    assert verified==[Path(row['source']) for row in admission['input_cases']]
    assert reads[-1]==readback/'summary.yaml'
    for name in access.NAMES:
        assert readback/(name+'-native-observation.json') in reads
        assert readback/(name+'-summary.yaml') in reads


@pytest.mark.parametrize('version',[access.VERSION,access.REROUTE_VERSION])
@pytest.mark.parametrize('change',['mixed_source','unknown_source','wrong_report_version','wrong_report_control',
                                  'partition_failed','stale_summary','claim_promotion'])
def test_mixed_or_inconsistent_saved_evidence_never_admits_decoder(tmp_path,monkeypatch,fixture,version,change):
    admission,*_=setup_context(tmp_path,monkeypatch,fixture,version,change)
    with pytest.raises(ValueError):subject._DecoderParentContext(admission)
