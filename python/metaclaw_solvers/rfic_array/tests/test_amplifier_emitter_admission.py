"""Current-operation native reader boundary; synthetic native IO only.

The real source/readback coordinator, exact byte/tree witness, request checks,
and pair partition assessor run here. IO adapters are synthetic; these tests
are not physical extraction evidence. Root must run through the campaign.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_solvers.rfic_array import amplifier_emitter_access as subject
from metaclaw_solvers.rfic_array import extraction_database as db, extraction_backend
from metaclaw_solvers.rfic_array.tests.test_amplifier_emitter_pair import native


def reader_boundary(tmp_path,monkeypatch,gap=None,during=None,request_fault=None):
    import pya
    before,current,record=native(gap)
    source=tmp_path/'source';job=tmp_path/'job';dependency=tmp_path/'dependency'
    for path in (source,job/'native',dependency):path.mkdir(parents=True)
    record.update(status='screened_local_emitter_access',artifact_id='current_emitter',source_binding={'design_revision_id':'rev8'})
    (source/'emitter-access.gds').write_bytes(b'source-layout')
    (source/'intended.sp').write_bytes(b'source-circuit')
    (dependency/'model.sp').write_bytes(b'original-model')
    (job/'native/result.l2n').write_bytes(b'synthetic-database')
    (job/'native/raw-extraction.json').write_text('{}',encoding='utf-8')
    request={key:'id_'+key for key in db.IDENTITY}
    request.update(geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',top_cell=subject.base.source.TOP,
        required_families=subject.base.reader.FAMILIES,source_binding=deepcopy(record['source_binding']),context={'declared':'context'},dbu_um=.005,
        inputs={'layout':{'source_path':str(source/'emitter-access.gds')},'intended':{'source_path':str(source/'intended.sp')}})
    profile={'profile_id':'profile','families':[]}
    expected={'primitive_expectation':{'devices':[],'source_dbu_um':.005}}
    result={'recognition':{'status':'complete'},'comparison':{'status':'not_requested'},'process_rules':{'status':'not_requested'},'reduction_map':[]}
    if request_fault=='context':request['context']={'other':'context'}
    elif request_fault=='source_binding':request['source_binding']={'design_revision_id':'rev9'}
    elif request_fault=='layout':request['inputs']['layout']['source_path']=str(source/'other.gds')
    elif request_fault:request[request_fault]='different'
    for name,value in [('request.yaml',request),('source-expectation.yaml',expected),('result.yaml',result),('extraction-plan.yaml',{})]:
        yaml_io.write_yaml(job/name,value)
    calls=[];witnesses=[]
    def verify(path):
        assert Path(path)==source;calls.append('source')
        witness=subject.base.reader._Witness()
        for root in (source,dependency):witness.tree(root)
        witnesses.append(witness)
        return deepcopy(record),{}, {'positive':deepcopy(before)},witness
    class Database:
        def read_l2n(self,path):assert Path(path)==job/'native/result.l2n';calls.append('database')
        def polygons_by_name(self,name):return None
        def netlist(self):return SimpleNamespace(each_circuit=lambda:[])
    def inventory(*args,**kwargs):
        if during=='source_bytes':(source/'emitter-access.gds').write_bytes(b'changed-bytes')
        elif during=='model_bytes':(dependency/'model.sp').write_bytes(b'modified-model')
        elif during=='native_bytes':(job/'native/result.l2n').write_bytes(b'modified--database')
        elif during=='source_membership':(source/'added.txt').write_text('new')
        elif during=='native_membership':(job/'native/added.txt').write_text('new')
        return dict(deepcopy(current['saved_inventory']),layers=[{'name':subject.base.reader.METALS['Metal2']}])
    monkeypatch.setattr(subject,'_verify_inputs',verify)
    monkeypatch.setattr(subject,'_context',lambda *args:deepcopy({'declared':'context'}))
    monkeypatch.setattr(subject,'_oracle',lambda *args:deepcopy(expected))
    monkeypatch.setattr(subject,'_baseline_profile',lambda rows:deepcopy(profile))
    monkeypatch.setattr(subject.base.extraction_request,'validate_staged',lambda *args:None)
    monkeypatch.setattr(subject.base.reader,'_admitted_profile',lambda *args:deepcopy(profile))
    monkeypatch.setattr(subject.base.reader,'_receipt',lambda *args:{'status':'synthetic_boundary'})
    monkeypatch.setattr(extraction_evidence,'inspect_result',lambda *args,**kwargs:None)
    monkeypatch.setattr(extraction_backend,'collect',lambda *args,**kwargs:None)
    monkeypatch.setattr(db,'source_layer_bindings',lambda *args:{subject.base.reader.METALS['Metal2']:{}})
    monkeypatch.setattr(pya,'LayoutToNetlist',Database)
    monkeypatch.setattr(db,'inventory',inventory)
    monkeypatch.setattr(db,'compare',lambda *args:{'status':'synthetic_boundary'})
    monkeypatch.setattr(subject.base.reader,'inductor_port_support',lambda *args,**kwargs:{'symbols':[]})
    monkeypatch.setattr(subject.base.reader,'_pin_observations',lambda *args,**kwargs:deepcopy(current['pin_observations']))
    monkeypatch.setattr(subject.base.reader,'_device_local_support',lambda *args,**kwargs:{})
    monkeypatch.setattr(subject.base.reader,'assess',lambda *args:deepcopy(current['assessment']))
    def landing(value,*args,**kwargs):
        return deepcopy(next(row for row in current['landing_observations'].values() if row['source_terminal']==value))
    monkeypatch.setattr(subject,'observe_landing',landing)
    return job,source,dependency,calls,witnesses


@pytest.mark.parametrize('gap',[None,1,2])
def test_single_admission_keeps_each_independent_control_and_native_read(tmp_path,monkeypatch,gap):
    job,source,dependency,calls,witnesses=reader_boundary(tmp_path,monkeypatch,gap)
    report,witness=subject._inspect_current(job,source)
    assert calls==['source','database'] and witness is witnesses[0]
    assert report['summary']['expected_topology_observed'] is True
    assert [r['emitter_landing_same_saved_net'] for r in report['summary']['stages']]==[gap!=1,gap!=2]
    assert set(report)=={'schema','source','observation','summary','physical_qualified','rf_qualified','adopted'}
    assert all(report[key] is False for key in ('physical_qualified','rf_qualified','adopted'))
    witness.current()
    (dependency/'model.sp').write_bytes(b'modified-model')
    with pytest.raises(ValueError,match='bytes changed'):witness.current()


@pytest.mark.parametrize('fault',['geometry_artifact_id','component_id','top_cell','required_families','source_binding','context','layout'])
def test_single_admission_still_rejects_native_request_source_mismatch(tmp_path,monkeypatch,fault):
    job,source,_,calls,_=reader_boundary(tmp_path,monkeypatch,request_fault=fault)
    with pytest.raises(ValueError,match='request/source differs'):subject._inspect_current(job,source)
    assert calls==['source']


@pytest.mark.parametrize('during',['source_bytes','model_bytes','native_bytes','source_membership','native_membership'])
def test_mutation_during_native_read_never_publishes_a_report(tmp_path,monkeypatch,during):
    job,source,_,calls,_=reader_boundary(tmp_path,monkeypatch,during=during)
    with pytest.raises(ValueError,match='changed during readback'):subject._inspect_current(job,source)
    assert calls==['source','database']


def test_public_report_contract_and_fresh_reentry_are_preserved(tmp_path,monkeypatch):
    job,source,_,calls,witnesses=reader_boundary(tmp_path,monkeypatch)
    first=subject.inspect_native(job,source);second=subject.inspect_native(job,source)
    assert first==second and isinstance(first,dict)
    assert calls==['source','database','source','database'] and witnesses[0] is not witnesses[1]
    with pytest.raises(TypeError):subject._inspect_current(job,source,verified=first)


