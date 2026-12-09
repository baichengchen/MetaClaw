"""Operation-local production _source boundary, pending the adjacent patch.

Synthetic verified-reader boundaries exercise the real coordinator and real
bounded byte/tree witness. No native execution, source geometry or timing claim.
"""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_matching_layout as subject


def boundary(tmp_path,monkeypatch,kind='emitter',mutation=None):
    development=tmp_path/'development';readback=tmp_path/'readback';route=tmp_path/'route';model=tmp_path/'model'
    for path in (development,readback,route,model):path.mkdir()
    source_file=development/'source.bin';source_file.write_bytes(b'original-source')
    (readback/'positive.bin').write_bytes(b'original-native')
    (model/'model.txt').write_bytes(b'model-bytes')
    (route/('emitter-access.yaml' if kind=='emitter' else 'route.yaml')).write_text('synthetic reader boundary',encoding='utf-8')
    original=dict(artifact_id='original',source_binding={'project_id':'synthetic','design_revision_id':'rev8'})
    rows={'positive':{'request_binding':{'request_id':'original_native','attempt_id':'original_attempt'}}}
    calls=[];state={}
    def admit(dev,read):
        calls.append(('admit',Path(dev),Path(read)))
        assert Path(dev)==development and Path(read)==readback
        witness=subject.base.reader._Witness()
        for path in (development,readback,model):witness.tree(path)
        return deepcopy(original),deepcopy(rows),witness
    def verified(path):
        calls.append(('verify',Path(path)))
        current,observed,witness=admit(development,readback);witness.tree(route)
        base=dict(schema=subject.base.SCHEMA,version=subject.base.VERSION,stage=1,conductor_open=False,
            plan=dict(stage=1,conductor_open=False,terminal_ids=['pa_ch_00.XS1_R1.MINUS0','pa_ch_00.XS1_npn13G3.B'],
                new_polygons=[{'id':'original_base_metal'}]))
        record=deepcopy(base)
        if kind=='emitter':record.update(schema=subject.emitter.SCHEMA,version=subject.emitter.VERSION,
            plan=dict(conductor_open=False,new_polygons=[{'id':'original_emitter_metal'}]),prior_base_route=base)
        record.update(source_root=str(development),source_readback_root=str(readback),source_artifact_id=current['artifact_id'],
            source_binding=deepcopy(current['source_binding']),source_request_binding=deepcopy(observed['positive']['request_binding']))
        if mutation=='source_path':record['source_root']=str(tmp_path/'other_development')
        elif mutation=='readback_path':record['source_readback_root']=str(tmp_path/'other_readback')
        elif mutation=='source_artifact':record['source_artifact_id']='other'
        elif mutation=='source_binding':record['source_binding']['design_revision_id']='rev9'
        elif mutation=='native_binding':record['source_request_binding']['request_id']='other'
        elif mutation=='same_size_source':source_file.write_bytes(b'changed!-source')
        elif mutation=='model_bytes':(model/'model.txt').write_bytes(b'other-bytes')
        elif mutation=='membership':(route/'unexpected.bin').write_bytes(b'extra')
        elif mutation=='not_positive':record['plan']['conductor_open']=True;record['conductor_open']=True
        state.update(witness=witness,record=record,original=current,rows=observed)
        return record,current,observed,witness
    monkeypatch.setattr(subject.base,'_admit',admit)
    monkeypatch.setattr(subject.base if kind=='base' else subject.emitter,'_verify_inputs',verified)
    return development,readback,route,source_file,calls,state


@pytest.mark.parametrize('kind',['emitter','base'])
def test_supplied_parent_consumes_its_fresh_original_context_once(tmp_path,monkeypatch,kind):
    development,readback,route,source_file,calls,state=boundary(tmp_path,monkeypatch,kind)
    original,rows,witness,path,prior,added=subject._source(development,readback,route)
    assert sum(row[0]=='verify' for row in calls)==sum(row[0]=='admit' for row in calls)==1
    assert original is state['original'] and rows is state['rows'] and witness is state['witness'] and prior is state['record']
    assert path==route/('emitter-access.gds' if kind=='emitter' else 'routed.gds')
    assert [row['id'] for row in added]==(['original_base_metal','original_emitter_metal'] if kind=='emitter' else ['original_base_metal'])
    added[-1]['id']='changed_output_copy'
    assert prior['plan']['new_polygons'][0]['id']!='changed_output_copy'
    source_file.write_bytes(b'changed!-source')
    with pytest.raises(ValueError,match='bytes changed'):witness.current()


@pytest.mark.parametrize('kind',['emitter','base'])
@pytest.mark.parametrize('mutation',['source_path','readback_path','source_artifact','source_binding','native_binding',
    'same_size_source','model_bytes','membership','not_positive'])
def test_parent_reuse_rejects_wrong_ancestor_or_changed_consumed_inputs(tmp_path,monkeypatch,kind,mutation):
    development,readback,route,_,_,_=boundary(tmp_path,monkeypatch,kind,mutation)
    with pytest.raises(ValueError):subject._source(development,readback,route)


def test_mutation_during_downstream_route_consumption_is_rejected(tmp_path,monkeypatch):
    development,readback,route,source_file,_,_=boundary(tmp_path,monkeypatch)
    actual=subject.base.positive_routes
    def routes(record):
        result=actual(record);source_file.write_bytes(b'changed!-source');return result
    monkeypatch.setattr(subject.base,'positive_routes',routes)
    with pytest.raises(ValueError,match='bytes changed'):subject._source(development,readback,route)


def test_no_route_preserves_existing_direct_admission_contract(tmp_path,monkeypatch):
    development,readback,_,_,calls,_=boundary(tmp_path,monkeypatch)
    original,rows,witness,path,prior,added=subject._source(development,readback,None)
    assert [row[0] for row in calls]==['admit']
    assert original['artifact_id']=='original' and rows['positive']['request_binding']['request_id']=='original_native'
    assert prior is None and added==[] and path==development/'two-stage.gds'
    witness.current()


def test_unrecognized_parent_never_falls_back_to_baseline_acceptance(tmp_path,monkeypatch):
    development,readback,route,_,calls,_=boundary(tmp_path,monkeypatch)
    (route/'emitter-access.yaml').unlink()
    with pytest.raises(ValueError,match='source-reverified'):subject._source(development,readback,route)
    assert calls==[]
