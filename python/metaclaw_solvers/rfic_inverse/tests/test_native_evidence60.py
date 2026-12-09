"""Transport corruption controls; native physics is replayed separately."""
import io
import json
import zipfile
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import native_evidence60 as evidence


def test_complete_complex_arrays_replay(tmp_path):
    path=tmp_path/'arrays.npz'; a=np.array([[1+2j,3-4j]])
    np.savez(path,a=a)
    result=evidence._npz(path,byte_limit=4096,max_members=1,checkpoint=lambda:None)
    assert np.array_equal(result['a'],a)


@pytest.mark.parametrize('kind',['object','duplicate','truncated','member_path'])
def test_malformed_array_rejected_before_allocation(tmp_path,kind):
    path=tmp_path/'bad.npz'; buffer=io.BytesIO()
    np.save(buffer,np.array([object()]) if kind=='object' else np.ones(2))
    payload=buffer.getvalue()
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('../a.npy' if kind=='member_path' else 'a.npy',payload[:-1] if kind=='truncated' else payload)
        if kind=='duplicate':archive.writestr('a.npy',payload)
    with pytest.raises((ValueError,MemoryError)):
        evidence._npz(path,byte_limit=4096,max_members=2,checkpoint=lambda:None)


def test_relocation_changes_only_explicit_raw_directory(tmp_path):
    point={'raw_directory':'old/location','solver':{'native_executed':True},'metrics':{'x':1}}
    actual,receipt=evidence._relocate_point(point,tmp_path)
    assert point['raw_directory']=='old/location'
    assert actual==dict(point,raw_directory=str(tmp_path.resolve()))
    assert receipt['original']=='old/location'


def test_incomplete_producer_is_not_admitted(tmp_path):
    (tmp_path/'completion.json').write_text(json.dumps(dict(child_exit=0,failure=None,reaped=True,
        remaining_owned_pids=[123],cleanup_errors=[])))
    with pytest.raises(ValueError,match='Closed successful'):evidence._closed(tmp_path)


def test_equal_length_model_mutation_rejected(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';a.write_bytes(b'modelA');b.write_bytes(b'modelB')
    with pytest.raises(ValueError,match='inputs differ'):evidence._equal_files(a,b,lambda:None)


def test_confined_evidence_required(tmp_path):
    root=tmp_path/'root';root.mkdir();(tmp_path/'outside').write_bytes(b'x')
    with pytest.raises(ValueError,match='Confined'):evidence._file(root,'../outside',10)


def test_redirected_subroot_is_refused_before_delegated_raw_reader(tmp_path):
    import os
    root=tmp_path/'packet';root.mkdir();outside=tmp_path/'outside';outside.mkdir()
    try:os.symlink(outside,root/'native-dc',target_is_directory=True)
    except OSError:pytest.skip('OS denies creating test directory symlink')
    with pytest.raises(ValueError,match='Redirected packet'):evidence._admit_packet_tree(root)


def test_study_verify_binds_recorded_candidate_without_promoting_readiness(tmp_path,monkeypatch,capsys):
    from types import SimpleNamespace
    from metaclaw_solvers.rfic_inverse import study60
    from metaclaw_solvers.rfic_inverse import replay60
    scene={'candidate_id':'actual-s1','geometry':[1,2,3]}
    (tmp_path/'candidate.json').write_text(json.dumps(scene))
    monkeypatch.setattr(study60,'doctor',lambda *a,**k:{'completion':{'complete':False}})
    def replay(packet,**kwargs):
        assert kwargs['expected_scene']==scene
        assert kwargs['memory_budget_bytes']==256*2**20
        kwargs['output'].mkdir()
        (kwargs['output']/'verification.json').write_text('{"software_control":true}')
        return {'verification':{'independent_replay_passed':True,'physical_amplifier_qualified':False}}
    monkeypatch.setattr(replay60,'run_owned_reader',replay)
    args=SimpleNamespace(command='verify',out=tmp_path,evidence=tmp_path/'packet',replay_seconds=30,
        memory_mib=256,candidate=None,parameters=None,physical_checks=None)
    assert study60.main_command(args)==2
    result=json.loads(capsys.readouterr().out)
    assert result['conditional_native_evidence_verified'] is True
    assert result['ready'] is False and result['completion']=={'complete':False}
    assert len(list(tmp_path.glob('native-evidence-replay-*/verification.json')))==1
