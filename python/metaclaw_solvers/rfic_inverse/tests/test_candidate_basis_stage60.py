from copy import deepcopy
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_basis_stage60 as stage
from metaclaw_solvers.rfic_inverse import candidate_static_basis60 as basis
from metaclaw_solvers.rfic_inverse import conditional_dc60 as dc
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc_io60 import fixture


def closed(mode):
    return dict(status=mode+'_completed_clean',mode=mode,dispatched=True,returncode=0,failure=None,
        cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[]))


def meta():
    system,arrays,metadata=fixture(13)
    metadata['resource_profile']=dc.ROUTING_PROFILE
    metadata['source_ids']=[f's{i}' for i in range(16)]
    metadata['array_roster']['source_incidence']['shape']=[26,16]
    metadata['estimated_combined_workspace_bytes']=system.estimated_workspace_bytes+2**20
    return system,metadata


def raw(tmp_path):
    arrays=dict(nodes_um=np.zeros((4,3),np.float64),node_tags=np.arange(1,5,dtype=np.int64),
        tetrahedra=np.arange(4,dtype=np.int64).reshape(1,4),tetrahedron_tags=np.array([1],np.int64),
        cell_cad_volume_tags=np.array([1],np.int32),surface_triangles=np.array([[0,1,2]],np.int64),
        surface_triangle_tags=np.array([1],np.int64),surface_cad_tags=np.array([1],np.int32))
    path=tmp_path/'original-mesh-arrays.npz';np.savez(path,**arrays)
    receipt=dict(file=path.name,bytes=path.stat().st_size,
        arrays={n:dict(shape=list(a.shape),dtype=str(a.dtype)) for n,a in arrays.items()})
    return path,arrays,receipt


def test_default_does_not_dispatch_or_write(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage,'run_stage',lambda **kw:pytest.fail('Default dispatched'))
    assert stage.main([])==0
    proposal=json.loads(capsys.readouterr().out)
    assert proposal['status']=='proposal_only' and not proposal['dispatched']
    assert proposal['limits']['total_seconds']==3600 and proposal['limits']['cleanup_seconds']==60
    assert list(tmp_path.iterdir())==[]


@pytest.mark.parametrize('change',[{'status':'stage_failed_clean'},{'returncode':True},{'dispatched':False},
    {'failure':{'message':'original failure'}},{'cleanup':{'all_owned_processes_gone':True}},
    {'cleanup':{'all_owned_processes_gone':True,'remaining_owned_pids':[9]}},
    {'cleanup':{'all_owned_processes_gone':True,'remaining_owned_pids':[],'close_error':'failed'}}])
def test_failed_or_uncertain_original_closure_refused(change):
    value=closed('static');value.update(change)
    with pytest.raises(ValueError,match='closure'):stage._closed(value,'static')


def test_dynamic_reservation_matches_actual_core_and_complete_staged_storage():
    s,m=meta();limit=2*s.interior_count**2
    actual=stage.allocation_forecast(m,factor_nnz_limit=limit,staged_input_bytes=987654)
    core=basis.forecast(s,factor_nnz_limit=limit)
    assert actual['estimated_peak_bytes']==core['estimated_peak_bytes']+2**20+stage.LIMITS['worker_overhead_bytes']
    assert actual['maximum_basis_output_bytes']==core['maximum_retained_output_bytes']
    assert actual['maximum_complete_output_bytes']==987654+stage.LIMITS['source_bytes']+core['maximum_retained_output_bytes']+80*2**20
    assert actual['contacts']==26 and actual['maximum_factorizations']==1 and not actual['physical_qualification']
    with pytest.raises(MemoryError,match='output'):
        stage.allocation_forecast(m,factor_nnz_limit=limit,staged_input_bytes=4*2**30)
    m['estimated_combined_workspace_bytes']=16*2**30
    with pytest.raises(MemoryError,match='memory'):stage.allocation_forecast(m,factor_nnz_limit=limit,staged_input_bytes=1)


def test_complete_original_npz_and_receipt_then_geometry_is_separate(tmp_path):
    path,arrays,receipt=raw(tmp_path);ticks=[]
    restored=stage.load_raw_mesh(path,receipt,checkpoint=lambda:ticks.append(1))
    assert restored.keys()==arrays.keys() and ticks
    for key in arrays:np.testing.assert_array_equal(restored[key],arrays[key])
    # Deliberately degenerate coordinates illustrate that header transport is
    # not a positive-orientation/geometry admission; assemble_candidate follows.
    changed=deepcopy(receipt);changed['arrays']['surface_cad_tags']['dtype']='int64'
    with pytest.raises(ValueError,match='receipt shape'):stage.load_raw_mesh(path,changed,checkpoint=lambda:None)


def test_npz_duplicate_member_refused_before_materialization(tmp_path,monkeypatch):
    path,arrays,receipt=raw(tmp_path)
    with zipfile.ZipFile(path,'a') as z:z.writestr('nodes_um.npy',b'bad')
    receipt['bytes']=path.stat().st_size
    monkeypatch.setattr(np,'load',lambda *a,**kw:pytest.fail('Unadmitted archive materialized'))
    with pytest.raises(ValueError,match='roster'):stage.load_raw_mesh(path,receipt,checkpoint=lambda:None)


def test_direct_original_bytes_compare_detects_equal_length_drift(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b';a.write_bytes(b'abc');b.write_bytes(b'abc')
    stage._same_bytes(a,b,lambda:None);b.write_bytes(b'abd')
    with pytest.raises(ValueError,match='differ'):stage._same_bytes(a,b,lambda:None)


def test_real_job_census_required_for_dedicated_reader_completion(monkeypatch):
    class Child:
        killed=False;closed=False
        def kill(self):self.killed=True
        def resource_usage(self):return {'peak':3}
        def close(self):self.closed=True
    c=Child();rosters=iter(([71,72],[],))
    monkeypatch.setattr(stage,'_job_ids',lambda child:next(rosters))
    clean=stage._cleanup(c,deadline=stage.time.monotonic()+1)
    assert c.killed and c.closed and clean['reaped'] and clean['all_owned_processes_gone']
    assert clean['owned_before_cleanup']==[71,72] and clean['remaining_owned_pids']==[] and clean['cleanup_errors']==[]
    c=Child();monkeypatch.setattr(stage,'_job_ids',lambda child:(_ for _ in ()).throw(OSError('census missing')))
    failed=stage._cleanup(c,deadline=stage.time.monotonic()+1)
    assert c.closed and not failed['reaped'] and failed['remaining_owned_pids'] is None and failed['cleanup_errors']


def test_live_owned_descendants_and_failed_close_never_pass(monkeypatch):
    class Child:
        def kill(self):pass
        def resource_usage(self):return {}
        def close(self):raise OSError('close failed')
    monkeypatch.setattr(stage,'_job_ids',lambda child:[3])
    value=stage._cleanup(Child(),deadline=stage.time.monotonic()-1)
    assert not value['reaped'] and value['remaining_owned_pids']==[3] and value['cleanup_errors']


def test_source_capture_preserves_entrypoint_dependencies_and_assets(tmp_path):
    source=Path(stage.__file__).parents[2];target=tmp_path/'capture'
    roster=stage._capture_source(source,target)
    names={r['path'] for r in roster}
    expected={'metaclaw_solvers/rfic_inverse/candidate_basis_stage60.py',
        'metaclaw_solvers/rfic_inverse/candidate_static_basis60.py',
        'metaclaw_solvers/rfic_inverse/candidate_dc_fields60.py','metaclaw_core/owned_process.py',
        'metaclaw_solvers/rfic_inverse/assets/seed-layout.yaml','metaclaw_solvers/rfic_amplifier/assets/SG13G2.xml'}
    assert expected<=names
    for name in expected:assert (source/name).read_bytes()==(target/name).read_bytes()


def test_execution_audit_refuses_network_and_children_without_installing_global_hook():
    for event in ('subprocess.Popen','os.system','socket.connect','os.spawnv'):
        with pytest.raises(RuntimeError,match='forbids'):stage._execution_audit(event,())
    stage._execution_audit('ctypes.dlopen',('in_process_scientific_library',))
