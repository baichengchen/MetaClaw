"""Bounded CPU orchestration controls; fake workers never dispatch a process."""
from copy import deepcopy
from pathlib import Path
import json,sys
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import candidate_field_stage60 as stage
from metaclaw_solvers.rfic_inverse.tests.test_candidate_maxwell_io60 import assembled,write_case
from metaclaw_solvers.rfic_inverse.tests.test_candidate_gpu_inputs60 import operation,frequency_operation


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_exact_streamed_sparse_row_census_and_memory_forecast(tmp_path,assembled):
    root,_,_=write_case(tmp_path,assembled);meta=json.loads((root/'assembly-metadata.json').read_text())
    census=stage.sparse_headers(root,meta,lambda:None)
    banks,_=stage.io._inventory(assembled)
    for name,row in census.items():
        assert row['maximum_row_nnz']==np.diff(banks[name]['indptr']).max(initial=0)
        assert row['rows']==banks[name]['shape'][0]
    for mode in stage.MODES:
        result=stage.forecast(meta,1,mode,csr_headers=census)
        assert result['committed_memory_bytes']==128*2**30
        assert result['estimated_peak_bytes']<result['committed_memory_bytes']
        assert result['cpu_threads'] in (1,2,4,8)
        assert not result['native_calls'] and not result['physical_qualification']
    with pytest.raises(ValueError,match='CSR row census'):stage.forecast(meta,1,'numerical')


@pytest.mark.parametrize('change',['decrease','end','header'])
def test_sparse_census_refuses_altered_row_pointer(tmp_path,assembled,change):
    root,_,_=write_case(tmp_path,assembled);meta=json.loads((root/'assembly-metadata.json').read_text())
    p=root/'original_A.npz'
    with np.load(p,allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    if change=='decrease':bank['indptr'][2]=-1
    elif change=='end':bank['indptr'][-1]-=1
    else:bank['indptr']=bank['indptr'].astype(np.float64)
    with p.open('wb') as f:np.savez(f,**bank)
    with pytest.raises(ValueError):stage.sparse_headers(root,meta,lambda:None)


def test_oversized_shape_vector_refused_before_array_allocation(tmp_path,assembled,monkeypatch):
    root,_,_=write_case(tmp_path,assembled);meta=json.loads((root/'assembly-metadata.json').read_text())
    meta['array_rosters']['volume_A']['shape']['shape']=[2**40]
    monkeypatch.setattr(np,'concatenate',lambda *a,**k:pytest.fail('Shape vector allocated before admission'))
    with pytest.raises(ValueError,match='two-element'):stage.sparse_headers(root,meta,lambda:None)


def test_band_disk_plan_keeps_all_five_native_states_and_refuses_overallocation(tmp_path,assembled):
    root,_,_=write_case(tmp_path,assembled);m=json.loads((root/'assembly-metadata.json').read_text())
    result=stage.band_disk_plan(m,free_disk_bytes=2**40,additional_reserved_bytes=777)
    assert result['native_samples_retained']==5 and result['new_frequency_operations']==4
    assert result['additional_reserved_bytes']==777 and not result['deletion_required']
    required=result['complete_remaining_bytes_upper']
    assert not stage.band_disk_plan(m,free_disk_bytes=required-1,additional_reserved_bytes=777)['complete_remaining_disk_admitted']
    assert stage.band_disk_plan(m,free_disk_bytes=required,additional_reserved_bytes=777)['complete_remaining_disk_admitted']
    copied=stage.band_disk_plan(m,free_disk_bytes=2**40,additional_reserved_bytes=777,frequency_storage_policy='copy')
    assert copied['complete_remaining_bytes_upper']>required
    assert copied['shared_frequency_banks']==[] and copied['cross_volume_frequency_outputs']
    census=stage.sparse_headers(root,m,lambda:None)
    a=stage.forecast(m,1,'frequency',csr_headers=census)
    b=stage.forecast(m,1,'frequency',csr_headers=census,frequency_storage_policy='copy')
    assert b['estimated_peak_bytes']==a['estimated_peak_bytes']
    assert b['output_bytes']==a['output_bytes']
    assert b['required_free_disk_bytes']-a['required_free_disk_bytes']==sum(stage.io._layout(m['array_rosters'][k])[1] for k in stage.io.SHARED_FREQUENCY_BANKS)
    with pytest.raises(ValueError):stage.band_disk_plan(m,free_disk_bytes=2**40,frequency_storage_policy='symlink')


def test_band_guarantee_uses_enforced_output_cap_and_complete_GPU_trees(tmp_path,assembled):
    root,_,_=write_case(tmp_path,assembled);m=json.loads((root/'assembly-metadata.json').read_text())
    first=stage.band_disk_plan(m,free_disk_bytes=2**40,frequency_storage_policy='copy')
    m['candidate_summary']['retained_output_bound']['total_upper_bytes']+=17*2**30
    next_value=stage.band_disk_plan(m,free_disk_bytes=2**40,frequency_storage_policy='copy')
    assert next_value['observed_frequency_packet_increment_bytes_estimate']==first['observed_frequency_packet_increment_bytes_estimate']
    assert next_value['frequency_incremental_disk_bytes_upper']==first['frequency_incremental_disk_bytes_upper']+17*2**30
    assert next_value['complete_remaining_bytes_upper']>=first['complete_remaining_bytes_upper']+4*17*2**30
    assert not first['observed_packet_estimate_is_admission_authority']
    assert first['native_vectors_per_sample']==51 and first['local_APF_staging_copy_bytes']==0
    assert first['native_vector_bytes_per_sample']==(m['mixed_size']+17)*17*48
    remote=first['symbolic_remote_output_cap_bytes']+first['factor_remote_output_cap_bytes']
    assert first['all_five_remote_retained_bytes_upper']==5*remote
    assert first['native_bytes_per_sample_upper']>first['native_vector_bytes_per_sample']
    assert first['terminal_operation_headroom_bytes']>=first['frequency_incremental_disk_bytes_upper']+8*2**30


@pytest.mark.parametrize('policy',['hardlink','copy'])
def test_original_assembly_preflight_lease_includes_pdk_rule_and_never_copies(operation,policy):
    root,_,_=operation;mesh=root/'inputs/mesh';path=mesh/'inputs/prepared-cad.json'
    packet=json.loads(path.read_text());packet['pdk_root']=str(root/'pdk');save(path,packet)
    rule=Path(packet['pdk_root'])/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json';save(rule,{})
    for name in stage.assembly.MESH_FILES:
        if not (mesh/name).exists():save(mesh/name,{})
    save(root/'allocation.json',{})
    p=root/'outputs/assembly-metadata.json';m=json.loads(p.read_text());m['candidate_summary']['enrichment']='source_and_cap_owners';save(p,m)
    result,pairs=stage.prepare_request(mode='frequency',assembly_operation=root,frequency_hz=59e9,frequency_storage_policy=policy)
    assert str(rule) in [r['source'] for r in result['inputs']]
    assert result['frequency_hz']==59e9 and result['csr_headers']
    assert not (root/'inputs/reference').exists()
    assert not result['native_dispatch']
    assert result['frequency_storage_policy']==policy
    with pytest.raises(ValueError):stage.prepare_request(mode='frequency',assembly_operation=root,frequency_hz=59)


def test_default_and_actions_remain_explicit(monkeypatch,capsys):
    monkeypatch.setattr(stage,'run_stage',lambda **k:pytest.fail('Unexpected dispatch'))
    assert stage.main([])==0
    assert not json.loads(capsys.readouterr().out)['dispatch']
    with pytest.raises(SystemExit):stage.main(['--numerical'])
    with pytest.raises(SystemExit):stage.main(['--frequency','--current'])


def test_frequency_reader_retains_distinct_base_wrapper_and_output_reports(frequency_operation):
    root,target,exe=frequency_operation;mesh=root/'inputs/mesh'
    for directory in (root,target):
        path=directory/'outputs/assembly-metadata.json';metadata=json.loads(path.read_text())
        metadata['candidate_summary']['enrichment']='source_and_cap_owners';save(path,metadata)
    packet=json.loads((mesh/'inputs/prepared-cad.json').read_text())
    packet['pdk_root']=str(root/'pdk')
    for path in (mesh/'inputs/prepared-cad.json',target/'inputs/mesh/inputs/prepared-cad.json'):
        save(path,packet)
    save(Path(packet['pdk_root'])/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json',{})
    for name in stage.assembly.MESH_FILES:
        if not (mesh/name).exists():save(mesh/name,{})
    save(root/'allocation.json',{})
    allocation=json.loads((target/'allocation.json').read_text());allocation['mesh_directory']=str(mesh)
    save(target/'allocation.json',allocation)
    native=root.parent/'native';ac=root.parent/'AC'
    binding=stage.gpu_inputs.prepare_inputs(target,exe,checkpoint=lambda:None)['binding']
    save(native/'completion.json',dict(status='native_process_completed_download_complete',failure=None,
        analysis_only=False,native_process_completed=True,download_complete=True,all_owned_processes_gone=True))
    save(native/'cleanup.json',dict(all_owned_processes_gone=True,remote_returncode=0,
        after=dict(all_owned_processes_gone=True,supervisor_alive=False,live_children=[])))
    save(native/'allocation.json',dict(inputs=binding,assembly_operation=str(target),native_ac_operation=str(ac)))
    save(native/'download.json',{})
    request,_=stage.prepare_request(mode='numerical',assembly_operation=target,native_operation=native,
        expected_ac_operation=ac,paired_library=exe)
    roles={row['source']:row['roles'] for row in request['inputs']}
    assert roles[str(root/'assembly-result.json')]==['inputs/shared/base/assembly-result.json']
    assert roles[str(root/'outputs/assembly-result.json')]==['inputs/shared/base/outputs/assembly-result.json']
    names=[name for row in request['inputs'] for name in row['roles']]
    assert len(names)==len(set(names))
    assert not request['native_dispatch'] and not (target/'inputs/reference').exists()


def test_native_cleanup_contradiction_refused_before_field_allocation(operation):
    root,exe,_=operation;mesh=root/'inputs/mesh';path=mesh/'inputs/prepared-cad.json'
    packet=json.loads(path.read_text());packet['pdk_root']=str(root/'pdk');save(path,packet)
    rule=Path(packet['pdk_root'])/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json';save(rule,{})
    for name in stage.assembly.MESH_FILES:
        if not (mesh/name).exists():save(mesh/name,{})
    save(root/'allocation.json',{})
    native=root/'native'
    save(native/'completion.json',dict(status='native_process_completed_download_complete',failure=None,
        analysis_only=False,native_process_completed=True,download_complete=True,all_owned_processes_gone=True))
    save(native/'cleanup.json',dict(all_owned_processes_gone=True,remote_returncode=0,status='cleanup-unverified',
        after=dict(all_owned_processes_gone=True,supervisor_alive=False,live_children=[])))
    # Native allocation/large states are deliberately absent: contradictory
    # ownership evidence must stop before those reads or any field Job.
    with pytest.raises(ValueError,match='cleanup retains'):
        stage.prepare_request(mode='numerical',assembly_operation=root,native_operation=native,
            expected_ac_operation=root/'AC',paired_library=exe)


@pytest.mark.parametrize('mode',stage.MODES)
def test_explicit256_policy_preserves_default128_and_unchanged_forecast(tmp_path,assembled,mode):
    from metaclaw_solvers.rfic_inverse.routing_interface60 import MEMBER_V2
    root,_,_=write_case(tmp_path,assembled);meta=json.loads((root/'assembly-metadata.json').read_text())
    meta['bound'].update(candidate_id='separate-routing-candidate',conditional_member=MEMBER_V2)
    census=stage.sparse_headers(root,meta,lambda:None)
    before=deepcopy(meta);resident=140*2**30
    with pytest.raises(MemoryError,match='128GiB'):
        stage.forecast(meta,1,mode,csr_headers=census,wrapper_resident_bytes=resident)
    large=stage.forecast(meta,1,mode,csr_headers=census,wrapper_resident_bytes=resident,
        resource_policy=stage.LARGE_RESOURCE_POLICY)
    ordinary=stage.forecast(meta,1,mode,csr_headers=census)
    assert large['estimated_peak_bytes']==ordinary['estimated_peak_bytes']+resident
    assert large['memory_terms']==ordinary['memory_terms']
    assert large['committed_memory_bytes']==256*2**30 and large['headroom_bytes']==16*2**30
    assert ordinary['committed_memory_bytes']==128*2**30 and ordinary['headroom_bytes']==4*2**30
    assert large['cpu_threads']==ordinary['cpu_threads'] and not large['physical_qualification']
    assert meta==before
    with pytest.raises(MemoryError,match='256GiB'):
        stage.forecast(meta,1,mode,csr_headers=census,wrapper_resident_bytes=256*2**30,
            resource_policy=stage.LARGE_RESOURCE_POLICY)
    with pytest.raises(ValueError,match='closed'):
        stage.forecast(meta,1,mode,csr_headers=census,resource_policy='auto')
    meta['bound']['conditional_member']='historical-S1'
    with pytest.raises(ValueError,match='routing-v2'):
        stage.forecast(meta,1,mode,csr_headers=census,resource_policy=stage.LARGE_RESOURCE_POLICY)


def test_large_policy_fresh_headroom_refuses_before_output_or_worker(tmp_path,monkeypatch):
    import psutil,shutil
    from metaclaw_core import owned_process
    out=tmp_path/'unissued';limits=dict(committed_memory_bytes=256*2**30,headroom_bytes=16*2**30,
        required_free_disk_bytes=2**30)
    monkeypatch.setattr(stage,'prepare_request',lambda **k:(dict(limits=limits),[]))
    monkeypatch.setattr(psutil,'virtual_memory',lambda:type('M',(),{'available':272*2**30})())
    monkeypatch.setattr(shutil,'disk_usage',lambda p:type('D',(),{'free':2**40})())
    monkeypatch.setattr(owned_process,'popen',lambda *a,**k:pytest.fail('No dispatch before fresh headroom'))
    with pytest.raises(MemoryError,match='reservation unavailable'):
        stage.run_stage(mode='frequency',out=out,assembly_operation=tmp_path,
            source_root=tmp_path,python_executable=sys.executable,resource_policy=stage.LARGE_RESOURCE_POLICY)
    assert not out.exists()


def test_tree_inventory_has_finite_checkpoint(tmp_path):
    def stop():raise TimeoutError('owned preflight deadline')
    with pytest.raises(TimeoutError):stage._files(tmp_path,'inputs',stop)


def test_default_hardlink_refuses_cross_volume_before_staging(tmp_path,monkeypatch):
    other='C:' if tmp_path.drive.upper()!='C:' else 'D:'
    target=Path(other+'/MetaClaw/tmp')/('field-storage-control-'+tmp_path.name)
    monkeypatch.setattr(stage,'prepare_request',lambda **k:(dict(limits={}),[]))
    with pytest.raises(ValueError,match='same volume'):
        stage.run_stage(mode='frequency',out=target,assembly_operation=tmp_path,
            source_root=tmp_path,python_executable=sys.executable)
    assert not target.exists()


@pytest.mark.parametrize('scenario',['success','worker_failure','descendant','lease_verify','lease_close','job_close'])
def test_owned_worker_and_lease_closure_faults(tmp_path,monkeypatch,scenario):
    from metaclaw_core import owned_process
    import psutil,shutil
    out=tmp_path/'operation';mesh=tmp_path/'mesh';save(mesh/'inputs/prepared-cad.json',{})
    limits=dict(output_bytes=2**30,receipt_reserve_bytes=2**20,committed_memory_bytes=stage.MEMORY,
        required_free_disk_bytes=2**30,wall_seconds=7200,cleanup_seconds=60)
    request=dict(limits=limits,input_bytes=1,mode='frequency',candidate_id='fresh',member='new',mesh_directory=str(mesh))
    monkeypatch.setattr(stage,'prepare_request',lambda **k:(request,[(mesh/'inputs/prepared-cad.json','packet')]))
    monkeypatch.setattr(stage.owner,'_capture_source',lambda *a,**k:[])
    monkeypatch.setattr(psutil,'virtual_memory',lambda:type('M',(),{'available':2**40})())
    monkeypatch.setattr(shutil,'disk_usage',lambda p:type('D',(),{'free':2**40})())
    class Process:
        def create_time(self):return 1.
        def memory_info(self):return type('M',(),{'rss':1024})()
    monkeypatch.setattr(psutil,'Process',lambda p:Process())
    leases=[]
    class Lease:
        def __init__(self,*a,**k):self.calls=0;self.closed=False;leases.append(self)
        def __enter__(self):return self
        def verify(self):
            self.calls+=1
            if scenario=='lease_verify' and self.calls>1:raise TimeoutError('lease verification interrupted')
            return dict(files=[])
        def close(self):
            self.closed=True
            if scenario=='lease_close':raise OSError('lease close failed')
    monkeypatch.setattr(stage,'ReadOnlyInputs',Lease)
    class Child:
        pid=123;killed=False;closed=False
        def poll(self):return 1 if self.killed or scenario=='worker_failure' else 0
        def kill(self):self.killed=True
        def close(self):
            self.closed=True
            if scenario=='job_close':raise OSError('job close failed')
        def resource_usage(self):return {}
    child=Child()
    def launch(*a,**k):save(out/'stage-result.json',dict(status='frequency_completed',candidate_id='fresh'));return child
    monkeypatch.setattr(owned_process,'popen',launch)
    monkeypatch.setattr(stage.owner,'_job_ids',lambda c:[123,124] if scenario=='descendant' and not c.killed else [])
    result=stage.run_stage(mode='frequency',out=out,assembly_operation=tmp_path,source_root=tmp_path,python_executable=sys.executable)
    assert child.closed and leases[0].closed
    if scenario=='success':assert result['status']=='frequency_completed_clean' and result['failure'] is None
    else:assert result['failure'] and result['status']!='frequency_completed_clean'
    if scenario=='descendant':assert child.killed
    if scenario=='job_close':assert not result['cleanup']['all_owned_processes_gone']
    if scenario=='lease_close':assert result['status']=='cleanup_unknown' and not result['cleanup']['input_leases_closed']
    assert json.loads((out/'completion.json').read_text())==result
