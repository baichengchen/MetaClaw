import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_maxwell_stage60 as stage


def record(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf8')


def mesh(directory):
    record(directory/'completion.json',dict(status='mesh_completed_clean',mode='mesh',dispatched=True,
        returncode=0,failure=None,cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[])))
    record(directory/'stage-result.json',dict(status='native_mesh_geometry_passed',candidate_id='fresh'))
    record(directory/'inputs/prepared-cad.json',dict(candidate_id='fresh'))
    for name in ('cad-result.json','cad-census.json','original-mesh-arrays.json','mesh-readback.json'):
        record(directory/name,{})
    with (directory/'original-mesh-arrays.npz').open('xb') as stream:np.savez(stream,stub=np.ones(1))
    return directory


@pytest.mark.parametrize('change',['exit_bool','failure','remaining','unclosed','wrong_candidate','wrong_mode'])
def test_mesh_gate_rejects_partial_or_foreign_execution_before_arrays(tmp_path,change):
    root=mesh(tmp_path/'mesh');path=root/'completion.json';c=json.loads(path.read_text())
    if change=='exit_bool':c['returncode']=False
    if change=='failure':c['failure']={'message':'failed'}
    if change=='remaining':c['cleanup']['remaining_owned_pids']=[123]
    if change=='unclosed':c['cleanup']['all_owned_processes_gone']=False
    if change=='wrong_mode':c['mode']='cad'
    if change=='wrong_candidate':record(root/'stage-result.json',dict(status='native_mesh_geometry_passed',candidate_id='old'))
    record(path,c)
    with pytest.raises(ValueError,match='clean exact-candidate'):stage._clean_mesh(root)


def native_bank(path):
    arrays={k:np.arange(1,dtype=np.int64) for k in stage.RAW_NAMES}
    arrays['nodes_um']=np.arange(12,dtype=float).reshape(4,3)
    arrays['node_tags']=np.arange(4,dtype=np.int64)
    arrays['cell_cad_volume_tags']=np.ones(1,np.int32)
    arrays['surface_cad_tags']=np.ones(1,np.int32)
    arrays['tetrahedra']=np.array([[0,1,2,3]],np.int64)
    arrays['surface_triangles']=np.array([[0,1,2]],np.int64)
    with path.open('xb') as stream:np.savez(stream,**arrays)
    metadata=dict(file=path.name,bytes=path.stat().st_size,
        arrays={name:dict(shape=list(a.shape),dtype=str(a.dtype)) for name,a in arrays.items()})
    return arrays,metadata


def test_native_archive_roundtrip_and_exact_header_before_body(tmp_path):
    path=tmp_path/'raw.npz';arrays,meta=native_bank(path)
    restored=stage._load_mesh_arrays(path,meta,checkpoint=lambda:None)
    for name,value in arrays.items():np.testing.assert_array_equal(restored[name],value)
    meta['arrays']['tetrahedra']['shape']=[999999999,4]
    with pytest.raises(ValueError,match='shape/type/order'):
        stage._load_mesh_arrays(path,meta,checkpoint=lambda:None)


def test_count_archive_detects_coefficient_and_duplicate_member_changes(tmp_path):
    path=tmp_path/'count.npz';a=dict(indices=np.array([0,1],np.int64),data=np.array([1.,2.]))
    stage._save_arrays(path,a,checkpoint=lambda:None,admit=lambda n:None)
    a['data'][1]=3.
    with pytest.raises(ValueError,match='coefficients differ'):stage._compare_arrays(path,a,checkpoint=lambda:None)
    with zipfile.ZipFile(path,'a') as archive:archive.writestr('unexpected.npy',b'junk')
    with pytest.raises(ValueError,match='archive differs'):stage._compare_arrays(path,a,checkpoint=lambda:None)


def test_count_default_is_metadata_and_never_dispatches(monkeypatch,capsys):
    monkeypatch.setattr(stage,'run_stage',lambda **kw:pytest.fail('Default dispatched'))
    assert stage.main([])==0
    value=json.loads(capsys.readouterr().out)
    assert value['native_dispatch'] is False and value['count']['native_calls']==0
    with pytest.raises(SystemExit):stage.main(['--count'])


def test_explicit_single_policy_count_has_one_bounded_policy_and_same_resource_ceilings(monkeypatch,capsys):
    captured=[]
    def run(**kwargs):
        captured.append(kwargs)
        return dict(status='count_completed_clean')
    monkeypatch.setattr(stage,'run_stage',run)
    assert stage.main(['--count','--enrichment',stage.maxwell.SOURCE_CAPS,'--out','new',
        '--mesh-directory','mesh','--source-root','python','--python',sys.executable])==0
    value=captured[0]
    assert stage._policy_roster(value['mode'],value['enrichment'])==(stage.maxwell.SOURCE_CAPS,)
    limits=stage._stage_limits(value['mode'],value['enrichment'])
    assert limits==dict(stage.COUNT_ALLOCATION,topology_policies=1)
    assert stage._policy_roster('count',None)==stage.maxwell.ENRICHMENTS
    for mode,enrichment in [('assembly',None),('count','unreviewed')]:
        with pytest.raises(ValueError,match='reviewed enrichment'):stage._stage_limits(mode,enrichment)


@pytest.mark.skipif(sys.version_info[:3]!=(3,11,7),reason='Pinned configured process adapter')
def test_staging_failure_is_closed_without_dispatch(tmp_path,monkeypatch):
    root=mesh(tmp_path/'mesh');out=tmp_path/'operation'
    def fail(*args,**kwargs):raise RuntimeError('staging interrupted')
    monkeypatch.setattr(stage.owner,'_capture_source',fail)
    import psutil,shutil
    monkeypatch.setattr(psutil,'virtual_memory',lambda:type('Memory',(),{'available':1024*2**30})())
    monkeypatch.setattr(shutil,'disk_usage',lambda p:type('Disk',(),{'free':1024*2**30})())
    result=stage.run_stage(mode='count',out=out,mesh_directory=root,source_root=tmp_path,python_executable=sys.executable)
    assert result['status']=='stage_failed_clean' and result['dispatched'] is False
    assert result['cleanup']['all_owned_processes_gone'] is True
    assert json.loads((out/'completion.json').read_text())==result
    with pytest.raises(FileExistsError):
        stage.run_stage(mode='count',out=out,mesh_directory=root,source_root=tmp_path,python_executable=sys.executable)


@pytest.mark.parametrize('event',['subprocess.Popen','socket.connect','os.system','os.posix_spawn'])
def test_maxwell_worker_cannot_dispatch_children_or_network(event):
    with pytest.raises(RuntimeError):stage.owner._execution_audit(event,())


def test_assembly_refuses_unclosed_or_foreign_count_before_capture(tmp_path):
    root=mesh(tmp_path/'mesh');count=tmp_path/'count'
    record(count/'completion.json',dict(status='count_completed_clean',returncode=0,failure=None,
        cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[])))
    record(count/'stage-result.json',dict(candidate_id='old'))
    with pytest.raises(ValueError,match='exact-candidate original count'):
        stage.run_stage(mode='assembly',out=tmp_path/'operation',mesh_directory=root,count_directory=count,
            enrichment=stage.maxwell.SOURCE_CAPS,source_root=tmp_path,python_executable=sys.executable)
    assert not (tmp_path/'operation').exists()


@pytest.mark.parametrize('scenario,expected',[
    ('success','count_completed_clean'),('worker_failure','stage_failed_clean'),
    ('owned_descendant','stage_failed_clean'),('timeout','stage_failed_clean'),
    ('census_failure','cleanup_unknown'),('close_failure','cleanup_unknown')])
def test_owned_lifecycle_faults_never_inherit_worker_success(tmp_path,monkeypatch,scenario,expected):
    """Exercise the actual supervisor around a fake worker; no process starts."""
    from metaclaw_core import owned_process
    import psutil
    import shutil
    if stage.os.name!='nt' or sys.version_info[:3]!=(3,11,7):pytest.skip('Pinned Windows owner adapter')
    root=mesh(tmp_path/'mesh');out=tmp_path/'operation';begin=stage.time.monotonic();clock=[begin];spawned=[]
    monkeypatch.setattr(stage.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(stage.owner,'_capture_source',lambda *a,**k:[])
    monkeypatch.setattr(psutil,'virtual_memory',lambda:type('Memory',(),{'available':1024*2**30})())
    monkeypatch.setattr(shutil,'disk_usage',lambda p:type('Disk',(),{'free':1024*2**30})())
    class Process:
        def create_time(self):return 17.
        def memory_info(self):return type('Memory',(),{'rss':1024})()
    monkeypatch.setattr(psutil,'Process',lambda pid:Process())
    class Child:
        pid=12345;killed=False;closed=False;returncode=None
        def poll(self):
            if self.killed:self.returncode=1;return 1
            if scenario=='timeout':clock[0]=begin+stage.COUNT_ALLOCATION['wall_seconds']+1;return None
            self.returncode=7 if scenario=='worker_failure' else 0
            return self.returncode
        def kill(self):self.killed=True
        def resource_usage(self):return dict(test_job_bytes=1024)
        def close(self):
            self.closed=True
            if scenario=='close_failure':raise OSError('owned close failed')
    child=Child()
    def census(c):
        assert c is child
        if scenario=='census_failure':raise OSError('kernel census unavailable')
        return [child.pid,999] if scenario in ('timeout','owned_descendant') and not child.killed else []
    def popen(argv,**kw):
        spawned.append((argv,kw))
        record(out/'stage-result.json',dict(status='count_completed',candidate_id='fresh'))
        return child
    monkeypatch.setattr(stage.owner,'_job_ids',census)
    monkeypatch.setattr(owned_process,'popen',popen)
    result=stage.run_stage(mode='count',out=out,mesh_directory=root,source_root=tmp_path,python_executable=sys.executable)
    assert len(spawned)==1 and child.closed and result['dispatched'] is True
    assert spawned[0][1]['max_memory_bytes']==stage.COUNT_ALLOCATION['committed_memory_bytes']
    assert result['status']==expected and json.loads((out/'completion.json').read_text())==result
    if scenario=='success':
        assert result['failure'] is None and result['returncode']==0
        assert result['cleanup']['remaining_owned_pids']==[] and result['cleanup']['all_owned_processes_gone']
    else:
        assert result['failure'] is not None
        assert result['status']!='count_completed_clean'
    if scenario in ('timeout','owned_descendant'):assert child.killed
    if scenario in ('census_failure','close_failure'):assert not result['cleanup']['all_owned_processes_gone']
    if scenario=='timeout':assert result['failure']['type']=='TimeoutError'


def test_input_copy_admission_before_target_and_bounded_timeout(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'z'*(2*2**20+5));target=tmp_path/'target'
    with pytest.raises(ValueError,match='Bounded regular'):
        stage._copy_input(source,target,maximum_bytes=2**20,checkpoint=lambda:None,admit=lambda n:None)
    assert not target.exists()
    def no_space(n):raise MemoryError('remaining output refused')
    with pytest.raises(MemoryError,match='remaining output'):
        stage._copy_input(source,target,maximum_bytes=3*2**20,checkpoint=lambda:None,admit=no_space)
    assert not target.exists()
    calls=[];reserved=[]
    def deadline():
        calls.append(1)
        if len(calls)==3:raise TimeoutError('staging deadline')
    with pytest.raises(TimeoutError,match='staging deadline'):
        stage._copy_input(source,target,maximum_bytes=3*2**20,checkpoint=deadline,admit=reserved.append)
    assert reserved==[source.stat().st_size] and target.stat().st_size==2**20
    assert source.stat().st_size==2*2**20+5


def test_input_copy_preserves_original_and_refuses_growth(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'abc');target=tmp_path/'copied';reserved=[]
    stage._copy_input(source,target,maximum_bytes=8,checkpoint=lambda:None,admit=reserved.append)
    assert target.read_bytes()==source.read_bytes()==b'abc' and reserved==[3]
    calls=[]
    def mutate():
        calls.append(1)
        if len(calls)==2:source.write_bytes(b'abcd')
    with pytest.raises(ValueError,match='grew'):
        stage._copy_input(source,tmp_path/'partial',maximum_bytes=8,checkpoint=mutate,admit=lambda n:None)
    assert (tmp_path/'partial').stat().st_size==0
