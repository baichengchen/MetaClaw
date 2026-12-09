"""Finite source-only spatial lifecycle controls, never a field dispatch."""
import json,sys
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_inverse import candidate_spatial_stage60 as s


def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_default_only_displays_bounded_proposal(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(s,'run_stage',lambda **kw:pytest.fail('Dispatch'))
    assert s.main([])==0 and not list(tmp_path.iterdir())
    value=json.loads(capsys.readouterr().out)
    assert value['status']=='proposal_only' and not value['dispatched']
    assert value['limits']['committed_memory_bytes']==256*2**30 and value['limits']['total_seconds']==7260


def test_prior_original_file_identity_must_survive_complete_reader_and_composer(tmp_path):
    file=tmp_path/'original';file.write_bytes(b'x')
    row=dict(path=str(file),volume_serial=3,file_index=4,bytes=1,write_time_100ns=5)
    a=tmp_path/'a';b=tmp_path/'b'
    for root in (a,b):
        put(root/'allocation.json',dict(input_file_identities=[row]))
        put(root/'input-lease.json',dict(files=[row],share_read_only=True,write_and_delete_denied=True))
    prior=s._prior_identities((a,b));s.verify_prior_identities([row],prior)
    for key in ('file_index','bytes','write_time_100ns'):
        with pytest.raises(ValueError,match='no longer'):s.verify_prior_identities([{**row,key:99}],prior)
    put(b/'allocation.json',dict(input_file_identities=[{**row,'write_time_100ns':6}]))
    put(b/'input-lease.json',dict(files=[{**row,'write_time_100ns':6}],share_read_only=True,write_and_delete_denied=True))
    with pytest.raises(ValueError,match='between stages'):s._prior_identities((a,b))


def test_peak_includes_all_original51_maps_snapshot_pair_and_output():
    metadata=dict(candidate_summary=dict(mixed_after_caps=1000,tetrahedra=20,exterior_triangles=8,electric_before_caps=50),
        bank_reservations=dict(original_topology_materials=4096,embedding_times6=1000,gradient_times6=2000))
    limits=dict(memory_terms=dict(restore_peak=20*2**30,resident=10*2**30),wrapper_resident_bytes=2**30)
    result=s.spatial_forecast(metadata,limits)
    assert result['spatial_workspace_bytes']==result['extractor_snapshot_upper_bytes']+51*16*1017+32*1000+64*20+1024*2**20
    assert result['estimated_peak_bytes']==21*2**30
    assert result['result_bytes_upper']==32*1000+64*20+128*8+128*2**20
    limits['memory_terms']['resident']=256*2**30
    with pytest.raises(MemoryError):s.spatial_forecast(metadata,limits)


@pytest.mark.parametrize('scenario',['clean','failure','timeout','descendant','job_close','lease_verify','lease_close'])
def test_owned_spatial_cleanup_and_original_lease_on_every_path(tmp_path,monkeypatch,scenario):
    from metaclaw_core import owned_process
    import psutil,shutil
    if s.os.name!='nt' or sys.version_info[:3]!=(3,11,7):pytest.skip('Configured Windows owner')
    inp=tmp_path/'original';inp.write_bytes(b'original');out=tmp_path/'operation';start=s.time.monotonic();clock=[start]
    request=dict(candidate_id='candidate',inputs=[dict(path=str(inp),bytes=8)],input_bytes=8,original_identity_requirements={})
    monkeypatch.setattr(s,'prepare_request',lambda **kw:request)
    monkeypatch.setattr(s.owner,'_capture_source',lambda *a,**kw:[])
    monkeypatch.setattr(s.time,'monotonic',lambda:clock[0])
    original=s.InventoryCheckpoint;monkeypatch.setattr(s,'InventoryCheckpoint',lambda *a,**kw:original(*a,clock=lambda:clock[0],**kw))
    monkeypatch.setattr(psutil,'virtual_memory',lambda:type('M',(),{'available':1024*2**30})())
    monkeypatch.setattr(shutil,'disk_usage',lambda p:type('D',(),{'free':1024*2**30})())
    class P:
        def create_time(self):return 1.
        def memory_info(self):return type('M',(),{'rss':1024})()
    monkeypatch.setattr(psutil,'Process',lambda pid:P())
    leases=[]
    class Lease:
        def __init__(self,paths,**kw):assert paths==[str(inp)];self.closed=False;self.verified=0;leases.append(self)
        def __enter__(self):return self
        def verify(self):
            self.verified+=1
            if scenario=='lease_verify' and self.verified>1:raise ValueError('Changed input')
            return dict(files=[{'path':str(inp),'bytes':8}],total_bytes=8)
        def close(self):
            self.closed=True
            if scenario=='lease_close':raise OSError('Input handle close failed')
    monkeypatch.setattr(s,'ReadOnlyInputs',Lease)
    class Child:
        pid=76543;returncode=None;killed=False;closed=False
        def poll(self):
            if self.killed:self.returncode=1;return 1
            if scenario=='timeout':clock[0]=start+s.LIMITS['work_seconds']+1;return None
            self.returncode=7 if scenario=='failure' else 0;return self.returncode
        def kill(self):self.killed=True
        def resource_usage(self):return {'test':1024}
        def close(self):
            self.closed=True
            if scenario=='job_close':raise OSError('Job close failed')
    child=Child();spawned=[]
    def ids(value):return [child.pid,987] if scenario in ('timeout','descendant') and not child.killed else []
    monkeypatch.setattr(s.owner,'_job_ids',ids)
    def popen(argv,**kw):
        spawned.append((argv,kw));put(out/'stage-result.json',dict(status='spatial_completed',mode='spatial',candidate_id='candidate',
            native_calls=0,gpu_calls=0));return child
    monkeypatch.setattr(owned_process,'popen',popen)
    result=s.run_stage(out=out,composition_operation=tmp_path/'composition',frequency_hz=60e9,member='B',paired_library=tmp_path/'paired.dll',
        source_root=tmp_path,python_executable=sys.executable)
    assert len(spawned)==1 and child.closed and leases[0].closed and inp.read_bytes()==b'original'
    assert spawned[0][1]['max_memory_bytes']==256*2**30 and spawned[0][1]['env']['CUDA_VISIBLE_DEVICES']==''
    assert result==json.loads((out/'completion.json').read_text())
    if scenario=='clean':assert result['status']=='spatial_completed_clean' and result['cleanup']['input_leases_closed']
    else:assert result['failure'] is not None and result['status']!='spatial_completed_clean'
    if scenario=='lease_close':assert result['status']=='cleanup_unknown' and not result['cleanup']['input_leases_closed']
    if scenario=='lease_verify':assert result['cleanup']['input_leases_closed']
    if scenario in ('timeout','descendant'):assert child.killed
