"""Composition inventory and actual owner failure controls without native work."""
import json,sys
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_inverse import candidate_composition_stage60 as s


def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_default_is_proposal_without_readback_or_native(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(s,'run_stage',lambda **kw:pytest.fail('Dispatch'))
    assert s.main([])==0
    value=json.loads(capsys.readouterr().out)
    assert value['status']=='proposal_only' and not value['dispatched'] and not list(tmp_path.iterdir())
    assert value['limits']['total_seconds']==3660 and value['limits']['committed_memory_bytes']==16*2**30


def test_five_large_state_banks_extend_only_stat_lease_extent_not_resident_allocation():
    banks={str(i):51*210*2**20 for i in range(5)}
    rows=[dict(bytes=210*2**20,native_state=True) for _ in range(5*51)]
    rows.append(dict(bytes=3*2**30,native_state=False))
    extent=s._lease_extent(rows,banks)
    assert extent['input_bytes']>50*2**30 and extent['input_lease_ceiling_bytes']>60*2**30
    assert s.LIMITS['committed_memory_bytes']==16*2**30 and not extent['input_extent_is_resident_memory']
    with pytest.raises(ValueError,match='all51'):s._lease_extent(rows[:-2]+rows[-1:],banks)


@pytest.mark.parametrize('scenario',['clean','failure','timeout','descendant','job_close','lease_verify','lease_close'])
def test_owned_composition_closes_job_and_input_handles_on_every_path(tmp_path,monkeypatch,scenario):
    from metaclaw_core import owned_process
    import psutil,shutil
    if s.os.name!='nt' or sys.version_info[:3]!=(3,11,7):pytest.skip('Configured Windows owner')
    inp=tmp_path/'original';inp.write_bytes(b'original');out=tmp_path/'operation';start=s.time.monotonic();clock=[start]
    request=dict(candidate_id='candidate',member='member',ac_operation=str(tmp_path/'ac'),inputs=[dict(path=str(inp),bytes=8)],input_bytes=8)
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
    monkeypatch.setattr(s.owner,'_job_ids',ids);monkeypatch.setattr(s.basis,'_job_ids',ids)
    def popen(argv,**kw):
        spawned.append((argv,kw));put(out/'stage-result.json',dict(status='composition_completed',mode='composition',candidate_id='candidate',
            source_member='member',native_calls=0,gpu_calls=0,original_input_read_leases=True,physical_qualification=False));return child
    monkeypatch.setattr(owned_process,'popen',popen)
    result=s.run_stage(out=out,ac_operation=tmp_path/'ac',numerical_operations=['unused'],current_operations=[],source_root=tmp_path,python_executable=sys.executable)
    assert len(spawned)==1 and child.closed and leases[0].closed and inp.read_bytes()==b'original'
    assert spawned[0][1]['max_memory_bytes']==16*2**30 and spawned[0][1]['env']['CUDA_VISIBLE_DEVICES']==''
    assert result==json.loads((out/'completion.json').read_text())
    if scenario=='clean':assert result['status']=='composition_completed_clean' and result['cleanup']['input_leases_closed']
    else:assert result['failure'] is not None and result['status']!='composition_completed_clean'
    if scenario=='lease_close':assert result['status']=='cleanup_unknown' and not result['cleanup']['input_leases_closed']
    if scenario=='lease_verify':assert result['cleanup']['input_leases_closed']
    if scenario in ('timeout','descendant'):assert child.killed


@pytest.fixture
def inventory(tmp_path,monkeypatch):
    ac=tmp_path/'ac';dc=tmp_path/'dc';basis=tmp_path/'basis';assembly=tmp_path/'assembly';number=tmp_path/'number';gpu=tmp_path/'gpu';pdk=tmp_path/'pdk'
    for root in (ac,dc,basis,assembly,number,gpu):root.mkdir()
    packet=dict(scene={'candidate_id':'candidate'},descriptor={'member':'member'},pdk_root=str(pdk))
    put(ac/'completion.json',dict(schema=s.native.SCHEMA,mode='ac',status='ac_completed_clean',dispatched=True,returncode=0,
        failure=None,cleanup=dict(reaped=True,remaining_owned_pids=[],cleanup_errors=[])))
    original=tmp_path/'original';original.write_bytes(b'original')
    binding=[dict(original=str(original),staged=str(original),bytes=8)]
    put(ac/'allocation.json',dict(limits=s.native.AC_LIMITS,dc_operation=str(dc),basis_operation=str(basis),input_binding=binding))
    put(dc/'allocation.json',dict(input_binding=binding))
    for root in (ac,dc):
        (root/'worker.log').write_bytes(b'');put(root/'issued-001.json',dict(index=1,status='issued'))
    monkeypatch.setattr(s.native,'_closed_dc',lambda p:(dc,{}))
    monkeypatch.setattr(s.native,'_closed_basis',lambda p:(basis,{'final_state_file':'state-01.npz'}))
    put(basis/'completion.json',{})
    for name in ('basis-result.json','candidate-binding.json','refined-reduction-arrays.npz','state-01.npz'):put(basis/'result'/name,{})
    mesh=assembly/'inputs/mesh';put(mesh/'inputs/prepared-cad.json',packet)
    for name in ('completion.json','stage-result.json','assembly-result.json','outputs/assembly-metadata.json','outputs/assembly-result.json'):put(assembly/name,{})
    put(assembly/'allocation.json',dict(mode='assembly'))
    monkeypatch.setattr(s,'_assembly_packet',lambda p,c:(packet,mesh,assembly))
    monkeypatch.setattr(s.composition,'discretization_binding',lambda p,c:dict(base_assembly_operation=str(assembly),enrichment='manufactured'))
    allocation=dict(frequency_hz=60e9,expected_ac_operation=str(ac),assembly_operation=str(assembly),native_operation=str(gpu))
    monkeypatch.setattr(s.composition,'_closed',lambda path,mode,checkpoint:(number,allocation,{}))
    monkeypatch.setattr(s.composition,'load_fields',lambda *a,**kw:[])
    for name in s.NUMERICAL_FILES:put(number/name,{})
    put(number/'outputs/extra-current-independent.json',{'extra':True})
    put(number/'owned-native-lineage.json',dict(native_binding={'state_bytes':64}))
    raw=gpu/'remote/native/states/state.bin';raw.parent.mkdir(parents=True);raw.write_bytes(b'x'*64)
    from metaclaw_solvers.rfic_inverse import candidate_gpu_contract60 as contract
    monkeypatch.setattr(contract,'raw_artifact_roster',lambda root,binding:dict(total_raw_state_bytes=64,raw_files=[dict(name='states/state.bin',bytes=64)]))
    for name in ('completion.json','allocation.json','cleanup.json','remote/allocation.json','remote/envelope-result.json'):put(gpu/name,{})
    put(gpu/'download.json',dict(transfers=[dict(path='native/states/state.bin',bytes=64)]))
    put(pdk/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json',{})
    return dict(ac=ac,dc=dc,basis=basis,assembly=assembly,number=number,gpu=gpu,raw=raw)


def test_complete_stat_only_native_and_receipt_inventory(inventory):
    f=inventory;result=s.prepare_request(ac_operation=f['ac'],numerical_operations=[f['number']],current_operations=[],checkpoint=lambda:None)
    paths={r['path'] for r in result['inputs']}
    for path in (f['raw'],f['gpu']/'cleanup.json',f['gpu']/'remote/allocation.json',f['assembly']/'outputs/assembly-metadata.json',f['number']/'outputs/extra-current-independent.json'):
        assert str(path) in paths
    assert str(f['ac']/'worker.log') not in paths
    assert result['original_native_state_bytes']==64 and result['input_lease_ceiling_bytes']==16*2**30+64
    assert not result['input_extent_is_resident_memory'] and not result['large_Maxwell_and_GPU_states_copied']
    assert f['raw'].read_bytes()==b'x'*64


def test_prepare_refuses_mixed_base_before_job_or_field_loading(inventory,monkeypatch):
    f=inventory;other=f['number'].parent/'other-number';other.mkdir()
    def closed(path,mode,checkpoint):
        return Path(path),dict(frequency_hz=60e9 if Path(path)==f['number'] else 59e9,
            expected_ac_operation=str(f['ac']),assembly_operation=str(f['assembly']),native_operation=str(f['gpu'])),{}
    monkeypatch.setattr(s.composition,'_closed',closed)
    calls=[]
    def binding(path,checkpoint):
        calls.append(path)
        return dict(base_assembly_operation='first' if len(calls)==1 else 'second',enrichment='same')
    monkeypatch.setattr(s.composition,'discretization_binding',binding)
    monkeypatch.setattr(s.composition,'load_fields',lambda *a,**kw:pytest.fail('Mixed band reached field loading'))
    with pytest.raises(ValueError,match='one original base assembly'):
        s.prepare_request(ac_operation=f['ac'],numerical_operations=[f['number'],other],current_operations=[],checkpoint=lambda:None)


@pytest.mark.parametrize('change',['missing_state','wrong_extent','escape','missing_metadata'])
def test_incomplete_original_lease_inventory_refused(inventory,change):
    f=inventory
    if change=='missing_state':put(f['gpu']/'download.json',dict(transfers=[]))
    if change=='wrong_extent':put(f['gpu']/'download.json',dict(transfers=[dict(path='native/states/state.bin',bytes=65)]))
    if change=='escape':put(f['gpu']/'download.json',dict(transfers=[dict(path='../elsewhere',bytes=64)]))
    if change=='missing_metadata':(f['assembly']/'outputs/assembly-metadata.json').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):
        s.prepare_request(ac_operation=f['ac'],numerical_operations=[f['number']],current_operations=[],checkpoint=lambda:None)
