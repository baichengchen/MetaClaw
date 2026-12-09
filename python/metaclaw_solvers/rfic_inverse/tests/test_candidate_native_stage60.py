import json
from pathlib import Path
import sys

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_native_stage60 as stage
from metaclaw_solvers.rfic_inverse import routing60


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf8')


def basis(tmp_path):
    root=tmp_path/'basis';result=root/'result';result.mkdir(parents=True)
    write(root/'completion.json',dict(schema=stage.basis_owner.SCHEMA,status='static_basis_completed',dispatched=True,
        returncode=0,failure=None,result_directory=str(result.resolve()),
        cleanup=dict(reaped=True,remaining_owned_pids=[],cleanup_errors=[])))
    write(result/'basis-result.json',dict(correction_count=0,final_state_file='state-00.npz'))
    write(result/'candidate-binding.json',{})
    for name in ('refined-reduction-arrays.npz','state-00.npz'):
        with (result/name).open('xb') as stream:np.savez(stream,manufactured=np.ones(1))
    protocol=routing60.frozen_protocol(created_at='2026-09-29T10:00:00.000+00:00')
    packet=dict(candidate_id='manufactured_owner_control',scene=dict(routing_protocol=protocol))
    write(root/'inputs/prepared-cad.json',packet);write(root/'inputs/cad-result.json',{})
    write(root/'inputs/original-mesh-arrays.json',{})
    with (root/'inputs/original-mesh-arrays.npz').open('xb') as stream:np.savez(stream,manufactured=np.ones(1))
    policy=tmp_path/'policy.json';write(policy,dict(schema='metahz.rfic60-routing-bias-prospective-packet/1',
        status='source_prepared_no_native_execution',maximum_coupled_DC_evaluations=12,native_calls=0,
        physical_qualification=False,policy=stage.candidate.search_policy(protocol)))
    return root,policy


def test_default_has_no_native_dispatch(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(stage,'run_stage',lambda **kw:pytest.fail('Native dispatch'))
    assert stage.main([])==0
    value=json.loads(capsys.readouterr().out)
    assert value['native_dispatch'] is False and value['DC']['maximum_issued_points']==12
    assert value['AC']['maximum_AC_runs']==1 and value['AC']['maximum_issued_points']==1
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('field',['failure','cleanup','dispatched','returncode','result_directory'])
def test_original_basis_closure_cannot_be_replaced_by_state_presence(tmp_path,field):
    root,policy=basis(tmp_path);path=root/'completion.json';value=json.loads(path.read_text())
    changes=dict(failure={'message':'native failure'},cleanup={'reaped':True},dispatched=False,returncode=True,result_directory=str(tmp_path))
    value[field]=changes[field];write(path,value)
    with pytest.raises(ValueError,match='clean original'):stage._closed_basis(root)


def test_ac_requires_accepted_dc_and_never_treats_clean_stop_as_acceptance(tmp_path):
    root=tmp_path/'dc';write(root/'completion.json',dict(schema=stage.SCHEMA,mode='dc',status='dc_completed_clean',
        dispatched=True,returncode=0,failure=None,cleanup=dict(reaped=True,remaining_owned_pids=[],cleanup_errors=[])))
    write(root/'stage-result.json',dict(status='dc_campaign_completed',accepted_bias=False))
    with pytest.raises(ValueError,match='accepted DC'):stage._closed_dc(root)
    write(root/'stage-result.json',dict(status='dc_campaign_completed',accepted_bias=True))
    assert stage._closed_dc(root)[0]==root.resolve()


def test_changed_prefrozen_policy_refused_before_any_native(tmp_path):
    root,path=basis(tmp_path);policy=json.loads(path.read_text());packet=json.loads((root/'inputs/prepared-cad.json').read_text())
    stage.validate_policy(policy,packet['scene'])
    policy['policy']['maximum_upward_step_V']=.05
    with pytest.raises(ValueError,match='pre-frozen'):stage.validate_policy(policy,packet['scene'])


@pytest.mark.parametrize('scenario,expected',[('clean','dc_completed_clean'),('worker_failure','native_stage_failed'),
    ('timeout','native_stage_failed'),('descendant','native_stage_failed'),('close_failure','native_stage_failed')])
def test_actual_owner_logic_with_fake_worker_and_no_native_process(tmp_path,monkeypatch,scenario,expected):
    from metaclaw_core import owned_process
    import psutil,shutil
    if stage.os.name!='nt' or sys.version_info[:3]!=(3,11,7):pytest.skip('Configured Windows owner adapter')
    root,policy=basis(tmp_path);out=tmp_path/'operation';exe=tmp_path/'ngspice_con.exe';exe.write_bytes(b'non-executable fixture')
    monkeypatch.setattr(stage.process,'dependency_roster',lambda:[(exe,Path('bin/ngspice_con.exe'))])
    monkeypatch.setattr(stage,'_capture_source',lambda *a,**kw:[])
    monkeypatch.setattr(psutil,'virtual_memory',lambda:type('Memory',(),{'available':1024*2**30})())
    monkeypatch.setattr(shutil,'disk_usage',lambda p:type('Disk',(),{'free':1024*2**30})())
    begin=stage.time.monotonic();clock=[begin];spawned=[]
    monkeypatch.setattr(stage.time,'monotonic',lambda:clock[0])
    original_guard=stage.InventoryCheckpoint
    monkeypatch.setattr(stage,'InventoryCheckpoint',lambda *a,**kw:original_guard(*a,clock=lambda:clock[0],**kw))
    class Process:
        def create_time(self):return 1.
        def memory_info(self):return type('Memory',(),{'rss':1024})()
    monkeypatch.setattr(psutil,'Process',lambda pid:Process())
    class Child:
        pid=45678;returncode=None;killed=False;closed=False
        def poll(self):
            if self.killed:self.returncode=1;return 1
            if scenario=='timeout':clock[0]=begin+stage.DC_LIMITS['total_seconds']-stage.DC_LIMITS['cleanup_seconds']+1;return None
            self.returncode=5 if scenario=='worker_failure' else 0;return self.returncode
        def kill(self):self.killed=True
        def resource_usage(self):return dict(test_job=1024)
        def close(self):
            self.closed=True
            if scenario=='close_failure':raise OSError('Job close failed')
    child=Child()
    def ids(value):return [child.pid,999] if scenario in ('timeout','descendant') and not child.killed else []
    monkeypatch.setattr(stage,'_job_ids',ids);monkeypatch.setattr(stage.basis_owner,'_job_ids',ids)
    def popen(argv,**kw):
        spawned.append((argv,kw));write(out/'stage-result.json',dict(status='dc_campaign_completed',candidate_id='manufactured_owner_control',accepted_bias=False))
        return child
    monkeypatch.setattr(owned_process,'popen',popen)
    result=stage.run_stage(mode='dc',out=out,basis_operation=root,policy_path=policy,source_root=tmp_path,python_executable=sys.executable)
    assert len(spawned)==1 and child.closed and result['status']==expected
    env=spawned[0][1]['env']
    assert env['METACLAW_RFIC_NGSPICE']==str(out/'dependencies/bin/ngspice_con.exe')
    assert env['METACLAW_RFIC_DEPENDENCIES']==str(out/'dependencies/amplifier') and env['CUDA_VISIBLE_DEVICES']==''
    assert spawned[0][1]['max_memory_bytes']==stage.DC_LIMITS['committed_memory_bytes']
    assert json.loads((out/'completion.json').read_text())==result
    if scenario=='clean':assert result['failure'] is None and result['cleanup']['reaped']
    else:assert result['failure'] is not None
    if scenario in ('timeout','descendant'):assert child.killed
    if scenario=='close_failure':assert not result['cleanup']['reaped']


def test_original_basis_bytes_are_rechecked_without_rewriting_its_receipt(tmp_path):
    a=tmp_path/'original';b=tmp_path/'snapshot';a.write_bytes(b'abc');b.write_bytes(b'abc')
    row=dict(original=str(a),staged=str(b),bytes=3)
    stage._originals([row],lambda:None);a.write_bytes(b'xyz')
    with pytest.raises(ValueError,match='differ'):stage._originals([row],lambda:None)
    assert b.read_bytes()==b'abc'


def test_frozen_record_strips_only_fresh_numeric_context_and_field_arrays():
    reduction={'G_S':np.ones((26,26))};fields={'current_high':np.ones((4,3))}
    frozen=dict(accepted_bias=True,prepared_context=dict(reduction=reduction,descriptor={'exact':True}),
        current_field_observations=dict(field_arrays=fields,all_physical_objects_observed=True))
    record,arrays=stage._freeze_record(frozen)
    assert 'prepared_context' not in record and 'field_arrays' not in record['current_field_observations']
    assert arrays is fields and record['current_field_observations']['all_physical_objects_observed']
    assert frozen['prepared_context']['reduction'] is reduction and frozen['current_field_observations']['field_arrays'] is fields


@pytest.mark.parametrize('change',[{'status':'native_stage_failed'},{'returncode':False},
    {'cleanup':dict(reaped=True,remaining_owned_pids=[9],cleanup_errors=[])}, {'dispatched':False}])
def test_public_lineage_reader_rejects_unclosed_ac_before_any_equation_replay(tmp_path,monkeypatch,change):
    root=tmp_path/'ac'
    record=dict(schema=stage.SCHEMA,mode='ac',status='ac_completed_clean',dispatched=True,returncode=0,failure=None,
        cleanup=dict(reaped=True,remaining_owned_pids=[],cleanup_errors=[]));record.update(change)
    write(root/'completion.json',record)
    write(root/'stage-result.json',dict(status='ac_characterization_completed',native_processes=1,source_columns=18,
        frequencies_hz=[58e9,59e9,60e9,61e9,62e9],rebias=False,physical_qualification=False))
    write(root/'allocation.json',dict(limits=stage.AC_LIMITS))
    monkeypatch.setattr(stage,'_reopen_dc',lambda *a,**kw:pytest.fail('Unclosed operation reached equations'))
    with pytest.raises(ValueError,match='clean complete'):
        stage.read_completed_lineage(root,expected_scene={},expected_descriptor={},memory_budget_bytes=2**30,checkpoint=lambda:None)
