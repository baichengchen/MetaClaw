"""Owned tiny-worker controls; none opens a native scientific packet."""
from pathlib import Path
import json
import os
import sys
import time

import psutil
import pytest
from metaclaw_solvers.rfic_inverse import replay60 as replay


def proof():
    return dict(schema='metahz.rfic60-portable-conditional-native-replay/1', candidate_id='source_fixture',
        independent_replay_passed=True, original_native_DC_replayed=True, all_six_devices_replayed=True,
        independent_native_columns=18, native_runs=0, factorization_runs=0,
        physical_interface_qualified=False, full_layout_RF_verified=False,
        physical_amplifier_qualified=False, joint_stability_admitted=False,
        frequencies_hz=[58e9,59e9,60e9,61e9,62e9])


@pytest.fixture
def study(tmp_path):
    scene={'candidate_id':'source_fixture'}
    root=tmp_path/'study'; root.mkdir(); (root/'candidate.json').write_text(json.dumps(scene))
    packet=tmp_path/'packet'; packet.mkdir()
    return root,packet,scene


def tiny(monkeypatch, body):
    # This source-owned test hook is never passed through a public request.
    monkeypatch.setattr(replay,'_worker_script',lambda:body)
    monkeypatch.setattr(replay,'_capture_sources',lambda destination,check:[])


def emit(extra=''):
    return ('from pathlib import Path\nimport json,time,os,sys\nroot=Path(__file__).parent\n'
            +extra+'\n(root/"verification.json").write_text('+repr(json.dumps(proof()))+')\n')


def run(study, **kwargs):
    root,packet,scene=study
    # Production admission charges the already-running caller as well as the
    # child. A broad pytest process retains other solvers' imports/fixtures;
    # reserve that measured parent plus a fixed 512 MiB tiny-worker allowance.
    # The 1 GiB denial control still exceeds the enforced child commitment.
    memory=psutil.Process().memory_info().rss+512*2**20
    return replay.run_owned_reader(packet,expected_scene=scene,memory_budget_bytes=memory,
        timeout_seconds=30,output=root/'attempt',**kwargs)


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_success_closed_worker_proof_and_create_only(study,monkeypatch):
    tiny(monkeypatch,emit('time.sleep(.1)'))
    result=run(study); row=result['supervision']
    assert result['verification']==proof()
    assert row['passed'] and row['assigned_before_resume'] and row['child_exit_code']==0
    assert row['remaining_owned_pids']==[] and row['worker_processes']==1 and row['native_launches']==0
    assert row['job_memory']['enforced_limit_bytes']==row['child_commit_limit_bytes']
    assert row['peak_parent_and_child_rss_bytes']>=row['peak_child_rss_bytes']>0
    with pytest.raises(FileExistsError):run(study)


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_timeout_preserves_failure_and_closes_child(study,monkeypatch):
    tiny(monkeypatch,'import time\ntime.sleep(120)\n')
    start=time.monotonic()
    with pytest.raises(replay.ReplayFailure,match='deadline') as error:run(study)
    row=error.value.receipt
    assert 18<=time.monotonic()-start<30
    assert row['passed'] is False and row['remaining_owned_pids']==[]
    assert (study[0]/'attempt/supervision.json').is_file()


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_commit_denial_worker_fails_without_large_allocation(study,monkeypatch):
    tiny(monkeypatch,'import time\ntime.sleep(.1)\na=bytearray(2**30)\n')
    with pytest.raises(replay.ReplayFailure) as error:run(study)
    assert error.value.receipt['remaining_owned_pids']==[]
    assert 'MemoryError' in (study[0]/'attempt/worker.log').read_text()


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_root_exit_closes_owned_descendant(study,monkeypatch):
    tiny(monkeypatch,emit('import subprocess\np=subprocess.Popen([sys.executable,"-I","-B","-c","import time;time.sleep(120)"])\n'
                          '(root/"descendant.json").write_text(json.dumps({"pid":p.pid}))\ntime.sleep(.2)'))
    row=run(study)['supervision']
    child=json.loads((study[0]/'attempt/descendant.json').read_text())['pid']
    assert any(p['pid']==child for p in row['process_identities'])
    assert row['remaining_owned_pids']==[]
    assert not psutil.pid_exists(child)


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_bad_proof_after_zero_exit_is_refused(study,monkeypatch):
    bad=proof();bad['native_runs']=False
    tiny(monkeypatch,emit().replace(repr(json.dumps(proof())),repr(json.dumps(bad))))
    with pytest.raises(replay.ReplayFailure,match='operation count') as error:run(study)
    assert error.value.receipt['child_exit_code']==0
    assert (study[0]/'attempt/verification.json').is_file()


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_inventory_failure_still_closes_exact_child(study,monkeypatch):
    tiny(monkeypatch,'from pathlib import Path\nimport time\nPath("started").write_text("yes")\ntime.sleep(120)\n')
    original=replay._inventory
    def fail(root):
        if (root/'started').exists():raise OSError('synthetic scan failure')
        return original(root)
    monkeypatch.setattr(replay,'_inventory',fail)
    with pytest.raises(replay.ReplayFailure,match='scan failure') as error:run(study)
    assert error.value.receipt['remaining_owned_pids']==[]
    assert (study[0]/'attempt/supervision.json').is_file()


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_capture_and_isolated_import_origins(study,monkeypatch):
    monkeypatch.setenv('PYTHONPATH',str(study[0]/'unavailable-external-source'))
    bootstrap=replay._worker_script()
    body='''from metaclaw_solvers.rfic_inverse import native_evidence60
import json
rows={name:str(module.__file__) for name,module in sys.modules.items()
      if name.split('.')[0] in {'metaclaw_core','metaclaw_hfss','metaclaw_solvers','metamaxwell','simulation'}}
assert rows and all(Path(value).resolve().is_relative_to(source) for value in rows.values())
try:
    import metaclaw_hfss.unbound_replay_member
except ImportError as exc:
    assert str(exc).startswith('Captured source absent: metaclaw_hfss'), exc
else:
    raise AssertionError('Uncaptured HFSS import succeeded')
(root/'import-origins.json').write_text(json.dumps(rows))
(root/'verification.json').write_text(PROOF)
'''.replace('PROOF',repr(json.dumps(proof())))
    monkeypatch.setattr(replay,'_worker_script',lambda:bootstrap.replace('_worker(root)',body))
    result=run(study)
    assert result['supervision']['passed']
    names=json.loads((study[0]/'attempt/import-origins.json').read_text())
    assert 'metaclaw_solvers.rfic_inverse.native_evidence60' in names
    assert (study[0]/'attempt/source-roster.json').is_file()


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_actual_worker_bootstrap_stops_on_absent_scientific_inputs(study):
    with pytest.raises(replay.ReplayFailure) as error:run(study)
    row=error.value.receipt
    assert row['worker_processes']==1 and row['remaining_owned_pids']==[]
    log=(study[0]/'attempt/worker.log').read_text()
    assert 'Original' not in log or 'Traceback' in log
    assert 'Confined bounded evidence file required' in log
    assert 'Captured source absent' not in log and 'PermissionError' not in log


@pytest.mark.parametrize('change',[
    {'candidate_id':'wrong'}, {'independent_native_columns':17}, {'all_six_devices_replayed':False},
    {'physical_amplifier_qualified':True}, {'frequencies_hz':[60e9]}, {'native_runs':True},
])
def test_proof_negative_controls(change):
    row=proof();row.update(change)
    with pytest.raises(ValueError):replay._validate_proof(row,{'candidate_id':'source_fixture'})


@pytest.mark.parametrize('seconds',[0,29,601,float('nan'),True])
def test_invalid_allocation_has_no_output(study,seconds):
    root,packet,scene=study
    with pytest.raises(ValueError):
        replay.run_owned_reader(packet,expected_scene=scene,memory_budget_bytes=768*2**20,
            timeout_seconds=seconds,output=root/'attempt')
    assert not (root/'attempt').exists()


def test_unresolved_packet_reparse_is_rejected_before_resolve(study,monkeypatch):
    from types import SimpleNamespace
    root,packet,scene=study
    original_lstat=Path.lstat; original_resolve=Path.resolve
    def lstat(path,*args,**kwargs):
        info=original_lstat(path,*args,**kwargs)
        if path==packet:
            return SimpleNamespace(st_mode=info.st_mode,st_file_attributes=0x400)
        return info
    def resolve(path,*args,**kwargs):
        if path==packet:raise AssertionError('Original redirect was hidden by resolve')
        return original_resolve(path,*args,**kwargs)
    monkeypatch.setattr(Path,'lstat',lstat)
    monkeypatch.setattr(Path,'resolve',resolve)
    with pytest.raises(ValueError,match='Redirected'):run(study)
    assert not (root/'attempt').exists()


@pytest.mark.skipif(os.name!='nt',reason='Pinned Windows owned Job route')
def test_final_output_inventory_can_refuse_after_valid_proof(study,monkeypatch):
    tiny(monkeypatch,emit('time.sleep(.1)'))
    original_inventory=replay._inventory;original_popen=replay.owned_process.popen
    created=[]
    def popen(*args,**kwargs):
        child=original_popen(*args,**kwargs);created.append(child);return child
    def inventory(root):
        if created and created[0]._job is None:return replay.OUTPUT_BYTES
        return original_inventory(root)
    monkeypatch.setattr(replay.owned_process,'popen',popen)
    monkeypatch.setattr(replay,'_inventory',inventory)
    with pytest.raises(replay.ReplayFailure) as error:run(study)
    row=error.value.receipt
    assert row['child_exit_code']==0 and row['remaining_owned_pids']==[]
    assert 'Final output ceiling exceeded' in row['cleanup_errors']
    assert (study[0]/'attempt/verification.json').is_file()


def test_input_admission_is_inside_whole_call_deadline(study,monkeypatch):
    from types import SimpleNamespace
    offset=[0.];clock=time.monotonic;original=replay._regular
    monkeypatch.setattr(replay,'time',SimpleNamespace(monotonic=lambda:clock()+offset[0],sleep=time.sleep))
    def regular(path):
        original(path)
        if path.name=='candidate.json':offset[0]=25.
    monkeypatch.setattr(replay,'_regular',regular)
    with pytest.raises(replay.ReplayFailure,match='deadline') as error:run(study)
    row=error.value.receipt
    assert row['worker_processes']==0 and row['elapsed_seconds']>=25
    assert row['remaining_owned_pids']==[]
