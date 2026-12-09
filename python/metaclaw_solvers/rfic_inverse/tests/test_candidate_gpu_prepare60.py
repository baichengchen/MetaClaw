"""Finite preparation policy and an owned sleep-child deadline, no solver calls."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

import pytest

from metaclaw_solvers.rfic_inverse import candidate_gpu_prepare60 as prepare
from metaclaw_solvers.rfic_inverse.tests.test_candidate_gpu_contract60 import binding


def allocation(policy=prepare.DEFAULT_POLICY):
    limits=prepare.preparation_limits(policy)
    return dict(schema=prepare.SCHEMA,preparation_policy=policy,limits=limits,
        started_monotonic=100.,deadline_monotonic=100.+limits['work_seconds'],
        aggregate_deadline_monotonic=100.+limits['work_seconds']+limits['cleanup_seconds'])


def completed(root,policy=prepare.DEFAULT_POLICY):
    a=allocation(policy);limits=a['limits'];b=binding()
    operation=root/'original-producer';executable=root/'original-executable';ac=root/'original-ac'
    a.update(assembly_operation=str(operation),executable=str(executable),ac_operation=str(ac))
    proof=dict(schema='metahz.rfic60-routing-complete-native-lineage/1',candidate_id=b['candidate_id'],
        original_geometry_descriptor_equal=True,complete_original_basis_current_DC_AC_replayed=True,
        native_terminal_columns=18,independent_native_readback_passed=True,native_runs=0,
        factorizations=0,physical_qualification=False,AC_operation=str(ac))
    records={'allocation.json':a,
        'completion.json':dict(schema=prepare.SCHEMA,status='gpu_prepared_clean',dispatched=True,
            returncode=0,failure=None,native_dispatch=False,preparation_policy=policy,
            preparation_limits=limits,elapsed_seconds=55.,
            cleanup=dict(reaped=True,remaining_owned_pids=[],cleanup_errors=[])),
        'prepared-inputs.json':dict(schema=prepare.SCHEMA,status='gpu_prepared',native_dispatch=False,
            native_lineage_readback_passed=True,binding=b,native_lineage=proof,
            preparation_policy=policy,preparation_limits=limits,
            assembly_operation=str(operation),executable=str(executable),
            apf=str(operation/'outputs/apf/original.apf'),sidecar=str(operation/'outputs/mixed-local.bin'))}
    for name,value in records.items():(root/name).write_text(json.dumps(value))
    return records


def test_default_and_named_policy_change_only_fresh_work_time():
    default=prepare.preparation_limits();large=prepare.preparation_limits(prepare.FULL_HISTORY_POLICY)
    assert default==prepare.LIMITS and default['work_seconds']==1200
    assert large==dict(default,work_seconds=3600)
    assert large['memory_bytes']==16*2**30 and large['cleanup_seconds']==30
    large['output_bytes']=1
    assert prepare.preparation_limits(prepare.FULL_HISTORY_POLICY)['output_bytes']==256*2**20
    with pytest.raises(ValueError):prepare.preparation_limits('unbounded')


@pytest.mark.parametrize('policy',[prepare.DEFAULT_POLICY,prepare.FULL_HISTORY_POLICY])
def test_proposal_cli_never_dispatches(policy,tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prepare,'run_prepare',lambda **kw:pytest.fail('Proposal dispatched'))
    assert prepare.main(['--preparation-policy',policy])==0
    value=json.loads(capsys.readouterr().out)
    assert value['preparation_policy']==policy and value['limits']==prepare.preparation_limits(policy)
    assert not value['native_dispatch'] and list(tmp_path.iterdir())==[]


def test_explicit_cli_propagates_selected_fresh_policy(monkeypatch,capsys):
    calls=[]
    monkeypatch.setattr(prepare,'run_prepare',lambda **kw:(calls.append(kw) or dict(status='gpu_prepared_clean')))
    args=['--prepare','--preparation-policy',prepare.FULL_HISTORY_POLICY]
    for name in ('out','assembly-operation','ac-operation','executable','source-root','python-executable'):
        args.extend(['--'+name,name])
    assert prepare.main(args)==0 and calls[0]['preparation_policy']==prepare.FULL_HISTORY_POLICY
    capsys.readouterr()


def test_full_history_requires_complete_verified_v2_binding_and_packet():
    b=binding();ready={'binding':b}
    packet=dict(scene=dict(family_id='ce-nx10-distributed-access-return-v2',candidate_id=b['candidate_id']),
        descriptor=dict(member=b['conditional_member']))
    prepare._admit_policy(prepare.FULL_HISTORY_POLICY,ready,packet)
    old=deepcopy(ready);old['binding']['conditional_member']='routing-distributed-access-transparent-halo0p5-depth1-v1'
    prepare._admit_policy(prepare.DEFAULT_POLICY,old)
    with pytest.raises(ValueError,match='routing v2'):prepare._admit_policy(prepare.FULL_HISTORY_POLICY,old)
    packet['scene']['family_id']='unreviewed-family'
    with pytest.raises(ValueError,match='packet'):prepare._admit_policy(prepare.FULL_HISTORY_POLICY,ready,packet)
    bad=deepcopy(ready);bad['binding']['producer_APF_readback_passed']=False
    with pytest.raises(ValueError):prepare._admit_policy(prepare.FULL_HISTORY_POLICY,bad)


@pytest.mark.parametrize('key,value',[
    ('preparation_policy',prepare.DEFAULT_POLICY),('deadline_monotonic',3701.),
    ('aggregate_deadline_monotonic',3731.),('started_monotonic',float('nan'))])
def test_worker_refuses_changed_policy_or_deadline_before_replay(tmp_path,key,value,monkeypatch):
    from metaclaw_solvers.rfic_inverse import candidate_gpu_inputs60 as inputs
    a=allocation(prepare.FULL_HISTORY_POLICY);a[key]=value
    path=tmp_path/'allocation.json';path.write_text(json.dumps(a))
    monkeypatch.setattr(inputs,'prepare_inputs',lambda *a,**kw:pytest.fail('Invalid allocation replayed'))
    with pytest.raises(ValueError):prepare._worker(path)


@pytest.mark.parametrize('policy',[prepare.DEFAULT_POLICY,prepare.FULL_HISTORY_POLICY])
def test_read_prepared_binds_all_three_policy_receipts(tmp_path,policy):
    rows=completed(tmp_path,policy)
    assert prepare.read_prepared(tmp_path)['preparation_policy']==policy
    rows['prepared-inputs.json']['preparation_policy']='changed'
    (tmp_path/'prepared-inputs.json').write_text(json.dumps(rows['prepared-inputs.json']))
    with pytest.raises(ValueError):prepare.read_prepared(tmp_path)


@pytest.mark.parametrize('fault',['allocation_limit','completion_policy','elapsed','v1'])
def test_closed_readback_refuses_changed_policy_limits_or_family(tmp_path,fault):
    rows=completed(tmp_path,prepare.FULL_HISTORY_POLICY)
    if fault=='allocation_limit':rows['allocation.json']['limits']['memory_bytes']+=1
    elif fault=='completion_policy':rows['completion.json']['preparation_policy']=prepare.DEFAULT_POLICY
    elif fault=='elapsed':rows['completion.json']['elapsed_seconds']=3630.001
    else:rows['prepared-inputs.json']['binding']['conditional_member']='routing-distributed-access-transparent-halo0p5-depth1-v1'
    for name,value in rows.items():(tmp_path/name).write_text(json.dumps(value))
    with pytest.raises(ValueError):prepare.read_prepared(tmp_path)


@pytest.mark.parametrize('field',['assembly_operation','executable','AC_operation','apf','sidecar'])
def test_prepared_original_paths_cannot_cross_bind_to_another_operation(tmp_path,field):
    rows=completed(tmp_path,prepare.FULL_HISTORY_POLICY)
    ready=rows['prepared-inputs.json']
    target=ready['native_lineage'] if field=='AC_operation' else ready
    target[field]=str(tmp_path/'other-operation'/field)
    (tmp_path/'prepared-inputs.json').write_text(json.dumps(ready))
    with pytest.raises(ValueError,match='differs from allocation'):prepare.read_prepared(tmp_path)


@pytest.mark.parametrize('field',['assembly_operation','executable','ac_operation'])
def test_original_allocation_path_changes_are_rejected(tmp_path,field):
    rows=completed(tmp_path)
    rows['allocation.json'][field]=str(tmp_path/'different-original')
    (tmp_path/'allocation.json').write_text(json.dumps(rows['allocation.json']))
    with pytest.raises(ValueError,match='differs from allocation'):prepare.read_prepared(tmp_path)


@pytest.mark.skipif(os.name!='nt' or sys.version_info[:3]!=(3,11,7),reason='Configured Windows Job control')
@pytest.mark.parametrize('policy',[prepare.DEFAULT_POLICY,prepare.FULL_HISTORY_POLICY])
def test_actual_owned_job_deadline_retains_16g_and_clean_failure(tmp_path,monkeypatch,policy):
    """Only a sleeping Python child runs; short test deadline exercises cleanup."""
    from metaclaw_core import owned_process
    original_popen=owned_process.popen;original_guard=prepare.InventoryCheckpoint
    requested=[];spawned=[];start=time.monotonic()
    def guard(*args,**kwargs):
        requested.append(dict(kwargs))
        return original_guard(*args,**dict(kwargs,deadline=time.monotonic()+.35))
    def capture(source,target,checkpoint):target.mkdir(parents=True);return []
    def popen(args,**kwargs):
        spawned.append(dict(args=args,memory=kwargs['max_memory_bytes']))
        return original_popen([sys.executable,'-B','-c','import time; time.sleep(10)'],**kwargs)
    monkeypatch.setattr(prepare,'InventoryCheckpoint',guard)
    monkeypatch.setattr(prepare,'_capture_source',capture)
    monkeypatch.setattr(owned_process,'popen',popen)
    out=tmp_path/'owned-preparation-control'
    result=prepare.run_prepare(out=out,assembly_operation=tmp_path/'unused-assembly',
        ac_operation=tmp_path/'unused-ac',executable=tmp_path/'unused-gpu-executable',
        source_root=tmp_path,python_executable=sys.executable,preparation_policy=policy)
    assert result['status']=='gpu_preparation_failed' and result['dispatched']
    assert result['failure']['type']=='TimeoutError'
    assert result['cleanup']['reaped'] and result['cleanup']['remaining_owned_pids']==[]
    assert result['cleanup']['cleanup_errors']==[]
    assert spawned[0]['memory']==16*2**30
    assert result['cleanup']['job_usage']['enforced_limit_bytes']==16*2**30
    limits=prepare.preparation_limits(policy);a=json.loads((out/'allocation.json').read_text())
    assert prepare._allocation_limits(a)==limits
    assert start+limits['work_seconds']<=requested[0]['deadline']<=time.monotonic()+limits['work_seconds']
    assert a['deadline_monotonic']==requested[0]['deadline']
    assert result['preparation_policy']==policy and result['preparation_limits']==limits
    assert time.monotonic()-start<15
