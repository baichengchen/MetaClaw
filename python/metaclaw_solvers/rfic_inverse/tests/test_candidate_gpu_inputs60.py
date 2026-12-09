"""Small numerical transport controls; source reconstruction is mocked explicitly."""
from copy import deepcopy
import json
import os
import struct
import zipfile

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_gpu_inputs60 as inputs
from metaclaw_solvers.rfic_inverse import candidate_gpu_contract60 as gpu
from metaclaw_solvers.rfic_inverse import candidate_maxwell_io60 as io
from metaclaw_solvers.rfic_inverse import candidate_stages60 as stages
from metaclaw_solvers.rfic_inverse.tests.test_candidate_maxwell_io60 import assembled


@pytest.fixture
def operation(tmp_path,assembled,monkeypatch):
    bundle=deepcopy(assembled)
    bundle['space'].bound['conditional_member']=gpu.MEMBERS[1]
    root=tmp_path/'operation';root.mkdir()
    result=io.retain_assembly(bundle,root/'outputs',memory_budget_bytes=2**30,output_budget_bytes=2**30,
        checkpoint=lambda:None,admit=lambda size:None)
    packet=dict(candidate_id=result['candidate_id'],member=gpu.MEMBERS[1])
    source=root/'inputs/mesh/inputs';source.mkdir(parents=True)
    (source/'prepared-cad.json').write_text(json.dumps(packet))
    closed=dict(status='assembly_completed_clean',mode='assembly',dispatched=True,returncode=0,
        failure=None,physical_qualification=False,cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[]))
    (root/'completion.json').write_text(json.dumps(closed))
    stage=dict(status='assembly_completed',candidate_id=packet['candidate_id'],source_member=packet['member'],native_calls=0,physical_qualification=False)
    (root/'stage-result.json').write_text(json.dumps(stage))
    (root/'assembly-result.json').write_text(json.dumps(result))
    exe=tmp_path/'generic-apf';exe.write_bytes(b'\x7fELF\x02\x01'+bytes(gpu.DRIVER_BYTES-6))
    calls=[]
    def source_control(packet,*,checkpoint):
        calls.append('manufactured_source_reconstruction');checkpoint()
    monkeypatch.setattr(stages,'validate_cad_packet',source_control)
    return root,exe,calls


def test_exact_new_dimensions_from_complete_original_transport(operation):
    root,exe,calls=operation
    result=inputs.prepare_inputs(root,exe,checkpoint=lambda:None)
    b=result['binding'];assert b['n']==b['electric']+b['auxiliary']+17
    assert b['cells']==2 and b['cell_degree_counts']=={'3':0,'12':2}
    assert calls==['manufactured_source_reconstruction']
    assert result['native_dispatch'] is False and result['complete_coefficient_replay_by_this_reader'] is False


@pytest.mark.parametrize('change',['wrapper_failure','cleanup_unknown','degree','scaling','sidecar','source_order','stage_result'])
def test_fresh_original_binding_changes_refused(operation,change):
    root,exe,_=operation;output=root/'outputs'
    if change in ('wrapper_failure','cleanup_unknown'):
        path=root/'completion.json';r=json.loads(path.read_text())
        if change=='wrapper_failure':r['status']='stage_failed_clean';r['failure']={'type':'Error'}
        else:r['cleanup']['remaining_owned_pids']=[123]
        path.write_text(json.dumps(r))
    elif change in ('degree','scaling'):
        path=output/('original_topology_materials.npz' if change=='degree' else 'congruence.npz')
        with np.load(path,allow_pickle=False) as archive:bank={k:archive[k] for k in archive.files}
        bank['plan__auxiliary_sizes' if change=='degree' else 'row_exponents'][0]+=1
        with path.open('wb') as stream:np.savez(stream,**bank)
    elif change=='sidecar':
        with (output/'mixed-local.bin').open('r+b') as stream:
            stream.seek(40);stream.write(struct.pack('<q',777))
    elif change=='source_order':
        path=output/'apf/manifest.json';r=json.loads(path.read_text());r['source_order'][0]='foreign';path.write_text(json.dumps(r))
    else:
        path=root/'assembly-result.json';r=json.loads(path.read_text());r['source_columns']=16;path.write_text(json.dumps(r))
    with pytest.raises(ValueError):inputs.prepare_inputs(root,exe,checkpoint=lambda:None)


def test_cancel_before_any_input_read(operation):
    root,exe,_=operation
    def cancelled():raise TimeoutError('owned readback deadline')
    with pytest.raises(TimeoutError):inputs.prepare_inputs(root,exe,checkpoint=cancelled)


@pytest.fixture
def frequency_operation(operation,assembled,monkeypatch):
    """Real two-cell frequency coefficients and NTFS links; manufactured source."""
    if os.name!='nt':pytest.skip('Original Windows hardlink identities required')
    from metaclaw_solvers.rfic_inverse import candidate_frequency60 as frequency
    from metaclaw_solvers.rfic_inverse import candidate_maxwell60 as core
    root,exe,calls=operation;bundle=deepcopy(assembled)
    bundle['space'].bound['conditional_member']=gpu.MEMBERS[1]
    monkeypatch.setattr(core,'prepare_candidate',lambda *a,**k:bundle['space'])
    packet=json.loads((root/'inputs/mesh/inputs/prepared-cad.json').read_text())
    rebound=frequency.restore_candidate({}, {}, {}, {'member':packet['member']},
        {'candidate_id':packet['candidate_id']},root/'outputs',enrichment=core.SOURCE_CAPS,
        binding_memory_bytes=2**30,memory_budget_bytes=2**30,preparation_timeout_seconds=30,
        checkpoint=lambda:None,pdk_root=root)
    target=root.parent/'frequency';target.mkdir()
    receipt=frequency.retain_frequency(rebound,59e9,target/'outputs',memory_budget_bytes=2**30,
        output_budget_bytes=2**30,checkpoint=lambda:None,admit=lambda n:None,
        shared_banks_directory=root/'outputs')
    source=target/'inputs/mesh/inputs';source.mkdir(parents=True)
    (source/'prepared-cad.json').write_text(json.dumps(packet))
    closed=json.loads((root/'completion.json').read_text());closed.update(mode='frequency',status='frequency_completed_clean')
    stage=json.loads((root/'stage-result.json').read_text());stage.update(status='frequency_completed',frequency_hz=59e9)
    allocation=dict(mode='frequency',assembly_operation=str(root),candidate_id=packet['candidate_id'],
        member=packet['member'],frequency_hz=59e9,native_dispatch=False,physical_qualification=False)
    for name,value in [('completion.json',closed),('stage-result.json',stage),('assembly-result.json',receipt),('allocation.json',allocation)]:
        (target/name).write_text(json.dumps(value))
    return root,target,exe


def test_exact_fresh_frequency_and_original_hardlinks_admitted(frequency_operation):
    root,target,exe=frequency_operation
    value=inputs.prepare_inputs(target,exe,checkpoint=lambda:None)
    assert value['producer_operation_kind']=='frequency'
    assert value['reference_assembly_operation']==str(root)
    assert value['frequency_shared_banks_verified'] and value['binding']['frequency_hz']==59e9
    assert value['binding']['cells']==2 and not value['native_dispatch']


@pytest.mark.parametrize('change',['failed_base','missing_bank','foreign_source','copied_bank','changed_identity','unknown_mode'])
def test_frequency_requires_clean_original_and_unchanged_link_identity(frequency_operation,change):
    root,target,exe=frequency_operation
    if change=='failed_base':
        path=root/'completion.json';value=json.loads(path.read_text());value['failure']={'type':'Error'}
    elif change=='unknown_mode':
        path=target/'completion.json';value=json.loads(path.read_text());value['mode']='arbitrary'
    elif change=='copied_bank':
        path=target/'outputs/epsilon_mass.npz';data=path.read_bytes();path.unlink();path.write_bytes(data)
        with pytest.raises(ValueError):inputs.prepare_inputs(target,exe,checkpoint=lambda:None)
        return
    else:
        path=target/'outputs/assembly-metadata.json';value=json.loads(path.read_text());bank=value['shared_bank_files']['epsilon_mass']
        if change=='missing_bank':del value['shared_bank_files']['epsilon_mass']
        elif change=='foreign_source':bank['source']=str(root/'outputs/sigma_mass.npz')
        else:bank['identity']['file_index']+=1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):inputs.prepare_inputs(target,exe,checkpoint=lambda:None)


@pytest.fixture
def copied_frequency_operation(frequency_operation):
    root,target,exe=frequency_operation
    for name in io.SHARED_FREQUENCY_BANKS:
        path=target/'outputs'/(name+'.npz');data=path.read_bytes();path.unlink();path.write_bytes(data)
    # The ZIP envelope may differ while every original typed member is exact.
    with zipfile.ZipFile(target/'outputs/epsilon_mass.npz','a') as archive:
        archive.comment=b'distinct copied archive envelope'
    path=target/'outputs/assembly-metadata.json';value=json.loads(path.read_text())
    value.pop('shared_bank_files');path.write_text(json.dumps(value))
    path=target/'allocation.json';value=json.loads(path.read_text());value['frequency_storage_policy']='copy'
    path.write_text(json.dumps(value))
    return root,target,exe


def test_explicit_frequency_copies_compare_all_typed_members(copied_frequency_operation):
    root,target,exe=copied_frequency_operation
    assert (root/'outputs/epsilon_mass.npz').read_bytes()!=(target/'outputs/epsilon_mass.npz').read_bytes()
    result=inputs.prepare_inputs(target,exe,checkpoint=lambda:None)
    assert result['frequency_storage_policy']=='copy'
    assert result['frequency_unchanged_banks_verified'] and not result['frequency_shared_banks_verified']
    assert result['binding']['frequency_hz']==59e9 and result['reference_assembly_operation']==str(root)


@pytest.mark.parametrize('change',['coefficient','topology','missing_member','false_link_claim','unknown_policy','undeclared_copy','retained_hardlink'])
def test_frequency_copy_changes_or_undeclared_policy_refused(copied_frequency_operation,change):
    root,target,exe=copied_frequency_operation
    if change in ('coefficient','topology','missing_member'):
        name='original_topology_materials' if change=='topology' else 'epsilon_mass'
        path=target/'outputs'/(name+'.npz')
        with np.load(path,allow_pickle=False) as archive:bank={k:archive[k] for k in archive.files}
        if change=='coefficient':bank['data'][0]+=1.
        elif change=='topology':bank['geometry__nodes_m'][0,0]+=1e-9
        else:bank.pop('indices')
        with path.open('wb') as stream:np.savez(stream,**bank)
    elif change=='false_link_claim':
        path=target/'outputs/assembly-metadata.json';value=json.loads(path.read_text());value['shared_bank_files']={}
        path.write_text(json.dumps(value))
    elif change=='retained_hardlink':
        path=target/'outputs/epsilon_mass.npz';path.unlink();os.link(root/'outputs/epsilon_mass.npz',path)
    else:
        path=target/'allocation.json';value=json.loads(path.read_text())
        if change=='unknown_policy':value['frequency_storage_policy']='automatic'
        else:value.pop('frequency_storage_policy')
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):inputs.prepare_inputs(target,exe,checkpoint=lambda:None)


def test_copied_bank_stream_checkpoint_is_bounded(tmp_path):
    values=np.arange(300000,dtype=np.float64);paths=[tmp_path/'a.npz',tmp_path/'b.npz']
    for path in paths:
        with path.open('wb') as stream:np.savez(stream,data=values)
    calls=[]
    def stop():
        calls.append(True)
        if len(calls)==3:raise TimeoutError('owned copy comparison deadline')
    with pytest.raises(TimeoutError):inputs._same_bank(paths[0],paths[1],{'data':dict(shape=[300000],dtype='<f8',fortran=False)},3*2**20,stop)
    assert len(calls)==3


@pytest.mark.parametrize('fault',[None,'target_order','declared_order','coefficient'])
def test_original_fortran_source_gram_requires_exact_order_and_payload(tmp_path,fault):
    """Actual retained bank profile:16x16 float64 normalized_source_gram, F order."""
    source=np.asfortranarray(np.arange(256,dtype=np.float64).reshape(16,16))
    target=source.copy(order='F')
    if fault=='target_order':target=np.array(target,order='C')
    elif fault=='coefficient':target[7,11]+=1.
    paths=[tmp_path/'original.npz',tmp_path/'copied.npz']
    for path,value in zip(paths,(source,target)):
        with path.open('wb') as stream:np.savez(stream,normalized_source_gram=value)
    declared={'normalized_source_gram':dict(shape=[16,16],dtype='<f8',fortran=fault!='declared_order')}
    if fault is None:
        inputs._same_bank(*paths,declared,2**20,lambda:None)
    else:
        with pytest.raises(ValueError):inputs._same_bank(*paths,declared,2**20,lambda:None)
