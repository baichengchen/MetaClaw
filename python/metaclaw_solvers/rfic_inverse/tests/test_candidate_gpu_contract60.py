"""No native calls: dynamic extents, complete columns and precise refusal."""
from copy import deepcopy
import struct

import pytest

from metaclaw_solvers.rfic_inverse import candidate_gpu_contract60 as gpu
from metaclaw_solvers.rfic_inverse import fem_apf60


def binding(*,electric=5,cells3=2,cells12=1,nnz=100):
    cells=cells3+cells12;aux=3*cells3+12*cells12;n=electric+aux+17
    return dict(schema=gpu.SCHEMA,candidate_id='new-routing-control',conditional_member=gpu.MEMBERS[1],
        frequency_hz=60e9,n=n,nnz=nnz,electric=electric,auxiliary=aux,cells=cells,
        source_columns=17,physical_source_count=16,source_ids=list(gpu.SOURCE_IDS),
        cell_degree_counts={'3':cells3,'12':cells12},auxiliary_exponent=19,
        numerical_source_profile='s1_full_16plus1_v1',executable_bytes=gpu.DRIVER_BYTES,
        apf_bytes=32+8*(n+1)+24*nnz+8*17,sidecar_bytes=32+8*(cells+1),
        vector_bytes=n*16,state_bytes=n*17*48,response_bytes=17*17*16,
        assembly_complete=True,producer_array_readback_passed=True,producer_APF_readback_passed=True,
        producer_mixed_local_readback_passed=True,geometry_inherited=False,physical_qualification=False)


def files(root,b):
    apf=root/'original.apf';sidecar=root/'mixed-local.bin';exe=root/'generic-apf'
    with apf.open('wb') as stream:
        stream.write(struct.pack('<8sQQQ',b'MCAPF001',b['n'],b['nnz'],17))
        stream.write(bytes(b['apf_bytes']-32-136))
        stream.write(struct.pack('<17Q',*range(b['n']-17,b['n'])))
    sizes=[3]*b['cell_degree_counts']['3']+[12]*b['cell_degree_counts']['12']
    offsets=[0]
    for v in sizes:offsets.append(offsets[-1]+v)
    sidecar.write_bytes(struct.pack('<8sQQq',b'MCMLOC01',b['electric'],b['cells']+1,19)
                       +struct.pack('<'+'q'*len(offsets),*offsets))
    exe.write_bytes(b'\x7fELF\x02\x01'+bytes(gpu.DRIVER_BYTES-6))
    return apf,sidecar,exe


def test_source_convention_has_no_omissions():
    assert gpu.SOURCE_IDS==fem_apf60.S1_SOURCE_IDS


def cleanup_record():
    return dict(mode='cancel',utc='2026-09-29T07:25:14.392+00:00',elapsed_seconds=.012,
        before=dict(supervisor_alive=False,live_children=[],all_owned_processes_gone=True),
        after=dict(supervisor_alive=False,live_children=[],all_owned_processes_gone=True),
        cancelled_groups=[],all_owned_processes_gone=True,remote_returncode=0)


def test_successful_original_owned_cleanup_grammar_is_preserved():
    row=cleanup_record();before=deepcopy(row)
    assert gpu.validate_cleanup(row) is row and row==before


@pytest.mark.parametrize('fault',['return','bool_return','missing_after','after_false','supervisor',
    'children','error','unverified','stderr','nested_error'])
def test_top_level_true_cannot_mask_incomplete_or_failed_cleanup(fault):
    row=cleanup_record()
    if fault=='return':row['remote_returncode']=1
    elif fault=='bool_return':row['remote_returncode']=False
    elif fault=='missing_after':row.pop('after')
    elif fault=='after_false':row['after']['all_owned_processes_gone']=False
    elif fault=='supervisor':row['after']['supervisor_alive']=True
    elif fault=='children':row['after']['live_children']=[{'pid':999}]
    elif fault=='error':row['error']='transport close failed'
    elif fault=='unverified':row['status']='cleanup-unverified'
    elif fault=='stderr':row['remote_stderr']='permission failure'
    elif fault=='nested_error':row['after']['error']='ownership census failed'
    before=deepcopy(row)
    with pytest.raises(ValueError):gpu.validate_cleanup(row)
    assert row==before and row['all_owned_processes_gone'] is True


def test_actual_dimensions_and_vector_larger_than_legacy256mib():
    b=binding(electric=6_000_000,cells3=700_000,cells12=800_000,nnz=500_000_000)
    assert b['vector_bytes']>256*2**20
    p=gpu.resource_plan(b,analysis_only=False)
    assert p['native_output_bytes']>=b['state_bytes']+b['response_bytes']+16*2**20
    assert p['total_output_bytes']>=b['apf_bytes']+b['sidecar_bytes']+p['native_output_bytes']
    assert p['execute'] is False


@pytest.mark.parametrize('key,value',[('n',True),('source_columns',16),('physical_source_count',17),
    ('cells',4),('auxiliary',19),('auxiliary_exponent',501),('frequency_hz',float('nan')),
    ('producer_APF_readback_passed',False),('geometry_inherited',True),('physical_qualification',True),
    ('conditional_member','old-family'),('state_bytes',16)])
def test_changed_original_contract_is_refused(key,value):
    b=binding();b[key]=value
    with pytest.raises(ValueError):gpu.validate_binding(b)


def test_all17_min2_and_separate_device_hybrid_symbolic_flags(tmp_path):
    b=binding();p=gpu.resource_plan(b,analysis_only=False)
    args=gpu.arguments(tmp_path,b,p)
    assert args[-2:]==['--minimum-streamed-corrections','2']
    assert args[args.index('--source-columns')+1]=='17'
    assert '--hybrid-memory' not in args and '--analyze-only' not in args
    symbolic=gpu.resource_plan(b,analysis_only=True,memory_mode='hybrid')
    args=gpu.arguments(tmp_path,b,symbolic)
    assert '--hybrid-memory' in args and '--analyze-only' in args
    assert '--minimum-streamed-corrections' not in args


def test_no_mutation_or_expanded_plan_admission():
    b=binding();p=gpu.resource_plan(b,analysis_only=False);p['execute']=True
    with pytest.raises(ValueError):gpu.validate_plan(b,p)
    with pytest.raises(MemoryError):gpu.resource_plan(b,analysis_only=False,device_bytes=91*gpu.GIB)


def test_complete_streamed_wire_layout_and_checkpoint(tmp_path):
    b=binding();paths=files(tmp_path,b);calls=[]
    got=gpu.admit_inputs(*paths,b,checkpoint=lambda:calls.append(True))
    assert got['input_wire_layout_verified'] and len(calls)>=3
    assert got['coefficient_replay_by_this_reader'] is False
    raw=bytearray(paths[1].read_bytes());raw[40:48]=struct.pack('<q',4);paths[1].write_bytes(raw)
    with pytest.raises(ValueError,match='exactly3 or12'):gpu.admit_inputs(*paths,b,checkpoint=lambda:None)


def test_missing_or_permuted_original_source_is_refused(tmp_path):
    b=binding();paths=files(tmp_path,b)
    with paths[0].open('r+b') as stream:
        stream.seek(-136,2);stream.write(struct.pack('<17Q',*reversed(range(b['n']-17,b['n']))))
    with pytest.raises(ValueError,match='source row'):gpu.admit_inputs(*paths,b,checkpoint=lambda:None)


def test_all51_artifacts_exact_extent_and_no_extra_state(tmp_path):
    b=binding();states=tmp_path/'states';states.mkdir()
    for i in range(17):
        for suffix in ('.state-high.bin','.state-low.bin','.rhs.bin'):
            (states/(f'column-1-{i}'+suffix)).write_bytes(bytes(b['vector_bytes']))
        (states/f'column-1-{i}.yaml').write_text('column: '+str(i))
    (tmp_path/'events.yaml').write_text('events: required')
    (tmp_path/'response.bin').write_bytes(bytes(b['response_bytes']))
    result=gpu.raw_artifact_roster(tmp_path,b)
    assert len(result['raw_files'])==51 and result['total_raw_state_bytes']==b['state_bytes']
    (states/'extra.bin').write_bytes(b'x')
    with pytest.raises(ValueError,match='All17'):gpu.raw_artifact_roster(tmp_path,b)
