"""Dependency-free dynamic contracts for a fresh routing candidate GPU stage.

This module does not connect, dispatch or qualify physics. Dimensions belong to
the newly completed assembly; the numerical sixteen-plus-one column convention
does not import any historical geometry or matrix. Symbolic memory estimates
must precede a separate factor allocation.
"""
from pathlib import Path
import array
import math
import os
import stat
import struct
import sys

GIB = 2**30
Q = 17
SCHEMA = 'metahz.rfic60-candidate-gpu-inputs/1'
SOURCE_IDS = ('B__E', 'C__E', 'CIN_P__CIN_T', 'CIN_N__CIN_T',
    'CBYP_P__CBYP_T', 'CBYP_N__CBYP_T', 'COUT_P__COUT_T', 'COUT_N__COUT_T',
    'RSTAB_P__RSTAB_N', 'RF_IN', 'VBIAS', 'RF_OUT', 'VCC',
    'Q1_BN__E', 'RSTAB_BN__RSTAB_N', 'TAP_SUB__TAP')
MEMBERS = ('routing-distributed-access-transparent-halo0p5-depth1-v1',
           'routing-distributed-access-transparent-halo0p5-depth1-v2')
GPU_NAME = 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition'
DRIVER_BYTES = 260424
REMOTE_PARENT = '/home/baicheng/metaclaw_runs'
REMOTE_PREFIX = 'rfic60-pro6000-candidate-'
LIBRARY_DIRS = (
 '/home/baicheng/metaclaw_runs/pngf-cudss-benchmark-20260906/venv/lib/python3.14/site-packages/nvidia/cu12/lib',
 '/home/baicheng/metaclaw_runs/pngf-cudss-benchmark-20260906/venv/lib/python3.14/site-packages/nvidia/cuda_runtime/lib',
 '/home/baicheng/metaclaw_runs/pngf-cudss-benchmark-20260906/venv/lib/python3.14/site-packages/nvidia/cublas/lib')


def integer(value, name, minimum=0):
    if type(value) is not int or not minimum <= value <= 2**63-1:
        raise ValueError('Finite exact integer required: '+name)
    return value


def exact(record, **fields):
    for key, want in fields.items():
        if type(record.get(key)) is not type(want) or record[key] != want:
            raise ValueError('Exact candidate GPU field required: '+key)


def validate_cleanup(record):
    """Require complete owned closure, including transport success and no errors."""
    if not isinstance(record,dict) or not isinstance(record.get('after'),dict):
        raise ValueError('Complete original GPU cleanup and after-ownership receipt required')
    # Successful owned cleanup emits no status/error fields. A later transport
    # failure may retain an earlier true ownership flag; that is still unknown.
    errors=('error','message','remote_stderr','status','failure','cleanup_errors',
            'close_error','input_lease_close_error')
    if any(key in scope for scope in (record,record['after']) for key in errors):
        raise ValueError('GPU cleanup retains error or unverified status evidence')
    exact(record,all_owned_processes_gone=True,remote_returncode=0)
    exact(record['after'],all_owned_processes_gone=True,supervisor_alive=False,live_children=[])
    return record


def regular(path, expected=None, maximum=None):
    info = Path(path).lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_size <= 0
            or expected is not None and info.st_size != expected
            or maximum is not None and info.st_size > maximum):
        raise ValueError('Bounded regular original file required: '+str(path))
    return info.st_size


def validate_binding(binding):
    if not isinstance(binding, dict):
        raise ValueError('Explicit candidate assembly binding required')
    exact(binding, schema=SCHEMA, source_columns=Q, physical_source_count=16,
          source_ids=list(SOURCE_IDS), numerical_source_profile='s1_full_16plus1_v1',
          executable_bytes=DRIVER_BYTES, assembly_complete=True,
          producer_array_readback_passed=True, producer_APF_readback_passed=True,
          producer_mixed_local_readback_passed=True, geometry_inherited=False,
          physical_qualification=False)
    if (binding.get('conditional_member') not in MEMBERS
            or not isinstance(binding.get('candidate_id'), str)
            or not 1 <= len(binding['candidate_id']) <= 256):
        raise ValueError('Explicit reviewed routing candidate identity required')
    for key in ('n', 'nnz', 'electric', 'auxiliary', 'cells'):
        integer(binding.get(key), key, 1)
    n, nnz, ne, nh, cells = (binding[k] for k in ('n','nnz','electric','auxiliary','cells'))
    if n != ne+nh+Q or not 3*cells <= nh <= 12*cells:
        raise ValueError('Complete original electric/auxiliary/cell dimensions required')
    counts = binding.get('cell_degree_counts')
    if not isinstance(counts, dict) or set(counts) != {'3','12'}:
        raise ValueError('Actual complete degree roster required')
    a, b = (integer(counts[k], 'cell_degree_'+k) for k in ('3','12'))
    if a+b != cells or 3*a+12*b != nh:
        raise ValueError('Original degree roster does not span every mixed cell')
    exponent = binding.get('auxiliary_exponent')
    if type(exponent) is not int or not -500 <= exponent <= 500:
        raise ValueError('Actual reciprocal congruence exponent required')
    f = binding.get('frequency_hz')
    if type(f) not in (int, float) or not math.isfinite(f) or f <= 0:
        raise ValueError('Actual positive finite assembly frequency required')
    exact(binding, apf_bytes=32+8*(n+1)+24*nnz+8*Q,
          sidecar_bytes=32+8*(cells+1), vector_bytes=n*16,
          state_bytes=n*Q*48, response_bytes=Q*Q*16)
    for key in ('apf_bytes','sidecar_bytes','vector_bytes','state_bytes'):
        integer(binding[key], key, 1)
    return binding


def resource_plan(binding, *, analysis_only, memory_mode='device',
                  device_bytes=90*GIB, host_bytes=48*GIB,
                  apf_limit_bytes=16*GIB):
    """Prospective finite envelopes; calling this never authorizes dispatch."""
    b = validate_binding(binding)
    if type(analysis_only) is not bool or memory_mode not in ('device','hybrid'):
        raise ValueError('Explicit analysis/factor and memory policy required')
    for key, value in (('device_bytes',device_bytes),('host_bytes',host_bytes),
                       ('apf_limit_bytes',apf_limit_bytes)):
        integer(value,key,1)
    if device_bytes > 90*GIB or host_bytes > 48*GIB or apf_limit_bytes > 32*GIB:
        raise MemoryError('PRO6000 closed device/host/APF ceilings exceeded')
    if b['apf_bytes'] > apf_limit_bytes:
        raise MemoryError('Actual APF exceeds explicitly selected staging ceiling')
    # Include all 51 raw vectors, the complete response and bounded metadata.
    native = 16*2**20 if analysis_only else b['state_bytes']+b['response_bytes']+16*2**20
    total = b['apf_bytes']+b['sidecar_bytes']+b['executable_bytes']+native+64*2**20
    native = ((native+GIB-1)//GIB)*GIB
    total = ((total+GIB-1)//GIB)*GIB+GIB
    return dict(analysis_only=analysis_only, memory_mode=memory_mode,
        device_bytes=device_bytes, host_bytes=host_bytes,
        host_headroom_bytes=4*GIB, device_headroom_bytes=GIB,
        apf_limit_bytes=apf_limit_bytes, state_bytes=b['state_bytes'],
        native_output_bytes=native, total_output_bytes=total,
        fresh_remote_disk_bytes=total+4*GIB, fresh_local_disk_bytes=total+4*GIB,
        stage_seconds=600, native_seconds=600 if analysis_only else 3600,
        download_seconds=60 if analysis_only else 2400, cleanup_seconds=60,
        execute=False)


def validate_plan(binding, plan):
    wanted = resource_plan(binding, analysis_only=plan.get('analysis_only'),
        memory_mode=plan.get('memory_mode'), device_bytes=plan.get('device_bytes'),
        host_bytes=plan.get('host_bytes'), apf_limit_bytes=plan.get('apf_limit_bytes'))
    if plan != wanted:
        raise ValueError('Exact independently derived candidate resource plan required')
    return plan


def admit_inputs(apf, sidecar, executable, binding, *, checkpoint):
    """Stream exact wire headers/offsets; coefficient replay belongs to producer."""
    if not callable(checkpoint):
        raise ValueError('Owned finite checkpoint required')
    b = validate_binding(binding); checkpoint()
    regular(apf,b['apf_bytes']); regular(sidecar,b['sidecar_bytes'])
    regular(executable,b['executable_bytes'])
    with Path(executable).open('rb') as stream:
        if stream.read(6) != b'\x7fELF\x02\x01':
            raise ValueError('Reviewed Linux64 generic-apf executable required')
    with Path(apf).open('rb') as stream:
        if stream.read(32) != struct.pack('<8sQQQ',b'MCAPF001',b['n'],b['nnz'],Q):
            raise ValueError('Actual original APF header differs')
        stream.seek(-8*Q,os.SEEK_END)
        if struct.unpack('<'+'Q'*Q,stream.read(8*Q)) != tuple(range(b['n']-Q,b['n'])):
            raise ValueError('Every original trailing source row required')
    counts = {'3':0,'12':0}; previous = None
    with Path(sidecar).open('rb') as stream:
        if stream.read(32) != struct.pack('<8sQQq',b'MCMLOC01',b['electric'],b['cells']+1,b['auxiliary_exponent']):
            raise ValueError('Actual original mixed-local header differs')
        remaining = b['cells']+1
        while remaining:
            checkpoint(); size = min(remaining,65536)
            offsets = array.array('q'); offsets.fromfile(stream,size)
            if sys.byteorder != 'little': offsets.byteswap()
            for value in offsets:
                if previous is None:
                    if value != 0: raise ValueError('Mixed offset starts at zero')
                else:
                    delta = str(value-previous)
                    if delta not in counts: raise ValueError('Every cell has exactly3 or12 auxiliary rows')
                    counts[delta] += 1
                previous = value
            remaining -= size
    if previous != b['auxiliary'] or counts != b['cell_degree_counts']:
        raise ValueError('Every original cell degree and auxiliary endpoint required')
    checkpoint()
    return dict(binding, input_wire_layout_verified=True,
        coefficient_replay_by_this_reader=False, physical_qualification=False)


def arguments(root, binding, plan):
    validate_plan(binding,plan); root=Path(root)
    args = [str(root/'generic-apf'),'--input',str(root/'original.apf'),
        '--output',str(root/'native'),'--device','0','--host-threads','1',
        '--device-bytes',str(plan['device_bytes']),
        '--device-headroom-bytes',str(plan['device_headroom_bytes']),
        '--host-bytes',str(plan['host_bytes']),'--state-bytes',str(binding['state_bytes']),
        '--output-bytes',str(plan['native_output_bytes']),
        '--seconds',str(plan['native_seconds']),'--source-columns',str(Q),
        '--mixed-local-layout',str(root/'mixed-local.bin')]
    args += ['--analyze-only'] if plan['analysis_only'] else ['--minimum-streamed-corrections','2']
    if plan['memory_mode']=='hybrid': args += ['--hybrid-memory']
    return args


def raw_artifact_roster(root, binding):
    """Exact extent only; full events and original-SI replay remain mandatory."""
    b=validate_binding(binding); root=Path(root)
    if {p.name for p in root.iterdir()} != {'states','response.bin','events.yaml'}:
        raise ValueError('Complete exact native output roster required')
    rows=[]; expected=set()
    for column in range(Q):
        name='column-1-'+str(column)
        for suffix in ('.state-high.bin','.state-low.bin','.rhs.bin'):
            filename=name+suffix; expected.add(filename)
            regular(root/'states'/filename,b['vector_bytes'])
            rows.append(dict(name='states/'+filename,bytes=b['vector_bytes']))
        expected.add(name+'.yaml'); regular(root/'states'/(name+'.yaml'),maximum=65536)
    if {p.name for p in (root/'states').iterdir()} != expected:
        raise ValueError('All17 complete high/low/RHS and metadata files required')
    regular(root/'response.bin',b['response_bytes']); regular(root/'events.yaml',maximum=2**20)
    return dict(all17_state_file_sizes_passed=True,raw_files=rows,
        total_raw_state_bytes=b['state_bytes'],independent_events_and_original_SI_readback_required=True,
        physical_qualification=False)
