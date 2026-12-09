"""Dependency-free admission for separately identified HARP passive jobs.

This validates a discrete experiment. It does not turn an arbitrary discretized
die, material, port or region partition into a qualified physical model.
"""
from __future__ import annotations
from copy import deepcopy
import math
import re

BACKEND_ID='harp_v1'
DISPLAY_NAME='MetaHz HARP'
TECHNICAL_NAME='Hybrid Adaptive Response Propagation'
MODES=('direct','hybrid','hybrid_response','adaptive')
CASE_SCHEMA='metahz.harp-case/1'
RESULT_SCHEMA='metahz.harp-passive-result/1'
CHECKPOINT_SCHEMA='metahz.harp-checkpoint/1'
IMPLEMENTATION_REVISION='harp-production-correction-20260922-v1'
# Physical antenna identities are separate from the old discrete-fixture route.
ANTENNA_IMPLEMENTATION_REVISION='harp_v1-owned-antenna-yee-cpml-midpoint/20'
ANTENNA_CPU_ABI='harp_v1-owned-antenna-native-cpu/8'


def finite(value,name,positive=False):
    if type(value) not in (int,float) or not math.isfinite(value) or positive and value<=0:
        raise ValueError(f'{name} requires a finite'+(' positive' if positive else '')+' number')
    return value


def _keys(value,required,optional,name):
    if not isinstance(value,dict) or set(required)-set(value) or set(value)-set(required)-set(optional):
        raise ValueError(f'{name} has missing or unknown fields')


def _waveform(value):
    _keys(value,{'kind','center_s','width_s'},set(),'Waveform')
    if value['kind']!='gaussian':raise ValueError('Unsupported source waveform')
    finite(value['center_s'],'Pulse center')
    finite(value['width_s'],'Pulse width',True)


def validate_case(value):
    required={'schema','id','mesh','dt_s','steps'}
    optional={'family','revision','physical_scope','qualification_scope','accuracy',
        'frequencies_hz','sources','waveform','implicit_e_indices','monitor_e_indices',
        'initialization','expected_reuses','observations','status','reason','calibration',
        'reference','legal_edits','materials','admission','notes','comparison','execution'}
    _keys(value,required,optional,'HARP case')
    for key in ('materials', 'observations'):
        if key in value and value[key] not in (None, {}, []):
            raise ValueError(f'{key} is not implemented in this discrete case schema; use mesh coefficients and monitor_e_indices')
    if value['schema']!=CASE_SCHEMA:raise ValueError('Unsupported HARP case schema')
    if not isinstance(value['id'],str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,127}',value['id']):
        raise ValueError('Invalid case identifier')
    mesh=value['mesh']
    _keys(mesh,{'shape','spacing_m'}, {'epsilon_r','mu_r','conductivity_s_m','boundary'},'Mesh')
    shape=mesh['shape']
    if not isinstance(shape,list) or len(shape)!=3 or any(type(x) is not int or x<2 for x in shape):
        raise ValueError('Mesh shape requires three integers >=2')
    if math.prod(shape)>250000:raise ValueError('Mesh exceeds admitted bounded HARP cell count')
    spacing=mesh['spacing_m']
    if not isinstance(spacing,list) or len(spacing)!=3:raise ValueError('Three metric axes required')
    for n,axis in zip(shape,spacing):
        if isinstance(axis,list):
            if len(axis)!=n:raise ValueError('Metric axis must contain one width per cell')
            for v in axis:finite(v,'Cell width',True)
        else:finite(axis,'Cell width',True)
    if mesh.get('boundary','pec') not in ('pec','periodic'):
        raise ValueError('This revision admits PEC and periodic boundaries only; absorbing boundary unqualified')
    nx,ny,nz=shape
    ne=3*nx*ny*nz if mesh.get('boundary','pec')=='periodic' else nx*(ny-1)*(nz-1)+(nx-1)*ny*(nz-1)+(nx-1)*(ny-1)*nz
    nh=3*nx*ny*nz if mesh.get('boundary','pec')=='periodic' else (nx+1)*ny*nz+nx*(ny+1)*nz+nx*ny*(nz+1)
    for key in ('epsilon_r','mu_r','conductivity_s_m'):
        if key in mesh:
            vals=mesh[key] if isinstance(mesh[key],list) else [mesh[key]]
            if isinstance(mesh[key],list) and len(vals)!=(nh if key=='mu_r' else ne):
                raise ValueError(f'{key} array must match the independent staggered states')
            for item in vals:
                finite(item,key,key!='conductivity_s_m')
                if key=='conductivity_s_m' and item<0:raise ValueError('Negative conductivity is not passive')
    finite(value['dt_s'],'dt_s',True)
    if type(value['steps']) is not int or not 1<=value['steps']<=200000:
        raise ValueError('Steps outside finite admitted range 1..200000')
    for key in ('implicit_e_indices','monitor_e_indices'):
        if key in value:
            if (not isinstance(value[key],list) or len(value[key])>ne or
                    any(type(i) is not int or not 0<=i<ne for i in value[key])):
                raise ValueError(f'{key} requires bounded independent electric indices')
            if len(set(value[key]))!=len(value[key]):raise ValueError('Duplicate state index')
    sources=value.get('sources',[])
    if not isinstance(sources,list) or len(sources)>32:
        raise ValueError('Sources require a list of at most 32 independent directions')
    for source in sources:
        if isinstance(source,dict) and 'electric_indices' in source:
            _keys(source,{'electric_indices','amplitudes'},{'waveform'},'Distributed source')
            indices=source['electric_indices'];amps=source['amplitudes']
            if (not isinstance(indices,list) or not indices or len(indices)>ne or
                    any(type(i) is not int or not 0<=i<ne for i in indices) or indices!=sorted(set(indices)) or
                    not isinstance(amps,list) or len(amps)!=len(indices)):
                raise ValueError('Distributed source needs ordered indices and matched amplitudes')
            for a in amps:finite(a,'Source amplitude')
        else:
            _keys(source,{'electric_index','amplitude'},{'waveform'},'Source')
            if type(source['electric_index']) is not int or not 0<=source['electric_index']<ne:raise ValueError('Invalid source index')
            finite(source['amplitude'],'Source amplitude')
        if 'waveform' in source:_waveform(source['waveform'])
    f=value.get('frequencies_hz',[])
    if not isinstance(f,list) or len(f)>256:raise ValueError('Bounded frequency list required')
    for x in f:finite(x,'Frequency',True)
    if f!=sorted(set(f)):raise ValueError('Unique ordered frequencies required')
    init=value.get('initialization',{'kind':'zero'})
    _keys(init,{'kind'},{'amplitude_v_m','e','h','magnetic'},'Initialization')
    magnetic=init.get('magnetic','staggered_zero')
    if magnetic not in ('staggered_zero','staggered_arrays') or magnetic=='staggered_arrays' and init['kind']!='arrays':
        raise ValueError('Explicit staggered H arrays require arrays initialization; other initializers require staggered_zero')
    if init['kind'] not in ('zero','pec_tm110','arrays'):raise ValueError('Unsupported initialization')
    if 'amplitude_v_m' in init:finite(init['amplitude_v_m'],'Initial amplitude')
    if init['kind']=='arrays':
        lanes=max(1,len(sources))
        if (ne+nh)*lanes>8*1024**2:
            raise ValueError('Initial arrays exceed the bounded 8-million-value admission')
        for field,count in (('e',ne),('h',nh)):
            rows=init.get(field)
            if (not isinstance(rows,list) or len(rows)!=count or
                    any(not isinstance(row,list) or len(row)!=lanes for row in rows)):
                raise ValueError('Initial arrays must match independent staggered state and source dimensions')
            for row in rows:
                for item in row:finite(item,'Initial array value')
        if magnetic=='staggered_zero' and any(item!=0 for row in init['h'] for item in row):
            raise ValueError('Nonzero H at -dt/2 requires explicit magnetic=staggered_arrays')
    elif 'e' in init or 'h' in init:
        raise ValueError('Explicit state arrays require arrays initialization')
    if 'waveform' in value:
        _waveform(value['waveform'])
    if any('waveform' not in source for source in sources) and 'waveform' not in value:
        raise ValueError('Driven case requires explicit waveform for every source')
    if type(value.get('expected_reuses',1)) is not int or value.get('expected_reuses',1)<1:
        raise ValueError('Positive integral expected reuse count required')
    execution=value.get('execution',{'device':'cpu','precision':'float32'})
    _keys(execution,{'device','precision'},{'chunk_size','cuda_graph','spectral_precision','output_format',
        'record_history','memory_limits','evidence_reuse','evidence_store','cuda_kernel'},'Execution')
    if 'evidence_reuse' in execution and type(execution['evidence_reuse']) is not bool:
        raise ValueError('evidence_reuse must be boolean')
    if 'evidence_store' in execution and (not isinstance(execution['evidence_store'],str) or not execution['evidence_store'].strip()):
        raise ValueError('evidence_store must be a non-empty directory path')
    if execution.get('cuda_kernel','stencil') not in ('stencil','sparse'):
        raise ValueError('cuda_kernel must be the owned stencil or the sparse composition')
    if execution['device'] not in ('cpu','cuda') or execution['precision'] not in ('float32','float64'):
        raise ValueError('Unsupported execution device or precision')
    if type(execution.get('chunk_size',64)) is not int or not 1<=execution.get('chunk_size',64)<=256:
        raise ValueError('Bounded execution chunk size must be in 1..256')
    for name in ('cuda_graph','record_history'):
        if name in execution and type(execution[name]) is not bool:raise ValueError(name+' must be boolean')
    if execution.get('spectral_precision','complex64') not in ('complex64','complex128'):
        raise ValueError('Spectral precision must be explicitly complex64 or complex128')
    if execution.get('output_format','arrays') not in ('arrays','json','none'):
        raise ValueError('Unknown requested field output format')
    limits=execution.get('memory_limits',{})
    _keys(limits,set(),{'host_bytes','device_bytes','storage_bytes'},'Memory limits')
    for name,amount in limits.items():
        cap=(4 if name=='storage_bytes' else 8)*1024**3
        if type(amount) is not int or not 0<amount<=cap:raise ValueError('Memory limit exceeds whole-job admission cap')
    result=deepcopy(value)
    result['execution']=deepcopy(execution)
    result['execution'].setdefault('spectral_precision','complex64' if execution['precision']=='float32' else 'complex128')
    result['execution'].setdefault('chunk_size',64)
    result['execution'].setdefault('cuda_graph',True)
    result['execution'].setdefault('output_format','arrays')
    result['execution'].setdefault('record_history',False)
    result['execution'].setdefault('evidence_reuse',True)
    result['execution'].setdefault('cuda_kernel','stencil')
    return result
