"""Original device-memory cuDSS analysis replay with complete mixed-local reserve.

No execution, factorization or physical qualification is inferred. Hybrid mode
is deliberately refused until its different event roster is independently read.
"""
from pathlib import Path
import math,stat
from metaclaw_core.yaml_io import load_all

BACKEND='metaclaw.pngf-preparation-cudss.v2'
ORDER=[('metaclaw.generic-apf-driver/1','admitted',None),
 (BACKEND,'environment','completed'),(BACKEND,'input','started'),(BACKEND,'input','completed'),
 (BACKEND,'host_memory_policy','configured_before_analysis'),(BACKEND,'upload','started'),(BACKEND,'upload','completed'),
 (BACKEND,'analysis','started'),(BACKEND,'analysis','completed'),(BACKEND,'memory_admission',None),
 (BACKEND,'cleanup','started'),(BACKEND,'cleanup','completed'),(BACKEND,'complete','analyzed_only'),
 (BACKEND,'backend_close','completed'),('metaclaw.generic-apf-analysis/1','analysis_completed',None)]

def integer(value,name,minimum=0):
    if type(value) is not int or not minimum<=value<=2**63-1:raise ValueError('Invalid native integer '+name)
    return value
def finite(value,name):
    if type(value) not in (int,float) or not math.isfinite(value) or value<0:raise ValueError('Invalid native finite value '+name)
    return value
def exact(row,**fields):
    for key,want in fields.items():
        got=row.get(key)
        if type(got) is not type(want) or got!=want:raise ValueError('Native field mismatch: '+key)

def recovery_reserve(n,q,cells):
    """Compiled mixed-local Policy::workspace_bytes plus streamed high/low/RHS."""
    integer(n,'n',1);integer(q,'q',1);integer(cells,'cells',1)
    mixed=4096+64*(cells+1)
    reserve=n*48+q*q*16+mixed
    integer(reserve,'complete recovery reserve',1)
    return reserve,mixed

def validate_records(records,expected):
    if not isinstance(records,list) or len(records)!=len(ORDER):raise ValueError('Complete closed analysis-only event roster required')
    for index,(row,(schema,stage,state)) in enumerate(zip(records,ORDER)):
        if not isinstance(row,dict):raise ValueError('Native event mapping required')
        exact(row,schema=schema,stage=stage)
        if state is not None:exact(row,state=state)
        if schema==BACKEND:
            exact(row,frequency_sequence=0 if index==1 else 1)
            finite(row.get('elapsed_seconds'),'elapsed_seconds')
            integer(row.get('native_process_peak_rss_bytes'),'native_process_peak_rss_bytes')
        if 'physical_qualification' in row:exact(row,physical_qualification=False)
    elapsed=[r['elapsed_seconds'] for r in records if r['schema']==BACKEND]
    if any(b<a for a,b in zip(elapsed,elapsed[1:])):raise ValueError('Native backend chronology reversed')
    admit,env,inp,policy,memory,clean,complete,close,final=(records[i] for i in (0,1,3,4,9,11,12,13,14))
    n=integer(expected['n'],'n',1);nnz=integer(expected['nnz'],'nnz',1);q=integer(expected['q'],'q',1)
    device=integer(expected['device_bytes'],'device_bytes',1);host=integer(expected['host_bytes'],'host_bytes',1)
    head=integer(expected['headroom_bytes'],'headroom_bytes');sources=integer(expected['source_columns'],'source_columns',1)
    exact(admit,original_CSR_unchanged=True,D_exactly_zero=True,physical_qualification=False,
        device_budget_bytes=device,host_budget_bytes=host,untracked_device_headroom_bytes=head)
    exact(env,device=0,device_name='NVIDIA RTX PRO 6000 Blackwell Workstation Edition',cudss_version='0.8.0',hybrid_memory_mode=False,hybrid_execute_mode=False,
        matching=False,multi_gpu=False,reordering='nested_dissection',factorization='general',symbolic_reuse=False,factor_reuse=False,
        requested_host_threads=1,threading_library='',device_allocation_budget_bytes=device,host_admission_limit_bytes=host,
        untracked_device_headroom_bytes=head)
    exact(inp,n=n,nnz=nnz,schur_size=q,index_bytes=8,complex_value_bytes=16,explicit_zeros_preserved=True,
        input_array_bytes=8*(n+1)+24*nnz+8*q,output_bytes=16*q*q,
        application_device_array_bytes=8*(n+1)+24*nnz+32*n+16*q*q,
        application_device_reserved_bytes=8*(n+1)+24*nnz+32*n+16*q*q+head,
        untracked_device_headroom_bytes=head)
    exact(policy,use_cuda_register_memory=True)
    estimates=memory.get('estimates_int64')
    if not isinstance(estimates,list) or len(estimates)!=16:raise ValueError('Complete16-slot native estimates required')
    for i,v in enumerate(estimates):integer(v,'estimate'+str(i))
    factor=memory.get('factorization_admitted')
    if type(factor) is not bool:raise ValueError('Explicit memory admission boolean required')
    exact(memory,state='accepted' if factor else 'denied',hybrid_memory_mode=False,estimate_units='bytes')
    integer(memory.get('factor_lu_nnz'),'LU entries');integer(memory.get('factorization_flops_reported'),'flops')
    total=inp['application_device_reserved_bytes']+estimates[1]
    exact(memory,estimated_total_device_bytes=total,untracked_device_headroom_bytes=head,
        estimated_permanent_device_bytes=estimates[0],estimated_peak_device_bytes=estimates[1],
        estimated_permanent_host_bytes=estimates[2],estimated_peak_host_bytes=estimates[3],
        hybrid_estimated_minimum_device_bytes=estimates[4],hybrid_estimated_maximum_host_bytes=estimates[5])
    for key in ('hybrid_device_memory_min_bytes','conservative_total_host_bytes','coherent_recovery_host_reserved_bytes',
        'host_current_rss_bytes','host_available_bytes','additional_device_bytes_after_analysis','global_device_free_bytes',
        'cudss_allocator_limit_bytes','hybrid_device_memory_limit_bytes'):
        integer(memory.get(key),key)
    reserve,mixed_workspace=recovery_reserve(n,q,expected['cells'])
    exact(memory,coherent_recovery_host_reserved_bytes=reserve,
        conservative_total_host_bytes=memory['host_current_rss_bytes']+estimates[3]+q*q*16+reserve,
        hybrid_device_memory_limit_bytes=0,hybrid_device_memory_min_bytes=0)
    # The native input event does not publish device_before.free. Its allocator
    # ceiling is observable at upload start and must remain unchanged thereafter.
    allocator_limit=integer(records[5].get('cudss_allocator_limit_bytes'),'initial allocator limit',1)
    if allocator_limit>device-inp['application_device_reserved_bytes']:raise ValueError('Allocator exceeds declared total device budget')
    integer(memory.get('cudss_allocator_live_bytes'),'analysis allocator live bytes')
    exact(memory,cudss_allocator_limit_bytes=allocator_limit,
        additional_device_bytes_after_analysis=max(0,estimates[1]-memory['cudss_allocator_live_bytes'])+16*q*q+head)
    computed=(estimates[1]<=memory['cudss_allocator_limit_bytes'] and total<=device
        and memory['additional_device_bytes_after_analysis']<=memory['global_device_free_bytes']
        and memory['conservative_total_host_bytes']<=host
        and estimates[3]+q*q*16+reserve<=memory['host_available_bytes'])
    if computed is not factor:raise ValueError('Native factor-memory decision inconsistent with original quantities')
    exact(clean,cleanup_return_statuses_checked=True,frequency_data_released=True,persistent_stream_retained=True,cudss_allocator_live_bytes=0)
    exact(complete,factorization_executed=False,response_produced=False,state_recovery_executed=False,frequency_teardown_checked=True,physical_validation=False,cudss_allocator_live_bytes=0)
    exact(close,persistent_stream_teardown_checked=True)
    exact(final,analysis_completed=True,native_analysis_executed=True,factorization_executed=False,response_produced=False,
        state_recovery_executed=False,unknowns=n,selected_columns=q,prospective_source_columns=sources,
        future_state_bytes=n*sources*48,checked_native_close=True,physical_qualification=False,
        factorization_memory_admitted=factor,estimated_total_device_bytes=total,
        conservative_total_host_bytes=memory['conservative_total_host_bytes'],factor_lu_nnz=memory['factor_lu_nnz'],
        factorization_flops_reported=memory['factorization_flops_reported'],hybrid_minimum_device_bytes=memory['hybrid_device_memory_min_bytes'])
    if final.get('memory_estimates_bytes')!=estimates:raise ValueError('Final native estimates differ')
    finite(final.get('elapsed_seconds'),'final elapsed')
    return dict(schema='metaclaw.original-apf-analysis-readback/1',symbolic_readback_passed=True,
        original_n=n,original_nnz=nnz,selected_columns=q,prospective_source_columns=sources,
        memory_estimates_bytes=estimates,factorization_memory_admitted=factor,
        factor_lu_nnz=memory['factor_lu_nnz'],factorization_flops_reported=memory['factorization_flops_reported'],
        hybrid_minimum_device_bytes=memory['hybrid_device_memory_min_bytes'],
        estimated_total_device_bytes=total,conservative_total_host_bytes=memory['conservative_total_host_bytes'],
        future_state_bytes=n*sources*48,factorization_executed=False,response_produced=False,
        state_recovery_executed=False,mixed_cell_count=expected['cells'],
        mixed_local_workspace_bytes=mixed_workspace,coherent_recovery_host_reserved_bytes=reserve,
        physical_qualification=False)

def replay(directory,expected):
    directory=Path(directory)
    if not directory.is_dir():raise ValueError('Original native output directory required')
    children=list(directory.iterdir())
    if len(children)!=1 or children[0].name!='events.yaml':raise ValueError('Analysis may produce only original events, no states/response')
    path=children[0];info=path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0<info.st_size<=2**20:raise ValueError('Bounded regular native events required')
    records=load_all(path.read_text(),max_bytes=2**20)
    return validate_records(records,expected)


def replay_candidate(directory,binding,plan):
    from .candidate_gpu_contract60 import validate_plan
    validate_plan(binding,plan)
    if not plan['analysis_only'] or plan['memory_mode']!='device':
        raise ValueError('This closed reader accepts device-memory symbolic analysis only')
    return replay(directory,dict(n=binding['n'],nnz=binding['nnz'],q=17,source_columns=17,
        cells=binding['cells'],device_bytes=plan['device_bytes'],host_bytes=plan['host_bytes'],
        headroom_bytes=plan['device_headroom_bytes']))


def admit_factor_record(record,binding,plan):
    from .candidate_gpu_contract60 import validate_plan
    validate_plan(binding,plan)
    if plan['analysis_only'] or plan['memory_mode']!='device':
        raise ValueError('Fresh device-memory factor plan required')
    exact(record,schema='metaclaw.original-apf-analysis-readback/1',symbolic_readback_passed=True,
        original_n=binding['n'],original_nnz=binding['nnz'],selected_columns=17,
        prospective_source_columns=17,future_state_bytes=binding['state_bytes'],
        mixed_cell_count=binding['cells'],factorization_memory_admitted=True,
        factorization_executed=False,response_produced=False,state_recovery_executed=False,
        physical_qualification=False)
    for key,cap in (('estimated_total_device_bytes',plan['device_bytes']),
                    ('conservative_total_host_bytes',plan['host_bytes'])):
        if not 0<integer(record.get(key),key)<=cap:
            raise ValueError('Actual original symbolic memory exceeds fresh factor allocation')
    reserve,mixed=recovery_reserve(binding['n'],17,binding['cells'])
    exact(record,mixed_local_workspace_bytes=mixed,coherent_recovery_host_reserved_bytes=reserve)
    estimates=record.get('memory_estimates_bytes')
    if not isinstance(estimates,list) or len(estimates)!=16:
        raise ValueError('Complete original sixteen-slot memory estimates required')
    for i,value in enumerate(estimates):integer(value,'estimate'+str(i))
    return record
