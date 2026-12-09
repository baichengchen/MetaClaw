"""Formula controls for the complete device-memory native symbolic grammar."""
from copy import deepcopy
import pytest

from metaclaw_solvers.rfic_inverse import candidate_gpu_analysis60 as reader


def records():
    n=40;nnz=100;q=17;cells=3;head=2**30;device=90*2**30;host=48*2**30
    expected=dict(n=n,nnz=nnz,q=q,cells=cells,source_columns=q,
                  device_bytes=device,host_bytes=host,headroom_bytes=head)
    out=[]
    for i,(schema,stage,state) in enumerate(reader.ORDER):
        r=dict(schema=schema,stage=stage)
        if state is not None:r['state']=state
        if schema==reader.BACKEND:r.update(frequency_sequence=0 if i==1 else 1,
            elapsed_seconds=float(i),native_process_peak_rss_bytes=5000)
        out.append(r)
    out[0].update(original_CSR_unchanged=True,D_exactly_zero=True,physical_qualification=False,
        device_budget_bytes=device,host_budget_bytes=host,untracked_device_headroom_bytes=head)
    out[1].update(device=0,device_name='NVIDIA RTX PRO 6000 Blackwell Workstation Edition',
        cudss_version='0.8.0',hybrid_memory_mode=False,hybrid_execute_mode=False,matching=False,
        multi_gpu=False,reordering='nested_dissection',factorization='general',symbolic_reuse=False,
        factor_reuse=False,requested_host_threads=1,threading_library='',device_allocation_budget_bytes=device,
        host_admission_limit_bytes=host,untracked_device_headroom_bytes=head)
    app=8*(n+1)+24*nnz+32*n+16*q*q;reserved=app+head
    out[3].update(n=n,nnz=nnz,schur_size=q,index_bytes=8,complex_value_bytes=16,
        explicit_zeros_preserved=True,input_array_bytes=8*(n+1)+24*nnz+8*q,output_bytes=16*q*q,
        application_device_array_bytes=app,application_device_reserved_bytes=reserved,
        untracked_device_headroom_bytes=head)
    out[4]['use_cuda_register_memory']=True
    allocator=device-reserved;out[5]['cudss_allocator_limit_bytes']=allocator
    estimates=[1000,2000,3000,4000]+[0]*12
    reserve,mixed=reader.recovery_reserve(n,q,cells);total=reserved+estimates[1]
    host_total=5000+estimates[3]+16*q*q+reserve
    out[9].update(state='accepted',hybrid_memory_mode=False,estimate_units='bytes',estimates_int64=estimates,
        factorization_admitted=True,factor_lu_nnz=300,factorization_flops_reported=9000,
        estimated_total_device_bytes=total,untracked_device_headroom_bytes=head,
        estimated_permanent_device_bytes=1000,estimated_peak_device_bytes=2000,
        estimated_permanent_host_bytes=3000,estimated_peak_host_bytes=4000,
        hybrid_estimated_minimum_device_bytes=0,hybrid_estimated_maximum_host_bytes=0,
        hybrid_device_memory_min_bytes=0,conservative_total_host_bytes=host_total,
        coherent_recovery_host_reserved_bytes=reserve,host_current_rss_bytes=5000,
        host_available_bytes=10*2**30,additional_device_bytes_after_analysis=1900+16*q*q+head,
        global_device_free_bytes=20*2**30,cudss_allocator_limit_bytes=allocator,
        hybrid_device_memory_limit_bytes=0,cudss_allocator_live_bytes=100)
    out[11].update(cleanup_return_statuses_checked=True,frequency_data_released=True,
        persistent_stream_retained=True,cudss_allocator_live_bytes=0)
    out[12].update(factorization_executed=False,response_produced=False,state_recovery_executed=False,
        frequency_teardown_checked=True,physical_validation=False,cudss_allocator_live_bytes=0)
    out[13]['persistent_stream_teardown_checked']=True
    out[14].update(analysis_completed=True,native_analysis_executed=True,factorization_executed=False,
        response_produced=False,state_recovery_executed=False,unknowns=n,selected_columns=q,
        prospective_source_columns=q,future_state_bytes=n*q*48,checked_native_close=True,
        physical_qualification=False,factorization_memory_admitted=True,estimated_total_device_bytes=total,
        conservative_total_host_bytes=host_total,factor_lu_nnz=300,factorization_flops_reported=9000,
        hybrid_minimum_device_bytes=0,memory_estimates_bytes=estimates,elapsed_seconds=15.)
    return out,expected


def test_complete_mixed_reserve_and_native_analysis_are_recomputed():
    rows,expected=records();result=reader.validate_records(rows,expected)
    assert result['mixed_local_workspace_bytes']==4096+64*4
    assert result['coherent_recovery_host_reserved_bytes']==40*48+17*17*16+4096+64*4
    assert result['factorization_memory_admitted'] is True
    assert result['factorization_executed'] is False


@pytest.mark.parametrize('change',['omit_mixed','wrong_cells','unclosed','hybrid','false_memory_pass','events_missing','factor_ran'])
def test_missing_reserve_or_wrong_native_stage_refused(change):
    rows,expected=records()
    if change=='omit_mixed':rows[9]['coherent_recovery_host_reserved_bytes']-=4096+64*4
    elif change=='wrong_cells':expected['cells']=4
    elif change=='unclosed':rows[13]['persistent_stream_teardown_checked']=False
    elif change=='hybrid':rows[1]['hybrid_memory_mode']=True
    elif change=='false_memory_pass':rows[9]['global_device_free_bytes']=0
    elif change=='events_missing':rows.pop(8)
    else:rows[14]['factorization_executed']=True
    with pytest.raises(ValueError):reader.validate_records(rows,expected)
