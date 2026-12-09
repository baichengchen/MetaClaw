from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_inverse.hfss60_finalize import validate_release


def evidence():
    report={'success':False,'stage':'native_exports','operational_completion_observed':True,
        'convergence_verified':True,'native_reopen':{'verified':True},
        'cleanup_error':{'type':'ImportError','message':'attempted relative import with no known parent package'},
        'release_desktop':{'success':True,'owned_processes_exit_verified':True,'unexpected_new_processes':[]},
        'retained_solution_export_only':True,'setups':[{'resource_solve':{'native_analysis_performed_this_invocation':False}}],
        'run_id':'synthetic-only'}
    original={'success':False,'stage':'native_worker_failed','execution_id':'synthetic-only'}
    host={'processReleaseVerified':True,'timedOut':False,'failure':None}
    receipt={'status':'already_restored','accepted_host_state':True,'user_config_mutated':False,
        'native_launch_performed':False,'aedt_family_inventory_empty':True,'transaction_id':'synthetic-only'}
    return report,original,host,receipt


def test_separate_readback_preserves_failed_original_and_requires_exact_release_fault():
    rows=evidence();before=deepcopy(rows);validate_release(*rows);assert rows==before


@pytest.mark.parametrize('defect',['native_error','different_cleanup','incomplete','unconverged','live_solver',
    'live_host','timeout','transaction','config_write','new_analysis','rewritten_success','original_run'])
def test_finalization_cannot_hide_native_or_ownership_failure(defect):
    report,original,host,receipt=evidence()
    if defect=='native_error':report['error']={'message':'native failure'}
    elif defect=='different_cleanup':report['cleanup_error']['message']='other'
    elif defect=='incomplete':report['operational_completion_observed']=False
    elif defect=='unconverged':report['convergence_verified']=False
    elif defect=='live_solver':report['release_desktop']['owned_processes_exit_verified']=False
    elif defect=='live_host':host['processReleaseVerified']=False
    elif defect=='timeout':host['timedOut']=True
    elif defect=='transaction':receipt['transaction_id']='other'
    elif defect=='config_write':receipt['user_config_mutated']=True
    elif defect=='new_analysis':report['setups'][0]['resource_solve']['native_analysis_performed_this_invocation']=True
    elif defect=='original_run':original['execution_id']='other'
    else:original['success']=True
    with pytest.raises(ValueError):validate_release(report,original,host,receipt)


@pytest.mark.parametrize('defect',['roster','phase','waves','array','post_processing','restored_magnitude'])
def test_complete_source_and_restored_readbacks_refuse_drift(defect):
    import numpy as np
    from metaclaw_solvers.rfic_inverse.hfss60_finalize import source_waves,validate_case_source
    row={'canonical_source_order':['P1','P2'],'native_source_order':['P1','P2'],
        'include_port_post_processing':True,'native_magnitudes':['1W','0W'],'native_phases':['0deg','0deg'],
        'actual_incident_waves_real':[1.,0.],'actual_incident_waves_imag':[0.,0.]}
    fields={'incident_response':np.eye(2)[None],'coherent_incident_waves':np.ones((1,2))}
    if defect=='roster':row['native_source_order'].reverse()
    elif defect=='phase':row['native_phases'][0]='180deg'
    elif defect=='waves':row['actual_incident_waves_real'][0]=-1
    elif defect=='array':fields['incident_response'][0,0,0]=-1
    elif defect=='post_processing':row['include_port_post_processing']=False
    else:row['native_magnitudes'][0]='NaNW'
    with pytest.raises(ValueError):validate_case_source({'source_before':row,'source_after':deepcopy(row)},fields,0,0,['P1','P2'],1e-10)
