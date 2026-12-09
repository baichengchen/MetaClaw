import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.projections import streamed_projections,stream_plan


def test_stream_plan_bounds_workspace_and_counts_every_frequency_rhs():
    plan=stream_plan(3102160,2387,15,18,[40e9,45e9,50e9,55e9,60e9])
    assert plan['factor_schur_dimension']==33 and plan['retained_matrix_dimension']==2420
    assert plan['full_rhs_workspace_bytes']==(3102160+33)*32
    assert plan['retained_bytes_per_frequency']==93702400
    assert plan['streamed_rhs_total']==12010 and plan['factorizations_total']==5
    assert plan['projected_total_seconds'] is None and not plan['single_frequency_fits_operation']
    measured=stream_plan(3102160,2387,15,18,[50e9],factor_seconds=600,rhs_seconds=.3,build_seconds=60)
    assert measured['projected_seconds_per_frequency']==pytest.approx(1380.6)
    assert not measured['single_frequency_fits_operation']


def test_streamed_updates_do_not_enlarge_augmented_projection_columns():
    current=np.zeros((8,2));current[0,0]=2;current[2,1]=-3
    lowered=dict(source_current_density_A_m2=current,voltage_weights_m=current.T*.25)
    value=streamed_projections(lowered,[3,4,5])
    assert value['count']==2 and value['stream_update_indices']==[3,4,5]
    assert value['source_triplets']==[[0,0,2.],[1,2,-3.]]
    assert value['measurement_triplets']==[[0,0,.5],[1,2,-.75]]


@pytest.mark.parametrize('timing',[float('inf'),float('nan'),-1,True])
def test_stream_cost_never_admits_invalid_timings(timing):
    with pytest.raises(ValueError):stream_plan(10,2,1,1,[50e9],rhs_seconds=timing)
