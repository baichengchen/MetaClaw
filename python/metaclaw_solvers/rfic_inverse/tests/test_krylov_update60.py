"""Independent high-precision controls; no native Maxwell qualification."""
from decimal import Decimal, localcontext

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.krylov_update60 import combine_krylov_states


def run(high,low,coefficients,**kwargs):
    return combine_krylov_states(high,low,coefficients,memory_budget_bytes=64*2**20,**kwargs)


def check_decimal(high,low,coefficients,result):
    with localcontext() as context:
        context.prec=160
        decimal=lambda x:Decimal.from_float(float(x))
        for row in range(high.shape[0]):
            for out in range(coefficients.shape[1]):
                real=imag=Decimal(0)
                for col in range(high.shape[1]):
                    wr,wi=map(decimal,(coefficients[col,out].real,coefficients[col,out].imag))
                    for array in (high,low):
                        ar,ai=map(decimal,(array[row,col].real,array[row,col].imag))
                        real+=ar*wr-ai*wi;imag+=ar*wi+ai*wr
                for name,exact in (('real',real),('imag',imag)):
                    actual=decimal(getattr(result['high'][row,out],name))+decimal(getattr(result['low'][row,out],name))
                    bound=decimal(result['absolute_error_bound_'+name][row,out])
                    assert abs(actual-exact)<=bound,(row,out,name,actual,exact,bound)


def test_decimal_oracle_complex_high_low_multiple_columns_and_chunks():
    rng=np.random.default_rng(92025)
    high=(rng.normal(size=(8,24))+1j*rng.normal(size=(8,24)))*np.logspace(-20,20,24)
    low=(rng.normal(size=(8,24))+1j*rng.normal(size=(8,24)))*abs(high)*1e-17
    weights=rng.normal(size=(24,3))+1j*rng.normal(size=(24,3))
    before=[a.copy() for a in (high,low,weights)]
    first=run(high,low,weights,chunk_rows=3)
    check_decimal(high,low,weights,first)
    second=run(high,low,weights,chunk_rows=7)
    for key in ('high','low','absolute_error_bound_real','absolute_error_bound_imag'):
        np.testing.assert_array_equal(first[key],second[key])
    for old,new in zip(before,(high,low,weights)):
        np.testing.assert_array_equal(old,new)
    assert first['original_residual_required'] and not first['physical_qualification']


def test_product_roundoff_and_severe_cancellation_are_retained():
    high=np.array([[1+2**-27,1,0,0,0],[0,0,1e16,1,-1e16]],complex)
    weights=np.array([[1-2**-27],[-1],[1],[1],[1]],complex)
    low=np.zeros_like(high)
    result=run(high,low,weights)
    check_decimal(high,low,weights,result)
    assert result['high'][0,0].real==-2**-54
    assert result['high'][1,0].real==1


def test_beyond_twofold_precision_exposes_large_bound_instead_of_exact_claim():
    high=np.array([[1e100,1e60,1,-1e100,-1e60]],complex)
    low=np.zeros_like(high);weights=np.ones((5,1),complex)
    result=run(high,low,weights)
    check_decimal(high,low,weights,result)
    assert result['absolute_error_bound_real'][0,0]>1


def test_binary_scaling_avoids_splitter_overflow():
    high=np.array([[1e300+1e299j,2e300-1e299j]],complex)
    low=np.zeros_like(high);weights=np.array([[1e-100],[2e-100j]])
    result=run(high,low,weights)
    check_decimal(high,low,weights,result)


def test_explicit_product_underflow_and_overflow_refusal():
    high=np.array([[1e-200]],complex)
    with pytest.raises(ValueError,match='underflow'):
        run(high,np.zeros_like(high),high.T)
    high=np.array([[1e300]],complex)
    with pytest.raises(FloatingPointError):
        run(high,np.zeros_like(high),high.T)


@pytest.mark.parametrize('kind',['shape','dtype','nonfinite','chunk','large_chunk','count'])
def test_invalid_input_cannot_create_an_update(kind):
    high=np.ones((3,2),complex);low=np.zeros_like(high);weights=np.ones((2,1),complex);options={}
    if kind=='shape':low=low[:1]
    if kind=='dtype':high=high.real
    if kind=='nonfinite':weights[0,0]=np.nan
    if kind=='chunk':options['chunk_rows']=0
    if kind=='large_chunk':options['chunk_rows']=65537
    if kind=='count':weights=np.ones((2,17),complex)
    with pytest.raises(ValueError):run(high,low,weights,**options)


def test_memory_and_cancellation_checkpoint_are_enforced_before_return():
    high=np.ones((20,24),complex);low=np.zeros_like(high);weights=np.ones((24,1),complex)
    with pytest.raises(MemoryError):
        combine_krylov_states(high,low,weights,memory_budget_bytes=1)
    def cancelled():raise TimeoutError('owned deadline')
    with pytest.raises(TimeoutError,match='owned deadline'):
        run(high,low,weights,checkpoint=cancelled)


def test_cancellation_is_checked_inside_a_single_row_chunk():
    high=np.ones((2,24),complex);low=np.zeros_like(high);weights=np.ones((24,1),complex)
    calls=[]
    def cancel_during_basis():
        calls.append(1)
        if len(calls)==2:raise TimeoutError('inside basis')
    with pytest.raises(TimeoutError,match='inside basis'):
        run(high,low,weights,chunk_rows=2,checkpoint=cancel_during_basis)
    assert len(calls)==2
