from decimal import Decimal,localcontext
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.yee_auxiliary60 import multiply_twofold_real_diagonal as multiply


def test_declared_diagonal_products_and_low_part_agree_with_decimal80():
    high=np.array([[1e16+2+3.1j],[.123456789012345+7.32j],[1e-70+2e80j]],complex)
    low=np.array([[-1e16+1e-16j],[1e-17-1e-16j],[1e-86+2e64j]],complex)
    diagonal=np.array([17.3,1/.0000023,1.7e-6])
    copies=[x.copy() for x in (high,low,diagonal)]
    rh,rl=multiply(high,low,diagonal,memory_budget_bytes=2**20,chunk_rows=2)
    with localcontext() as ctx:
        ctx.prec=160
        for row in range(len(high)):
            for component in ('real','imag'):
                expected=(Decimal.from_float(float(getattr(high[row,0],component)))+
                          Decimal.from_float(float(getattr(low[row,0],component))))*Decimal.from_float(float(diagonal[row]))
                observed=Decimal.from_float(float(getattr(rh[row,0],component)))+Decimal.from_float(float(getattr(rl[row,0],component)))
                assert abs(observed-expected)<=max(abs(expected),Decimal('1e-290'))*Decimal('2e-30')
    for before,after in zip(copies,(high,low,diagonal)):np.testing.assert_array_equal(before,after)
    assert rh[0,0].real==34.6


@pytest.mark.parametrize('bad',[np.array([0.]),np.array([np.inf]),np.array([1.+1j]),np.array([1.],np.float32)])
def test_invalid_diagonal_refused(bad):
    with pytest.raises(ValueError):multiply(np.ones((1,1),complex),np.zeros((1,1),complex),bad,memory_budget_bytes=2**20)


def test_memory_and_cancel_are_enforced_before_unbounded_coordinate_work():
    high=np.ones((3,1),complex);low=np.zeros_like(high);d=np.ones(3)
    with pytest.raises(MemoryError):multiply(high,low,d,memory_budget_bytes=1)
    def stop():raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError):multiply(high,low,d,memory_budget_bytes=2**20,checkpoint=stop)
