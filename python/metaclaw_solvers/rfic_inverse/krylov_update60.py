"""Linear-cost compensated Krylov updates, separate from coherent field sums.

Uses the Dot2 error accumulation of Ogita, Rump and Oishi (2005), Algorithm
5.3/5.8, retaining the final pair instead of rounding it into one number.
https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf

The absolute error bound can be large under extreme cancellation. This is
not arbitrary precision, a solver, or permission to omit the original A/B
residual. The existing full-expansion coherent projection remains unchanged.
"""
from __future__ import annotations

import numpy as np

from .maxwell_solve import _product, _two_sum


def combine_krylov_states(high, low, coefficients, *, memory_budget_bytes,
                          chunk_rows=8192, checkpoint=None):
    """Return a complex high/low pair and componentwise absolute error bounds.

    Each real or imaginary dot has four real products per complex basis column
    (two from each state part). Only the product/sum errors accumulate in the
    correction. Bound inflation conservatively covers rounded bound arithmetic
    and underflow in error terms. Nonzero underflowing main products are refused
    by the shared error-free product. Input arrays are never changed.
    """
    arrays = (high, low, coefficients)
    if any(not isinstance(a, np.ndarray) or a.dtype != np.complex128 or a.ndim != 2
           for a in arrays):
        raise ValueError('Explicit complex128 matrices required for bounded input admission')
    if (not all(high.shape) or low.shape != high.shape or coefficients.shape[0] != high.shape[1]
            or not 1 <= high.shape[1] <= 256 or not 1 <= coefficients.shape[1] <= 16
            or type(chunk_rows) is not int or not 1 <= chunk_rows <= 65536):
        raise ValueError('Complete bounded basis, low part, coefficients and positive chunk required')
    rows, columns = high.shape[0], coefficients.shape[1]
    estimate = 2*sum(a.nbytes for a in arrays)+48*rows*columns+512*min(rows,chunk_rows)*columns
    if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
        raise MemoryError('Krylov update prospective memory exceeds the explicit ceiling')
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError('Finite Krylov states and coefficients required')
    result_high = np.empty((rows,columns),complex)
    result_low = np.empty_like(result_high)
    real_bound = np.empty((rows,columns))
    imag_bound = np.empty_like(real_bound)
    unit = np.finfo(float).eps/2
    count = 4*high.shape[1]+1
    delta = (count*unit)/(1-2*count*unit)
    with np.errstate(over='raise',invalid='raise',under='ignore'):
        for begin in range(0,rows,chunk_rows):
            if checkpoint:
                checkpoint()
            end = min(rows,begin+chunk_rows)
            shape = (end-begin,columns)
            # p contains the ordinary product sum; s contains its accumulated
            # product/addition errors; e bounds absolute correction additions.
            p = [np.zeros(shape),np.zeros(shape)]
            s = [np.zeros(shape),np.zeros(shape)]
            e = [np.zeros(shape),np.zeros(shape)]
            for column in range(high.shape[1]):
                if checkpoint and column and column % 8 == 0:
                    checkpoint()
                weight = coefficients[column][None,:]
                for source in (high,low):
                    state = source[begin:end,column,None]
                    for left,right,sign,index in (
                        (state.real,weight.real,1,0),(state.imag,weight.imag,-1,0),
                        (state.real,weight.imag,1,1),(state.imag,weight.real,1,1)):
                        value,error = _product(left,right)
                        p[index],remainder = _two_sum(p[index],sign*value)
                        correction = remainder+sign*error
                        s[index] += correction
                        e[index] += abs(correction)
            rh,rl = _two_sum(p[0],s[0])
            ih,il = _two_sum(p[1],s[1])
            result_high[begin:end] = rh+1j*ih
            result_low[begin:end] = rl+1j*il
            # The retained pair exactly represents p+s; omit the single-value
            # final-rounding term and conservatively inflate the error-sum bound.
            real_bound[begin:end] = np.nextafter(2*(delta*e[0]+8*np.finfo(float).tiny),np.inf)
            imag_bound[begin:end] = np.nextafter(2*(delta*e[1]+8*np.finfo(float).tiny),np.inf)
            if checkpoint:
                checkpoint()
    if any(not np.isfinite(a).all() for a in (result_high,result_low,real_bound,imag_bound)):
        raise ValueError('Nonfinite Krylov update or error bound')
    return dict(high=result_high,low=result_low,absolute_error_bound_real=real_bound,
                absolute_error_bound_imag=imag_bound,prospective_memory_bytes=estimate,
                algorithm='complex_dot2_retained_pair',original_residual_required=True,
                physical_qualification=False)
