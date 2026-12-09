"""Explicit-library controls; no auto-build or native solver dispatch."""
from decimal import Decimal, localcontext
import os
import numpy as np
from scipy import sparse
from metaclaw_solvers.rfic_inverse.charge_correction60 import paired_product
from metaclaw_solvers.rfic_inverse.paired_csr60 import CompiledPairedCSR


def run_controls(library_path):
    compiled = CompiledPairedCSR(library_path)
    records = []
    def compare(name, a, high, low, decimal_check=True):
        reference = paired_product(a, high, low, memory_budget_bytes=64*2**20)
        actual = compiled.product(a, high, low, memory_budget_bytes=64*2**20, chunk_rows=1)
        for x, y in zip(actual, reference):
            assert np.array_equal(x, y), name
        if decimal_check:
            with localcontext() as ctx:
                ctx.prec = 180
                D = lambda x: Decimal.from_float(float(x))
                for row in range(a.shape[0]):
                    for source in range(high.shape[1]):
                        er = ei = Decimal(0)
                        for offset in range(a.indptr[row], a.indptr[row+1]):
                            j = a.indices[offset]; v = a.data[offset]
                            xr = D(high[j, source].real)+D(low[j, source].real)
                            xi = D(high[j, source].imag)+D(low[j, source].imag)
                            er += D(v.real)*xr-D(v.imag)*xi
                            ei += D(v.real)*xi+D(v.imag)*xr
                        for component, expected in [('real', er), ('imag', ei)]:
                            observed = D(getattr(actual[0][row, source], component))+D(getattr(actual[1][row, source], component))
                            bound = max(Decimal('1e-29')*abs(expected), Decimal(2)**-1074*max(1, a.nnz*16))
                            assert abs(observed-expected) <= bound, (name, row, source, component)
        records.append(dict(name=name, row_count=a.shape[0], sources=high.shape[1],
                            high_equal=True, low_equal=True, decimal_checked=decimal_check))

    a = sparse.csr_matrix(np.array([[1e100, 1., -1e100, 0, 0],
        [1+2j, -3j, 2, 1e80, -1e80], [0, 0, 0, 0, 0]], complex))
    high = np.array([[1+1j, 1, -.7j], [2-.2j, 1e-30, .3], [1+1j, 1, -.7j],
                     [1+2j, 3j, 2], [1+2j, 3j, 2]], complex)
    low = np.zeros_like(high); low[1] = [3e-17, 1e-60j, -3e-20]
    compare('late cancellation and empty row, all three columns', a, high, low)
    rng = np.random.default_rng(6026)
    a = sparse.csr_matrix(rng.normal(size=(13, 9))+1j*rng.normal(size=(13, 9)))
    high = rng.normal(size=(9, 4))+1j*rng.normal(size=(9, 4))
    low = (rng.normal(size=(9, 4))+1j*rng.normal(size=(9, 4)))*2.**-55
    compare('nonnormal complex four-column product', a, high, low)
    # Inputs may be subnormal when their exact products are safely normal.
    a = sparse.csr_matrix(np.array([[np.nextafter(0., 1.), 1., -1.]], complex))
    high = np.array([[2.**1022], [1.], [1.]], complex)
    compare('subnormal input with normal product', a, high, np.zeros_like(high))
    # Boundary normal product can retain a subnormal low component.
    a = sparse.csr_matrix(np.array([[np.finfo(float).tiny*(1+2.**-30)]], complex))
    high = np.array([[1+2.**-30]], complex)
    compare('subnormal product error retained', a, high, np.zeros_like(high))
    for name, coefficients, values in [
        ('product underflow refused', [np.finfo(float).tiny], [.5]),
        ('product overflow refused', [np.finfo(float).max], [2.]),
        ('intermediate sum overflow refused', [1e308, 1e308, -1e308], [1., 1., 1.])]:
        a = sparse.csr_matrix(np.array([coefficients], complex)); h = np.array(values, complex)[:, None]
        for method in [paired_product, compiled.product]:
            refused = False
            try: method(a, h, np.zeros_like(h), memory_budget_bytes=64*2**20)
            except (ValueError, FloatingPointError, OverflowError): refused = True
            assert refused, name
        records.append(dict(name=name, Python_refused=True, compiled_refused=True))
    a = sparse.eye(2, format='csr', dtype=complex); h = np.ones((2, 1), complex)
    def cancel(): raise InterruptedError('owned cancellation')
    cancelled = False
    try: compiled.product(a, h, h, memory_budget_bytes=64*2**20, checkpoint=cancel)
    except InterruptedError: cancelled = True
    assert cancelled
    for budget in [0, 100]:
        refused = False
        try: compiled.product(a, h, h, memory_budget_bytes=budget)
        except MemoryError: refused = True
        assert refused
    records.append(dict(name='cancellation and prospective memory', passed=True))
    return records


def test_explicit_compiled_library_parity_and_decimal_controls():
    path = os.environ.get('METACLAW_PAIRED_CSR_LIBRARY')
    if path is None:
        import pytest
        pytest.skip('Requires separately built explicit paired-CSR library')
    assert len(run_controls(path)) == 8
