"""Exact reversible power-of-two congruence for the explicit mixed SI operator.

With R=diag(2**k on electric edges, 2**(-k) on local face variables), solve
(R A R)y=R B and observe (C R)y. Original x=R y recovery consumes high and
low independently. Reciprocal block factors preserve the integer D couplings
exactly. The exponent is frozen from coefficient magnitudes alone, never from
observed fields, convergence or errors. Original SI A/B/C and each local block
remain the acceptance authority; this helper cannot run or qualify a solve.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse

S1_PROFILE='s1_full_16plus1_v1'


@dataclass(frozen=True)
class Power2Congruence:
    operator: sparse.csr_matrix
    sources: sparse.csr_matrix
    observations: sparse.csr_matrix
    electric_size: int
    electric_exponent: int
    row_exponents: np.ndarray
    metadata: dict


def _csr(value, name, *, inspect_values=True):
    if (not sparse.isspmatrix_csr(value) or value.data.dtype != np.complex128
            or inspect_values and (not value.has_canonical_format or not np.isfinite(value.data).all())):
        raise ValueError(f"Finite canonical original complex128 CSR required for {name}")
    return value


def _maximum_component(value):
    return max(float(np.max(abs(value.real), initial=0)), float(np.max(abs(value.imag), initial=0)))


def _scale_exact(value, exponent):
    """Finite normal components or exact zeros, with exact inverse readback."""
    value = np.asarray(value)
    if value.dtype != np.complex128 or not np.isfinite(value).all():
        raise ValueError("Finite original complex128 data required")
    exponent = np.asarray(exponent)
    if exponent.dtype.kind not in 'iu' or np.any(exponent < -1022) or np.any(exponent > 1022):
        raise ValueError("Explicit bounded integer power-of-two exponents required")
    # NumPy's ldexp exponent loop uses a C int on Windows. The admitted range
    # fits int32, and conversion also makes inverse scaling safe for uint input.
    exponent = exponent.astype(np.int32)
    tiny = np.finfo(np.float64).tiny
    output = np.empty_like(value)
    for original, target in [(value.real, output.real), (value.imag, output.imag)]:
        if np.any((original != 0) & (abs(original) < tiny)):
            raise ValueError("Subnormal original components are outside exact scaling admission")
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            transformed = np.ldexp(original, exponent)
            recovered = np.ldexp(transformed, -exponent)
        if (not np.isfinite(transformed).all()
                or np.any((original != 0) & (abs(transformed) < tiny))
                or not np.array_equal(original.view(np.uint64), recovered.view(np.uint64))):
            raise ValueError("Power-of-two scaling would overflow, underflow or lose coefficient reversibility")
        target[...] = transformed
    return output


def prepare(mixed, sources, observations, *, memory_budget_bytes, checkpoint=None, profile="default"):
    """Construct new scaled matrices without changing the original input arrays.

    The nearest integer quarter of the *binary exponent difference* balances
    the two diagonal-block maxima to a bounded range. Mantissas and measured
    fields are not fitted. A distinct numerical protocol must still verify the
    recovered original high/low states and physical/local residuals.
    """
    if type(profile) is not str or profile not in ('default',S1_PROFILE):
        raise ValueError('Unknown explicit congruence source profile')
    if type(memory_budget_bytes) is not int or memory_budget_bytes <= 0:
        raise ValueError("Explicit positive congruence workspace budget required")
    a = _csr(mixed.operator, 'A', inspect_values=False)
    b = _csr(sources, 'B', inspect_values=False); c = _csr(observations, 'C', inspect_values=False)
    ne = mixed.electric_size; n = a.shape[0]
    if (a.shape != (n, n) or not 0 < ne < n or b.shape[0] != n or c.shape[1] != n
            or (not 1 <= b.shape[1] <= 8 or not 1 <= c.shape[0] <= 8) and profile=='default'
            or profile==S1_PROFILE and (b.shape[1]!=17 or c.shape[0]!=16)):
        raise ValueError("Original mixed A/B/C dimensions differ")
    raw = sum(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes for x in [a,b,c])
    estimate = raw*6 + a.nnz*24 + n*64 + 1024**2
    if estimate > memory_budget_bytes:
        raise MemoryError("Exact congruence workspace estimate exceeds budget")
    for value,name in ((a,'A'),(b,'B'),(c,'C')):_csr(value,name)
    if checkpoint is not None:
        checkpoint()
    # Verify the explicit representation before selecting any scaling.
    d = mixed.incidence.astype(complex)
    if ((a[:ne, :ne]-mixed.material_block).nnz or (a[:ne, ne:]-d.T).nnz
            or (a[ne:, :ne]-d).nnz or (a[ne:, ne:]+mixed.inverse_curl_metric).nnz):
        raise ValueError("Original matrix differs from its explicit mixed block representation")
    material_max = _maximum_component(mixed.material_block.data)
    geometry_max = _maximum_component(mixed.inverse_curl_metric.data)
    if material_max <= 0 or geometry_max <= 0:
        raise ValueError("Nonzero original material and geometry blocks required")
    material_exponent = math.frexp(material_max)[1]
    geometry_exponent = math.frexp(geometry_max)[1]
    k = (geometry_exponent-material_exponent+2)//4
    if not -511 <= k <= 511:
        raise ValueError("Reciprocal block scaling exponent exceeds finite admission")
    row = np.r_[np.full(ne, k, dtype=np.int64), np.full(n-ne, -k, dtype=np.int64)]
    rows = np.repeat(np.arange(n), np.diff(a.indptr))
    scaled_a = a.copy(); scaled_a.data = _scale_exact(a.data, row[rows]+row[a.indices])
    rows_b = np.repeat(np.arange(n), np.diff(b.indptr))
    scaled_b = b.copy(); scaled_b.data = _scale_exact(b.data, row[rows_b])
    scaled_c = c.copy(); scaled_c.data = _scale_exact(c.data, row[c.indices])
    if (not np.array_equal(scaled_a[:ne, ne:].data, a[:ne, ne:].data)
            or not np.array_equal(scaled_a[ne:, :ne].data, a[ne:, :ne].data)):
        raise ValueError("Reciprocal congruence failed exact integer circulation preservation")
    if checkpoint is not None:
        checkpoint()
    row.flags.writeable = False
    return Power2Congruence(scaled_a, scaled_b, scaled_c, ne, k, row,
        {'schema': 'metahz.mixed-power2-congruence/1',
         'rule': 'k=floor((frexp_exp(max_component_W_inverse)-frexp_exp(max_component_L)+2)/4)',
         'electric_exponent': k, 'local_face_exponent': -k,
         'material_maximum_component': material_max, 'geometry_maximum_component': geometry_max,
         'material_binary_exponent': material_exponent, 'geometry_binary_exponent': geometry_exponent,
         'original_coefficients_bitwise_recoverable': True, 'integer_incidence_unchanged': True,
         'scaled_operator_is_new_transport_only': True, 'acceptance_authority': 'original SI A/B/C and each local block',
         'estimated_workspace_bytes': estimate, 'native_execution': False, 'physical_qualification': False,
         **({'source_profile':profile} if profile!="default" else {})})


def recover_pair(congruence, high, low, *, memory_budget_bytes, checkpoint=None):
    """Recover original SI high and low separately; never collapse their sum."""
    if not isinstance(congruence, Power2Congruence):
        raise ValueError("Explicit recorded Power2Congruence required")
    if type(memory_budget_bytes) is not int or memory_budget_bytes <= 0:
        raise ValueError("Explicit positive recovery workspace budget required")
    if not isinstance(high,np.ndarray) or not isinstance(low,np.ndarray):
        raise ValueError('Original high/low ndarrays required before memory admission')
    n = congruence.operator.shape[0]
    profile=congruence.metadata.get('source_profile','default')
    if type(profile) is not str or profile not in ('default',S1_PROFILE):
        raise ValueError('Unknown retained congruence source profile')
    if (high.dtype != np.complex128 or low.dtype != np.complex128
            or high.ndim != 2 or high.shape[0] != n or not 1 <= high.shape[1] <= (17 if profile==S1_PROFILE else 8)
            or profile==S1_PROFILE and high.shape[1]!=17
            or low.shape != high.shape):
        raise ValueError("Matching complete high/low mixed states required")
    estimate = 8*(high.nbytes+low.nbytes)+n*16
    if estimate > memory_budget_bytes:
        raise MemoryError("Original-pair recovery workspace estimate exceeds budget")
    if checkpoint is not None:
        checkpoint()
    exponents = congruence.row_exponents[:,None]
    recovered_high = _scale_exact(high, exponents)
    recovered_low = _scale_exact(low, exponents)
    if checkpoint is not None:
        checkpoint()
    return recovered_high, recovered_low
