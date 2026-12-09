"""Complete paired polynomial fields for bounded enriched element batches.

This is a representation change, not a solve, fit, smoothing, or field repair.
Electric reference coefficients are formed by compensated exact-integer
products before affine geometry. Actual auxiliary and integer-curl magnetic
fields remain distinct. Coefficient banks retain high and low components;
point observations and moment integrals are explicitly rounded final values.
Original global equations, physical source/current and mesh gates are separate.
"""
from functools import lru_cache
import math
import numpy as np
from scipy import sparse
from . import fem_nedelec2_60 as element
from .charge_correction60 import paired_product
from .maxwell_solve import project_twofold

REVISION = 'paired-complete-quadratic-E-affine-H/1'
FIELDS = ('E', 'H_auxiliary', 'H_integer_curl')


@lru_cache(maxsize=1)
def _reference_maps():
    ref = element.reference_element()
    coefficients = [[0 for _ in range(20)] for _ in range(30)]
    for column, basis in enumerate(ref.basis):
        for axis, polynomial in enumerate(basis):
            for powers, value in polynomial:
                coefficients[3 * element.MONOMIALS.index(powers) + axis][column] = value
    scales = np.asarray([math.lcm(*(getattr(v, 'denominator', 1) for v in row))
                         for row in coefficients], dtype=np.int64)
    integers = np.asarray([[int(v * scale) for v in row]
                           for row, scale in zip(coefficients, scales)], dtype=np.int64)
    curl_scales = np.asarray(ref.curl_row_scales, dtype=np.int64)
    aux = np.kron(20 * np.eye(4, dtype=np.int64) - 4 * np.ones((4, 4), dtype=np.int64),
                  np.eye(3, dtype=np.int64)) * curl_scales[None, :]
    for a in (integers, scales, curl_scales, aux):
        a.setflags(write=False)
    return integers, scales, curl_scales, aux


def _selected_product(paired_backend):
    if paired_backend is None:
        return paired_product
    from .paired_csr60 import CompiledPairedCSR
    if not isinstance(paired_backend, CompiledPairedCSR):
        raise ValueError('Explicit compiled paired-CSR instance required')
    return paired_backend.product


def _product(matrix, high, low, budget, checkpoint, product=paired_product):
    ns = high.shape[1]
    oh = np.empty((matrix.shape[0], ns), dtype=np.complex128)
    ol = np.empty_like(oh)
    for first in range(0, ns, 4):
        end = min(first + 4, ns)
        oh[:, first:end], ol[:, first:end] = product(
            matrix, high[:, first:end], low[:, first:end],
            memory_budget_bytes=budget, checkpoint=checkpoint)
    return oh, ol


def _rebind(local):
    required = ('nodes_m', 'frequency_hz', 'epsilon_F_m', 'mu_H_m', 'conductivity_S_m')
    if not isinstance(local, dict) or any(k not in local for k in required):
        raise ValueError('Complete original local material/geometry record required')
    original = element.local_matrices(local['nodes_m'], frequency_hz=local['frequency_hz'],
        epsilon_F_m=local['epsilon_F_m'], mu_H_m=local['mu_H_m'],
        conductivity_S_m=local['conductivity_S_m'])
    for key, value in original.items():
        if isinstance(value, np.ndarray):
            if (key not in local or not isinstance(local[key], np.ndarray)
                    or local[key].dtype != value.dtype or not np.array_equal(local[key], value)):
                raise ValueError('Original local coefficient binding changed: ' + key)
        elif local.get(key) != value:
            raise ValueError('Original local scalar binding changed: ' + key)


def build(locals_, high, low, *, memory_budget_bytes, checkpoint=None, paired_backend=None):
    """Build all polynomial coefficients for1..64 original local32-row pairs.

    The caller must extract local electric moments with the original compensated
    global integer map and append the actual auxiliary rows. This function
    rebinds each local operator, but cannot prove the caller's global extraction.
    A compiled arithmetic backend requires an explicit separately built instance;
    the Python paired product remains the default and independent authority.
    """
    if not isinstance(locals_, (tuple, list)) or not 1 <= len(locals_) <= 64:
        raise ValueError('Explicit bounded1..64 local records required')
    count = len(locals_)
    if (not isinstance(high, np.ndarray) or high.dtype != np.complex128 or high.ndim != 3
            or high.shape[:2] != (count, 32) or not 1 <= high.shape[2] <= 17
            or not isinstance(low, np.ndarray) or low.dtype != np.complex128 or low.shape != high.shape):
        raise ValueError('Complete local32-row high/low pairs for1..17 sources required')
    local_bytes = sum(v.nbytes for local in locals_ if isinstance(local, dict)
                      for v in local.values() if isinstance(v, np.ndarray))
    ns = high.shape[2]
    resident = high.nbytes + low.nbytes + local_bytes
    output = count * ns * 16 * 2 * (30 + 12 + 12)
    # Includes all sparse maps/COO coexistence, pair temporaries and local rebind.
    reserve = 128 * 2**20 + count * (30 * 20 + 12 * 20 + 12 * 12) * 96
    estimate = resident + output + reserve
    if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
        raise MemoryError('Polynomial coefficient aggregate byte admission')
    if not np.isfinite(high).all() or not np.isfinite(low).all():
        raise ValueError('Finite original high/low pairs required')
    product = _selected_product(paired_backend)
    ints, scales, curl_scales, aux_int = _reference_maps()
    maps = {k: [] for k in ('electric_integer', 'electric_geometry', 'D', 'aux_integer', 'curl_geometry', 'aux_geometry')}
    for local in locals_:
        if checkpoint:
            checkpoint()
        _rebind(local)
        omega = 2 * math.pi * local['frequency_hz']
        ej = sparse.block_diag([local['inverse_J'].T for _ in range(10)], format='csr')
        ej = ej @ sparse.diags(1. / scales)
        hc = 1j / (omega * local['mu_H_m']) * local['J'] / local['det_J']
        hc = sparse.block_diag([hc for _ in range(4)], format='csr') @ sparse.diags(1. / curl_scales)
        ha = 1j / (omega * local['volume_m3']) * (local['det_J'] * local['inverse_J']).T
        entries = (ints, ej, local['integer_curl'], aux_int, hc,
                   sparse.block_diag([ha for _ in range(4)], format='csr'))
        for name, entry in zip(maps, entries):
            maps[name].append(sparse.csr_matrix(entry, dtype=np.complex128))
    operators = {name: sparse.block_diag(value, format='csr') for name, value in maps.items()}
    del maps
    budget = memory_budget_bytes - resident - output
    eh, el = high[:, :20].reshape(count * 20, ns), low[:, :20].reshape(count * 20, ns)
    zh, zl = high[:, 20:].reshape(count * 12, ns), low[:, 20:].reshape(count * 12, ns)
    rh, rl = _product(operators['electric_integer'], eh, el, budget, checkpoint, product)
    ehi, elo = _product(operators['electric_geometry'], rh, rl, budget, checkpoint, product)
    ch, cl = _product(operators['D'], eh, el, budget, checkpoint, product)
    hchi, hclo = _product(operators['curl_geometry'], ch, cl, budget, checkpoint, product)
    ah, al = _product(operators['aux_integer'], zh, zl, budget, checkpoint, product)
    hahi, halo = _product(operators['aux_geometry'], ah, al, budget, checkpoint, product)
    arrays = dict(E_high=ehi.reshape(count, 10, 3, ns), E_low=elo.reshape(count, 10, 3, ns),
        H_auxiliary_high=hahi.reshape(count, 4, 3, ns), H_auxiliary_low=halo.reshape(count, 4, 3, ns),
        H_integer_curl_high=hchi.reshape(count, 4, 3, ns), H_integer_curl_low=hclo.reshape(count, 4, 3, ns))
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Nonfinite derived polynomial coefficient')
    if checkpoint:
        checkpoint()
    return dict(method_revision=REVISION, **arrays, estimated_workspace_bytes=estimate,
        original_local_coefficients_rebound=True, global_extraction_verified=False,
        monomials=element.MONOMIALS, magnetic_basis='barycentric_vertex_order_0_1_2_3',
        actual_auxiliary_preserved=True, native_execution=False, physical_qualification=False)


def _admit(record, extra_bytes, memory_budget_bytes):
    if not isinstance(record, dict) or record.get('method_revision') != REVISION:
        raise ValueError('Explicit polynomial method revision required')
    count = sources = None
    arrays = []
    for name in FIELDS:
        size = 10 if name == 'E' else 4
        for suffix in ('high', 'low'):
            a = record.get(name + '_' + suffix)
            if (not isinstance(a, np.ndarray) or a.dtype != np.complex128 or a.ndim != 4
                    or a.shape[1:3] != (size, 3) or not 1 <= a.shape[0] <= 64 or not 1 <= a.shape[3] <= 17):
                raise ValueError('Complete bounded complex128 polynomial pairs required')
            if count is None:
                count, sources = a.shape[0], a.shape[3]
            if a.shape[0] != count or a.shape[3] != sources:
                raise ValueError('Polynomial cell/source roster mismatch')
            arrays.append(a)
    resident = sum(a.nbytes for a in arrays)
    estimate = resident + extra_bytes + 128 * 2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
        raise MemoryError('Polynomial observation aggregate byte admission')
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Finite complete polynomial coefficients required')
    if record.get('monomials') != element.MONOMIALS or record.get('magnetic_basis') != 'barycentric_vertex_order_0_1_2_3':
        raise ValueError('Polynomial basis identity changed')
    return count, sources, resident


def evaluate(record, reference_points, *, memory_budget_bytes, checkpoint=None):
    """Reconstruct every signed vector component with both retained parts.

    One common point roster or explicitly different points per cell are allowed;
    the latter is necessary to preserve each side of an original physical face.
    """
    p = reference_points
    if (not isinstance(p, np.ndarray) or p.dtype != np.float64 or p.ndim not in (2, 3)
            or p.shape[-1] != 3 or not 1 <= p.shape[-2] <= 64
            or (p.ndim == 3 and not 1 <= p.shape[0] <= 64)):
        raise ValueError('Bounded explicit float64 reference coordinates required')
    # Worst-case64cells/17sources avoids shape-dependent scans before admission.
    extra = p.nbytes + 64 * 17 * p.shape[-2] * 3 * 16 * 3 + 64 * p.shape[-2] * 30 * 48
    count, ns, resident = _admit(record, extra, memory_budget_bytes)
    if (p.ndim == 3 and p.shape[0] != count) or not np.isfinite(p).all():
        raise ValueError('Finite complete cell point roster required')
    if np.any(p < -1e-13) or np.any(p.sum(axis=-1) > 1 + 1e-13):
        raise ValueError('Points must lie in the reference tetrahedron')
    points = np.broadcast_to(p, (count, p.shape[-2], 3)) if p.ndim == 2 else p
    powers = np.asarray(element.MONOMIALS)
    values = np.prod(points[:, :, None, :] ** powers[None, None, :, :], axis=-1)
    bary = np.concatenate((1 - points.sum(axis=-1, keepdims=True), points), axis=-1)
    result = {}
    for name in FIELDS:
        tables = values if name == 'E' else bary
        matrix = sparse.block_diag([sparse.kron(sparse.csr_matrix(t), sparse.eye(3), format='csr')
                                    for t in tables], format='csr').astype(np.complex128)
        h = record[name + '_high'].reshape(-1, ns)
        l = record[name + '_low'].reshape(-1, ns)
        out = np.empty((matrix.shape[0], ns), dtype=np.complex128)
        for first in range(0, ns, 4):
            end = min(first + 4, ns)
            out[:, first:end] = project_twofold(matrix, h[:, first:end], l[:, first:end], checkpoint=checkpoint)
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite reconstructed polynomial field')
        result[name] = out.reshape(count, points.shape[1], 3, ns)
    return result


@lru_cache(maxsize=1)
def _moments():
    powers = element.MONOMIALS
    m = np.asarray([[math.prod(math.factorial(a + b) for a, b in zip(x, y)) /
                     math.factorial(sum(x) + sum(y) + 3) for y in powers] for x in powers])
    n = (np.eye(4) + np.ones((4, 4))) / 120.  # reference volume1/6
    m.setflags(write=False); n.setflags(write=False)
    return m, n


@lru_cache(maxsize=8)
def _moment_operator(count, electric):
    """Bounded immutable reference operator; no geometry or state is cached."""
    moments = _moments()[0 if electric else 1]
    block = sparse.kron(sparse.csr_matrix(moments), sparse.eye(3), format='csr')
    matrix = sparse.block_diag([block] * count, format='csr').astype(np.complex128)
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.setflags(write=False)
    return matrix


def squared_integrals(record, absolute_determinants, *, memory_budget_bytes, checkpoint=None, paired_backend=None):
    """Exact degree4/2 moment integration of all three complete field banks.

    Four high/low product combinations are retained. The final real integral is
    rounded float64. Material factors and all original equation/energy checks
    remain the reader's responsibility; no source-minus-loss identity is used.
    """
    d = absolute_determinants
    if not isinstance(d, np.ndarray) or d.dtype != np.float64 or d.ndim != 1 or not 1 <= len(d) <= 64:
        raise ValueError('Explicit bounded absolute cell determinants required')
    count, ns, resident = _admit(record, d.nbytes + 64 * 30 * 17 * 32 * 4, memory_budget_bytes)
    if len(d) != count or not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError('Positive finite complete cell determinants required')
    product = _selected_product(paired_backend)
    output = {}
    for name in FIELDS:
        matrix = _moment_operator(count, name == 'E')
        h = record[name + '_high'].reshape(-1, ns)
        l = record[name + '_low'].reshape(-1, ns)
        yh, yl = _product(matrix, h, l, memory_budget_bytes - resident, checkpoint, product)
        size = 30 if name == 'E' else 12
        result = np.empty((count, ns))
        with np.errstate(over='raise', invalid='raise'):
            for cell in range(count):
                if checkpoint:
                    checkpoint()
                sl = slice(cell * size, (cell + 1) * size)
                for column in range(ns):
                    terms = []
                    for x in (h[sl, column], l[sl, column]):
                        for y in (yh[sl, column], yl[sl, column]):
                            terms.extend((x.real * y.real).tolist())
                            terms.extend((x.imag * y.imag).tolist())
                    result[cell, column] = d[cell] * math.fsum(terms)
        if not np.isfinite(result).all() or np.any(result < 0):
            raise ValueError('Nonfinite or negative complete polynomial squared integral')
        output[name] = result
    return output
