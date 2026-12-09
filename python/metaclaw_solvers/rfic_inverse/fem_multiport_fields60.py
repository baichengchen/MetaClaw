"""Explicit complete-terminal mixed sources and chunked paired observations.

The existing eight-column reference APIs and mesh limits are unchanged. Every
declared basis and actual coherent column is retained; this module neither
solves Maxwell nor qualifies physical contact geometry or reference planes.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .fem_apf60 import _budget
from .fem_multiport_apf60 import _roles
from .fem_fields60 import project_ports_twofold
from .fem_mixed60 import project_fields_twofold


def _loads(value, n, p, budget):
    if (not sparse.isspmatrix_csr(value) or value.shape != (n, p)
            or value.dtype.kind not in 'fc'):
        raise ValueError('Every ordered terminal requires its finite real CSR sheet load')
    if 16*_storage(value) > budget:
        raise MemoryError('Sheet-load validation workspace exceeds budget')
    # Check the arrays themselves, not SciPy's possibly cached canonical flag.
    ptr=value.indptr; col=value.indices
    index_types=(np.dtype('int32'),np.dtype('int64'))
    if (ptr.ndim != 1 or len(ptr) != n+1 or ptr.dtype not in index_types
            or col.ndim != 1 or col.dtype not in index_types or value.data.ndim != 1
            or ptr[0] != 0 or ptr[-1] != len(col) or len(col) != len(value.data)
            or np.any(ptr < 0) or np.any(ptr > len(col)) or np.any(ptr[1:] < ptr[:-1])
            or np.any(col < 0) or np.any(col >= p)):
        raise ValueError('Malformed original CSR sheet-load structure')
    for row in np.flatnonzero(ptr[1:]-ptr[:-1] > 1):
        entries=col[ptr[row]:ptr[row+1]]
        if np.any(entries[1:] <= entries[:-1]):
            raise ValueError('Sorted duplicate-free original CSR sheet loads required')
    if (not np.isfinite(value.data).all()
            or np.iscomplexobj(value.data) and np.any(value.data.imag != 0)
            or np.any((value != 0).getnnz(axis=0) == 0)):
        raise ValueError('Every ordered terminal requires its finite real CSR sheet load')
    return value


def _storage(value):
    return value.data.nbytes+value.indices.nbytes+value.indptr.nbytes


def _pair(high, low, n, s, budget):
    _budget(budget, 'complete-terminal observation memory budget')
    if any(not isinstance(a, np.ndarray) or a.dtype != np.complex128
           or a.shape != (n, s) for a in (high, low)):
        raise ValueError('All declared columns of both original complex128 states are required')
    scan_rows=max(1,65536//s)
    if high.nbytes+low.nbytes+min(n,scan_rows)*s > budget:
        raise MemoryError('Complete original state pair exceeds observation budget')
    for a in (high, low):
        for first in range(0,n,scan_rows):
            if not np.isfinite(a[first:first+scan_rows]).all():
                raise ValueError('All declared columns of both original states must be finite')
    return high.nbytes+low.nbytes


def port_system(mixed, port_loads, *, port_ids, coherent_weights,
                memory_budget_bytes, checkpoint=None):
    """Build all basis/coherent B and every C row with original mixed signs."""
    _budget(memory_budget_bytes, 'complete-terminal construction memory budget')
    p, s, weights = _roles(port_ids, coherent_weights)
    ne = mixed.electric_size; n = mixed.operator.shape[0]
    loads = _loads(port_loads, ne, p, memory_budget_bytes)
    estimate = 8*_storage(loads)+128*n*s+8*1024**2
    if estimate > memory_budget_bytes:
        raise MemoryError('Complete B/C construction workspace exceeds budget')
    if checkpoint is not None: checkpoint()
    currents = np.column_stack((np.eye(p, dtype=complex), weights))
    electric = -1j*mixed.electric_system.omega_rad_s*(loads @ currents)
    if not np.isfinite(electric).all() or np.any(~np.any(electric != 0, axis=0)):
        raise ValueError('A declared source is zero or nonfinite after physical injection')
    sources = sparse.vstack((sparse.csr_matrix(electric),
        sparse.csr_matrix((n-ne, s), dtype=complex)), format='csr')
    observations = sparse.hstack((-loads.T,
        sparse.csr_matrix((p, n-ne), dtype=complex)), format='csr')
    if checkpoint is not None: checkpoint()
    return dict(sources=sources, observations=observations,
        source_currents_A=currents, port_ids=list(port_ids),
        independent_basis_columns=p, required_source_columns=s,
        estimated_workspace_bytes=estimate, normalization='RMS',
        current_direction='into passive', native_execution=False,
        physical_qualification=False)


def fields(mixed, high, low, element_ids, barycentric, *, port_ids,
           coherent_weights, memory_budget_bytes, checkpoint=None):
    """Observe every retained column in eight-column chunks, without summing states."""
    _, s, _ = _roles(port_ids, coherent_weights)
    resident = _pair(high, low, mixed.operator.shape[0], s, memory_budget_bytes)
    ids = np.asarray(element_ids); lam = np.asarray(barycentric)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not 1 <= len(ids) <= 65536
            or np.any(ids < 0) or np.any(ids >= len(mixed.volumes_m3))
            or lam.shape != (len(ids), 4) or lam.dtype.kind not in 'fiu'
            or not np.isfinite(lam).all()):
        raise ValueError('Bounded matching finite element observation roster required')
    count = len(ids); chunk = min(s, 8)
    output_bytes = count*6*s*16
    # The unchanged eight-column kernel scans one complete chunk for finiteness.
    # Include that Boolean temporary in addition to its geometric workspace.
    extra = (count*(27*256+chunk*16*12)+len(mixed.electric_system.edges)*8
             + mixed.operator.shape[0]*chunk)
    estimate = resident+output_bytes+extra
    if estimate > memory_budget_bytes:
        raise MemoryError('Complete field output and chunk workspace exceed budget')
    if checkpoint is not None: checkpoint()
    electric = np.empty((count, 3, s), complex); magnetic = np.empty_like(electric)
    for first in range(0, s, 8):
        end = min(first+8, s); h = high[:, first:end]; l = low[:, first:end]
        available = memory_budget_bytes-(resident-h.nbytes-l.nbytes+output_bytes)
        result = project_fields_twofold(mixed, h, l, ids, lam,
            memory_budget_bytes=available, checkpoint=checkpoint)
        electric[:, :, first:end] = result['E_V_m']
        magnetic[:, :, first:end] = result['H_A_m']
        del result
    return dict(E_V_m=electric, H_A_m=magnetic, port_ids=list(port_ids),
        retained_source_columns=s, estimated_workspace_bytes=estimate,
        state_components_consumed=['high', 'low'], state_recombined_before_projection=False,
        magnetic_representation='mixed_local_face_auxiliary', normalization='RMS',
        native_execution=False, physical_qualification=False)


def ports(mixed, port_loads, high, low, *, port_ids, coherent_weights,
          memory_budget_bytes, checkpoint=None):
    """Observe the full rectangular V matrix, including every off-diagonal entry."""
    p, s, _ = _roles(port_ids, coherent_weights)
    resident = _pair(high, low, mixed.operator.shape[0], s, memory_budget_bytes)
    ne = mixed.electric_size; loads = _loads(port_loads, ne, p, memory_budget_bytes-resident)
    output_bytes = p*s*16
    extra = 16*_storage(loads)+128*1024
    estimate = resident+output_bytes+extra
    if estimate > memory_budget_bytes:
        raise MemoryError('Complete port output and chunk workspace exceed budget')
    if checkpoint is not None: checkpoint()
    voltage = np.empty((p, s), complex)
    for row in range(0, p, 8):
        endrow = min(row+8, p); part = loads[:, row:endrow]
        for first in range(0, s, 8):
            end = min(first+8, s); h = high[:ne, first:end]; l = low[:ne, first:end]
            available = memory_budget_bytes-(resident-h.nbytes-l.nbytes+output_bytes+_storage(loads))
            result = project_ports_twofold(part, h, l,
                memory_budget_bytes=available, checkpoint=checkpoint)
            voltage[row:endrow, first:end] = result['voltage_V']
            del result
    return dict(voltage_V=voltage, port_ids=list(port_ids),
        retained_source_columns=s, observed_physical_ports=p,
        estimated_workspace_bytes=estimate, state_components_consumed=['high', 'low'],
        state_recombined_before_projection=False, normalization='RMS',
        native_execution=False, physical_qualification=False)
