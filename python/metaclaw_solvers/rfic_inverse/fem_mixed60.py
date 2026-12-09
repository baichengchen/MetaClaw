"""Isolated incidence/geometry Maxwell representation on affine tetrahedra.

For exp(+j omega t), retain electric edge integrals e and three independent
local face variables z per tetrahedron. D is exact oriented edge circulation,
W = (volume/mu) area^-T area^-1, and z = W D e. The represented matrix is
[[L, D.T], [D, -W^-1]], L = -omega**2 M_epsilon + j omega M_sigma.
Its mathematical electric Schur complement is L + D.T W D. It is explicitly
NOT the previously rounded assembled curl matrix. Full consistent material
mass blocks, finite sheets and constrained PEC edges remain unchanged.

This small source control neither meshes nor launches a solver. Three local
faces are a basis for the constant element curl, not additional physical ports
or new material boundaries. Spatial, interface and RFIC qualification remain
false. General full-block material updates and native resource admission are
separate future work; independent scalar normal-column/sheet substitutes are
not used here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy import sparse

from .fem_maxwell60 import LOCAL_EDGES, MAXIMUM_NODES, MAXIMUM_SOURCES, MAXIMUM_TETRAHEDRA
from .fem_fields60 import _states, field_projectors
from .maxwell_solve import project_twofold


@dataclass(frozen=True)
class MixedSystem:
    electric_system: object
    incidence: sparse.csr_matrix
    inverse_curl_metric: sparse.csr_matrix
    material_block: sparse.csr_matrix
    operator: sparse.csr_matrix
    area_vectors_m2: np.ndarray
    volumes_m3: np.ndarray
    diagnostics: dict

    @property
    def electric_size(self):
        return len(self.electric_system.free_edges)

    @property
    def qualification(self):
        return {"native_execution": False, "physical_qualification": False,
                "canonical_geometry_qualified": False,
                "mesh_nonoverlap_and_material_partition_qualified": False,
                "operator_representation": "mixed_integer_incidence_local_geometry_v1",
                "equivalent_to_historical_rounded_CSR": False}


@dataclass(frozen=True)
class MixedAssemblyPolicy:
    """Explicit larger source workspace; never native execution permission."""
    maximum_tetrahedra: int
    maximum_nodes: int
    maximum_edges: int
    memory_budget_bytes: int
    timeout_seconds: float
    chunk_tetrahedra: int = 256

    def __post_init__(self):
        for name, ceiling in [('maximum_tetrahedra', 200000), ('maximum_nodes', 300000),
                              ('maximum_edges', 300000), ('chunk_tetrahedra', 4096)]:
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= ceiling:
                raise ValueError(f"Explicit {name} must be positive and at most {ceiling}")
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes <= 0:
            raise ValueError("An explicit positive mixed assembly memory budget is required")
        if (isinstance(self.timeout_seconds, (bool, np.bool_)) or np.iscomplexobj(self.timeout_seconds)
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ValueError("Finite positive mixed assembly time budget required")


@dataclass(frozen=True)
class RefinedMixedAssemblyPolicy(MixedAssemblyPolicy):
    """Explicit refinement count ceiling; no native or scientific admission.

    Original MixedAssemblyPolicy and the small reference limits are unchanged.
    Full material masses, integer incidence and local geometry use the exact
    existing algorithm, including its original workspace and time requirements.
    """
    def __post_init__(self):
        for name,ceiling in [('maximum_tetrahedra',300000),('maximum_nodes',500000),
                             ('maximum_edges',500000),('chunk_tetrahedra',4096)]:
            if type(getattr(self,name)) is not int or not 1<=getattr(self,name)<=ceiling:
                raise ValueError(f'Explicit refined {name} must be positive and at most {ceiling}')
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes<=0:
            raise ValueError('Explicit refined mixed assembly memory budget required')
        if (isinstance(self.timeout_seconds,(bool,np.bool_)) or np.iscomplexobj(self.timeout_seconds)
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds<=0):
            raise ValueError('Finite positive refined mixed assembly time budget required')


@dataclass(frozen=True)
class FullS1MixedAssemblyPolicy(MixedAssemblyPolicy):
    """Full-layout first-order count/workspace profile; no native authorization."""
    def __post_init__(self):
        from .fem_assembly60 import FullS1AssemblyPolicy
        # One closed count/time/byte contract, with the original mixed
        # algorithm and its independent workspace estimate retained below.
        FullS1AssemblyPolicy(self.maximum_tetrahedra,self.maximum_nodes,
            self.maximum_edges,self.memory_budget_bytes,self.timeout_seconds,
            self.chunk_tetrahedra)


def _real_csr(matrix, size, name):
    if (not sparse.isspmatrix_csr(matrix) or matrix.shape != (size, size)
            or not matrix.has_canonical_format or not np.isfinite(matrix.data).all()
            or np.iscomplexobj(matrix.data) and np.any(matrix.data.imag != 0)):
        raise ValueError(f"{name} must be the finite canonical real material CSR")
    real = matrix.real.astype(np.float64, copy=True)
    # Preserve the original full consistent coefficients. Independently
    # evaluated symmetric local entries can differ by arithmetic roundoff;
    # admit that explicitly without symmetrizing or editing historical mass.
    difference = real-real.T
    if np.max(abs(difference.data), initial=0) > 64*np.finfo(float).eps*np.max(abs(real.data), initial=0):
        raise ValueError(f"{name} must be symmetric")
    return real


def assemble_mixed(system, *, memory_budget_bytes, checkpoint=None):
    """Build a bounded new representation from an admitted MeshSystem.

    The 4096-tetrahedron source cap is retained. Input mass matrices and mesh
    provenance must be bound by the caller; this adapter validates orientation
    and geometry but does not independently qualify mesh overlap/materials.
    Memory includes retained input CSR arrays and conservative sparse assembly
    workspace, but callers still contain blocking library calls externally.
    """
    return _assemble_mixed(system, memory_budget_bytes=memory_budget_bytes,
        maximum_tetrahedra=MAXIMUM_TETRAHEDRA, maximum_nodes=MAXIMUM_NODES,
        maximum_edges=6*MAXIMUM_TETRAHEDRA, chunk_tetrahedra=256, checkpoint=checkpoint)


def assemble_mixed_bounded(system, policy, *, checkpoint=None):
    """Separate explicit larger policy; the original small entrypoint is unchanged.

    Vectorized CSR/topology construction and chunked local geometry avoid
    per-entry Python objects. An external process watchdog is still required
    to bound memory and blocking NumPy/SciPy calls during actual large controls.
    """
    if not isinstance(policy, MixedAssemblyPolicy):
        raise ValueError("An explicit MixedAssemblyPolicy is required")
    started = time.monotonic()
    def check():
        if time.monotonic()-started > policy.timeout_seconds:
            raise TimeoutError("Mixed assembly source deadline reached")
        if checkpoint is not None:
            checkpoint()
    result = _assemble_mixed(system, memory_budget_bytes=policy.memory_budget_bytes,
        maximum_tetrahedra=policy.maximum_tetrahedra, maximum_nodes=policy.maximum_nodes,
        maximum_edges=policy.maximum_edges, chunk_tetrahedra=policy.chunk_tetrahedra, checkpoint=check)
    result.diagnostics['explicit_larger_policy'] = True
    result.diagnostics['timeout_seconds'] = policy.timeout_seconds
    result.diagnostics['source_elapsed_seconds'] = time.monotonic()-started
    return result


def _assemble_mixed(system, *, memory_budget_bytes, maximum_tetrahedra, maximum_nodes,
                    maximum_edges, chunk_tetrahedra, checkpoint):
    if type(memory_budget_bytes) is not int or memory_budget_bytes <= 0:
        raise ValueError("An explicit positive mixed assembly memory budget is required")
    nt = len(system.tetrahedra)
    ne = len(system.free_edges)
    if (not 1 <= nt <= maximum_tetrahedra or not 4 <= len(system.nodes_m) <= maximum_nodes
            or len(system.edges) > maximum_edges or ne < 1):
        raise ValueError("Mixed source control exceeds its explicit tetrahedron/node/edge cap")
    if checkpoint is not None:
        checkpoint()
    # Include already-retained inputs; no per-entry Python object lists.
    matrix_bytes = sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for m in (
        system.operator, system.electric_mass, system.conduction_mass, system.curl_matrix))
    estimated = (matrix_bytes*4 + nt*8192 + len(system.edges)*192
                 + len(system.nodes_m)*128 + 1024**2)
    if estimated > memory_budget_bytes:
        raise MemoryError("Mixed assembly workspace estimate exceeds the explicit budget")
    nodes = np.asarray(system.nodes_m)
    cells = np.asarray(system.tetrahedra)
    edges = np.asarray(system.edges)
    local = np.asarray(system.element_edges)
    signs = np.asarray(system.element_signs)
    free = np.asarray(system.free_edges)
    if (nodes.shape != (len(nodes), 3) or np.iscomplexobj(nodes) or not np.isfinite(nodes).all()
            or cells.shape != (nt, 4) or cells.dtype.kind not in 'iu'
            or np.any(cells < 0) or np.any(cells >= len(nodes))
            or edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu'
            or np.any(edges < 0) or np.any(edges >= len(nodes)) or np.any(edges[:, 0] >= edges[:, 1])
            or len(np.unique(edges, axis=0)) != len(edges)
            or local.shape != (nt, 6) or local.dtype.kind not in 'iu'
            or np.any(local < 0) or np.any(local >= len(edges))
            or signs.shape != (nt, 6) or np.iscomplexobj(signs)
            or free.ndim != 1 or free.dtype.kind not in 'iu'
            or np.any(free < 0) or np.any(free >= len(edges)) or len(np.unique(free)) != ne):
        raise ValueError("Invalid supplied electric mesh topology")
    pairs = cells[:, np.asarray(LOCAL_EDGES)]
    expected_signs = np.where(pairs[:, :, 0] < pairs[:, :, 1], 1, -1)
    if not np.array_equal(edges[local], np.sort(pairs, axis=2)) or not np.array_equal(signs, expected_signs):
        raise ValueError("Local edge identities/orientations disagree with actual node geometry")
    mu = np.asarray(system.mu_H_m)
    omega = system.omega_rad_s
    if (mu.shape != (nt,) or np.iscomplexobj(mu) or not np.isfinite(mu).all() or np.any(mu <= 0)
            or np.iscomplexobj(omega) or isinstance(omega, (bool, np.bool_))
            or not np.isfinite(omega) or omega <= 0):
        raise ValueError("Finite positive permeability and angular frequency are required")
    area = np.empty((nt, 3, 3)); volume = np.empty(nt); inverse_metric = np.empty_like(area)
    for first in range(0, nt, chunk_tetrahedra):
        if checkpoint is not None:
            checkpoint()
        end = min(first+chunk_tetrahedra, nt)
        v = nodes[cells[first:end]]
        displacement = v[:, 1:]-v[:, :1]
        scale = np.linalg.norm(displacement, axis=2).max(axis=1)
        if np.any(scale <= 0):
            raise ValueError("Degenerate local geometry")
        determinant = np.linalg.det(displacement/scale[:, None, None])
        if not np.isfinite(determinant).all() or np.any(abs(determinant) < 1e-12):
            raise ValueError("Degenerate or unadmitted near-flat local geometry")
        volume[first:end] = abs(determinant)*scale**3/6
        area[first:end] = np.stack((np.cross(displacement[:, 0], displacement[:, 1]),
                         np.cross(displacement[:, 0], displacement[:, 2]),
                         np.cross(displacement[:, 1], displacement[:, 2])), axis=1)/2
        inverse_metric[first:end] = ((mu[first:end]/volume[first:end])[:, None, None]
            * (area[first:end] @ np.swapaxes(area[first:end], 1, 2)))
        if (not np.isfinite(inverse_metric[first:end]).all() or np.any(volume[first:end] <= 0)
                or not np.isfinite(volume[first:end]).all()):
            raise ValueError("Nonfinite mixed geometry metric")
        # Cholesky is only a local geometry check, not a field solve.
        try:
            np.linalg.cholesky(inverse_metric[first:end])
        except np.linalg.LinAlgError as exc:
            raise ValueError("Mixed local geometry metric is not positive definite") from exc
    lookup = np.full(len(edges), -1, dtype=np.int64)
    lookup[free] = np.arange(ne)
    face_edges = np.array([[0, 3, 1], [0, 4, 2], [1, 5, 2]])
    cols = lookup[local[:, face_edges]].ravel()
    rows = np.repeat(np.arange(3*nt), 3)
    values = (expected_signs[:, face_edges]*np.array([1, 1, -1])).ravel()
    keep = cols >= 0
    incidence = sparse.coo_matrix((values[keep], (rows[keep], cols[keep])), shape=(3*nt, ne)).tocsr()
    incidence.sort_indices()
    # Preserve integer circulation coefficients until the solver CSR boundary.
    block_cols = np.broadcast_to(3*np.arange(nt)[:, None, None]+np.arange(3), (nt, 3, 3)).ravel()
    metric = sparse.coo_matrix((inverse_metric.ravel(), (rows, block_cols)), shape=(3*nt, 3*nt)).tocsr()
    metric.eliminate_zeros(); metric.sort_indices()
    eps = _real_csr(system.electric_mass, ne, 'M_epsilon')
    sigma = _real_csr(system.conduction_mass, ne, 'M_sigma')
    material = (-omega**2*eps + 1j*omega*sigma).astype(np.complex128).tocsr()
    material.eliminate_zeros(); material.sort_indices()
    operator = sparse.bmat([[material, incidence.T], [incidence, -metric]], format='csr', dtype=np.complex128)
    operator.eliminate_zeros(); operator.sort_indices()
    if not np.isfinite(operator.data).all():
        raise ValueError("Nonfinite mixed Maxwell operator")
    if checkpoint is not None:
        checkpoint()
    area.flags.writeable = False; volume.flags.writeable = False
    return MixedSystem(system, incidence, metric, material, operator, area, volume,
        {'estimated_workspace_bytes': estimated, 'memory_budget_bytes': memory_budget_bytes,
         'electric_unknowns': ne, 'local_face_unknowns': 3*nt,
         'chunk_tetrahedra': chunk_tetrahedra, 'explicit_larger_policy': False,
         'operator_nnz': operator.nnz, 'factorization_included': False,
         'material_mass_ownership': 'unchanged full consistent M_epsilon and M_sigma',
         'curl_ownership': 'integer D and local W_inverse; historical rounded K unused'})


def port_system(mixed, port_loads, *, source_currents=None):
    """Append zero auxiliary forcing/observation to existing finite sheet loads."""
    loads = sparse.csr_matrix(port_loads)
    if (loads.shape[0] != mixed.electric_size or not 1 <= loads.shape[1] <= MAXIMUM_SOURCES
            or not np.isfinite(loads.data).all()
            or np.iscomplexobj(loads.data) and np.any(loads.data.imag != 0)
            or np.any(np.asarray(abs(loads).sum(axis=0)).ravel() == 0)):
        raise ValueError("Bound finite real source-sheet columns are required")
    loads = loads.real.astype(np.float64)
    if source_currents is None:
        currents = np.eye(loads.shape[1], dtype=complex)
    else:
        currents = np.asarray(source_currents, dtype=complex)
    if (currents.ndim != 2 or currents.shape[0] != loads.shape[1]
            or not 1 <= currents.shape[1] <= MAXIMUM_SOURCES or not np.isfinite(currents).all()
            or np.any(np.linalg.norm(currents, axis=0) == 0)):
        raise ValueError("Finite nonzero source current columns are required")
    source = sparse.vstack((sparse.csr_matrix(-1j*mixed.electric_system.omega_rad_s*(loads @ currents)),
        sparse.csr_matrix((3*len(mixed.volumes_m3), currents.shape[1]), dtype=complex)), format='csr')
    observation = sparse.hstack((-loads.T,
        sparse.csr_matrix((loads.shape[1], 3*len(mixed.volumes_m3)))), format='csr', dtype=complex)
    return {'sources': source, 'observations': observation, 'source_currents_A': currents.copy(),
            'normalization': 'RMS', 'current_direction': 'into passive',
            'native_execution': False, 'physical_qualification': False}


def project_fields_twofold(mixed, high, low, element_ids, barycentric, *, memory_budget_bytes, checkpoint=None):
    """Consume both mixed state components; H is read from local face variables.

    H = j area.T z/(omega volume). Original mixed-equation residuals, including
    D e - W_inverse z, must be checked by the solver/readback. This projection
    cannot itself claim consistency of an arbitrary caller-supplied mixed pair.
    """
    high, low = _states(high, low, mixed.operator.shape[0], memory_budget_bytes)
    ids = np.asarray(element_ids)
    if ids.ndim != 1:
        raise ValueError("A bounded element observation roster is required")
    count = len(ids)
    estimate = high.nbytes+low.nbytes+count*(27*256+high.shape[1]*16*12)+len(mixed.electric_system.edges)*8
    if estimate > memory_budget_bytes:
        raise MemoryError("Mixed observation workspace estimate exceeds the explicit budget")
    electric, _ = field_projectors(mixed.electric_system, ids, barycentric,
                                   checkpoint=checkpoint, include_magnetic=False)
    geometric = (1j*np.swapaxes(mixed.area_vectors_m2[ids], 1, 2)
                 /(mixed.electric_system.omega_rad_s*mixed.volumes_m3[ids, None, None]))
    rows = np.repeat(np.arange(3*count), 3)
    cols = np.broadcast_to(3*ids[:, None, None]+np.arange(3), (count, 3, 3)).ravel()
    magnetic = sparse.coo_matrix((geometric.ravel(), (rows, cols)), shape=(3*count, 3*len(mixed.volumes_m3))).tocsr()
    magnetic.eliminate_zeros(); magnetic.sort_indices()
    ne = mixed.electric_size
    e = project_twofold(electric, high[:ne], low[:ne], checkpoint=checkpoint).reshape(count, 3, -1)
    h = project_twofold(magnetic, high[ne:], low[ne:], checkpoint=checkpoint).reshape(count, 3, -1)
    return {'E_V_m': e, 'H_A_m': h, 'state_components_consumed': ['high', 'low'],
            'state_recombined_before_projection': False, 'output': 'rounded complex128 observations',
            'magnetic_representation': 'mixed_local_face_auxiliary',
            'estimated_workspace_bytes': estimate, 'native_execution': False,
            'physical_qualification': False, 'continuous_material_interface_field_qualified': False}
