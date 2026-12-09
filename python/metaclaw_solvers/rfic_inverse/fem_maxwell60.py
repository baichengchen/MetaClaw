"""Isolated conforming tetrahedral Maxwell assembly for selected responses.

The input is an explicitly supplied affine tetrahedral mesh, not a Gmsh/native
launcher or a canonical RFIC geometry lowerer. Lowest-order Nedelec edge
unknowns are oriented line integrals of RMS E, with exp(+j omega t). Copper
remains a finite volume. Full local mass matrices retain tangential coupling.
Mesh overlap, canonical material/contact ownership, exterior truncation and
spatial accuracy are not qualified by this numerical helper.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse

from .maxwell_solve import SolvePolicy, original_residual, solve_selected, solve_selected_contained


LOCAL_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
LOCAL_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
MAXIMUM_TETRAHEDRA = 4096
MAXIMUM_NODES = 8192
MAXIMUM_SOURCES = 8


def _real_array(value, name, *, shape=None):
    raw = np.asarray(value)
    if (np.iscomplexobj(raw) or raw.dtype.kind not in "fiu"
            or (shape is not None and raw.shape != shape)):
        raise ValueError(f"{name} must be real numerical data with the required shape")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value, name):
    raw = _real_array(value, name, shape=())
    if raw <= 0:
        raise ValueError(f"{name} must be positive")
    return float(raw)


def _integer_array(value, name, *, columns):
    result = np.asarray(value)
    if result.ndim != 2 or result.shape[1] != columns or result.dtype.kind not in "iu":
        raise ValueError(f"{name} requires integer rows of length {columns}")
    return result.astype(np.int64, copy=True)


def _coefficient(value, count, name, *, positive):
    raw = _real_array(value, name)
    if raw.shape not in ((), (count,)):
        raise ValueError(f"{name} must be scalar or one value per tetrahedron")
    result = np.broadcast_to(raw, (count,)).copy()
    if np.any(result <= 0 if positive else result < 0):
        raise ValueError(f"{name} has an invalid sign")
    return result


@dataclass(frozen=True)
class Tetrahedron:
    vertices_m: np.ndarray
    volume_m3: float
    gradients_per_m: np.ndarray
    curls_per_m2: np.ndarray
    mass_m: np.ndarray
    curl_mass_per_m: np.ndarray

    def barycentric(self, points_m):
        points = _real_array(points_m, "points_m")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Points must be [point, xyz]")
        tail = (points - self.vertices_m[0]) @ self.gradients_per_m[1:].T
        return np.column_stack((1-tail.sum(axis=1), tail))

    def basis(self, barycentric):
        lam = _real_array(barycentric, "barycentric")
        if (lam.ndim != 2 or lam.shape[1] != 4
                or np.max(abs(lam.sum(axis=1)-1), initial=0) > 1e-12
                or np.any(lam < -1e-12) or np.any(lam > 1+1e-12)):
            raise ValueError("Barycentric samples must be inside the tetrahedron")
        return np.stack([lam[:, i, None]*self.gradients_per_m[j]
                         -lam[:, j, None]*self.gradients_per_m[i]
                         for i, j in LOCAL_EDGES], axis=1)


def tetrahedron(vertices_m):
    """Exact affine edge mass/curl integrals; no numerical field solve."""
    vertices = _real_array(vertices_m, "vertices_m", shape=(4, 3)).copy()
    jacobian = (vertices[1:] - vertices[0]).T
    scale = np.linalg.norm(jacobian, axis=0).max()
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate tetrahedron")
    determinant = float(np.linalg.det(jacobian/scale))
    if not math.isfinite(determinant) or abs(determinant) < 1e-12:
        raise ValueError("Degenerate or unadmitted near-flat tetrahedron")
    gradients = np.empty((4, 3))
    gradients[1:] = np.linalg.inv(jacobian)
    gradients[0] = -gradients[1:].sum(axis=0)
    volume = abs(determinant)*scale**3/6
    if not math.isfinite(volume) or volume <= 0 or not np.isfinite(gradients).all():
        raise ValueError("Tetrahedron scale is outside finite numerical range")
    curls = np.array([2*np.cross(gradients[i], gradients[j]) for i, j in LOCAL_EDGES])
    moments = volume*(np.ones((4, 4))+np.eye(4))/20
    mass = np.empty((6, 6))
    for a, (i, j) in enumerate(LOCAL_EDGES):
        for b, (k, ell) in enumerate(LOCAL_EDGES):
            mass[a, b] = (
                moments[i, k]*np.dot(gradients[j], gradients[ell])
                -moments[i, ell]*np.dot(gradients[j], gradients[k])
                -moments[j, k]*np.dot(gradients[i], gradients[ell])
                +moments[j, ell]*np.dot(gradients[i], gradients[k]))
    curl_mass = volume*(curls @ curls.T)
    if not np.isfinite(mass).all() or not np.isfinite(curl_mass).all():
        raise ValueError("Nonfinite local Maxwell integral")
    for array in (vertices, gradients, curls, mass, curl_mass):
        array.flags.writeable = False
    return Tetrahedron(vertices, volume, gradients, curls, mass, curl_mass)


@dataclass(frozen=True)
class MeshSystem:
    nodes_m: np.ndarray
    tetrahedra: np.ndarray
    edges: np.ndarray
    element_edges: np.ndarray
    element_signs: np.ndarray
    free_edges: np.ndarray
    omega_rad_s: float
    epsilon_F_m: np.ndarray
    mu_H_m: np.ndarray
    sigma_S_m: np.ndarray
    elements: tuple[Tetrahedron, ...]
    operator: sparse.csr_matrix
    electric_mass: sparse.csr_matrix
    conduction_mass: sparse.csr_matrix
    curl_matrix: sparse.csr_matrix
    face_owners: dict

    @property
    def qualification(self):
        return {"native_execution": False, "physical_qualification": False,
                "canonical_geometry_qualified": False,
                "method": "affine lowest-order conforming Nedelec source control",
                "mesh_nonoverlap_and_material_partition_qualified": False}


def assemble_mesh(nodes_m, cells, *, frequency_hz, epsilon_F_m, mu_H_m,
                  conductivity_S_m, loss_tangent=0.0, pec_edges=(), checkpoint=None):
    """Assemble a small supplied conforming mesh; PEC constrains only named edges.

    This source helper is capped at 4096 tetrahedra/8192 nodes. No parent native
    cell or resource admission is changed. Boundary-face coverage and nonoverlap
    still require the future geometry/mesher adapter's independent readback.
    """
    if len(cells) < 1 or len(cells) > MAXIMUM_TETRAHEDRA or len(nodes_m) > MAXIMUM_NODES:
        raise ValueError("Source-only tetrahedral assembly count cap exceeded")
    nodes = _real_array(nodes_m, "nodes_m")
    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) < 4:
        raise ValueError("nodes_m must contain xyz rows")
    nodes = nodes.copy()
    if len(np.unique(nodes, axis=0)) != len(nodes):
        raise ValueError("Coincident distinct nodes are not a conforming shared-node mesh")
    tets = _integer_array(cells, "tetrahedra", columns=4)
    if np.any(tets < 0) or np.any(tets >= len(nodes)):
        raise ValueError("Invalid tetrahedron node index")
    unique_cells = set()
    for row in tets:
        key = tuple(sorted(row))
        if len(set(key)) != 4 or key in unique_cells:
            raise ValueError("Repeated vertex or duplicate tetrahedron")
        unique_cells.add(key)
    if len(set(np.unique(tets))) != len(nodes):
        raise ValueError("Every supplied node must belong to a tetrahedron")
    omega = 2*math.pi*_positive(frequency_hz, "frequency_hz")
    eps = _coefficient(epsilon_F_m, len(tets), "epsilon_F_m", positive=True)
    mu = _coefficient(mu_H_m, len(tets), "mu_H_m", positive=True)
    sigma = _coefficient(conductivity_S_m, len(tets), "conductivity_S_m", positive=False)
    tangent = _coefficient(loss_tangent, len(tets), "loss_tangent", positive=False)
    sigma += omega*eps*tangent
    if not np.isfinite(sigma).all() or not math.isfinite(omega):
        raise ValueError("Nonfinite constitutive coefficient")
    edge_keys = sorted({tuple(sorted((int(row[i]), int(row[j]))))
                        for row in tets for i, j in LOCAL_EDGES})
    edge_index = {edge: number for number, edge in enumerate(edge_keys)}
    edges = np.asarray(edge_keys, dtype=np.int64)
    element_edges = np.empty((len(tets), 6), dtype=np.int64)
    element_signs = np.empty((len(tets), 6), dtype=np.float64)
    owners = {}
    elements = []
    rows, columns, kvals, evals, svals = [], [], [], [], []
    for number, row in enumerate(tets):
        if checkpoint is not None:
            checkpoint()
        element = tetrahedron(nodes[row])
        elements.append(element)
        ids, signs = [], []
        for i, j in LOCAL_EDGES:
            a, b = int(row[i]), int(row[j])
            ids.append(edge_index[tuple(sorted((a, b)))])
            signs.append(1 if a < b else -1)
        ids, signs = np.array(ids), np.array(signs)
        element_edges[number], element_signs[number] = ids, signs
        sign_matrix = signs[:, None]*signs[None, :]
        rows.extend(np.repeat(ids, 6)); columns.extend(np.tile(ids, 6))
        kvals.extend((element.curl_mass_per_m/mu[number]*sign_matrix).ravel())
        evals.extend((element.mass_m*eps[number]*sign_matrix).ravel())
        svals.extend((element.mass_m*sigma[number]*sign_matrix).ravel())
        for local_face in LOCAL_FACES:
            key = tuple(sorted(int(row[index]) for index in local_face))
            owners.setdefault(key, []).append(number)
            if len(owners[key]) > 2:
                raise ValueError("Nonmanifold tetrahedral face")
    for face, adjacent in owners.items():
        if len(adjacent) == 2:
            points = nodes[list(face)]
            normal = np.cross(points[1]-points[0], points[2]-points[0])
            opposite = [next(int(index) for index in tets[owner] if int(index) not in face)
                        for owner in adjacent]
            distances = (nodes[opposite]-points[0]) @ normal
            if distances[0]*distances[1] >= 0:
                raise ValueError("Shared-face tetrahedra must lie on opposite sides")
    pec = np.asarray(pec_edges)
    if pec.size == 0:
        pec = np.empty((0, 2), dtype=np.int64)
    pec = _integer_array(pec, "pec_edges", columns=2)
    constrained = set()
    for pair in pec:
        key = tuple(sorted(pair))
        if key not in edge_index or edge_index[key] in constrained:
            raise ValueError("PEC edge is absent or duplicated")
        constrained.add(edge_index[key])
    free = np.array([index for index in range(len(edges)) if index not in constrained], dtype=np.int64)
    if not len(free):
        raise ValueError("No unconstrained Maxwell unknowns")
    shape = (len(edges), len(edges))
    def matrix(values):
        full = sparse.coo_matrix((values, (rows, columns)), shape=shape).tocsr()
        result = full[free][:, free].tocsr()
        result.sum_duplicates(); result.eliminate_zeros(); result.sort_indices()
        return result
    k, e, s = matrix(kvals), matrix(evals), matrix(svals)
    a = (k - omega**2*e + 1j*omega*s).astype(np.complex128).tocsr()
    a.sum_duplicates(); a.eliminate_zeros(); a.sort_indices()
    if not np.isfinite(a.data).all():
        raise ValueError("Nonfinite assembled Maxwell matrix")
    for value in (nodes, tets, edges, element_edges, element_signs, free, eps, mu, sigma):
        value.flags.writeable = False
    return MeshSystem(nodes, tets, edges, element_edges, element_signs, free,
                      omega, eps, mu, sigma, tuple(elements), a, e, s, k, owners)


def sheet_port_load(system, *, face_nodes, corners_m):
    """Integrate the exact finite rectangular sheet, negative edge to positive.

    Corners are [negative-left, negative-right, positive-right, positive-left].
    All triangles must be actual mesh faces and tile the stated rectangle. The
    returned dimensionless F satisfies B=-j omega F and V=-F.T u. This validates
    the sheet discretization, not its contacts against canonical RFIC solids.
    """
    corners = _real_array(corners_m, "corners_m", shape=(4, 3))
    width_vector, length_vector = corners[1]-corners[0], corners[3]-corners[0]
    width, length = np.linalg.norm(width_vector), np.linalg.norm(length_vector)
    scale = max(width, length)
    if (min(width, length) <= 0 or not math.isfinite(scale)
            or np.linalg.norm(corners[2] - corners[1] - length_vector) > scale*1e-12
            or abs(np.dot(width_vector, length_vector)) > width*length*1e-12):
        raise ValueError("A nondegenerate oriented rectangle is required")
    faces = _integer_array(face_nodes, "face_nodes", columns=3)
    if not len(faces) or len(faces) > 8192:
        raise ValueError("Finite nonempty sheet face roster required")
    keys = [tuple(sorted(int(index) for index in face)) for face in faces]
    if len(set(keys)) != len(keys) or any(key not in system.face_owners for key in keys):
        raise ValueError("Sheet triangles must be distinct existing mesh faces")
    normal = np.cross(width_vector/width, length_vector/length)
    coordinates = {}
    oriented_edges = {}
    total_area = 0.0
    full = np.zeros(len(system.edges))
    for face, key in zip(faces, keys):
        points = system.nodes_m[face]
        delta = points-corners[0]
        xy = np.column_stack((delta @ width_vector/width**2,
                              delta @ length_vector/length**2))
        if (np.max(abs(delta @ normal)) > scale*1e-12
                or np.any(xy < -1e-12) or np.any(xy > 1+1e-12)):
            raise ValueError("Sheet triangles leave the exact rectangle")
        first, second = xy[1]-xy[0], xy[2]-xy[0]
        signed = float(first[0]*second[1]-first[1]*second[0])
        if abs(signed) < 1e-14:
            raise ValueError("Degenerate sheet triangle")
        if signed < 0:
            face = face[[0, 2, 1]]; points = points[[0, 2, 1]]; xy = xy[[0, 2, 1]]
            signed = -signed
        area = signed*width*length/2
        total_area += area
        for index, coordinate in zip(face, xy):
            coordinates[int(index)] = coordinate
        for first, second in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge = tuple(sorted((int(first), int(second))))
            oriented_edges.setdefault(edge, []).append(1 if first < second else -1)
        contributions = []
        for owner in system.face_owners[key]:
            element = system.elements[owner]
            basis = element.basis(element.barycentric(points.mean(axis=0, keepdims=True)))[0]
            local = area*(basis @ (length_vector/length))/width
            contribution = np.zeros(len(system.edges))
            contribution[system.element_edges[owner]] = local*system.element_signs[owner]
            contributions.append(contribution)
        if (len(contributions) == 2 and np.linalg.norm(contributions[0]-contributions[1])
                > 1e-11*max(np.linalg.norm(contributions[0]), 1e-300)):
            raise ValueError("Shared-face tangential source maps disagree")
        full += contributions[0]
    if abs(total_area-width*length) > 1e-11*width*length:
        raise ValueError("Sheet faces do not cover the entire rectangle")
    boundary_intervals = {0: [], 1: [], 2: [], 3: []}
    for edge, directions in oriented_edges.items():
        if len(directions) == 2 and sum(directions) == 0:
            continue
        if len(directions) != 1:
            raise ValueError("Overlapping or inconsistent sheet triangulation")
        endpoints = np.array([coordinates[index] for index in edge])
        assigned = False
        for side, axis, coordinate in ((0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)):
            if np.all(abs(endpoints[:, axis]-coordinate) <= 1e-12):
                boundary_intervals[side].append(sorted(endpoints[:, 1-axis]))
                assigned = True
                break
        if not assigned:
            raise ValueError("Sheet contains an interior boundary/hole")
    for intervals in boundary_intervals.values():
        position = 0.0
        for start, end in sorted(intervals):
            if abs(start-position) > 1e-12 or end <= start:
                raise ValueError("Sheet boundary has a gap or overlap")
            position = end
        if abs(position-1) > 1e-12:
            raise ValueError("Incomplete rectangular sheet boundary")
    result = full[system.free_edges]
    if not np.isfinite(result).all() or np.linalg.norm(result) == 0:
        raise ValueError("Source is zero on unconstrained Maxwell unknowns")
    return result


def selected_response(system, port_loads, *, policy, source_currents=None,
                      observations=None, cancel_check=None, workdir=None):
    """Use the existing bounded selected-response engine, without new dispatch."""
    loads = _real_array(port_loads, "port_loads")
    n = len(system.free_edges)
    if loads.ndim != 2 or loads.shape[0] != n or not 1 <= loads.shape[1] <= MAXIMUM_SOURCES:
        raise ValueError("At most eight explicit source-sheet columns are required")
    if np.any(np.linalg.norm(loads, axis=0) == 0):
        raise ValueError("Every port load must be nonzero")
    current = np.eye(loads.shape[1], dtype=complex) if source_currents is None else np.asarray(source_currents, dtype=complex)
    if (current.ndim != 2 or current.shape[0] != loads.shape[1]
            or not 1 <= current.shape[1] <= MAXIMUM_SOURCES or not np.isfinite(current).all()):
        raise ValueError("Finite explicit independent/coherent source currents required")
    b = sparse.csr_matrix(-1j*system.omega_rad_s*(loads @ current))
    c = sparse.csr_matrix(-loads.T, dtype=complex) if observations is None else sparse.csr_matrix(observations, dtype=complex)
    if c.shape[1] != n or c.shape[0] < 1 or not np.isfinite(c.data).all():
        raise ValueError("Explicit finite field/network observations required")
    if not isinstance(policy, SolvePolicy):
        raise ValueError("The existing SolvePolicy must bound selected-response work")
    if policy.preconditioner == "equilibrated_lu_refinement" or policy.retain_states:
        raise ValueError("Compensated high/low projection is not implemented by this FEM source control")
    if policy.preconditioner == "block_jacobi":
        if workdir is not None:
            raise ValueError("The in-process source control does not consume a work directory")
        answer = solve_selected(system.operator, b, c, policy=policy, cancel_check=cancel_check)
    else:
        if workdir is None:
            raise ValueError("An explicit fresh workdir is required for contained sparse factors")
        answer = solve_selected_contained(system.operator, b, c, policy=policy,
                                         cancel_check=cancel_check, workdir=workdir)
    return {**answer, "assembly": system.qualification,
            "source_convention": "B=-j*omega*F; port V=-F.T*u; RMS exp(+j*omega*t)",
            "constitutive_update": "full local edge mass blocks; no diagonal-contrast adapter"}


def fields(system, states, element_ids, barycentric, *, state_low=None):
    """One-sided E/H for single-complex source controls, not high/low authority.

    A compensated outcome must retain both components through every projection.
    That path is not implemented here and is explicitly refused; passing only a
    retained native high component is outside this API's source-control scope.
    """
    if state_low is not None or isinstance(states, dict):
        raise ValueError("Compensated high/low field projection is not implemented")
    u = np.asarray(states, dtype=complex)
    ids = np.asarray(element_ids)
    lam = _real_array(barycentric, "barycentric")
    if (u.ndim != 2 or u.shape[0] != len(system.free_edges)
            or not 1 <= u.shape[1] <= MAXIMUM_SOURCES or not np.isfinite(u).all()
            or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or len(ids) > 65536 or lam.shape != (len(ids), 4)
            or np.any(ids < 0) or np.any(ids >= len(system.elements))):
        raise ValueError("Finite bounded states and matching element samples required")
    full = np.zeros((len(system.edges), u.shape[1]), dtype=complex)
    full[system.free_edges] = u
    electric = np.empty((len(ids), 3, u.shape[1]), dtype=complex)
    magnetic = np.empty_like(electric)
    for index, (element_id, point) in enumerate(zip(ids, lam)):
        element = system.elements[element_id]
        local = full[system.element_edges[element_id]]*system.element_signs[element_id, :, None]
        electric[index] = element.basis(point[None, :])[0].T @ local
        magnetic[index] = -(element.curls_per_m2.T @ local)/(1j*system.omega_rad_s*system.mu_H_m[element_id])
    return {"E_V_m": electric, "H_A_m": magnetic,
            "representation": "element-sided affine E and piecewise-constant curl-derived H",
            **system.qualification}


def local_material_delta(system, element_id, *, epsilon_F_m, mu_H_m,
                         conductivity_S_m, loss_tangent=0.0):
    """Full indexed Delta for one element; does not mutate the original matrix."""
    if type(element_id) is not int or not 0 <= element_id < len(system.elements):
        raise ValueError("One actual tetrahedron index required")
    eps = _positive(epsilon_F_m, "epsilon_F_m")
    mu = _positive(mu_H_m, "mu_H_m")
    sigma = _coefficient(conductivity_S_m, 1, "conductivity_S_m", positive=False)[0]
    tangent = _coefficient(loss_tangent, 1, "loss_tangent", positive=False)[0]
    sigma += system.omega_rad_s*eps*tangent
    element = system.elements[element_id]
    delta = ((1/mu-1/system.mu_H_m[element_id])*element.curl_mass_per_m
             -system.omega_rad_s**2*(eps-system.epsilon_F_m[element_id])*element.mass_m
             +1j*system.omega_rad_s*(sigma-system.sigma_S_m[element_id])*element.mass_m)
    signs = system.element_signs[element_id]
    delta *= signs[:, None]*signs[None, :]
    lookup = {int(edge): index for index, edge in enumerate(system.free_edges)}
    keep = [index for index, edge in enumerate(system.element_edges[element_id]) if int(edge) in lookup]
    indices = np.array([lookup[int(system.element_edges[element_id, index])] for index in keep], dtype=int)
    delta = delta[np.ix_(keep, keep)]
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite full local material update")
    return {"indices": indices, "delta": delta, "diagonal_only": False,
            "physical_qualification": False, "native_execution": False}


def green_update_states(operator, sources, base_states, patch_response, *, indices, delta,
                        base_state_low=None, patch_response_low=None):
    """Bounded full-block algebra with mandatory original updated-A residual.

    Q=solve(A0,U) and X0=solve(A0,B) are caller-retained numerical states. This
    helper performs no native operation and confers no physical qualification.
    Its small patch cap is independent of any future material-search admission.
    """
    if (base_state_low is not None or patch_response_low is not None
            or isinstance(base_states, dict) or isinstance(patch_response, dict)):
        raise ValueError("Compensated high/low Green updates are not implemented")
    if not sparse.isspmatrix_csr(operator) or operator.shape[0] != operator.shape[1]:
        raise ValueError("Original square CSR Maxwell operator required")
    n = operator.shape[0]
    ids = np.asarray(indices)
    d = np.asarray(delta, dtype=complex)
    x = np.asarray(base_states, dtype=complex)
    q = np.asarray(patch_response, dtype=complex)
    b = np.asarray(sources, dtype=complex)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 1 <= len(ids) <= 64
            or len(set(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= n)
            or d.shape != (len(ids), len(ids)) or q.shape != (n, len(ids))
            or x.ndim != 2 or x.shape[0] != n or not 1 <= x.shape[1] <= MAXIMUM_SOURCES
            or b.shape != x.shape or q.nbytes+x.nbytes+b.nbytes > 128*1024**2
            or any(not np.isfinite(array).all() for array in (d, x, q, b))):
        raise ValueError("Finite bounded full-block update data required")
    if not np.isfinite(operator.data).all():
        raise ValueError("Nonfinite original operator")
    injection = np.zeros_like(q)
    injection[ids, np.arange(len(ids))] = 1
    _, base_residual = original_residual(operator, x, b)
    _, patch_residual = original_residual(operator, q, injection)
    if np.any(base_residual > 1e-10) or np.any(patch_residual > 1e-10):
        raise ValueError("Original base/patch response residual fails")
    correction = np.linalg.solve(np.eye(len(ids))+q[ids] @ d, x[ids])
    updated = x-q @ (d @ correction)
    addition = sparse.coo_matrix((d.ravel(), (np.repeat(ids, len(ids)), np.tile(ids, len(ids)))),
                                 shape=operator.shape).tocsr()
    new_operator = (operator+addition).tocsr()
    _, residual = original_residual(new_operator, updated, b)
    if not np.isfinite(updated).all() or np.any(residual > 1e-10):
        raise ValueError("Original updated Maxwell residual fails")
    return {"states": updated, "original_each_source_residual": residual,
            "full_local_block_retained": True, "physical_qualification": False,
            "native_execution": False}
