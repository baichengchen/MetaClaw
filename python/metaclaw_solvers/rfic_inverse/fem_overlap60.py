"""Exact polynomial volume integration on affine tetrahedron intersections.

This is a mesh-comparison observer, not a field solver. Convex intersections
are partitioned into tetrahedra; moments through degree two integrate affine
complex E and constant H on a common physical volume. Callers must verify
material identity and complete per-cell volume coverage before acceptance.
"""
from __future__ import annotations

from itertools import combinations
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull, QhullError

_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
_TOL = 2e-12


def stellar_candidate_graph(nodes_m, tetrahedra, material_ids, face_rosters,
                            child_arrays, *, memory_budget_bytes, checkpoint=None):
    """Rebind a canonical stellar partition and return its complete pair graph.

    The caller must already have admitted the parent mesh as a conforming,
    nonoverlapping partition. Local face checks do not establish global parent
    nonoverlap. Exact canonical regeneration proves that each child is contained
    in its stated parent and that the children partition each parent; therefore
    intersections with other admitted parents have zero volume. Integration,
    independent original-volume coverage, material checks and fine-field norm
    checks remain the caller's responsibility.

    No field is interpolated here. Both selected four-child parents and unchanged
    one-child parents are included. Int32 offset storage is accepted only through
    an exact int64 round trip; indices never inherit the platform's default int.
    """
    from .fem_stellar60 import subdivide

    if (type(memory_budget_bytes) is not int or memory_budget_bytes <= 0
            or (checkpoint is not None and not callable(checkpoint))):
        raise ValueError('Finite memory bound and callable checkpoint required')
    required = ('nodes_m', 'tetrahedra', 'material_ids', 'parent_map',
                'parent_child_offsets', 'selected_parents')
    if not isinstance(child_arrays, dict) or not set(required) <= set(child_arrays):
        raise ValueError('Complete original child geometry and lineage required')
    for key in required:
        value = child_arrays[key]
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            raise ValueError('Bounded numeric original child arrays required')
    retained_bytes = (sum(child_arrays[key].nbytes for key in required)
                      + 64*child_arrays['tetrahedra'].size + 32*tetrahedra.size)
    if retained_bytes + 2**20 >= memory_budget_bytes:
        raise MemoryError('Retained child and graph reservation before regeneration')
    check = checkpoint if checkpoint is not None else lambda: None
    expected, proof = subdivide(nodes_m, tetrahedra, material_ids, face_rosters,
        memory_budget_bytes=memory_budget_bytes-retained_bytes-2**20, checkpoint=check)
    for key in required:
        actual, value = child_arrays[key], expected[key]
        if key == 'parent_child_offsets':
            if actual.dtype not in (np.dtype('int32'), np.dtype('int64')):
                raise ValueError('Exact signed original child offsets required')
            widened = actual.astype(np.int64)
            if not np.array_equal(widened.astype(actual.dtype), actual):
                raise ValueError('Child offset widening must be reversible')
            equal = actual.shape == value.shape and np.array_equal(widened, value)
        else:
            equal = (actual.dtype == value.dtype and actual.shape == value.shape
                     and np.array_equal(np.ascontiguousarray(actual).view(np.uint8),
                                        np.ascontiguousarray(value).view(np.uint8)))
        if not equal:
            raise ValueError('Exact original stellar array differs: '+key)
    check()
    count = len(expected['tetrahedra'])
    indptr = expected['parent_child_offsets'].astype(np.int64)
    indices = np.arange(count, dtype=np.int64)
    widths = np.ones(len(tetrahedra), dtype=np.int64)
    widths[expected['selected_parents']] = 4
    if (indptr[0] != 0 or indptr[-1] != count
            or not np.array_equal(np.diff(indptr), widths)
            or not np.array_equal(expected['parent_map'],
                                  np.repeat(np.arange(len(tetrahedra), dtype=np.int64), widths))):
        raise ValueError('Complete one-or-four-child partition required')
    graph = dict(indptr=indptr, indices=indices,
                 coarse_material=material_ids.copy(),
                 fine_material=expected['material_ids'].copy())
    for value in graph.values():
        value.flags.writeable = False
    return graph, dict(stellar=proof, all_children_once=True,
        complete_positive_pair_count=count, exact_original_geometry_rebound=True,
        parent_conforming_nonoverlap_is_required_input=True,
        parent_global_nonoverlap_independently_proved=False,
        independent_coverage_and_field_integrals_still_required=True,
        field_comparison_performed=False, physical_qualification=False)


def candidate_rows(left_vertices, right_vertices, *, max_pairs,
                   memory_budget_bytes, checkpoint=None):
    """Yield every strict bounding-box overlap without a global-radius query.

    A positive-volume tetrahedron intersection requires strict overlap of its
    three bounding intervals. Size-binned infinity-norm trees accelerate that
    exact necessary condition; they do not decide geometric intersection or
    material identity. Callers still owe complete volume coverage on both meshes.
    The pair ceiling is cumulative and charged before yielding each row.
    """
    from scipy.spatial import cKDTree

    if (type(max_pairs) is not int or max_pairs <= 0
            or type(memory_budget_bytes) is not int or memory_budget_bytes <= 0
            or (checkpoint is not None and not callable(checkpoint))):
        raise ValueError('Finite pair/memory bounds and callable checkpoint required')
    arrays = (left_vertices, right_vertices)
    for value in arrays:
        if (not isinstance(value, np.ndarray) or value.dtype != np.float64
                or value.ndim != 3 or value.shape[1:] != (4, 3)
                or not 0 < len(value) <= 2_000_000):
            raise ValueError('Bounded original float64 tetrahedron vertices required')
    # Includes original vertices, all bounding arrays, tree/index copies, a
    # maximum query/list conversion and a caller-retained int64 pair roster.
    reservation = 384 * len(arrays[0]) + 768 * len(arrays[1]) + 16 * max_pairs + 2**20
    if reservation > memory_budget_bytes:
        raise MemoryError('Complete broad-phase working and pair reservation')
    check = checkpoint if checkpoint is not None else lambda: None
    bounds = []
    for value in arrays:
        check()
        if not np.isfinite(value).all():
            raise ValueError('Original vertices must be finite')
        low, high = value.min(axis=1), value.max(axis=1)
        center = low * .5 + high * .5
        # Outward error allowance encloses the represented bounding intervals
        # even when their center is rounded at a large translated origin.
        extent = np.maximum(abs(high-center), abs(low-center)).max(axis=1)
        scale = np.maximum(abs(low), abs(high)).max(axis=1)
        extent = np.nextafter(extent + 8*np.finfo(float).eps*scale, np.inf)
        if not np.isfinite(extent).all() or np.any(extent <= 0):
            raise ValueError('Finite positive bounding extent required')
        bounds.append((low, high, center, extent))
    lo, hi, center, radius = bounds[1]
    exponents = np.frexp(radius)[1]
    levels = np.unique(exponents)
    if len(levels) > 128:
        raise ValueError('At most128 represented cell-size levels are admitted')
    groups = []
    for level in levels:
        check()
        ids = np.flatnonzero(exponents == level)
        groups.append((ids, cKDTree(center[ids]), float(radius[ids].max())))
    left_low, left_high, left_center, left_radius = bounds[0]
    count = 0
    for index in range(len(left_vertices)):
        check(); pieces = []
        for ids, tree, maximum in groups:
            check()
            query_radius = np.nextafter(left_radius[index] + maximum, np.inf)
            if not np.isfinite(query_radius):
                raise ValueError('Bounding query overflow')
            hits = np.asarray(tree.query_ball_point(left_center[index], query_radius,
                                                   p=np.inf, eps=0), dtype=np.int64)
            if len(hits):
                candidates = ids[hits]
                accepted = (np.all(hi[candidates] > left_low[index], axis=1)
                            & np.all(lo[candidates] < left_high[index], axis=1))
                pieces.append(candidates[accepted])
        row = np.sort(np.concatenate(pieces)) if pieces else np.empty(0, np.int64)
        count += len(row)
        if count > max_pairs:
            raise MemoryError('Complete candidate pair ceiling exceeded')
        yield index, row


def _exact_hull_faces(points):
    """Fallback supporting-plane predicates on exact binary64 integer ratios.

    No point is moved. All binary64 denominators are powers of two, so one
    common denominator makes every orientation an exact Python integer test.
    This bounded fallback is for near-degenerate Qhull failures, not a mesh.
    """
    if not 4 <= len(points) <= 56:
        raise ValueError('Bounded intersection vertex roster required')
    ratios = [[float(x).as_integer_ratio() for x in row] for row in points]
    denominator = max(d for row in ratios for _, d in row)
    p = [tuple(n*(denominator//d) for n, d in row) for row in ratios]
    faces = {}
    def subtract(a, b):return tuple(x-y for x, y in zip(a, b))
    def cross(a, b):return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    for i, j, k in combinations(range(len(p)), 3):
        normal = cross(subtract(p[j], p[i]), subtract(p[k], p[i]))
        if not any(normal):continue
        positive = negative = False
        coplanar = []
        for index, point in enumerate(p):
            orientation = sum(a*b for a, b in zip(normal, subtract(point, p[i])))
            positive |= orientation > 0; negative |= orientation < 0
            if positive and negative:break
            if orientation == 0:coplanar.append(index)
        if positive and negative:continue
        if not positive and not negative:continue
        key = tuple(coplanar)
        if key in faces:continue
        drop = max(range(3), key=lambda axis:abs(normal[axis]))
        axes = [axis for axis in range(3) if axis != drop]
        vertices = sorted(coplanar, key=lambda index:(p[index][axes[0]],p[index][axes[1]]))
        def turn(a, b, c):
            return ((p[b][axes[0]]-p[a][axes[0]])*(p[c][axes[1]]-p[a][axes[1]])
                    -(p[b][axes[1]]-p[a][axes[1]])*(p[c][axes[0]]-p[a][axes[0]]))
        chains = []
        for sequence in (vertices, vertices[::-1]):
            chain = []
            for index in sequence:
                while len(chain)>=2 and turn(chain[-2],chain[-1],index)<=0:chain.pop()
                chain.append(index)
            chains.append(chain)
        polygon = chains[0][:-1]+chains[1][:-1]
        if len(polygon)<3:raise ValueError('Exact supporting face has no polygon')
        faces[key] = polygon
    # Exactly coplanar/collinear represented points have zero three-volume.
    # This is an integer-predicate dimension result, not a float tolerance.
    if not faces:return np.empty((0,3),dtype=int)
    if len(faces)<4:raise ValueError('Incomplete exact three-dimensional supporting-face roster')
    return np.asarray([(face[0],face[i],face[i+1]) for face in faces.values()
                       for i in range(1,len(face)-1)], dtype=int)


def _hull_faces(points, centered, singular, directions):
    try:
        return ConvexHull((centered @ directions.T)/singular).simplices
    except QhullError:
        return _exact_hull_faces(points)


def _tetrahedron(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 3) or not np.isfinite(value).all():
        raise ValueError('Finite four-vertex tetrahedron required')
    delta = value[1:] - value[0]
    if np.linalg.det(delta) == 0:
        raise ValueError('Degenerate tetrahedron')
    return value


def _barycentric(points, vertices):
    tail = (points - vertices[0]) @ np.linalg.inv(vertices[1:] - vertices[0])
    return np.column_stack((1 - tail.sum(axis=1), tail))


def _edge_face_points(vertices, barycentric):
    first = barycentric[_EDGES[:, 0]]
    last = barycentric[_EDGES[:, 1]]
    delta = last - first
    t = np.divide(-first, delta, out=np.full_like(delta, np.nan), where=delta != 0)
    admitted = np.isfinite(t) & (t >= 0) & (t <= 1)
    row, face = np.nonzero(admitted)
    if not len(row):
        return np.empty((0, 3))
    fraction = t[row, face]
    lam = first[row] + fraction[:, None] * delta[row]
    keep = np.all(lam >= -_TOL, axis=1)
    row = row[keep]
    fraction = fraction[keep]
    return (vertices[_EDGES[row, 0]] + fraction[:, None]
            * (vertices[_EDGES[row, 1]] - vertices[_EDGES[row, 0]]))


def intersection_moments(left, right):
    """Return (origin, scale, M) with M=integral [1,y][1,y]^T dV.

    y=(x-origin)/scale. The represented tetrahedra use the supplied binary64
    coordinates. Intersections are exact polynomial integrations subject to
    floating-point geometric construction, with no quadrature sampling error.
    Empty or face/edge/point-only overlap returns a zero moment matrix.
    """
    left = _tetrahedron(left)
    right = _tetrahedron(right)
    origin = left[0].copy()
    scale = float(np.max(np.ptp(np.vstack((left, right)), axis=0)))
    a = (left - origin) / scale
    b = (right - origin) / scale
    zero = np.zeros((4, 4))
    if np.any(a.max(axis=0) <= b.min(axis=0)) or np.any(b.max(axis=0) <= a.min(axis=0)):
        return origin, scale, zero
    a_in_b = _barycentric(a, b)
    b_in_a = _barycentric(b, a)
    points = np.vstack((a[np.all(a_in_b >= -_TOL, axis=1)],
                        b[np.all(b_in_a >= -_TOL, axis=1)],
                        _edge_face_points(a, a_in_b),
                        _edge_face_points(b, b_in_a)))
    if len(points) < 4:
        return origin, scale, zero
    # Deduplicate geometric intersections; keep the original unrounded point.
    _, indices = np.unique(np.round(points, 13), axis=0, return_index=True)
    points = points[np.sort(indices)]
    if len(points) < 4:
        return origin, scale, zero
    centered = points - points.mean(axis=0)
    _, singular, directions = np.linalg.svd(centered, full_matrices=False)
    if singular[-1] <= 8e-14 * max(singular[0], 1e-300):
        return origin, scale, zero
    # Invertible affine conditioning preserves incidence. If Qhull still fails,
    # exact integer predicates recover supporting faces of the same points.
    faces = _hull_faces(points, centered, singular, directions)
    center = points.mean(axis=0)
    triangles = points[faces]
    delta = triangles - center
    volumes = abs(np.einsum('ij,ij->i', delta[:, 0],
                           np.cross(delta[:, 1], delta[:, 2]))) / 6 * scale**3
    vertices = np.concatenate((np.broadcast_to(center, (len(triangles), 1, 3)), triangles), axis=1)
    homogeneous = np.concatenate((np.ones((len(vertices), 4, 1)), vertices), axis=2)
    summed = homogeneous.sum(axis=1)
    moment = np.einsum('n,nvi,nvj->ij', volumes / 20, homogeneous, homogeneous)
    moment += np.einsum('n,ni,nj->ij', volumes / 20, summed, summed)
    if not np.isfinite(moment).all() or moment[0, 0] < 0:
        raise ValueError('Invalid geometric overlap moments')
    return origin, scale, moment


def affine_coefficients(vertices, values, origin, scale):
    """Express complex affine vectors in the common [1,y] coordinates."""
    vertices = _tetrahedron(vertices)
    values = np.asarray(values, dtype=complex)
    if values.ndim != 3 or values.shape[:2] != (4, 3) or not 1 <= values.shape[2] <= 8:
        raise ValueError('Four vertex vectors for one to eight sources required')
    if not np.isfinite(values).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Finite fields and positive geometric scale required')
    coordinates = np.column_stack((np.ones(4), (vertices - origin) / scale))
    return np.linalg.solve(coordinates, values.reshape(4, -1)).reshape(values.shape)


def integrated_squared_norm(coefficients, moments):
    coefficients = np.asarray(coefficients, dtype=complex)
    moments = np.asarray(moments, dtype=float)
    if (coefficients.ndim != 3 or coefficients.shape[:2] != (4, 3)
            or moments.shape != (4, 4) or not np.isfinite(coefficients).all()
            or not np.isfinite(moments).all()):
        raise ValueError('Finite affine vector coefficients and moments required')
    answer = np.einsum('ics,ij,jcs->s', coefficients.conj(), moments, coefficients).real
    scale = np.einsum('ics,ij,jcs->s', abs(coefficients), abs(moments), abs(coefficients))
    if np.any(answer < -1e-12 * np.maximum(scale, 1e-300)):
        raise ValueError('Negative squared field integral')
    return np.maximum(answer, 0)


@lru_cache(maxsize=1)
def _quartic_rule():
    """Positive Duffy rule exact through total polynomial degree four.

    Four Gauss points integrate degree seven in each cube variable. The
    transformed quartic and Duffy Jacobian have degrees at most six/five/four.
    """
    x,w=np.polynomial.legendre.leggauss(4);x=(x+1)/2;w=w/2
    q=[];weights=[]
    for u,a in zip(x,w):
        for v,b in zip(x,w):
            for z,c in zip(x,w):
                p=np.array([u,(1-u)*v,(1-u)*(1-v)*z])
                q.append(np.r_[1-p.sum(),p]);weights.append(a*b*c*(1-u)**2*(1-v))
    q=np.asarray(q);weights=np.asarray(weights)
    q.setflags(write=False);weights.setflags(write=False)
    return q,weights


def intersection_moments_batch(left, right, *, degree=2):
    """Bounded vectorized construction with the same unperturbed hull rule.

    Broad-phase candidate arrays may include disjoint cells. At most 1024
    candidate pairs are admitted per call; no full Cartesian product is made.
    """
    if type(degree) is not int or degree not in (2,4):
        raise ValueError('Explicit degree two or four overlap moments required')
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if (left.ndim != 3 or left.shape[1:] != (4, 3) or right.shape != left.shape
            or not 1 <= len(left) <= 1024 or not np.isfinite(left).all()
            or not np.isfinite(right).all()):
        raise ValueError('One to 1024 finite paired tetrahedra required')
    origin = left[:, 0].copy()
    scale = np.ptp(np.concatenate((left, right), axis=1), axis=1).max(axis=1)
    if np.any(scale <= 0):
        raise ValueError('Degenerate tetrahedron')
    a = (left - origin[:, None]) / scale[:, None, None]
    b = (right - origin[:, None]) / scale[:, None, None]
    try:
        ia = np.linalg.inv(a[:, 1:] - a[:, :1])
        ib = np.linalg.inv(b[:, 1:] - b[:, :1])
    except np.linalg.LinAlgError as exc:
        raise ValueError('Degenerate tetrahedron') from exc
    def bary(points, base, inverse):
        tail = np.einsum('npi,nij->npj', points - base[:, :1], inverse)
        return np.concatenate((1-tail.sum(axis=2, keepdims=True), tail), axis=2)
    ab = bary(a, b, ib)
    ba = bary(b, a, ia)
    disjoint = (np.any(np.all(ab < -_TOL, axis=1), axis=1)
                | np.any(np.all(ba < -_TOL, axis=1), axis=1))
    def crossings(vertices, lam):
        first = lam[:, _EDGES[:, 0]]
        delta = lam[:, _EDGES[:, 1]] - first
        t = np.divide(-first, delta, out=np.zeros_like(delta), where=delta != 0)
        valid = (delta != 0) & (t >= 0) & (t <= 1)
        location = first[:, :, None, :] + t[:, :, :, None] * delta[:, :, None, :]
        valid &= np.all(location >= -_TOL, axis=3)
        xyz = (vertices[:, _EDGES[:, 0], None, :] + t[:, :, :, None]
               * (vertices[:, _EDGES[:, 1], None, :] - vertices[:, _EDGES[:, 0], None, :]))
        return xyz.reshape(len(left), 24, 3), valid.reshape(len(left), 24)
    ap, av = crossings(a, ab)
    bp, bv = crossings(b, ba)
    points = np.concatenate((a, b, ap, bp), axis=1)
    valid = np.concatenate((np.all(ab >= -_TOL, axis=2), np.all(ba >= -_TOL, axis=2), av, bv), axis=1)
    size=4 if degree==2 else 10
    result = np.zeros((len(left), size, size))
    for index in np.flatnonzero(~disjoint):
        p = points[index, valid[index]]
        if len(p) < 4:
            continue
        _, unique = np.unique(np.round(p, 13), axis=0, return_index=True)
        p = p[np.sort(unique)]
        if len(p) < 4:
            continue
        center = p.mean(axis=0)
        _, singular, directions = np.linalg.svd(p-center, full_matrices=False)
        if singular[-1] <= 8e-14 * max(singular[0], 1e-300):
            continue
        faces = _hull_faces(p, p-center, singular, directions)
        triangles = p[faces]
        delta = triangles-center
        volume = abs(np.einsum('ij,ij->i', delta[:, 0], np.cross(delta[:, 1], delta[:, 2]))) / 6 * scale[index]**3
        vertices = np.concatenate((np.broadcast_to(center, (len(triangles), 1, 3)), triangles), axis=1)
        if degree==2:
            homogeneous = np.concatenate((np.ones((len(vertices), 4, 1)), vertices), axis=2)
            summed = homogeneous.sum(axis=1)
            result[index] = (np.einsum('n,nvi,nvj->ij', volume/20, homogeneous, homogeneous)
                             + np.einsum('n,ni,nj->ij', volume/20, summed, summed))
        else:
            from .fem_nedelec2_60 import MONOMIALS
            bary,weights=_quartic_rule()
            quadrature_points=np.einsum('qi,nij->nqj',bary,vertices).reshape(-1,3)
            table=np.prod(quadrature_points[:,None,:]**np.asarray(MONOMIALS)[None,:,:],axis=2)
            weighted=(6*volume[:,None]*weights).ravel()
            result[index]=table.T@(weighted[:,None]*table)
    if not np.isfinite(result).all() or np.any(result[:, 0, 0] < 0):
        raise ValueError('Invalid geometric overlap moments')
    return origin, scale, result
