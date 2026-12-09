"""FV02 geometry and selected interactions; no antenna solve is performed.

The coordinate oracle integrates the prescribed unit tangent with an independent
Gauss rule. The separated-pair oracle directly integrates the full Green kernel;
neither oracle calls BendMap or the production singular integration routines.
"""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from metaclaw_solvers.flexible_antenna.surface import (
    C0, EPS0, MU0, compile_surface, _local_operators,
)


POLICIES = (("uniform", .008), ("graded", .004), ("graded_edge", .004))


def independent_coordinates(uv, offsets, curvature):
    """Integrate dx/ds=cos(q*s), dz/ds=sin(q*s) along each wing."""
    u, v = np.asarray(uv).T
    length = np.maximum(abs(u)-.002, 0.)
    nodes, weights = leggauss(24)
    s = length[:, None]*(nodes+1)/2
    integral_x = length*(np.cos(curvature*s)@weights)/2
    integral_z = length*(np.sin(curvature*s)@weights)/2
    theta = curvature*np.sign(u)*length
    normal = np.column_stack((-np.sin(theta), np.zeros(len(u)), np.cos(theta)))
    neutral = np.column_stack((np.where(length > 0, np.sign(u)*(.002+integral_x), u), v, integral_z))
    return neutral+np.asarray(offsets)[:, None]*normal


def validate_geometry(disc):
    mesh, basis, q = disc.mesh, disc.basis, disc.curvature_m_inv
    reference = independent_coordinates(mesh.material_uv_m, mesh.layer_offsets_m, q)
    coordinate_error = float(np.max(abs(mesh.vertices_m-reference)))
    if coordinate_error > 2e-14:
        raise ValueError("physical interface differs from independent prescribed bend")
    if not np.array_equal(basis.vertices_m, mesh.vertices_m):
        raise ValueError("solver basis and material interfaces disagree")
    expected_triangles = reference[mesh.triangles]
    np.testing.assert_allclose(basis.triangle_vertices_m, expected_triangles, rtol=0, atol=2e-14)
    cross = np.cross(expected_triangles[:, 1]-expected_triangles[:, 0],
                     expected_triangles[:, 2]-expected_triangles[:, 0])
    area = np.linalg.norm(cross, axis=1)/2
    assert np.min(area) > 1e-12
    np.testing.assert_allclose(basis.areas_m2, area, rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(basis.normals, cross/(2*area[:, None]), rtol=0, atol=1e-11)

    directed = Counter(tuple(edge) for face in mesh.triangles
                       for edge in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])))
    assert all(value == 1 and directed[(b, a)] == 1 for (a, b), value in directed.items())
    assert len(reference)-len(directed)//2+len(mesh.triangles) == 2
    assert basis.count == len(directed)//2
    volume = float(np.einsum("ij,ij->i", expected_triangles[:, 0],
                            np.cross(expected_triangles[:, 1], expected_triangles[:, 2])).sum()/6)
    # An independent 2D polygon shoelace calculation of this extruded faceted
    # solid checks volume and orientation without assuming continuum arc volume.
    centerline = np.flatnonzero((mesh.material_uv_m[:, 1] == 0) & (mesh.layer_offsets_m > 0))
    centerline = centerline[np.argsort(mesh.material_uv_m[centerline, 0])]
    outline = np.vstack((reference[centerline][:, [0, 2]],
                         reference[centerline+mesh.top_vertex_count][::-1][:, [0, 2]]))
    polygon_volume = abs(np.sum(outline[:, 0]*np.roll(outline[:, 1], -1)
                                -outline[:, 1]*np.roll(outline[:, 0], -1)))*.012/2
    assert volume > 0
    assert abs(volume-polygon_volume) < 2e-18
    # Positive dx/du on both layers, positive thickness, and an extruded simple
    # cross-section establish no self-intersection for this restricted geometry.
    minimum_dx_du = (1-abs(q)*.000125)*np.cos(abs(q)*.030)
    assert minimum_dx_du > 0
    for offset in (-.000125, .000125):
        points = mesh.vertices_m[(mesh.material_uv_m[:, 1] == 0) & (mesh.layer_offsets_m == offset)]
        assert np.all(np.diff(points[:, 0]) > 0)
    upper, lower = mesh.vertices_m[:mesh.top_vertex_count], mesh.vertices_m[mesh.top_vertex_count:]
    thickness_error = float(np.max(abs(np.linalg.norm(upper-lower, axis=1)-.00025)))
    assert thickness_error < 2e-17

    uv = mesh.material_uv_m[mesh.triangles]
    top = mesh.interface_ids == 0
    expected_source = top & np.all(abs(uv[:, :, 0]) <= .001+1e-14, axis=1) & np.all(abs(uv[:, :, 1]) <= .001+1e-14, axis=1)
    within = np.all(abs(uv[:, :, 1]) <= .001, axis=1)
    left = top & within & np.all((uv[:, :, 0] >= -.029) & (uv[:, :, 0] <= -.001), axis=1)
    right = top & within & np.all((uv[:, :, 0] >= .001) & (uv[:, :, 0] <= .029), axis=1)
    np.testing.assert_array_equal(mesh.metal_region_ids, np.where(left, 1, np.where(right, 2, 0)))
    np.testing.assert_array_equal(disc.source_face_mask, expected_source)
    np.testing.assert_array_equal(disc.physical_face_mask, left | right | expected_source)
    assert not np.any(expected_source & (mesh.metal_region_ids != 0))
    np.testing.assert_array_equal(disc.conductor_basis_indices,
        np.flatnonzero(np.all(disc.physical_face_mask[basis.basis_triangles], axis=1)))
    # Material-coordinate areas check arm/gap lengths, not deformed chords.
    uv_area = abs(np.cross(uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0]))/2
    np.testing.assert_allclose([uv_area[left].sum(), uv_area[right].sum(), uv_area[expected_source].sum()],
                               [.028*.002, .028*.002, .002*.002], rtol=1e-13, atol=1e-20)
    protected = np.all(abs(uv[:, :, 0]) <= .002, axis=1)
    np.testing.assert_array_equal(mesh.protected_face_mask, protected)
    fixed = np.unique(mesh.triangles[protected])
    flat = np.column_stack((mesh.material_uv_m[fixed], mesh.layer_offsets_m[fixed]))
    np.testing.assert_array_equal(mesh.vertices_m[fixed], flat)
    assert len(mesh.left_feed_vertex_ids) == len(mesh.right_feed_vertex_ids) > 1
    for ids, u in ((mesh.left_feed_vertex_ids, -.001), (mesh.right_feed_vertex_ids, .001)):
        np.testing.assert_array_equal(mesh.vertices_m[ids, 0], np.full(len(ids), u))
        np.testing.assert_array_equal(mesh.vertices_m[ids, 2], np.full(len(ids), .000125))
    return {"curvature_m_inv": q, "vertex_count": len(reference), "triangle_count": len(area),
            "rwg_count": basis.count, "physical_rwg_count": len(disc.conductor_basis_indices),
            "coordinate_max_absolute_m": coordinate_error, "minimum_triangle_area_m2": float(area.min()),
            "signed_volume_m3": volume, "polygon_volume_m3": float(polygon_volume),
            "minimum_longitudinal_dx_du": float(minimum_dx_du), "thickness_max_error_m": thickness_error,
            "source_face_count": int(expected_source.sum()), "oriented_manifold": True,
            "protected_source_unchanged": True, "material_contact_and_gap_passed": True}


def independent_rule(triangle, order):
    x, w = leggauss(order)
    u, v = np.meshgrid((x+1)/2, (x+1)/2, indexing="ij")
    area2 = np.linalg.norm(np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0]))
    points = triangle[0]+u[..., None]*(triangle[1]-triangle[0])+(1-u)[..., None]*v[..., None]*(triangle[2]-triangle[0])
    weights = np.outer(w, w)/4*(1-u)*area2
    return points.reshape(-1, 3), weights.ravel()


def direct_pair(test, source, test_sign, source_sign, epsilon_r, order):
    x, wx = independent_rule(test, order)
    y, wy = independent_rule(source, order)
    at = np.linalg.norm(np.cross(test[1]-test[0], test[2]-test[0]))/2
    ass = np.linalg.norm(np.cross(source[1]-source[0], source[2]-source[0]))/2
    bt = (x[:, None]-test[None])*test_sign[None, :, None]/(2*at)
    bs = (y[:, None]-source[None])*source_sign[None, :, None]/(2*ass)
    displacement = x[:, None]-y[None]
    radius = np.linalg.norm(displacement, axis=-1)
    assert radius.min() > .01  # This direct oracle is only for separated pairs.
    omega, epsilon = 2*np.pi*2.4e9, EPS0*epsilon_r
    k = omega*np.sqrt(MU0*epsilon)
    green = np.exp(-1j*k*radius)/(4*np.pi*radius)
    weights = wx[:, None]*wy[None]
    vector = np.einsum("pq,pac,qbc->ab", weights*green, bt, bs)
    charge = np.sum(weights*green)*test_sign[:, None]*source_sign[None]/(at*ass)
    gradient = -green[..., None]*(1+1j*k*radius)[..., None]*displacement/radius[..., None]**2
    curl = np.einsum("pq,pac,pqbc->ab", weights, bt, np.cross(gradient[:, :, None], bs[None]))
    return np.asarray((1j*omega*MU0*vector+charge/(1j*omega*epsilon),
                       1j*omega*epsilon*vector+charge/(1j*omega*MU0), curl))


def interaction_record(q, epsilon_r):
    disc = compile_surface(q, .004, mesh_policy="graded")
    mesh, basis = disc.mesh, disc.basis
    top = np.flatnonzero(mesh.interface_ids == 0)
    centroids = mesh.material_uv_m[mesh.triangles[top]].mean(axis=1)
    test, source = [int(top[np.argmin(np.linalg.norm(centroids-point, axis=1))])
                    for point in ((-.021, -.003), (.019, .002))]
    vertices = independent_coordinates(mesh.material_uv_m, mesh.layer_offsets_m, q)
    reference = direct_pair(vertices[mesh.triangles[test]], vertices[mesh.triangles[source]],
                            basis.triangle_signs[test], basis.triangle_signs[source], epsilon_r, 14)
    lower = direct_pair(vertices[mesh.triangles[test]], vertices[mesh.triangles[source]],
                        basis.triangle_signs[test], basis.triangle_signs[source], epsilon_r, 10)
    omega, epsilon = 2*np.pi*2.4e9, EPS0*epsilon_r
    production = np.asarray([value[:, 0, :] for value in _local_operators(
        basis, test, np.array([source]), omega*np.sqrt(MU0*epsilon), omega, epsilon, MU0, 6)])
    # Scale blocks into common physical units; admit each separately.
    eta = np.sqrt(MU0/EPS0)
    scaled = np.asarray([1/eta, eta, 1])[:, None, None]
    norms = np.linalg.norm(reference*scaled, axis=(1, 2))
    errors = np.linalg.norm((production-reference)*scaled, axis=(1, 2))
    refinement = np.linalg.norm((lower-reference)*scaled, axis=(1, 2))
    assert np.all(refinement <= 1e-11*norms+1e-13*norms.max())
    assert np.all(errors <= 2e-9*norms+1e-12*norms.max())
    return {"curvature_m_inv": q, "epsilon_r": epsilon_r, "test_triangle": test,
            "source_triangle": source, "scaled_block_norms": norms.tolist(),
            "scaled_absolute_errors": errors.tolist(), "reference_refinement_errors": refinement.tolist(),
            "test_vertices_m": vertices[mesh.triangles[test]].tolist(),
            "source_vertices_m": vertices[mesh.triangles[source]].tolist(),
            "production_blocks_real_imag": np.stack((production.real, production.imag), axis=-1).tolist(),
            "reference_blocks_real_imag": np.stack((reference.real, reference.imag), axis=-1).tolist()}


@pytest.mark.parametrize("mesh_policy,step", POLICIES)
def test_all_31_complete_bends_match_independent_coordinates_and_contact(mesh_policy, step):
    for index in range(31):
        validate_geometry(compile_surface(40*(index-15)/15, step, mesh_policy=mesh_policy))


@pytest.mark.parametrize("q", [-40., 0., 40.])
@pytest.mark.parametrize("epsilon_r", [1., 2.2])
def test_actual_flat_and_bent_interactions_match_independent_coordinates_and_green(q, epsilon_r):
    interaction_record(q, epsilon_r)


def test_metal_only_bend_and_flat_substrate_cannot_pass_geometry_audit():
    flat, bent = compile_surface(0., .004, mesh_policy="graded"), compile_surface(40., .004, mesh_policy="graded")
    for mode in ("flat_interfaces", "metal_vertices_only"):
        bad = flat.mesh.vertices_m.copy()
        if mode == "metal_vertices_only":
            metal_vertices = np.unique(bent.mesh.triangles[bent.mesh.metal_region_ids != 0])
            bad[metal_vertices] = bent.mesh.vertices_m[metal_vertices]
        fake = SimpleNamespace(**vars(bent))
        fake.mesh = SimpleNamespace(**vars(bent.mesh))
        fake.mesh.vertices_m = bad
        with pytest.raises(ValueError, match="independent prescribed bend"):
            validate_geometry(fake)
