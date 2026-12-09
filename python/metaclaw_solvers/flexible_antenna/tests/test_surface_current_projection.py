"""Exact integration and covariance tests; prescribed currents, no EM solves."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_solvers.flexible_antenna.surface import compile_surface
from metaclaw_solvers.flexible_antenna.surface_current_projection import (
    FORMULATION, POLICY_ID, RELATIVE_LIMIT, _clip_rectangle, _polygon_area_centroid,
    compare_surface_currents, project_surface_currents,
)


def fixture(q=0., step=.008, rotation=None, translation=None):
    disc = compile_surface(q, step, rotation=rotation, translation_m=translation)
    rng = np.random.default_rng(9705)
    current = lambda n: rng.normal(size=n)+1j*rng.normal(size=n)
    return SimpleNamespace(mesh=disc.mesh, basis=disc.basis,
        conductor_basis_indices=disc.conductor_basis_indices,
        coefficients_c_a=current(len(disc.conductor_basis_indices)),
        coefficients_d_a=current(disc.basis.count), coefficients_m_v=current(disc.basis.count),
        diagnostics={"formulation": FORMULATION, "curvature_m_inv": q,
            "frequency_hz": 2.4e9, "epsilon_r": 2.2, "phasor_time_convention": "exp(+jwt)",
            "phasor_amplitude_convention": "peak", "incident_power_w": 1.,
            "rigid_rotation": np.eye(3) if rotation is None else rotation,
            "rigid_translation_m": np.zeros(3) if translation is None else translation})


@pytest.mark.parametrize("reverse", [False, True])
def test_rectangle_clip_has_exact_area_and_first_moment(reverse):
    triangle = np.array([[0., 0.], [2., 0.], [0., 2.]])
    if reverse:
        triangle = triangle[::-1]
    area, center = _polygon_area_centroid(_clip_rectangle(triangle, (0., 1., 0., 2.)))
    assert area == 1.5
    np.testing.assert_allclose(center, [4/9, 7/9], rtol=0, atol=1e-15)
    area, center = _polygon_area_centroid(_clip_rectangle(triangle, (0., 1., 0., 1.)))
    assert area == 1.
    np.testing.assert_array_equal(center, [.5, .5])
    assert _polygon_area_centroid(_clip_rectangle(triangle, (2., 3., 0., 1.)))[0] == 0


@pytest.mark.parametrize("q", [0., -40., 40.])
def test_all_patch_integrals_conserve_exact_triangle_affine_integrals(q):
    result = fixture(q)
    projection = project_surface_currents(result)
    assert projection["policy_id"] == POLICY_ID
    assert len(projection["patch_keys"]) == 392
    assert projection["conductor_patch_mask"].sum() == 64
    assert np.all(projection["patch_physical_area_m2"] > 0)
    np.testing.assert_array_equal(projection["c_integrals"][~projection["conductor_patch_mask"]], 0.)
    basis = result.basis
    full_c = np.zeros(basis.count, complex)
    full_c[result.conductor_basis_indices] = result.coefficients_c_a
    for name, coefficients in zip(("c", "d", "m"), (full_c, result.coefficients_d_a, result.coefficients_m_v)):
        # Integrate each unit-flux RWG directly from its free vertex: the
        # triangle area cancels 2A. Do not call affine_current for this oracle.
        centers = basis.triangle_vertices_m.mean(axis=1)
        local = coefficients[np.maximum(basis.triangle_basis, 0)]*basis.triangle_signs
        exact = .5*np.sum(local[:, :, None]*(centers[:, None, :]-basis.triangle_vertices_m), axis=1)
        for interface in range(6):
            mask = projection["patch_keys"][:, 0] == interface
            np.testing.assert_allclose(projection[name+"_integrals"][mask].sum(axis=0),
                                       exact[result.mesh.interface_ids == interface].sum(axis=0),
                                       rtol=1e-11, atol=2e-15)
        np.testing.assert_allclose(projection[name+"_means"]*projection["patch_physical_area_m2"][:, None],
                                   projection[name+"_integrals"], rtol=2e-16, atol=2e-18)
    for interface in range(6):
        area = projection["patch_physical_area_m2"][projection["patch_keys"][:, 0] == interface].sum()
        expected = basis.areas_m2[result.mesh.interface_ids == interface].sum()
        assert abs(area-expected) < 2e-17


def constant_curl_current(basis, gradient):
    """Analytic J=n cross gradient has edge flux -gradient dot directed edge."""
    result = np.zeros(basis.count, complex)
    for edge, (first, _) in enumerate(basis.basis_triangles):
        opposite = int(np.flatnonzero(basis.triangle_basis[first] == edge)[0])
        points = basis.triangle_vertices_m[first]
        directed = points[(opposite+2) % 3]-points[(opposite+1) % 3]
        result[edge] = -np.dot(gradient, directed)
    return result


def test_constant_surface_curl_density_reproduces_across_different_flat_meshes():
    projections = []
    gradient = np.array([2+.3j, -1+.2j, .4-.1j])
    for step in (.008, .004):
        result = fixture(step=step)
        result.coefficients_d_a = constant_curl_current(result.basis, gradient)
        result.coefficients_m_v = (3+2j)*result.coefficients_d_a
        p = project_surface_currents(result)
        for interface in range(6):
            triangle = np.flatnonzero(result.mesh.interface_ids == interface)[0]
            expected = np.cross(result.basis.normals[triangle], gradient)
            rows = p["patch_keys"][:, 0] == interface
            np.testing.assert_allclose(p["d_means"][rows], np.broadcast_to(expected, (rows.sum(), 3)), rtol=1e-11, atol=1e-12)
        projections.append(p)
    for name in ("d_means", "m_means"):
        np.testing.assert_allclose(projections[0][name], projections[1][name], rtol=1e-11, atol=1e-12)


def test_rigid_pose_rotates_vectors_and_preserves_areas_without_changing_patch_keys():
    theta = .63
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0.], [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]])
    base = fixture(40.)
    moved = fixture(40., rotation=rotation, translation=np.array([.012, -.007, .004]))
    p, r = project_surface_currents(base), project_surface_currents(moved)
    np.testing.assert_array_equal(p["patch_keys"], r["patch_keys"])
    np.testing.assert_allclose(p["patch_physical_area_m2"], r["patch_physical_area_m2"], rtol=2e-13, atol=1e-20)
    for name in ("c", "d", "m"):
        np.testing.assert_allclose(p[name+"_means"]@rotation.T, r[name+"_means"], rtol=2e-11, atol=1e-9)
    with pytest.raises(ValueError, match="same curvature, pose"):
        compare_surface_currents(base, moved)


def test_separate_complex_block_gates_use_weighted_norm_without_phase_fit():
    reference = fixture()
    same = compare_surface_currents(reference, reference)
    assert same["passed"] and RELATIVE_LIMIT == .05
    for name in ("c", "d", "m"):
        candidate = deepcopy(reference)
        attribute = {"c": "coefficients_c_a", "d": "coefficients_d_a", "m": "coefficients_m_v"}[name]
        setattr(candidate, attribute, getattr(candidate, attribute)*(1+.051j))
        errors = compare_surface_currents(candidate, reference)
        assert not errors["passed"]
        assert abs(errors[f"current_{name}_patch_relative_error"]-.051) < 1e-12
        for other in set(("c", "d", "m"))-{name}:
            assert errors[f"current_{other}_patch_relative_error"] == 0


@pytest.mark.parametrize("defect", ["nonfinite", "zero_reference", "curvature", "formulation", "interface", "domain", "pose", "conductor_indices", "foreign_conductor"])
def test_incompatible_or_undefined_projection_fails_closed(defect):
    reference = fixture()
    candidate = deepcopy(reference)
    if defect == "nonfinite": candidate.coefficients_m_v[0] = np.nan
    elif defect == "zero_reference": reference.coefficients_d_a.fill(0)
    elif defect == "curvature": candidate.diagnostics["curvature_m_inv"] = 1.
    elif defect == "formulation": candidate.diagnostics["formulation"] = "interior_equivalence_traces"
    elif defect == "interface": candidate.mesh.interface_ids[0] = 5
    elif defect == "domain": candidate.mesh.material_uv_m[0, 0] = -.033
    elif defect == "pose": candidate.diagnostics["rigid_rotation"][0, 0] = 2.
    elif defect == "conductor_indices": candidate.conductor_basis_indices[0] = candidate.conductor_basis_indices[1]
    else: candidate.conductor_basis_indices[0] = np.setdiff1d(np.arange(candidate.basis.count), candidate.conductor_basis_indices)[0]
    with pytest.raises(ValueError):
        compare_surface_currents(candidate, reference)
