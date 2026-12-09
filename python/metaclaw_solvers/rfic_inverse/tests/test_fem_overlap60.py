import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.fem_overlap60 import (
    intersection_moments, intersection_moments_batch, affine_coefficients, integrated_squared_norm)

TET = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [0, 0, 1.]])


def test_identical_tetrahedron_moments_match_analytic_integrals():
    origin, scale, moment = intersection_moments(TET, TET)
    expected = np.full((4, 4), 1/120)
    expected[0, 0] = 1/6
    expected[0, 1:] = expected[1:, 0] = 1/24
    expected[np.arange(1, 4), np.arange(1, 4)] = 1/60
    assert np.array_equal(origin, [0, 0, 0]) and scale == 1
    np.testing.assert_allclose(moment, expected, rtol=3e-15, atol=1e-17)


@pytest.mark.parametrize('displacement', [[1., 0, 0], [2., 0, 0], [0, 1., 0]])
def test_disjoint_and_touching_cells_have_zero_volume(displacement):
    assert intersection_moments(TET, TET + displacement)[2][0, 0] == 0


def test_nontrivial_intersection_is_translated_smaller_simplex():
    offset = np.array([.1, .2, .15])
    _, _, moment = intersection_moments(TET, TET + offset)
    factor = 1 - offset.sum()
    assert moment[0, 0] == pytest.approx(factor**3/6, rel=2e-14)


def test_partition_and_vertex_order_preserve_volume_and_moments():
    center = TET.mean(axis=0)
    actual = np.zeros((4, 4))
    for omitted in range(4):
        child = np.vstack((center, np.delete(TET, omitted, axis=0)))
        origin, scale, moments = intersection_moments(TET, child[::-1])
        # These intersections use the same origin/scale as their parent.
        assert np.array_equal(origin, TET[0]) and scale == 1
        actual += moments
    np.testing.assert_allclose(actual, intersection_moments(TET, TET)[2], rtol=3e-15)


def test_affine_complex_field_norm_agrees_degree_two_quadrature():
    tet = TET @ np.array([[2., .2, .1], [.1, 1., .3], [.2, -.1, .8]]) + [2, -3, 1]
    origin, scale, moment = intersection_moments(tet, tet)
    rng = np.random.default_rng(778)
    values = rng.normal(size=(4, 3, 3)) + 1j*rng.normal(size=(4, 3, 3))
    coefficients = affine_coefficients(tet, values, origin, scale)
    a = (5+3*np.sqrt(5))/20
    b = (5-np.sqrt(5))/20
    lam = np.full((4, 4), b); np.fill_diagonal(lam, a)
    fields = np.einsum('qi,ics->qcs', lam, values)
    expected = moment[0, 0] * np.sum(abs(fields)**2, axis=1).mean(axis=0)
    np.testing.assert_allclose(integrated_squared_norm(coefficients, moment), expected, rtol=4e-15)


def test_small_physical_units_and_large_translation_do_not_change_volume():
    physical = TET * 1e-6 + [7e-6, 3e-6, -4e-6]
    _, _, m = intersection_moments(physical, physical)
    assert m[0, 0] == pytest.approx(1e-18/6, rel=2e-14)


def test_degenerate_or_nonfinite_geometry_fails_closed():
    bad = TET.copy(); bad[3] = bad[2]
    with pytest.raises(ValueError, match='Degenerate'): intersection_moments(bad, TET)
    bad = TET.copy(); bad[3, 0] = np.nan
    with pytest.raises(ValueError, match='Finite'): intersection_moments(TET, bad)


def test_bounded_batch_matches_scalar_for_general_skewed_intersections():
    rng = np.random.default_rng(18)
    a = np.array([TET @ (np.eye(3) + rng.normal(size=(3, 3))*.13) for _ in range(80)])
    b = a + rng.uniform(-.7, .7, (80, 1, 3))
    origins, scales, moments = intersection_moments_batch(a, b)
    for index in range(len(a)):
        origin, scale, moment = intersection_moments(a[index], b[index])
        np.testing.assert_array_equal(origins[index], origin)
        assert scales[index] == scale
        np.testing.assert_allclose(moments[index], moment, rtol=2e-12, atol=2e-16)


def test_batch_rejects_unbounded_roster():
    values = np.broadcast_to(TET, (1025, 4, 3))
    with pytest.raises(ValueError, match='1024'): intersection_moments_batch(values, values)


def test_tiny_translated_intersection_keeps_its_volume_without_jitter():
    # A small, full-dimensional cut near a translated vertex must not rely on
    # Qhull's roundoff relative to an unrelated large absolute coordinate.
    tiny = TET * [1e-8, 1e-8, 1e-12] + [.1, .2, .3]
    _, _, moment = intersection_moments(TET, tiny)
    expected = abs(np.linalg.det(tiny[1:]-tiny[0]))/6
    assert moment[0, 0] == pytest.approx(expected, rel=1e-4)
    _, _, batch = intersection_moments_batch(TET[None], tiny[None])
    assert batch[0, 0, 0] == pytest.approx(expected, rel=1e-4)


def test_retained_almost_tangent_mesh_pair_uses_unperturbed_affine_hull():
    # Retained coarse5064/medium12692 caused a Qhull wide-facet error with
    # uniform scaling. A nonsingular affine hull coordinate change fixes it.
    left = np.array([
        [-1.2500000000000044e-7,-1.0048094716167055e-7,-7.5e-7],
        [-1.8749999999999955e-7,7.77222831138491e-9,-7.5e-7],
        [-2.500000000000004e-7,-1.0048094716167032e-7,-7.5e-7],
        [-2.415509259259265e-7,-9.560287197060054e-8,-6.249999999999999e-7]])
    right = np.array([
        [-1.2500000000004928e-7,-1.004809471617516e-7,-7.5e-7],
        [-1.6666666666671914e-7,-2.8312163513052877e-8,-7.5e-7],
        [-1.6666666666670463e-7,-1.1602537236804413e-7,-6.548079366645599e-7],
        [-1.2295009961382494e-7,-3.072391757024357e-9,-6.695221545664607e-7]])
    _, _, moments = intersection_moments_batch(left[None], right[None])
    assert np.isfinite(moments).all()
    assert 0 <= moments[0,0,0] < 1e-10*abs(np.linalg.det(left[1:]-left[0]))/6


def test_exact_integer_predicate_fallback_preserves_analytic_moments(monkeypatch):
    import metaclaw_solvers.rfic_inverse.fem_overlap60 as module
    expected = intersection_moments(TET, TET)[2]
    def fail(*args, **kwargs):raise module.QhullError('deliberate predicate fallback control')
    monkeypatch.setattr(module,'ConvexHull',fail)
    np.testing.assert_allclose(intersection_moments(TET,TET)[2],expected,rtol=3e-15)
    np.testing.assert_allclose(intersection_moments_batch(TET[None],TET[None])[2][0],expected,rtol=3e-15)


def test_exact_integer_dimension_rejects_coplanar_volume_without_a_tolerance():
    import metaclaw_solvers.rfic_inverse.fem_overlap60 as module
    points=np.array([[1.,0,0],[0,1.,0],[0,0,1.],[.5,.5,0],[.25,.25,.5]])
    assert module._exact_hull_faces(points).shape==(0,3)
