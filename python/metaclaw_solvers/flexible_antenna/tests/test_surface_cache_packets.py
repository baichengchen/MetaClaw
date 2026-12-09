"""FV15 bounded cache ownership; no antenna system is solved by these tests."""

from copy import deepcopy

import numpy as np
import pytest

from metaclaw_core.flexible_antenna_contract import default_project, validate_project
from metaclaw_core.flexible_antenna_policy import (
    SURFACE_KERNEL_REVISION, SURFACE_NUMERICAL_POLICY_ID,
    compatible_surface_frame, surface_default_kwargs,
)
from metaclaw_solvers.flexible_antenna import surface
from metaclaw_solvers.flexible_antenna.surface_blocks import RowAssemblyContext
from metaclaw_solvers.flexible_antenna.surface_pair_cache import RigidPairCache


def pair(basis):
    centers = basis.triangle_vertices_m.mean(axis=1)
    first = int(np.argmin(np.linalg.norm(centers-[-.021, -.003, .000125], axis=1)))
    second = int(np.argmin(np.linalg.norm(centers-[.019, .002, .000125], axis=1)))
    return first, np.array([second])


def evaluate(cache, basis, epsilon_r=1., order=4):
    omega, epsilon = 2*np.pi*2.4e9, surface.EPS0*epsilon_r
    args = (*pair(basis), omega*np.sqrt(surface.MU0*epsilon+0j), omega, epsilon, surface.MU0, order)
    cached = cache.evaluate(basis, *args, surface._local_operators)
    direct = surface._local_operators(basis, *args)
    for value, expected in zip(cached, direct):
        np.testing.assert_allclose(value, expected, rtol=2e-10, atol=1e-10)
    return np.asarray(cached)


def exercise_geometry_cache():
    cache = RigidPairCache(8*4096)
    records = []
    values = []
    for name, q, step in (("flat_first", 0., .008), ("flat_repeat", 0., .008),
                          ("state16", 40/15, .008), ("flat_finer_mesh", 0., .004)):
        basis = surface.compile_surface(q, step).basis
        before = (cache.hits, cache.misses)
        values.append(evaluate(cache, basis))
        records.append({"case": name, "curvature_m_inv": q, "max_step_m": step,
                        "hits_added": cache.hits-before[0], "misses_added": cache.misses-before[1],
                        "retained_entries": len(cache.entries), "entry_limit": cache.max_entries})
    np.testing.assert_array_equal(values[0], values[1])
    assert records[1]["hits_added"] == 1 and records[1]["misses_added"] == 0
    for record in (records[0], records[2], records[3]):
        assert record["hits_added"] == 0 and record["misses_added"] == 1
    assert np.linalg.norm(values[2]-values[0])/np.linalg.norm(values[0]) > 1e-6
    assert all(record["retained_entries"] <= record["entry_limit"] for record in records)
    return records


def test_same_geometry_reuses_but_changed_curvature_and_mesh_recompute_real_pairs():
    exercise_geometry_cache()


def test_two_media_have_distinct_caches_and_new_solve_context_is_empty():
    first = RowAssemblyContext("fixed_reference", 1e-4, max_bytes=8*4096)
    second = RowAssemblyContext("fixed_reference", 1e-4, max_bytes=8*4096)
    assert len({id(cache) for context in (first, second) for cache, _ in context.regions}) == 4
    basis = surface.compile_surface(0., .008).basis
    air = evaluate(first.regions[0][0], basis, 1.)
    material = evaluate(first.regions[1][0], basis, 2.2)
    assert np.linalg.norm(air-material)/np.linalg.norm(air) > .01
    assert all(not cache.entries for cache, _ in second.regions)
    assert first.diagnostics["exterior"]["misses"] == first.diagnostics["interior"]["misses"] == 1


@pytest.mark.parametrize("change", ["medium", "frequency", "order", "kernel", "evaluator", "adaptive_tolerance"])
def test_cache_rejects_changed_physics_or_integration_signature(change, monkeypatch):
    from metaclaw_solvers.flexible_antenna import quadrature
    from metaclaw_solvers.flexible_antenna.surface_adaptive import AdaptiveLocalOperators
    basis = surface.compile_surface(0., .008).basis
    cache = RigidPairCache(8*4096)
    omega = 2*np.pi*2.4e9
    args = [*pair(basis), omega*np.sqrt(surface.MU0*surface.EPS0+0j), omega,
            surface.EPS0, surface.MU0, 4]
    evaluator = (AdaptiveLocalOperators(surface._local_operators, relative_tolerance=1e-4)
                 if change == "adaptive_tolerance" else surface._local_operators)
    cache.evaluate(basis, *args, evaluator)
    if change == "medium": args[4] *= 2.2
    elif change == "frequency": args[3] *= 1.1
    elif change == "order": args[6] = 6
    elif change == "kernel": monkeypatch.setattr(quadrature, "QUADRATURE_KERNEL_REVISION", "different_kernel")
    elif change == "evaluator": evaluator = lambda *values: surface._local_operators(*values)
    else: evaluator = AdaptiveLocalOperators(surface._local_operators, relative_tolerance=5e-5)
    with pytest.raises(ValueError, match="integration policy changed"):
        cache.evaluate(basis, *args, evaluator)


def test_equal_policy_worker_adapters_can_share_cache():
    from metaclaw_solvers.flexible_antenna.surface_adaptive import AdaptiveLocalOperators
    basis = surface.compile_surface(0., .008).basis
    cache = RigidPairCache(8*4096)
    omega = 2*np.pi*2.4e9
    args = [*pair(basis), omega*np.sqrt(surface.MU0*surface.EPS0+0j), omega,
            surface.EPS0, surface.MU0, 4]
    first = AdaptiveLocalOperators(surface._local_operators, cancel=lambda: False)
    second = AdaptiveLocalOperators(surface._local_operators, cancel=lambda: False)
    for left, right in zip(cache.evaluate(basis, *args, first), cache.evaluate(basis, *args, second)):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("variant", ["material", "frequency", "feed_gap", "source_phase", "reference_plane",
                                    "observation_plane", "observation_count"])
def test_unsupported_fixed_preset_variants_reject_instead_of_reusing(variant):
    project = default_project("printed")
    if variant == "material": project["epsilon_r"] = 3.
    elif variant == "frequency": project["frequency_hz"] = 2.5e9
    elif variant == "feed_gap": project["gap_m"] = .003
    elif variant == "source_phase": project["incident_phase_rad"] = .1
    elif variant == "reference_plane": project["reference_plane_offset_m"] = .001
    elif variant == "observation_plane": project["observation"]["y_m"] = .002
    else: project["observation"]["count"] = 65
    with pytest.raises(ValueError, match="fixed flexible-antenna physical specification"):
        validate_project(project)


def test_changed_numerical_mesh_or_kernel_cannot_join_cached_application_state():
    diag = surface_default_kwargs()
    diag.update(numerical_policy_id=SURFACE_NUMERICAL_POLICY_ID,
                formulation="contacted_direct_sheet_correction_efie_pmchwt_unit_flux_rwg_v2",
                operator_kernel_revision=SURFACE_KERNEL_REVISION, field_kernel_revision=SURFACE_KERNEL_REVISION)
    assert compatible_surface_frame({"diagnostics": diag})
    for key, value in (("max_step_m", .004), ("local_refinement", 1),
                       ("operator_kernel_revision", "older"), ("field_kernel_revision", "older")):
        altered = deepcopy(diag)
        altered[key] = value
        assert not compatible_surface_frame({"diagnostics": altered})


def test_new_observation_set_recomputes_fields_of_same_prescribed_current(monkeypatch):
    # A prescribed divergence-conforming current is sufficient to test the
    # observation operator's cache level; it is not an antenna solution.
    vertices = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]])*.001
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    basis = surface.build_rwg(vertices, faces)
    current = np.arange(1, 7)*(.01+.003j)
    points = np.array([[.019, .009, .013], [-.031, .008, -.018]])
    observed = []
    original = surface.radiation_integrals
    def recording(points_m, *args, **kwargs):
        observed.append(np.array(points_m, copy=True))
        return original(points_m, *args, **kwargs)
    monkeypatch.setattr(surface, "radiation_integrals", recording)
    first = surface.evaluate_fields(basis, current, np.zeros(6), points, quadrature_order=4)
    shifted_points = points+[.005, -.003, .001]
    second = surface.evaluate_fields(basis, current, np.zeros(6), shifted_points, quadrature_order=4)
    assert any(np.array_equal(item, points) for item in observed)
    assert any(np.array_equal(item, shifted_points) for item in observed)
    for original_field, shifted in zip(first, second):
        assert np.linalg.norm(original_field-shifted)/np.linalg.norm(original_field) > .01
