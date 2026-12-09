"""Independent geometric invariants; none of these tests validates EM physics."""

import math
import unittest
from collections import Counter

import numpy as np

from metaclaw_solvers.flexible_antenna.geometry import (
    BendMap,
    DemoDimensions,
    axis_knots,
    bend_schedule,
    closed_laminate_mesh,
    demo_axes,
    rectangular_surface_mesh,
    strip_region_ids,
)


class BendKinematicsTests(unittest.TestCase):
    def test_flat_positions_and_reference_frame(self):
        uv = np.array([[-0.031, -0.005], [0.0, 0.0], [0.007, 0.006]])
        model = BendMap(0.0)
        actual = model.coordinates(uv, 0.000125)
        expected = np.column_stack((uv, np.full(len(uv), 0.000125)))
        np.testing.assert_array_equal(actual, expected)
        tu, tv, n = model.frame(uv)
        np.testing.assert_array_equal(tu, np.tile([1.0, 0.0, 0.0], (len(uv), 1)))
        np.testing.assert_array_equal(tv, np.tile([0.0, 1.0, 0.0], (len(uv), 1)))
        np.testing.assert_array_equal(n, np.tile([0.0, 0.0, 1.0], (len(uv), 1)))

    def test_feed_island_does_not_translate_rotate_or_stretch(self):
        uv = np.array([[-0.002, -0.006], [-0.001, 0.0], [0.002, 0.006]])
        flat = BendMap(0.0)
        for q in (-40.0, -1.0e-10, 40.0):
            for offset in (-0.000125, 0.0, 0.000125):
                np.testing.assert_array_equal(
                    BendMap(q).coordinates(uv, offset), flat.coordinates(uv, offset)
                )

    def test_analytic_frames_agree_with_independent_finite_differences(self):
        uv = np.array([[-0.026, -0.004], [0.0, 0.002], [0.018, 0.003]])
        h = 1.0e-7
        for q in (-40.0, 40.0):
            bend = BendMap(q)
            tu, tv, normal = bend.frame(uv)
            du = (bend.coordinates(uv + [h, 0.0]) - bend.coordinates(uv - [h, 0.0])) / (2.0 * h)
            dv = (bend.coordinates(uv + [0.0, h]) - bend.coordinates(uv - [0.0, h])) / (2.0 * h)
            np.testing.assert_allclose(du, tu, rtol=1.0e-9, atol=1.0e-10)
            np.testing.assert_allclose(dv, tv, rtol=1.0e-9, atol=1.0e-10)
            np.testing.assert_allclose(np.cross(du, dv), normal, atol=1.0e-9)
            np.testing.assert_allclose(np.linalg.norm(du, axis=1), 1.0, atol=1.0e-9)

    def test_neutral_surface_is_c1_at_both_rigid_joins(self):
        h = 1.0e-8
        bend = BendMap(40.0)
        for u in (-0.002, 0.002):
            center = bend.coordinates(np.array([u, 0.0]))
            left = (center - bend.coordinates(np.array([u - h, 0.0]))) / h
            right = (bend.coordinates(np.array([u + h, 0.0])) - center) / h
            np.testing.assert_allclose(left, [1.0, 0.0, 0.0], atol=3.0e-7)
            np.testing.assert_allclose(right, [1.0, 0.0, 0.0], atol=3.0e-7)

    def test_signed_bend_reflects_the_neutral_surface(self):
        uv = np.array([[-0.032, -0.006], [-0.017, 0.0], [0.032, 0.006]])
        positive = BendMap(40.0).coordinates(uv)
        negative = BendMap(-40.0).coordinates(uv)
        np.testing.assert_array_equal(positive[:, :2], negative[:, :2])
        np.testing.assert_array_equal(positive[:, 2], -negative[:, 2])
        np.testing.assert_allclose(positive[[0, 2], 0], [-positive[2, 0], positive[2, 0]])
        self.assertTrue(np.all(positive[:, 2] > 0.0))

    def test_offset_stack_is_not_falsely_assumed_to_reflect_at_fixed_layer_sign(self):
        uv = np.array([[0.026, 0.001]])
        up = BendMap(40.0).coordinates(uv, 0.000125)
        down_same_layer = BendMap(-40.0).coordinates(uv, 0.000125)
        down_opposite_layer = BendMap(-40.0).coordinates(uv, -0.000125)
        reflected_up = up * np.array([1.0, 1.0, -1.0])
        self.assertGreater(np.linalg.norm(down_same_layer - reflected_up), 0.0002)
        np.testing.assert_allclose(down_opposite_layer, reflected_up, atol=1.0e-16)

    def test_tiny_curvature_retains_small_sag_without_cancellation(self):
        uv = np.array([[0.032, 0.0]])
        q = 1.0e-12
        actual = BendMap(q).coordinates(uv)[0]
        independent_small_angle_sag = q * (0.032 - 0.002)**2 / 2.0
        self.assertGreater(actual[2], 0.0)
        self.assertAlmostEqual(actual[2] / independent_small_angle_sag, 1.0, places=14)
        self.assertAlmostEqual(actual[0], 0.032, places=15)

    def test_neutral_arc_length_is_preserved_without_using_frame_implementation(self):
        u = np.linspace(-0.032, 0.032, 16001)
        uv = np.column_stack((u, np.zeros_like(u)))
        for q in (-40.0, 40.0):
            points = BendMap(q).coordinates(uv)
            chord_length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            self.assertLessEqual(chord_length, 0.064 + 1.0e-14)
            self.assertAlmostEqual(chord_length, 0.064, delta=1.0e-9)

    def test_interfaces_retain_the_declared_normal_thickness(self):
        uv = np.array([[-0.032, 0.0], [-0.012, 0.006], [0.0, 0.0], [0.027, -0.003]])
        for q in (-40.0, 0.0, 40.0):
            bend = BendMap(q)
            displacement = bend.coordinates(uv, 0.000125) - bend.coordinates(uv, -0.000125)
            np.testing.assert_allclose(np.linalg.norm(displacement, axis=1), 0.00025, atol=1.0e-17)
            np.testing.assert_allclose(displacement, 0.00025 * bend.frame(uv)[2], atol=1.0e-17)

    def test_outer_layer_strain_matches_independent_length_measurement(self):
        uv = np.array([[-0.020, 0.001], [0.0, 0.002], [0.019, -0.004]])
        h = 1.0e-7
        for q in (-40.0, 40.0):
            bend = BendMap(q)
            for offset in (-0.000125, 0.000125):
                delta = bend.coordinates(uv + [h, 0.0], offset) - bend.coordinates(uv - [h, 0.0], offset)
                measured = np.linalg.norm(delta, axis=1) / (2.0 * h)
                expected = np.array([1.0 - q * offset, 1.0, 1.0 - q * offset])
                np.testing.assert_allclose(measured, expected, atol=1.0e-9)
                np.testing.assert_allclose(bend.longitudinal_stretch(uv[:, 0], offset), expected)

    def test_focal_layer_and_unsupported_fold_are_rejected(self):
        for q, offset in ((40.0, 0.025), (-40.0, -0.025), (40.0, 0.03)):
            with self.assertRaisesRegex(ValueError, "1 - curvature"):
                BendMap(q).coordinates(np.array([[0.02, 0.0]]), offset)
        BendMap(40.0).validate_monotone_domain(0.032, [-0.000125, 0.000125])
        with self.assertRaisesRegex(ValueError, "wing turn"):
            BendMap(60.0).validate_monotone_domain(0.032)

    def test_invalid_numbers_and_coordinate_shapes_are_rejected(self):
        for q in (float("nan"), float("inf"), complex(1.0, 1.0), True):
            with self.assertRaises((ValueError, TypeError)):
                BendMap(q)
        for uv in (np.array([1.0, 2.0, 3.0]), np.array([[0.0, float("nan")]]), np.array([[1j, 0.0]])):
            with self.assertRaises(ValueError):
                BendMap(40.0).coordinates(uv)


class MeshConstructionTests(unittest.TestCase):
    def setUp(self):
        self.dimensions = DemoDimensions()

    def test_landmarks_are_exact_and_no_axis_interval_exceeds_its_limit(self):
        u, v = demo_axes(self.dimensions, 0.0013)
        for required in (-0.032, -0.029, -0.002, -0.001, 0.0, 0.001, 0.002, 0.029, 0.032):
            self.assertIn(required, u)
        for required in (-0.006, -0.001, 0.0, 0.001, 0.006):
            self.assertIn(required, v)
        self.assertLessEqual(np.max(np.diff(u)), 0.0013 * (1.0 + 1.0e-12))
        self.assertLessEqual(np.max(np.diff(v)), 0.0013 * (1.0 + 1.0e-12))
        np.testing.assert_array_equal(u, demo_axes(self.dimensions, 0.0013)[0])

    def test_missing_join_knot_or_invalid_axis_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "rigid-island"):
            rectangular_surface_mesh(np.array([-0.032, 0.0, 0.032]), np.array([-0.006, 0.006]), BendMap(40.0))
        with self.assertRaises(ValueError):
            axis_knots(-1.0, 1.0, 0.1, [1.1])
        with self.assertRaises(ValueError):
            rectangular_surface_mesh(np.array([-0.032, -0.002, 0.002, 0.032]), np.array([0.0, 0.0]), BendMap(40.0))

    def test_topology_region_tags_and_feed_ids_remain_stable_across_bends(self):
        flat = closed_laminate_mesh(self.dimensions, 0.0)
        self.assertGreater(np.count_nonzero(flat.metal_region_ids == 1), 0)
        self.assertEqual(np.count_nonzero(flat.metal_region_ids == 1), np.count_nonzero(flat.metal_region_ids == 2))
        for q in (-40.0, 40.0):
            bent = closed_laminate_mesh(self.dimensions, q)
            for name in ("material_uv_m", "triangles", "interface_ids", "metal_region_ids", "protected_face_mask", "left_feed_vertex_ids", "right_feed_vertex_ids"):
                np.testing.assert_array_equal(getattr(flat, name), getattr(bent, name))
            feed = np.concatenate((flat.left_feed_vertex_ids, flat.right_feed_vertex_ids))
            np.testing.assert_array_equal(bent.vertices_m[feed], flat.vertices_m[feed])

    def test_closed_laminate_is_watertight_oriented_and_topologically_spherical(self):
        mesh = closed_laminate_mesh(self.dimensions, 40.0, 0.0015)
        directed = Counter()
        for a, b, c in mesh.triangles:
            directed.update(((int(a), int(b)), (int(b), int(c)), (int(c), int(a))))
        for edge, count in directed.items():
            self.assertEqual(count, 1)
            self.assertEqual(directed[(edge[1], edge[0])], 1)
        edges = len(directed) // 2
        self.assertEqual(len(mesh.vertices_m) - edges + len(mesh.triangles), 2)
        self.assertEqual(set(mesh.interface_ids.tolist()), set(range(6)))

    def test_flat_volume_and_area_match_independent_rectangle_dimensions(self):
        d = self.dimensions
        mesh = closed_laminate_mesh(d, 0.0)
        tri = mesh.vertices_m[mesh.triangles]
        volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
        areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2.0
        expected_volume = d.laminate_length_m * d.laminate_width_m * d.laminate_thickness_m
        expected_area = 2.0 * (d.laminate_length_m * d.laminate_width_m + d.laminate_length_m * d.laminate_thickness_m + d.laminate_width_m * d.laminate_thickness_m)
        self.assertAlmostEqual(volume / expected_volume, 1.0, places=13)
        self.assertAlmostEqual(areas.sum() / expected_area, 1.0, places=13)

    def test_surface_facets_face_the_correct_normal_and_have_bounded_chord_error(self):
        d = self.dimensions
        u, v = demo_axes(d, 0.001)
        bend = BendMap(40.0)
        mesh = rectangular_surface_mesh(u, v, bend)
        tri = mesh.vertices_m[mesh.triangles]
        vectors = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        center_uv = mesh.material_uv_m[mesh.triangles].mean(axis=1)
        normal = bend.frame(center_uv)[2]
        self.assertTrue(np.all(np.einsum("ij,ij->i", vectors, normal) > 0.0))
        first_u, last_u = 0.010, 0.011
        endpoints = bend.coordinates(np.array([[first_u, 0.0], [last_u, 0.0]]))
        curve_mid = bend.coordinates(np.array([(first_u + last_u) / 2.0, 0.0]))
        sagitta = np.linalg.norm(curve_mid - endpoints.mean(axis=0))
        geometric_bound = 40.0 * (last_u - first_u)**2 / 8.0
        self.assertGreater(sagitta, 0.0)
        self.assertLessEqual(sagitta, geometric_bound * (1.0 + 1.0e-10))

    def test_conductor_area_is_explicit_and_the_gap_has_no_conductor_faces(self):
        d = self.dimensions
        u, v = demo_axes(d)
        mesh = rectangular_surface_mesh(u, v, BendMap(0.0), d.laminate_thickness_m / 2.0)
        tags = strip_region_ids(mesh, d)
        tri = mesh.vertices_m[mesh.triangles]
        areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2.0
        self.assertAlmostEqual(areas[tags > 0].sum(), (d.conductor_tip_span_m - d.feed_gap_m) * d.conductor_width_m, delta=1.0e-17)
        centers = mesh.material_uv_m[mesh.triangles].mean(axis=1)
        within_gap = np.abs(centers[:, 0]) < d.feed_gap_m / 2.0
        self.assertTrue(np.all(tags[within_gap] == 0))
        self.assertTrue(np.all(centers[tags == 1, 0] < 0.0))
        self.assertTrue(np.all(centers[tags == 2, 0] > 0.0))

    def test_dimensions_cannot_silently_destroy_the_feed_or_flexible_wings(self):
        for kwargs in (
            {"laminate_thickness_m": 0.0},
            {"feed_gap_m": 0.058},
            {"rigid_half_width_m": 0.0005},
            {"conductor_tip_span_m": 0.066},
            {"conductor_width_m": 0.013},
        ):
            with self.assertRaises(ValueError):
                DemoDimensions(**kwargs)


class BendScheduleTests(unittest.TestCase):
    def test_curvature_bits_follow_the_canonical_integer_numerator_contract(self):
        actual = np.asarray(bend_schedule().curvatures_m_inv, dtype=np.float64)
        expected = np.asarray(
            [40.0 * numerator / 15.0 for numerator in range(-15, 16)],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        # This distinguishes the required identity from the previous equally
        # spaced construction, which agrees numerically but differs in bits.
        self.assertNotEqual(actual.tobytes(), np.linspace(-40.0, 40.0, 31).tobytes())
        self.assertEqual(actual[15].view(np.uint64), np.float64(0.0).view(np.uint64))

    def test_default_is_31_unique_states_and_61_playback_entries(self):
        schedule = bend_schedule()
        q = np.array(schedule.curvatures_m_inv)
        playback = np.array(schedule.playback_indices)
        self.assertEqual(len(q), 31)
        self.assertEqual(len(playback), 61)
        self.assertEqual(len(set(playback.tolist())), 31)
        np.testing.assert_array_equal(q[playback[[0, 15, 30, 45, 60]]], [0.0, 40.0, 0.0, -40.0, 0.0])
        np.testing.assert_array_equal(np.abs(np.diff(playback)), np.ones(60, dtype=int))
        self.assertEqual(len(set(schedule.state_id(i) for i in range(31))), 31)
        self.assertEqual(np.count_nonzero(playback == schedule.flat_index), 3)

    def test_state_schedule_rejects_ambiguous_sampling(self):
        for count in (2, 30, 31.0, True):
            with self.assertRaises(ValueError):
                bend_schedule(unique_states=count)
        with self.assertRaises(ValueError):
            bend_schedule(maximum_curvature_m_inv=0.0)
        with self.assertRaises(IndexError):
            bend_schedule().state_id(31)


if __name__ == "__main__":
    unittest.main()
