"""Arithmetic first: every matrix bug shows up as a wrong pixel later."""

import math
import unittest

from tessera.vec import (EPS, Mat4, Vec2, Vec3, barycentric, cross, dot, lerp,
                         reflect)


class Vec3Tests(unittest.TestCase):
    def test_addition_and_subtraction(self):
        a, b = Vec3(1, 2, 3), Vec3(4, 5, 6)
        self.assertEqual(a + b, Vec3(5, 7, 9))
        self.assertEqual(b - a, Vec3(3, 3, 3))

    def test_scalar_multiplication_from_both_sides(self):
        a = Vec3(1, -2, 0.5)
        self.assertEqual(a * 2, Vec3(2, -4, 1))
        self.assertEqual(2 * a, a * 2)

    def test_division(self):
        self.assertEqual(Vec3(2, 4, 6) / 2, Vec3(1, 2, 3))

    def test_negation(self):
        self.assertEqual(-Vec3(1, -2, 3), Vec3(-1, 2, -3))

    def test_component_product(self):
        self.assertEqual(Vec3(1, 2, 3).mul(Vec3(2, 2, 2)), Vec3(2, 4, 6))

    def test_dot_of_perpendicular_is_zero(self):
        self.assertAlmostEqual(Vec3(1, 0, 0).dot(Vec3(0, 1, 0)), 0.0)

    def test_cross_follows_the_right_hand_rule(self):
        self.assertEqual(Vec3(1, 0, 0).cross(Vec3(0, 1, 0)), Vec3(0, 0, 1))
        self.assertEqual(Vec3(0, 1, 0).cross(Vec3(1, 0, 0)), Vec3(0, 0, -1))

    def test_cross_is_anticommutative(self):
        a, b = Vec3(1, 2, 3), Vec3(4, 5, 6)
        self.assertEqual(a.cross(b), -b.cross(a))

    def test_length_of_a_pythagorean_triple(self):
        self.assertAlmostEqual(Vec3(3, 4, 0).length, 5.0)

    def test_normalize_gives_unit_length(self):
        self.assertAlmostEqual(Vec3(3, 4, 12).normalized().length, 1.0)

    def test_normalize_of_zero_does_not_explode(self):
        # A zero normal must not produce NaN: it reaches the shading code.
        self.assertEqual(Vec3(0, 0, 0).normalized(), Vec3(0, 0, 0))

    def test_length_squared_matches_length(self):
        v = Vec3(1, 2, 2)
        self.assertAlmostEqual(v.length_squared, v.length ** 2)

    def test_reflect_off_a_floor(self):
        self.assertEqual(Vec3(1, -1, 0).reflect(Vec3(0, 1, 0)), Vec3(1, 1, 0))

    def test_clamp_limits_each_channel(self):
        self.assertEqual(Vec3(-1, 0.5, 2).clamp(), Vec3(0.0, 0.5, 1.0))

    def test_iteration_order_is_x_y_z(self):
        self.assertEqual(list(Vec3(1, 2, 3)), [1, 2, 3])

    def test_values_are_immutable(self):
        with self.assertRaises(Exception):
            Vec3(1, 2, 3).x = 4

    def test_lerp_hits_both_ends(self):
        a, b = Vec3(0, 0, 0), Vec3(2, 4, 6)
        self.assertEqual(lerp(a, b, 0.0), a)
        self.assertEqual(lerp(a, b, 1.0), b)


class Vec2Tests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(Vec2(1, 2) + Vec2(3, 4), Vec2(4, 6))
        self.assertEqual(Vec2(1, 2) - Vec2(3, 4), Vec2(-2, -2))
        self.assertEqual(Vec2(1, 2) * 3, Vec2(3, 6))

    def test_length_and_normalize(self):
        v = Vec2(3, 4)
        self.assertAlmostEqual(v.length, 5.0)
        self.assertAlmostEqual(v.normalized().length, 1.0)


class Mat4Tests(unittest.TestCase):
    def test_identity_leaves_points_alone(self):
        p = Vec3(1, 2, 3)
        self.assertEqual(Mat4.identity().transform_point(p), p)

    def test_matrix_needs_sixteen_numbers(self):
        with self.assertRaises(ValueError):
            Mat4((1.0, 2.0))

    def test_from_rows_flattens_row_major(self):
        m = Mat4.from_rows([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
        self.assertEqual(m.m[1], 2.0)
        self.assertEqual(m.row(1), (5.0, 6.0, 7.0, 8.0))
        self.assertEqual(m.column(1), (2.0, 6.0, 10.0, 14.0))

    def test_composition_applies_the_right_hand_matrix_first(self):
        move = Mat4.translate(Vec3(1, 0, 0))
        grow = Mat4.scale(2.0)
        # (move @ grow) scales, then moves.
        self.assertEqual((move @ grow).transform_point(Vec3(1, 0, 0)), Vec3(3, 0, 0))
        # (grow @ move) moves, then scales.
        self.assertEqual((grow @ move).transform_point(Vec3(1, 0, 0)), Vec3(4, 0, 0))

    def test_identity_is_the_unit_of_composition(self):
        m = Mat4.rotate_y(37.0)
        self.assertEqual(m @ Mat4.identity(), m)
        self.assertEqual(Mat4.identity() @ m, m)

    def test_transpose_twice_is_the_original(self):
        m = Mat4.rotate_z(23.0) @ Mat4.translate(Vec3(1, 2, 3))
        self.assertEqual(m.transpose().transpose(), m)

    def test_translation_moves_points_but_not_directions(self):
        m = Mat4.translate(Vec3(0, 5, 0))
        self.assertEqual(m.transform_point(Vec3(1, 1, 1)), Vec3(1, 6, 1))
        self.assertEqual(m.transform_direction(Vec3(1, 1, 1)), Vec3(1, 1, 1))

    def test_rotation_about_y_turns_a_vector(self):
        turned = Mat4.rotate_y(90.0).transform_direction(Vec3(1, 0, 0))
        self.assertAlmostEqual(turned.x, 0.0)
        self.assertAlmostEqual(turned.z, -1.0)

    def test_scale_takes_three_factors(self):
        m = Mat4.scale(Vec3(2, 3, 4))
        self.assertEqual(m.transform_point(Vec3(1, 1, 1)), Vec3(2, 3, 4))

    def test_look_at_puts_the_eye_at_the_origin(self):
        view = Mat4.look_at(Vec3(0, 0, 5), Vec3(0, 0, 0))
        self.assertEqual(view.transform_point(Vec3(0, 0, 5)), Vec3(0, 0, 0))

    def test_look_at_looks_down_negative_z(self):
        view = Mat4.look_at(Vec3(0, 0, 5), Vec3(0, 0, 0))
        self.assertEqual(view.transform_point(Vec3(0, 0, 4)), Vec3(0, 0, -1))

    def test_look_at_keeps_the_up_axis_up(self):
        view = Mat4.look_at(Vec3(3, 2, 4), Vec3(0, 1, 0))
        right = view.transform_direction(Vec3(1, 0, 0))
        up = view.transform_direction(Vec3(0, 1, 0))
        self.assertAlmostEqual(right.dot(up), 0.0)
        self.assertGreater(up.y, 0.0)

    def test_look_at_with_a_degenerate_up_still_produces_a_basis(self):
        view = Mat4.look_at(Vec3(0, 5, 0), Vec3(0, 0, 0), up=Vec3(0, 1, 0))
        for row in range(3):
            length = math.sqrt(sum(value * value for value in view.row(row)[:3]))
            self.assertAlmostEqual(length, 1.0)

    def test_perspective_maps_near_and_far_to_the_clip_edges(self):
        m = Mat4.perspective(90.0, 1.0, 1.0, 10.0)
        near, near_w = m.project(Vec3(0, 0, -1))
        far, far_w = m.project(Vec3(0, 0, -10))
        self.assertAlmostEqual(near.z / near_w, -1.0)
        self.assertAlmostEqual(far.z / far_w, 1.0)

    def test_perspective_w_is_distance_along_the_view(self):
        m = Mat4.perspective(60.0, 1.5, 0.1, 100.0)
        for depth in (0.5, 1.0, 4.0, 50.0):
            self.assertAlmostEqual(m.project(Vec3(0, 0, -depth))[1], depth)

    def test_perspective_scales_x_by_the_aspect(self):
        square = Mat4.perspective(60.0, 1.0, 0.1, 100.0)
        wide = Mat4.perspective(60.0, 2.0, 0.1, 100.0)
        self.assertAlmostEqual(square.m[0] / wide.m[0], 2.0)

    def test_perspective_rejects_nonsense(self):
        for arguments in ((0.0, 1.0, 0.1, 10.0), (60.0, 0.0, 0.1, 10.0),
                          (60.0, 1.0, 5.0, 1.0), (60.0, 1.0, -1.0, 10.0)):
            with self.assertRaises(ValueError):
                Mat4.perspective(*arguments)


class BarycentricTests(unittest.TestCase):
    def test_the_corners_give_unit_weights(self):
        a, b, c = Vec2(0, 0), Vec2(1, 0), Vec2(0, 1)
        self.assertEqual(barycentric(a, b, c, a), (1.0, 0.0, 0.0))
        self.assertEqual(barycentric(a, b, c, b), (0.0, 1.0, 0.0))
        self.assertEqual(barycentric(a, b, c, c), (0.0, 0.0, 1.0))

    def test_the_centroid_is_a_third_each(self):
        weights = barycentric(Vec2(0, 0), Vec2(1, 0), Vec2(0, 1), Vec2(1 / 3, 1 / 3))
        for weight in weights:
            self.assertAlmostEqual(weight, 1 / 3)

    def test_a_point_outside_has_a_negative_weight(self):
        weights = barycentric(Vec2(0, 0), Vec2(1, 0), Vec2(0, 1), Vec2(2, 2))
        self.assertLess(min(weights), 0.0)

    def test_a_degenerate_triangle_reports_all_negative(self):
        self.assertEqual(barycentric(Vec2(0, 0), Vec2(1, 1), Vec2(2, 2), Vec2(0, 0)),
                         (-1.0, -1.0, -1.0))

    def test_weights_sum_to_one(self):
        a, b, c = Vec2(0.2, 0.1), Vec2(1.3, 0.4), Vec2(0.5, 1.7)
        self.assertAlmostEqual(sum(barycentric(a, b, c, Vec2(0.6, 0.5))), 1.0)


class HelperTests(unittest.TestCase):
    def test_free_functions_agree_with_methods(self):
        a, b = Vec3(1, 2, 3), Vec3(3, 2, 1)
        self.assertEqual(dot(a, b), a.dot(b))
        self.assertEqual(cross(a, b), a.cross(b))
        self.assertEqual(reflect(Vec3(1, -1, 0), Vec3(0, 1, 0)), Vec3(1, 1, 0))

    def test_epsilon_is_small(self):
        self.assertLess(EPS, 1e-6)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
