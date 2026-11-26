"""The comparison and its metrics."""

import math
import unittest

from tessera import compare
from tessera.image import Image
from tessera.vec import Vec3


class CompareTests(unittest.TestCase):
    def test_equal_images_are_identical(self):
        a = Image.blank(4, 3, Vec3(0.2, 0.4, 0.6))
        result = compare.compare(a, a)
        self.assertTrue(result.identical)
        self.assertEqual(result.max_delta, 0.0)
        self.assertEqual(result.differing, 0)
        self.assertEqual(result.rmse, 0.0)

    def test_one_changed_pixel_is_counted(self):
        a = Image.blank(4, 3, Vec3(0.2, 0.2, 0.2))
        b = Image.blank(4, 3, Vec3(0.2, 0.2, 0.2))
        b.set(2, 1, Vec3(0.8, 0.2, 0.2))
        result = compare.compare(a, b)
        self.assertFalse(result.identical)
        self.assertEqual(result.differing, 1)
        self.assertEqual(result.differing_gt1, 1)
        self.assertGreater(result.max_delta, 0.5)

    def test_a_one_step_difference_is_not_a_disagreement(self):
        # Build the pixels from bytes, so the difference is exactly one step.
        a = Image.from_srgb8(1, 1, bytes([100, 100, 100]))
        b = Image.from_srgb8(1, 1, bytes([101, 100, 100]))
        result = compare.compare(a, b)
        self.assertEqual(result.differing, 1)
        self.assertEqual(result.differing_gt1, 0)

    def test_edges_are_excluded_from_the_interior(self):
        a = Image.blank(2, 1, Vec3(0.0, 0.0, 0.0))
        b = Image.blank(2, 1, Vec3(1.0, 1.0, 1.0))
        result = compare.compare(a, b, edges=[1, 0])
        self.assertEqual(result.edge_pixels, 1)
        self.assertEqual(result.interior_pixels, 1)
        self.assertGreater(result.interior_rmse, 200.0)

    def test_interior_is_zero_when_only_edges_differ(self):
        a = Image.blank(2, 1, Vec3(0.0, 0.0, 0.0))
        b = Image.blank(2, 1, Vec3(0.0, 0.0, 0.0))
        b.set(0, 0, Vec3(1.0, 1.0, 1.0))
        result = compare.compare(a, b, edges=[1, 0])
        self.assertEqual(result.interior_rmse, 0.0)
        self.assertAlmostEqual(result.interior_max, 0.0)

    def test_mismatched_sizes_are_refused(self):
        with self.assertRaises(ValueError):
            compare.compare(Image.blank(2, 2), Image.blank(3, 2))

    def test_the_dictionary_holds_every_field(self):
        payload = compare.compare(Image.blank(1, 1), Image.blank(1, 1)).as_dict()
        for key in ("pixels", "max_delta", "rmse", "differing", "differing_gt1",
                    "edge_pixels", "interior_pixels", "interior_rmse", "identical"):
            self.assertIn(key, payload)


class EdgeMaskTests(unittest.TestCase):
    def test_a_flat_surface_has_no_edges(self):
        mask = compare.edge_mask([1.0] * 6, 3, 2)
        self.assertEqual(sum(mask), 0)

    def test_a_depth_step_marks_the_pixel(self):
        mask = compare.edge_mask([1.0, 1.0, 5.0, 5.0], 4, 1)
        self.assertEqual(sum(mask), 2)

    def test_the_background_boundary_is_an_edge(self):
        mask = compare.edge_mask([math.inf, 1.0, 1.0, 1.0], 4, 1)
        self.assertEqual(sum(mask), 2)

    def test_a_different_object_marks_the_pixel(self):
        mask = compare.edge_mask([1.0, 1.0, 1.0, 1.0], 4, 1, objects=[0, 0, 1, 1])
        self.assertEqual(sum(mask), 2)

    def test_the_same_object_at_the_same_depth_is_interior(self):
        mask = compare.edge_mask([2.0] * 4, 4, 1, objects=[0, 0, 0, 0])
        self.assertEqual(sum(mask), 0)

    def test_a_grazing_floor_is_not_a_mountain_of_edges(self):
        # Depth doubles along the row, which a tight threshold would flag.
        mask = compare.edge_mask([1.0, 1.05, 1.1, 1.15], 4, 1, objects=[0] * 4)
        self.assertEqual(sum(mask), 0)


class HeatmapTests(unittest.TestCase):
    def test_agreement_is_dim_grey(self):
        a = Image.blank(1, 1, Vec3(0.5, 0.5, 0.5))
        pixel = compare.heatmap(a, a).get(0, 0)
        self.assertAlmostEqual(pixel.x, pixel.y)
        self.assertAlmostEqual(pixel.y, pixel.z)

    def test_a_large_difference_is_red(self):
        a = Image.blank(1, 1, Vec3(0.0, 0.0, 0.0))
        b = Image.blank(1, 1, Vec3(1.0, 1.0, 1.0))
        pixel = compare.heatmap(a, b).get(0, 0)
        self.assertGreater(pixel.x, 0.5)
        self.assertLess(pixel.y, 0.2)


class CoverageTests(unittest.TestCase):
    """The exact answer the antialiasing demo measures against."""

    def test_a_polygon_over_the_whole_frame_covers_everything(self):
        polygon = [(-5.0, -5.0), (25.0, -5.0), (25.0, 25.0), (-5.0, 25.0)]
        truth = compare.coverage(polygon, 8, 6)
        self.assertEqual(len(truth), 48)
        self.assertTrue(all(area == 1.0 for area in truth))

    def test_a_polygon_that_misses_the_frame_covers_nothing(self):
        polygon = [(20.0, 20.0), (30.0, 20.0), (30.0, 30.0)]
        self.assertEqual(set(compare.coverage(polygon, 8, 6)), {0.0})

    def test_a_half_plane_through_the_middle_is_a_half(self):
        polygon = [(-5.0, -5.0), (25.0, -5.0), (25.0, 0.5), (-5.0, 0.5)]
        for area in compare.coverage(polygon, 4, 4)[:4]:
            self.assertAlmostEqual(area, 0.5, places=12)

    def test_the_winding_does_not_matter(self):
        clockwise = [(1.0, 1.0), (6.0, 2.0), (3.0, 6.0)]
        counter = list(reversed(clockwise))
        self.assertEqual(compare.coverage(clockwise, 8, 8),
                         compare.coverage(counter, 8, 8))

    def test_the_areas_sum_to_the_polygon(self):
        triangle = [(1.5, 1.0), (6.5, 2.5), (2.5, 6.5)]
        total = sum(compare.coverage(triangle, 8, 8))
        exact = 0.5 * abs((6.5 - 1.5) * (6.5 - 1.0) - (2.5 - 1.0) * (2.5 - 1.5))
        self.assertAlmostEqual(total, exact, places=12)

    def test_a_pixel_straddling_an_edge_is_partly_covered(self):
        # This triangle covers the bottom-left half of pixel (2, 2) only.
        triangle = [(2.0, 3.0), (3.0, 3.0), (2.0, 2.0)]
        truth = compare.coverage(triangle, 4, 4)
        self.assertAlmostEqual(truth[2 * 4 + 2], 0.5, places=12)
        self.assertEqual(truth[0], 0.0)

    def test_a_degenerate_polygon_covers_nothing(self):
        self.assertEqual(compare.coverage([(1.0, 1.0), (2.0, 2.0)], 4, 4), [0.0] * 16)


class SlopeTests(unittest.TestCase):
    def test_a_known_power_law(self):
        samples = [(n, 3.0 * n ** -0.5) for n in (1, 4, 9, 16, 25)]
        self.assertAlmostEqual(compare.fit_slope(samples), -0.5, places=9)

    def test_a_different_exponent(self):
        samples = [(n, 7.0 * n ** -2.0) for n in (1, 2, 4, 8)]
        self.assertAlmostEqual(compare.fit_slope(samples), -2.0, places=9)

    def test_it_needs_two_positive_points(self):
        with self.assertRaises(ValueError):
            compare.fit_slope([(1.0, 1.0)])
        with self.assertRaises(ValueError):
            compare.fit_slope([(0.0, 1.0), (1.0, 1.0)])

    def test_identical_x_values_are_refused(self):
        with self.assertRaises(ValueError):
            compare.fit_slope([(2.0, 1.0), (2.0, 3.0)])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
