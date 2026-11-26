"""Pixels in linear light, and the sRGB edge."""

import os
import tempfile
import unittest

from tessera.image import (Image, compose, decode_srgb, difference, encode_srgb,
                           stack)
from tessera.vec import Vec3


class ChannelTests(unittest.TestCase):
    def test_the_ends_of_the_curve_are_fixed(self):
        self.assertAlmostEqual(encode_srgb(0.0), 0.0)
        self.assertAlmostEqual(encode_srgb(1.0), 1.0, places=12)

    def test_mid_grey_is_about_0_73(self):
        self.assertAlmostEqual(encode_srgb(0.5), 0.7354, places=4)

    def test_the_curve_is_monotonic(self):
        values = [encode_srgb(i / 50) for i in range(51)]
        self.assertEqual(values, sorted(values))

    def test_negative_light_clamps_to_black(self):
        self.assertEqual(encode_srgb(-0.5), 0.0)

    def test_decode_inverts_encode(self):
        for value in (0.0, 0.01, 0.2, 0.5, 0.9, 1.0):
            self.assertAlmostEqual(decode_srgb(encode_srgb(value)), value, places=10)

    def test_decode_of_zero_is_zero(self):
        self.assertEqual(decode_srgb(0.0), 0.0)


class ImageTests(unittest.TestCase):
    def test_a_blank_image_is_uniform(self):
        image = Image.blank(3, 2, Vec3(0.1, 0.2, 0.3))
        for _, _, colour in image.pixels():
            self.assertEqual(colour, Vec3(0.1, 0.2, 0.3))

    def test_set_then_get(self):
        image = Image(2, 2)
        image.set(1, 0, Vec3(0.5, 0.25, 0.125))
        self.assertEqual(image.get(1, 0), Vec3(0.5, 0.25, 0.125))
        self.assertEqual(image.get(0, 0), Vec3(0.0, 0.0, 0.0))

    def test_out_of_range_is_an_error(self):
        image = Image(2, 2)
        for x, y in ((2, 0), (0, 2), (-1, 0)):
            with self.assertRaises(IndexError):
                image.get(x, y)

    def test_a_wrong_data_length_is_refused(self):
        with self.assertRaises(ValueError):
            Image(2, 2, [0.0] * 5)

    def test_a_zero_size_is_refused(self):
        with self.assertRaises(ValueError):
            Image(0, 4)

    def test_srgb_bytes_are_in_range(self):
        image = Image.blank(2, 1, Vec3(0.5, 0.5, 0.5))
        data = image.srgb8()
        self.assertEqual(len(data), 6)
        for value in data:
            self.assertTrue(0 <= value <= 255)

    def test_bytes_and_back_keeps_the_picture(self):
        image = Image.blank(2, 1, Vec3(0.4, 0.6, 0.8))
        again = Image.from_srgb8(2, 1, image.srgb8())
        # Eight bits per channel is a quantisation: near 0.4 a single step is
        # worth about 0.006 in linear light.
        for a, b in zip(image.data, again.data):
            self.assertAlmostEqual(a, b, delta=0.01)

    def test_mean_of_a_uniform_image(self):
        image = Image.blank(4, 3, Vec3(0.2, 0.4, 0.6))
        mean = image.mean()
        self.assertAlmostEqual(mean.x, 0.2)
        self.assertAlmostEqual(mean.z, 0.6)

    def test_downsample_averages_the_block(self):
        image = Image.blank(2, 2)
        image.set(0, 0, Vec3(1, 1, 1))
        image.set(1, 0, Vec3(1, 1, 1))
        small = image.downsample(2)
        self.assertEqual((small.width, small.height), (1, 1))
        self.assertAlmostEqual(small.get(0, 0).x, 0.5)

    def test_downsample_rejects_zero(self):
        with self.assertRaises(ValueError):
            Image.blank(4, 4).downsample(0)

    def test_save_and_load(self):
        image = Image.blank(3, 2, Vec3(0.25, 0.5, 0.75))
        handle, path = tempfile.mkstemp(suffix=".png")
        os.close(handle)
        try:
            image.save(path)
            again = Image.load(path)
            self.assertEqual((again.width, again.height), (3, 2))
            for a, b in zip(image.data, again.data):
                self.assertAlmostEqual(a, b, places=2)
        finally:
            os.unlink(path)


class CompositeTests(unittest.TestCase):
    def test_difference_of_equal_images_is_zero(self):
        a = Image.blank(2, 2, Vec3(0.3, 0.3, 0.3))
        self.assertEqual(max(difference(a, a).data), 0.0)

    def test_difference_of_two_colours(self):
        a = Image.blank(1, 1, Vec3(1.0, 0.0, 0.0))
        b = Image.blank(1, 1, Vec3(0.0, 0.0, 0.0))
        self.assertEqual(difference(a, b).get(0, 0), Vec3(1.0, 0.0, 0.0))

    def test_difference_needs_matching_sizes(self):
        with self.assertRaises(ValueError):
            difference(Image.blank(2, 2), Image.blank(2, 3))

    def test_compose_adds_width(self):
        a = Image.blank(3, 2, Vec3(1, 0, 0))
        b = Image.blank(4, 2, Vec3(0, 1, 0))
        together = compose([a, b], gap=2)
        self.assertEqual((together.width, together.height), (3 + 2 + 4, 2))
        self.assertEqual(together.get(0, 0).x, 1.0)
        self.assertEqual(together.get(5, 0).y, 1.0)

    def test_stack_adds_height(self):
        a = Image.blank(3, 2, Vec3(1, 0, 0))
        b = Image.blank(3, 4, Vec3(0, 1, 0))
        together = stack([a, b], gap=1)
        self.assertEqual((together.width, together.height), (3, 2 + 1 + 4))
        self.assertEqual(together.get(0, 6).y, 1.0)

    def test_compose_of_nothing_is_an_error(self):
        with self.assertRaises(ValueError):
            compose([])

    def test_stack_of_nothing_is_an_error(self):
        with self.assertRaises(ValueError):
            stack([])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
