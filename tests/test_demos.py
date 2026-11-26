"""The seven demonstrations, and the claims they make about themselves."""

import re
import unittest

from tessera import compare, demos, raster, scene as scn, trace

EXPECTED = ["agree", "edges", "clipping", "depth", "coverage", "convergence", "png"]


class ListingTests(unittest.TestCase):
    def test_the_names_are_the_seven_we_ship(self):
        self.assertEqual(sorted(demos.names()), sorted(EXPECTED))

    def test_an_unknown_demo_is_refused(self):
        with self.assertRaises(KeyError):
            demos.build("not-a-demo")

    def test_build_all_returns_one_of_each(self):
        built = demos.build_all()
        self.assertEqual(len(built), len(EXPECTED))
        self.assertEqual(len({demo.title for demo in built}), len(EXPECTED))


class ClaimTests(unittest.TestCase):
    """Every demo asserts something before it prints; building one is the test."""

    def test_every_demo_holds_and_carries_numbers(self):
        for name in EXPECTED:
            with self.subTest(demo=name):
                demo = demos.build(name)
                self.assertTrue(demo.title)
                self.assertTrue(demo.body.strip())
                self.assertTrue(demo.claims, name)
                self.assertRegex(demo.body, re.compile(r"\d"), name)
                for claim in demo.claims:
                    self.assertTrue(claim.strip(), name)

    def test_the_same_demo_prints_the_same_thing_twice(self):
        self.assertEqual(demos.build("png").body, demos.build("png").body)


class TheCoverScene(unittest.TestCase):
    """The one scene whose correct image does not need a renderer."""

    def _truth(self, width=32, height=32):
        scene = scn.make("cover")
        polygon = []
        for tri in raster.project(scene, width, height):
            if tri.material == "black":
                polygon = list(zip(tri.x, tri.y))
        self.assertEqual(len(polygon), 3)
        return scene, [1.0 - area for area in compare.coverage(polygon, width, height)]

    def test_it_has_no_lights_and_two_materials(self):
        scene = scn.make("cover")
        self.assertEqual(scene.lights, [])
        self.assertEqual(len(scene.triangles), 3)
        self.assertEqual({mesh.material for mesh in scene.meshes}, {"white", "black"})

    def test_covered_pixels_are_exactly_black_and_bare_ones_exactly_white(self):
        scene, truth = self._truth(16, 16)
        image = raster.render(scene, 16, 16)
        black = white = 0
        for index, value in enumerate(image.data[::3]):
            if truth[index] == 1.0:
                self.assertEqual(value, 1.0)
                white += 1
            elif truth[index] == 0.0:
                self.assertEqual(value, 0.0)
                black += 1
        self.assertGreater(black, 0)
        self.assertGreater(white, 0)

    def test_both_renderers_measure_the_same_against_the_truth(self):
        scene, truth = self._truth()
        for render in (raster.render, trace.render):
            values = render(scene, 32, 32, 16).data[::3]
            worst = max(abs(a - b) for a, b in zip(values, truth))
            self.assertLess(worst, 0.06)

    def test_the_two_renderers_agree_bit_for_bit_over_coverage(self):
        scene = scn.make("cover")
        for spp in (1, 4, 9, 16):
            with self.subTest(spp=spp):
                self.assertEqual(raster.render(scene, 24, 24, spp).data,
                                 trace.render(scene, 24, 24, spp).data)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
