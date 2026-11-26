"""The tracer: nearest hit, shadows, identity, and agreement with the raster."""

import math
import unittest

from tessera import geom, raster, scene as scn, trace
from tessera.vec import Vec3


def two_spheres() -> scn.Scene:
    scene = scn.Scene(ambient=0.2)
    scene.meshes = [
        geom.uv_sphere(Vec3(0, 0, 0), 0.8, 16, 8).with_material("flat"),
        geom.uv_sphere(Vec3(0, 0, -3), 1.0, 16, 8).with_material("jade"),
    ]
    scene.build()
    return scene


class IntersectionTests(unittest.TestCase):
    def test_the_nearest_sphere_wins(self):
        hit = two_spheres().intersect(Vec3(0, 0, 5), Vec3(0, 0, -1))
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[4], 4.2, places=2)

    def test_a_miss_is_none(self):
        self.assertIsNone(two_spheres().intersect(Vec3(9, 9, 5), Vec3(0, 0, -1)))

    def test_the_normal_faces_the_ray(self):
        point, normal, _, _, _ = two_spheres().intersect(Vec3(0, 0, 5), Vec3(0, 0, -1))
        self.assertLess(normal.dot(Vec3(0, 0, -1)), 0.0)

    def test_from_inside_the_normal_still_faces_the_ray(self):
        scene = scn.Scene()
        scene.meshes = [geom.uv_sphere(Vec3(0, 0, 0), 1.0, 16, 8)]
        scene.build()
        _, normal, _, _, _ = scene.intersect(Vec3(0, 0, 0), Vec3(0, 0, -1))
        self.assertLess(normal.dot(Vec3(0, 0, -1)), 0.0)


class ShadowTests(unittest.TestCase):
    def setUp(self):
        scene = scn.Scene(ambient=0.1)
        scene.meshes = [
            geom.plane(y=0.0, size=10.0),
            geom.cube(Vec3(0, 1.2, 0), 1.0).with_material("flat"),
        ]
        scene.build()
        self.scene = scene

    def test_the_floor_under_the_cube_is_occluded(self):
        self.assertTrue(trace.occluded(self.scene, Vec3(0, 0.0, 0), Vec3(0, 1, 0)))

    def test_the_floor_beside_the_cube_is_not(self):
        self.assertFalse(trace.occluded(self.scene, Vec3(3, 0.0, 3), Vec3(0, 1, 0)))

    def test_shadows_change_the_picture(self):
        plain = trace.render(self.scene, 24, 18)
        shaded = trace.render(self.scene, 24, 18, shadows=True)
        differing = sum(1 for a, b in zip(plain.data, shaded.data) if abs(a - b) > 0.01)
        self.assertGreater(differing, 0)

    def test_the_rasteriser_never_produces_shadows(self):
        scene = self.scene
        fast = raster.render(scene, 24, 18)
        plain = trace.render(scene, 24, 18)
        self.assertLess(max(abs(a - b) for a, b in zip(fast.data, plain.data)), 1e-9)


class IdentityTests(unittest.TestCase):
    def test_background_is_minus_one(self):
        scene = two_spheres()
        ids = trace.identity(scene, 8, 6)
        self.assertEqual(len(ids), 48)
        self.assertIn(-1, ids)

    def test_each_pixel_names_a_mesh(self):
        scene = two_spheres()
        ids = set(trace.identity(scene, 24, 18))
        self.assertTrue(ids <= {-1, 0, 1})

    def test_depth_is_infinite_for_the_background(self):
        scene = two_spheres()
        depths = trace.depth(scene, 16, 12)
        self.assertTrue(any(math.isinf(value) for value in depths))
        self.assertTrue(any(not math.isinf(value) for value in depths))


class RenderTests(unittest.TestCase):
    def test_the_image_has_the_requested_size(self):
        picture = trace.render(scn.make("closeup"), 17, 13)
        self.assertEqual((picture.width, picture.height), (17, 13))

    def test_one_sample_matches_the_rasteriser(self):
        scene = scn.make("closeup")
        fast = raster.render(scene, 40, 30)
        slow = trace.render(scene, 40, 30)
        self.assertLess(max(abs(a - b) for a, b in zip(fast.data, slow.data)), 1e-9)

    def test_sample_agrees_with_the_full_render(self):
        scene = scn.make("closeup")
        picture = trace.render(scene, 20, 15)
        for x, y in ((0, 0), (7, 3), (19, 14)):
            self.assertAlmostEqual(trace.sample(scene, x + 0.5, y + 0.5, 20, 15).x,
                                   picture.get(x, y).x, places=12)

    def test_statistics_count_the_rays(self):
        stats = {}
        trace.render(scn.make("closeup"), 10, 8, 4, stats)
        self.assertEqual(stats["rays"], 10 * 8 * 4)
        self.assertLessEqual(stats["hits"], stats["rays"])

    def test_background_pixels_use_the_sky(self):
        scene = scn.Scene(sky_top=Vec3(0, 0, 1), sky_bottom=Vec3(0, 0, 1))
        scene.meshes = []
        scene.build()
        picture = trace.render(scene, 4, 4)
        self.assertAlmostEqual(picture.get(0, 0).z, 1.0, places=12)
        self.assertAlmostEqual(picture.get(3, 3).z, 1.0, places=12)

    def test_more_samples_average_rather_than_pick(self):
        scene = scn.make("closeup")
        one = trace.render(scene, 20, 15, 1)
        four = trace.render(scene, 20, 15, 4)
        self.assertNotEqual(one.data, four.data)
        for value in four.data:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
