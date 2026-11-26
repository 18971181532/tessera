"""The camera is the contract between the two renderers."""

import math
import unittest

from tessera import geom, scene as scn
from tessera.vec import Vec3


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.camera = scn.Camera(eye=Vec3(2.0, 1.5, 3.0), target=Vec3(0.0, 0.5, 0.0),
                                 fov_y=45.0)

    def test_the_basis_is_orthonormal(self):
        forward, right, up = (self.camera.forward, self.camera.right,
                              self.camera.true_up)
        for vector in (forward, right, up):
            self.assertAlmostEqual(vector.length, 1.0, places=12)
        self.assertAlmostEqual(forward.dot(right), 0.0, places=12)
        self.assertAlmostEqual(forward.dot(up), 0.0, places=12)
        self.assertAlmostEqual(right.dot(up), 0.0, places=12)

    def test_forward_points_at_the_target(self):
        expected = (self.camera.target - self.camera.eye).normalized()
        self.assertAlmostEqual(self.camera.forward.x, expected.x, places=12)
        self.assertAlmostEqual(self.camera.forward.y, expected.y, places=12)

    def test_the_centre_of_the_image_looks_straight_ahead(self):
        # Pixel centres sit at half-integers, so the exact centre of a
        # 100x100 image is the corner at (50, 50), not the middle pixel.
        camera = scn.Camera(eye=Vec3(0, 0, 3), target=Vec3(0, 0, 0), fov_y=50.0)
        _, direction = camera.ray(50.0, 50.0, 100, 100)
        self.assertAlmostEqual(direction.x, 0.0, places=9)
        self.assertAlmostEqual(direction.y, 0.0, places=9)
        self.assertAlmostEqual(direction.z, -1.0, places=9)

    def test_rays_are_normalised(self):
        for x, y in ((0, 0), (99, 0), (0, 99), (37, 61)):
            _, direction = self.camera.pixel_ray(x, y, 100, 80)
            self.assertAlmostEqual(direction.length, 1.0, places=12)

    def test_rays_spread_with_the_field_of_view(self):
        narrow = scn.Camera(fov_y=20.0)
        wide = scn.Camera(fov_y=90.0)
        for camera in (narrow, wide):
            _, direction = camera.pixel_ray(0, 50, 100, 100)
            angle = math.degrees(math.acos(max(-1.0, min(1.0, direction.dot(camera.forward)))))
            if camera is narrow:
                narrow_angle = angle
            else:
                wide_angle = angle
        self.assertLess(narrow_angle, 11.0)
        self.assertGreater(wide_angle, 40.0)

    def test_the_image_origin_is_top_left(self):
        _, top = self.camera.pixel_ray(50, 0, 100, 100)
        _, bottom = self.camera.pixel_ray(50, 99, 100, 100)
        self.assertGreater(top.y, bottom.y)

    def test_projection_and_rays_agree(self):
        """A point projected to a pixel must lie on that pixel's ray."""
        width, height = 160, 120
        matrix = self.camera.view_projection_for(width, height)
        for point in (Vec3(0.2, 0.4, 0.1), Vec3(-0.8, 0.9, -0.4), Vec3(0.0, 0.0, 0.0)):
            clip, w = matrix.project(point)
            pixel_x = (clip.x / w * 0.5 + 0.5) * width
            pixel_y = (0.5 - clip.y / w * 0.5) * height
            origin, direction = self.camera.ray(pixel_x, pixel_y, width, height)
            offset = point - origin
            closest = origin + direction * offset.dot(direction)
            self.assertLess((point - closest).length, 1e-6)

    def test_viewport_needs_a_size(self):
        with self.assertRaises(ValueError):
            self.camera.view_projection_for(0, 10)


class SceneTests(unittest.TestCase):
    def test_a_scene_knows_which_mesh_owns_a_triangle(self):
        scene = scn.Scene()
        scene.meshes = [geom.cube().with_material("jade"), geom.plane()]
        scene.build()
        self.assertEqual(scene.owner(0), "jade")
        self.assertEqual(scene.owner(len(scene.triangles) - 1), "checker")
        self.assertEqual(scene.mesh_of(0), 0)
        self.assertEqual(scene.mesh_of(len(scene.triangles) - 1), 1)

    def test_an_unknown_material_is_refused(self):
        scene = scn.Scene()
        scene.meshes = [geom.cube().with_material("unobtanium")]
        with self.assertRaises(KeyError):
            scene.build()

    def test_add_rebuilds(self):
        scene = scn.Scene()
        self.assertEqual(len(scene.triangles), 0)
        scene.add(geom.cube())
        self.assertEqual(len(scene.triangles), 12)

    def test_bounds_cover_every_mesh(self):
        scene = scn.Scene()
        scene.meshes = [geom.cube(Vec3(0, 0, 0), 2.0), geom.plane(y=0.0, size=10.0)]
        scene.build()
        self.assertAlmostEqual(scene.bounds().low.x, -5.0)
        self.assertAlmostEqual(scene.bounds().high.x, 5.0)

    def test_an_intersection_reports_material_and_normal(self):
        scene = scn.Scene()
        scene.meshes = [geom.uv_sphere(Vec3(0, 0, 0), 1.0, 16, 8).with_material("copper")]
        scene.build()
        hit = scene.intersect(Vec3(0, 0, 5), Vec3(0, 0, -1))
        self.assertIsNotNone(hit)
        point, normal, uv, material, distance = hit
        self.assertAlmostEqual(distance, 4.0, places=6)
        self.assertEqual(material.albedo, scene.materials["copper"].albedo)
        # The normal always faces the ray, so shading never goes black.
        self.assertLess(normal.dot(Vec3(0, 0, -1)), 0.0)

    def test_a_miss_returns_none(self):
        scene = scn.Scene()
        scene.meshes = [geom.uv_sphere(Vec3(0, 0, 0), 1.0, 8, 4)]
        scene.build()
        self.assertIsNone(scene.intersect(Vec3(10, 10, 5), Vec3(0, 0, -1)))

    def test_the_sky_runs_from_top_to_bottom(self):
        scene = scn.Scene()
        top, bottom = scene.sky(0, 100), scene.sky(99, 100)
        self.assertAlmostEqual(top.x, scene.sky_top.x, places=12)
        self.assertAlmostEqual(bottom.x, scene.sky_bottom.x, places=12)
        self.assertLess(top.x, bottom.x)

    def test_every_shipped_scene_builds(self):
        for name in scn.SCENES:
            scene = scn.make(name)
            self.assertGreater(len(scene.triangles), 0, name)
            self.assertIsNotNone(scene.bvh, name)

    def test_an_unknown_scene_is_refused(self):
        with self.assertRaises(KeyError):
            scn.make("not-a-scene")

    def test_the_hero_scene_has_one_of_each_shape(self):
        names = {mesh.name for mesh in scn.spheres().meshes}
        self.assertEqual(names, {"plane", "sphere", "torus", "cube"})

    def test_clipping_scene_puts_the_camera_inside(self):
        scene = scn.make("room")
        inside = scene.bounds()
        eye = scene.camera.eye
        self.assertTrue(inside.low.x < eye.x < inside.high.x)
        self.assertTrue(inside.low.z < eye.z < inside.high.z)


class LightTests(unittest.TestCase):
    def test_towards_light_is_the_opposite_of_direction(self):
        light = scn.Light(Vec3(0, -1, 0))
        self.assertEqual(light.towards_light, Vec3(0, 1, 0))

    def test_the_default_scene_has_three_lights(self):
        self.assertEqual(len(scn.Scene().lights), 3)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
