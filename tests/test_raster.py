"""The rasteriser: coverage, depth, orientation, perspective."""

import math
import unittest

from tessera import geom, raster, scene as scn, trace
from tessera.vec import Vec2, Vec3


def quad_scene(colour_material: str = "flat") -> scn.Scene:
    """A single quad filling the view, one unit in front of the camera."""
    scene = scn.Scene(
        camera=scn.Camera(eye=Vec3(0, 0, 0), target=Vec3(0, 0, -1), fov_y=60.0),
        ambient=0.0,
    )
    # The light shines along -z, i.e. from the camera towards the wall, so the
    # wall's normal (+z) faces it.
    scene.lights = [scn.Light(Vec3(0, 0, -1), Vec3(1, 1, 1), 1.0)]
    scene.meshes = [geom.Mesh(geom.quad(Vec3(-4, 4, -1), Vec3(-4, -4, -1),
                                        Vec3(4, -4, -1), Vec3(4, 4, -1)),
                              colour_material, "wall")]
    scene.build()
    return scene


class SampleGridTests(unittest.TestCase):
    def test_one_sample_is_the_pixel_centre(self):
        self.assertEqual(raster.sample_offsets(1), ((0.5, 0.5),))

    def test_four_samples_form_a_square(self):
        offsets = raster.sample_offsets(4)
        self.assertEqual(len(offsets), 4)
        self.assertEqual(set(offsets), {(0.25, 0.25), (0.75, 0.25),
                                        (0.25, 0.75), (0.75, 0.75)})

    def test_nine_samples_stay_inside_the_pixel(self):
        for x, y in raster.sample_offsets(9):
            self.assertTrue(0.0 < x < 1.0)
            self.assertTrue(0.0 < y < 1.0)

    def test_a_non_square_count_is_refused(self):
        with self.assertRaises(ValueError):
            raster.sample_offsets(3)

    def test_zero_samples_is_refused(self):
        with self.assertRaises(ValueError):
            raster.sample_offsets(0)


class ClipTests(unittest.TestCase):
    def vertices(self, depths):
        return [raster._ClipVertex(Vec3(0, 0, -d), Vec3(0, 0, 1), Vec2(0, 0), d)
                for d in depths]

    def test_everything_in_front_is_untouched(self):
        polygon = self.vertices([1.0, 2.0, 3.0])
        self.assertEqual(len(raster.clip_near(polygon, 0.1)), 3)

    def test_everything_behind_is_dropped(self):
        polygon = self.vertices([-1.0, -2.0, -3.0])
        self.assertEqual(raster.clip_near(polygon, 0.1), [])

    def test_a_straddling_triangle_gains_a_vertex(self):
        polygon = self.vertices([-1.0, 2.0, 3.0])
        clipped = raster.clip_near(polygon, 0.1)
        self.assertEqual(len(clipped), 4)
        for vertex in clipped:
            self.assertGreaterEqual(vertex.w, 0.1 - 1e-12)

    def test_the_interpolated_vertex_sits_on_the_plane(self):
        polygon = self.vertices([-1.0, 3.0, 3.0])
        clipped = raster.clip_near(polygon, 0.1)
        self.assertAlmostEqual(min(vertex.w for vertex in clipped), 0.1, places=12)

    def test_an_empty_polygon_stays_empty(self):
        self.assertEqual(raster.clip_near([], 0.1), [])


class ProjectionTests(unittest.TestCase):
    def test_a_quad_becomes_two_screen_triangles(self):
        screen = raster.project(quad_scene(), 40, 30)
        self.assertEqual(len(screen), 2)
        for triangle in screen:
            self.assertNotEqual(triangle.area, 0.0)

    def test_screen_coordinates_stay_inside_the_viewport(self):
        scene = quad_scene()
        scene.meshes = [geom.Mesh(geom.quad(Vec3(-0.3, 0.3, -1), Vec3(-0.3, -0.3, -1),
                                            Vec3(0.3, -0.3, -1), Vec3(0.3, 0.3, -1)),
                                  "flat", "wall")]
        scene.build()
        screen = raster.project(scene, 40, 30)
        xs = [x for triangle in screen for x in triangle.x]
        ys = [y for triangle in screen for y in triangle.y]
        self.assertGreaterEqual(min(xs), -1.0)
        self.assertLessEqual(max(xs), 41.0)
        self.assertGreaterEqual(min(ys), -1.0)
        self.assertLessEqual(max(ys), 31.0)

    def test_geometry_behind_the_camera_is_dropped(self):
        scene = quad_scene()
        behind = geom.quad(Vec3(-1, 1, 2), Vec3(-1, -1, 2),
                           Vec3(1, -1, 2), Vec3(1, 1, 2))
        scene.meshes = [geom.Mesh(behind, "flat", "wall")]
        scene.build()
        self.assertEqual(raster.project(scene, 20, 15), [])


class CoverageTests(unittest.TestCase):
    def test_a_full_screen_quad_covers_every_pixel_once(self):
        stats = {}
        raster.render(quad_scene(), 20, 15, 1, stats)
        self.assertEqual(stats["fragments"], 20 * 15)
        self.assertEqual(stats["samples"], 20 * 15)

    def test_there_are_no_gaps(self):
        picture = raster.render(quad_scene(), 24, 18)
        for _, _, colour in picture.pixels():
            self.assertGreater(colour.x, 0.1)

    def test_more_samples_mean_more_fragments(self):
        stats = {}
        raster.render(quad_scene(), 10, 10, 4, stats)
        self.assertEqual(stats["fragments"], 400)

    def test_the_two_triangles_of_a_quad_leave_no_seam(self):
        # A seam would show up as a line of pixels that are darker (shaded
        # twice) or missing.  Flat lighting makes the test exact: any variation
        # along the shared diagonal is a coverage bug.
        scene = quad_scene()
        scene.lights = []
        scene.ambient = 0.5
        picture = raster.render(scene, 40, 40)
        values = [colour.x for _, _, colour in picture.pixels()]
        self.assertGreater(min(values), 0.0)
        self.assertLess(max(values) - min(values), 1e-12)


class DepthTests(unittest.TestCase):
    def scene_with_two_cubes(self):
        scene = scn.Scene(
            camera=scn.Camera(eye=Vec3(0, 0, 4), target=Vec3(0, 0, 0), fov_y=45.0),
            ambient=0.2,
        )
        scene.meshes = [
            geom.cube(Vec3(0, 0, 0), 1.4).with_material("flat"),
            geom.cube(Vec3(0, 0, -2.5), 2.6).with_material("jade"),
        ]
        scene.build()
        return scene

    def test_the_near_cube_wins(self):
        picture = raster.render(self.scene_with_two_cubes(), 40, 40)
        centre = picture.get(20, 20)
        self.assertGreater(centre.x, centre.y * 1.5)

    def test_it_agrees_with_the_tracer(self):
        scene = self.scene_with_two_cubes()
        fast = raster.render(scene, 32, 24)
        slow = trace.render(scene, 32, 24)
        for a, b in zip(fast.data, slow.data):
            self.assertAlmostEqual(a, b, places=12)


class OrientationTests(unittest.TestCase):
    def scene_with_marks(self):
        """A red cube left of centre, a green one right of it."""
        scene = scn.Scene(
            camera=scn.Camera(eye=Vec3(0, 0, 5), target=Vec3(0, 0, 0), fov_y=45.0),
            ambient=0.2,
        )
        scene.meshes = [
            geom.cube(Vec3(-1.0, 0, 0), 0.8).with_material("flat"),
            geom.cube(Vec3(1.0, 0, 0), 0.8).with_material("jade"),
        ]
        scene.build()
        return scene

    def test_x_runs_left_to_right(self):
        picture = raster.render(self.scene_with_marks(), 60, 40)
        left, right = picture.get(20, 20), picture.get(40, 20)
        self.assertGreater(left.x, right.y)
        self.assertGreater(right.y, right.x)

    def test_y_runs_top_to_bottom(self):
        scene = self.scene_with_marks()
        scene.meshes = [geom.cube(Vec3(0, 1.2, 0), 1.0).with_material("flat")]
        scene.build()
        picture = raster.render(scene, 40, 40)
        top = picture.get(20, 6)
        bottom = picture.get(20, 30)
        self.assertGreater(top.x, bottom.x + 0.05)

    def test_the_picture_matches_the_tracer(self):
        scene = self.scene_with_marks()
        fast = raster.render(scene, 40, 30)
        slow = trace.render(scene, 40, 30)
        self.assertLess(max(abs(a - b) for a, b in zip(fast.data, slow.data)), 1e-9)


class PerspectiveTests(unittest.TestCase):
    def floor_scene(self, material: str) -> scn.Scene:
        scene = scn.Scene(
            camera=scn.Camera(eye=Vec3(0, 1.2, 3.0), target=Vec3(0, 0, 0), fov_y=55.0),
        )
        scene.meshes = [geom.plane(y=0.0, size=12.0, tiles=4.0).with_material(material)]
        scene.build()
        return scene

    def test_a_smooth_floor_agrees_exactly(self):
        scene = self.floor_scene("ink")
        fast = raster.render(scene, 60, 45)
        slow = trace.render(scene, 60, 45)
        self.assertLess(max(abs(a - b) for a, b in zip(fast.data, slow.data)), 1e-9)

    def test_a_textured_floor_agrees_away_from_texel_edges(self):
        """A checker boundary can fall between two samples; that is sampling,
        not interpolation.  Screen-linear UVs would smear the whole pattern:
        the same comparison then disagrees on a third of the pixels."""
        scene = self.floor_scene("checker")
        fast = raster.render(scene, 60, 45)
        slow = trace.render(scene, 60, 45)
        differing = 0
        for pixel in range(60 * 45):
            base = pixel * 3
            if max(abs(fast.data[base + c] - slow.data[base + c]) for c in range(3)) > 0.05:
                differing += 1
        self.assertLess(differing, 0.05 * 60 * 45)

    def test_nearer_things_are_bigger(self):
        scene = scn.Scene(
            camera=scn.Camera(eye=Vec3(0, 0, 4), target=Vec3(0, 0, 0), fov_y=45.0),
            ambient=0.2,
        )

        def count(colour_picture):
            return sum(1 for _, _, colour in colour_picture.pixels() if colour.x > 0.05)

        scene.sky_top = Vec3(0.0, 0.0, 0.0)
        scene.sky_bottom = Vec3(0.0, 0.0, 0.0)
        scene.meshes = [geom.cube(Vec3(0, 0, 0), 1.0).with_material("flat")]
        scene.build()
        near = count(raster.render(scene, 40, 40))
        scene.meshes = [geom.cube(Vec3(0, 0, -2), 1.0).with_material("flat")]
        scene.build()
        far = count(raster.render(scene, 40, 40))
        self.assertGreater(near, far)


class AntialiasingTests(unittest.TestCase):
    def scene_with_an_edge(self):
        scene = scn.Scene(
            camera=scn.Camera(eye=Vec3(0, 0, 5), target=Vec3(0, 0, 0), fov_y=45.0),
            ambient=0.2,
        )
        scene.meshes = [geom.cube(Vec3(0.3, 0.2, 0), 1.2).with_material("flat")]
        scene.build()
        return scene

    def test_supersampling_produces_intermediate_values(self):
        scene = self.scene_with_an_edge()

        def intermediate(picture):
            return sum(1 for _, _, colour in picture.pixels()
                       if 0.02 < colour.x < 0.30)

        plain = intermediate(raster.render(scene, 60, 45, 1))
        smooth = intermediate(raster.render(scene, 60, 45, 4))
        self.assertGreater(smooth, plain)

    def test_four_samples_agree_with_the_tracer(self):
        scene = self.scene_with_an_edge()
        fast = raster.render(scene, 40, 30, 4)
        slow = trace.render(scene, 40, 30, 4)
        self.assertLess(max(abs(a - b) for a, b in zip(fast.data, slow.data)), 1e-9)


class CoverageRuleTests(unittest.TestCase):
    def test_a_shared_edge_is_shaded_once(self):
        scene = quad_scene()
        stats = {}
        raster.render(scene, 32, 24, stats=stats)
        # The quad fills the frame; its two triangles share a diagonal that
        # runs through pixel samples.  Every pixel must be written exactly
        # once: more would mean double shading, fewer would mean a crack.
        self.assertEqual(stats["fragments"], 32 * 24)

    def test_no_pixel_falls_through_a_shared_edge(self):
        # Two cubes at 48x48 put pixel centres exactly on the diagonals that
        # split each face.  An exact ``w >= 0`` coverage test let both
        # triangles of the face reject those samples, and the depth buffer
        # then showed the face *behind* -- two holes, 0.069 too bright.
        scene = scn.Scene(
            camera=scn.Camera(eye=Vec3(0.0, 0.0, 4.0), target=Vec3(0.0, 0.0, 0.0), fov_y=45.0),
            ambient=0.2,
        )
        scene.meshes = [geom.cube(Vec3(0.0, 0.0, 0.0), 1.6).with_material("flat"),
                        geom.cube(Vec3(0.0, 0.0, -2.2), 2.4).with_material("jade")]
        scene.build()
        fast = raster.render(scene, 48, 48)
        slow = trace.render(scene, 48, 48)
        self.assertLess(max(abs(a - b) for a, b in zip(fast.data, slow.data)), 1e-12)


class ClippingToggleTests(unittest.TestCase):
    def test_the_room_changes_when_clipping_is_switched_off(self):
        scene = scn.make("room")
        clipped = raster.render(scene, 40, 30)
        naive = raster.render(scene, 40, 30, clip=False)
        differing = sum(1 for a, b in zip(clipped.data, naive.data) if abs(a - b) > 0.05)
        self.assertGreater(differing, 40 * 30 // 4)

    def test_with_clipping_on_the_room_matches_the_tracer(self):
        scene = scn.make("room")
        fast = raster.render(scene, 40, 30)
        slow = trace.render(scene, 40, 30)
        self.assertLess(max(abs(a - b) for a, b in zip(fast.data, slow.data)), 1e-9)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
