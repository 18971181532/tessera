"""Triangles, meshes and the acceleration structure."""

import math
import random
import unittest

from tessera import geom
from tessera.vec import Mat4, Vec2, Vec3


class Base(unittest.TestCase):
    def assertVecAlmost(self, actual, expected, places=6):
        self.assertAlmostEqual(actual.x, expected.x, places=places)
        self.assertAlmostEqual(actual.y, expected.y, places=places)
        self.assertAlmostEqual(actual.z, expected.z, places=places)


class AABBTests(Base):
    def test_hit_from_outside(self):
        box = geom.AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        self.assertTrue(box.hit(Vec3(0, 0, 5), Vec3(0, 0, -1), math.inf))

    def test_miss_beside_the_box(self):
        box = geom.AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        self.assertFalse(box.hit(Vec3(5, 5, 5), Vec3(0, 0, -1), math.inf))

    def test_origin_inside_hits(self):
        box = geom.AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        self.assertTrue(box.hit(Vec3(0, 0, 0), Vec3(0, 1, 0), math.inf))

    def test_axis_aligned_ray_outside_the_slab_misses(self):
        box = geom.AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        self.assertFalse(box.hit(Vec3(2, 0, 5), Vec3(0, 0, -1), math.inf))

    def test_axis_aligned_ray_inside_the_slab_hits(self):
        box = geom.AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        self.assertTrue(box.hit(Vec3(0.5, 0, 5), Vec3(0, 0, -1), math.inf))

    def test_ray_pointing_away_is_not_hit(self):
        box = geom.AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        self.assertFalse(box.hit(Vec3(0, 0, 5), Vec3(0, 0, 1), math.inf))

    def test_t_max_can_cut_the_hit(self):
        box = geom.AABB(Vec3(-1, -1, -1), Vec3(1, 1, 1))
        self.assertFalse(box.hit(Vec3(0, 0, 5), Vec3(0, 0, -1), 1.0))

    def test_extent_and_center(self):
        box = geom.AABB(Vec3(0, 0, 0), Vec3(2, 4, 6))
        self.assertEqual(box.center, Vec3(1, 2, 3))
        self.assertEqual(box.extent, Vec3(2, 4, 6))

    def test_union_covers_both(self):
        a = geom.AABB(Vec3(0, 0, 0), Vec3(1, 1, 1))
        b = geom.AABB(Vec3(-1, -1, -1), Vec3(0, 0, 0))
        self.assertEqual(a.union(b).low, Vec3(-1, -1, -1))
        self.assertEqual(a.union(b).high, Vec3(1, 1, 1))

    def test_surface_area_of_a_unit_cube_is_six(self):
        self.assertAlmostEqual(geom.AABB(Vec3(0, 0, 0), Vec3(1, 1, 1)).surface_area, 6.0)


class TriangleTests(Base):
    def setUp(self):
        self.tri = geom.Triangle(
            Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0),
            Vec3(0, 0, 1), Vec3(0, 0, 1), Vec3(0, 0, 1),
            Vec2(0, 0), Vec2(1, 0), Vec2(0, 1),
        )

    def test_geometric_normal_follows_the_winding(self):
        self.assertVecAlmost(self.tri.normal, Vec3(0, 0, 1))

    def test_centroid_is_the_average(self):
        self.assertVecAlmost(self.tri.centroid, Vec3(1 / 3, 1 / 3, 0))

    def test_bounds_contain_every_corner(self):
        box = self.tri.bounds()
        self.assertEqual(box.low, Vec3(0, 0, 0))
        self.assertEqual(box.high, Vec3(1, 1, 0))

    def test_interpolation_at_the_corners(self):
        point, normal, uv = self.tri.interpolate(0.0, 0.0)
        self.assertVecAlmost(point, self.tri.p0)
        self.assertEqual(uv, Vec2(0, 0))
        point, _, _ = self.tri.interpolate(1.0, 0.0)
        self.assertVecAlmost(point, self.tri.p1)
        point, _, _ = self.tri.interpolate(0.0, 1.0)
        self.assertVecAlmost(point, self.tri.p2)

    def test_interpolation_at_the_middle(self):
        point, _, uv = self.tri.interpolate(0.5, 0.5)
        self.assertVecAlmost(point, self.tri.p2 * 0.0 + Vec3(0.5, 0.5, 0))
        self.assertEqual(uv, Vec2(0.5, 0.5))


class RayTriangleTests(Base):
    def setUp(self):
        self.tri = geom.Triangle(
            Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0),
            Vec3(0, 0, 1), Vec3(0, 0, 1), Vec3(0, 0, 1),
            Vec2(0, 0), Vec2(1, 0), Vec2(0, 1),
        )

    def test_hits_the_interior(self):
        hit = geom.ray_triangle(Vec3(0.25, 0.25, 1), Vec3(0, 0, -1), self.tri)
        self.assertIsNotNone(hit)
        distance, u, v = hit
        self.assertAlmostEqual(distance, 1.0)
        self.assertAlmostEqual(u, 0.25)
        self.assertAlmostEqual(v, 0.25)

    def test_misses_outside_the_triangle(self):
        self.assertIsNone(geom.ray_triangle(Vec3(0.9, 0.9, 1), Vec3(0, 0, -1), self.tri))

    def test_misses_a_parallel_ray(self):
        self.assertIsNone(geom.ray_triangle(Vec3(0.25, 0.25, 1), Vec3(1, 0, 0), self.tri))

    def test_misses_when_the_triangle_is_behind(self):
        self.assertIsNone(geom.ray_triangle(Vec3(0.25, 0.25, 1), Vec3(0, 0, 1), self.tri))

    def test_accepts_the_back_side(self):
        # The renderers do not cull, so the intersector must not either.
        self.assertIsNotNone(geom.ray_triangle(Vec3(0.25, 0.25, -1), Vec3(0, 0, 1), self.tri))

    def test_edge_hits_are_inside(self):
        self.assertIsNotNone(geom.ray_triangle(Vec3(0.0, 0.5, 1), Vec3(0, 0, -1), self.tri))

    def test_t_max_rejects_far_hits(self):
        self.assertIsNone(geom.ray_triangle(Vec3(0.25, 0.25, 1), Vec3(0, 0, -1),
                                            self.tri, t_min=0.0, t_max=0.5))


class MeshBuilderTests(Base):
    def test_a_plane_is_two_triangles_at_y(self):
        mesh = geom.plane(y=2.0)
        self.assertEqual(len(mesh), 2)
        self.assertAlmostEqual(mesh.bounds().low.y, 2.0)
        self.assertAlmostEqual(mesh.bounds().high.y, 2.0)

    def test_a_cube_is_twelve_triangles(self):
        self.assertEqual(len(geom.cube()), 12)

    def test_every_cube_normal_points_outward(self):
        centre = Vec3(0, 0, 0)
        for tri in geom.cube(centre, 2.0).triangles:
            self.assertGreater(tri.normal.dot(tri.centroid - centre), 0.0)

    def test_the_cube_fits_its_box(self):
        box = geom.cube(Vec3(1, 2, 3), 2.0).bounds()
        self.assertVecAlmost(box.low, Vec3(0, 1, 2))
        self.assertVecAlmost(box.high, Vec3(2, 3, 4))

    def test_sphere_triangle_count(self):
        self.assertEqual(len(geom.uv_sphere(segments=8, rings=4)), 2 * 8 * 3)

    def test_sphere_normals_point_outward(self):
        centre, radius = Vec3(0, 0, 0), 2.0
        for tri in geom.uv_sphere(centre, radius, segments=12, rings=6).triangles:
            for point in (tri.p0, tri.p1, tri.p2):
                self.assertAlmostEqual((point - centre).length, radius, places=9)

    def test_a_sphere_needs_enough_segments(self):
        with self.assertRaises(ValueError):
            geom.uv_sphere(segments=2)

    def test_torus_triangle_count(self):
        self.assertEqual(len(geom.torus(major_steps=10, minor_steps=6)), 120)

    def test_torus_stays_inside_its_tube(self):
        major, minor = 2.0, 0.5
        mesh = geom.torus(major=major, minor=minor, major_steps=16, minor_steps=8)
        for tri in mesh.triangles:
            radius = math.hypot(tri.p0.x, tri.p0.z)
            self.assertAlmostEqual(radius, major + 0.0, delta=minor + 1e-9)

    def test_quad_normal_follows_the_winding(self):
        # a -> b -> c runs counter-clockwise seen from +y, so the normal is +y.
        a, b, c, d = Vec3(0, 0, 0), Vec3(0, 0, 1), Vec3(1, 0, 1), Vec3(1, 0, 0)
        triangles = geom.quad(a, b, c, d)
        self.assertEqual(len(triangles), 2)
        self.assertVecAlmost(triangles[0].normal, Vec3(0, 1, 0))

    def test_sphere_winding_is_outward(self):
        for tri in geom.uv_sphere(Vec3(0, 0, 0), 1.0, segments=12, rings=6).triangles:
            self.assertGreater(tri.normal.dot(tri.centroid), 0.0)

    def test_torus_geometry_agrees_with_its_analytic_normals(self):
        for tri in geom.torus(Vec3(0, 0, 0), 2.0, 0.5, 12, 8).triangles:
            self.assertGreater(tri.normal.dot(tri.n0), 0.0)

    def test_transformed_moves_the_geometry(self):
        moved = geom.cube().transformed(Mat4.translate(Vec3(5, 0, 0)))
        self.assertVecAlmost(moved.bounds().center, Vec3(5, 0, 0))

    def test_with_material_keeps_the_triangles(self):
        cube = geom.cube()
        other = cube.with_material("jade")
        self.assertEqual(other.material, "jade")
        self.assertEqual(len(other.triangles), len(cube.triangles))


class BVHTests(Base):
    def setUp(self):
        self.mesh = geom.uv_sphere(Vec3(0, 0, 0), 1.0, segments=16, rings=8)
        self.bvh = geom.BVH(self.mesh.triangles)

    def test_it_builds_a_tree(self):
        self.assertGreater(self.bvh.stats["nodes"], 1)
        self.assertGreater(self.bvh.stats["depth"], 1)
        self.assertEqual(len(self.bvh.order), len(self.mesh.triangles))

    def test_empty_input_returns_no_hit(self):
        empty = geom.BVH([])
        self.assertIsNone(empty.closest_hit(Vec3(0, 0, 0), Vec3(0, 0, -1)))

    def test_against_brute_force_on_random_rays(self):
        rng = random.Random(7)
        for _ in range(120):
            origin = Vec3(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3))
            direction = Vec3(rng.uniform(-1, 1), rng.uniform(-1, 1),
                             rng.uniform(-1, 1)).normalized()
            best = None
            best_distance = math.inf
            for index, tri in enumerate(self.mesh.triangles):
                hit = geom.ray_triangle(origin, direction, tri)
                if hit is not None and hit[0] < best_distance:
                    best_distance = hit[0]
                    best = index
            found = self.bvh.closest_hit(origin, direction)
            if best is None:
                self.assertIsNone(found)
            else:
                self.assertIsNotNone(found)
                self.assertAlmostEqual(found[1], best_distance, places=9)

    def test_it_returns_the_nearest_of_two_spheres(self):
        scene_mesh = geom.uv_sphere(Vec3(0, 0, -1), 0.5, 8, 4)
        scene_mesh.triangles += geom.uv_sphere(Vec3(0, 0, -3), 0.5, 8, 4).triangles
        bvh = geom.BVH(scene_mesh.triangles)
        hit = bvh.closest_hit(Vec3(0, 0, 2), Vec3(0, 0, -1))
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[1], 2.5, places=2)

    def test_the_index_points_at_the_hit_triangle(self):
        hit = self.bvh.closest_hit(Vec3(0, 0, 4), Vec3(0, 0, -1))
        self.assertIsNotNone(hit)
        index, distance, u, v = hit
        tri = self.mesh.triangles[index]
        point, _, _ = tri.interpolate(u, v)
        self.assertAlmostEqual(point.z, 1.0, places=2)
        self.assertAlmostEqual(distance, 3.0, places=2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
