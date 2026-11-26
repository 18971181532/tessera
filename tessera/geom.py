"""Triangles, meshes, and the two things you can do with them.

A scene is nothing but a bag of triangles, and both renderers read the same
bag.  The rasteriser walks screen tiles and asks "which triangle covers this
point, and how far away is it"; the tracer shoots a ray and asks "what does it
hit first".  Keeping one ``Mesh`` type for both is what makes the comparison
in ``compare.py`` mean something: any difference in the output is a difference
in the *renderers*, not in the input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .vec import EPS, Mat4, Vec2, Vec3

RAY_EPS = 1e-7


@dataclass(slots=True)
class AABB:
    low: Vec3
    high: Vec3

    @staticmethod
    def empty() -> "AABB":
        return AABB(Vec3(math.inf, math.inf, math.inf),
                    Vec3(-math.inf, -math.inf, -math.inf))

    def extend(self, point: Vec3) -> None:
        self.low = Vec3(min(self.low.x, point.x),
                        min(self.low.y, point.y),
                        min(self.low.z, point.z))
        self.high = Vec3(max(self.high.x, point.x),
                         max(self.high.y, point.y),
                         max(self.high.z, point.z))

    def union(self, other: "AABB") -> "AABB":
        return AABB(
            Vec3(min(self.low.x, other.low.x),
                 min(self.low.y, other.low.y),
                 min(self.low.z, other.low.z)),
            Vec3(max(self.high.x, other.high.x),
                 max(self.high.y, other.high.y),
                 max(self.high.z, other.high.z)),
        )

    @property
    def center(self) -> Vec3:
        return (self.low + self.high) * 0.5

    @property
    def extent(self) -> Vec3:
        return self.high - self.low

    @property
    def surface_area(self) -> float:
        size = self.extent
        return 2.0 * (size.x * size.y + size.y * size.z + size.z * size.x)

    def hit(self, origin: Vec3, direction: Vec3, t_max: float) -> bool:
        """Slab test.  A zero direction component yields an infinite slab,
        which is exactly the right behaviour for axis-aligned geometry.

        Written with plain floats and no temporary tuples: this is the single
        hottest function in the tracer, called once per node per ray.
        """
        t_near = 0.0
        t_far = t_max
        ox, oy, oz = origin.x, origin.y, origin.z
        dx, dy, dz = direction.x, direction.y, direction.z
        lo, hi = self.low, self.high
        if -1e-12 < dx < 1e-12:
            if ox < lo.x or ox > hi.x:
                return False
        else:
            inv = 1.0 / dx
            t0 = (lo.x - ox) * inv
            t1 = (hi.x - ox) * inv
            if t0 > t1:
                t0, t1 = t1, t0
            if t0 > t_near:
                t_near = t0
            if t1 < t_far:
                t_far = t1
            if t_near > t_far:
                return False
        if -1e-12 < dy < 1e-12:
            if oy < lo.y or oy > hi.y:
                return False
        else:
            inv = 1.0 / dy
            t0 = (lo.y - oy) * inv
            t1 = (hi.y - oy) * inv
            if t0 > t1:
                t0, t1 = t1, t0
            if t0 > t_near:
                t_near = t0
            if t1 < t_far:
                t_far = t1
            if t_near > t_far:
                return False
        if -1e-12 < dz < 1e-12:
            if oz < lo.z or oz > hi.z:
                return False
        else:
            inv = 1.0 / dz
            t0 = (lo.z - oz) * inv
            t1 = (hi.z - oz) * inv
            if t0 > t1:
                t0, t1 = t1, t0
            if t0 > t_near:
                t_near = t0
            if t1 < t_far:
                t_far = t1
            if t_near > t_far:
                return False
        return True


@dataclass(slots=True)
class Triangle:
    p0: Vec3
    p1: Vec3
    p2: Vec3
    n0: Vec3
    n1: Vec3
    n2: Vec3
    uv0: Vec2
    uv1: Vec2
    uv2: Vec2

    @property
    def normal(self) -> Vec3:
        """Geometric normal, from the winding: counter-clockwise is outward."""
        return (self.p1 - self.p0).cross(self.p2 - self.p0).normalized()

    @property
    def centroid(self) -> Vec3:
        return (self.p0 + self.p1 + self.p2) / 3.0

    def bounds(self) -> AABB:
        box = AABB.empty()
        box.extend(self.p0)
        box.extend(self.p1)
        box.extend(self.p2)
        return box

    def interpolate(self, u: float, v: float) -> Tuple[Vec3, Vec3, Vec2]:
        """Barycentric interpolation of position, normal and texture coordinate.

        ``u`` belongs to ``p1`` and ``v`` to ``p2``, matching the intersection
        routine so that the two renderers agree on the parameterisation -- and
        therefore on the shading.
        """
        w = 1.0 - u - v
        point = self.p0 * w + self.p1 * u + self.p2 * v
        normal = (self.n0 * w + self.n1 * u + self.n2 * v)
        uv = Vec2(self.uv0.x * w + self.uv1.x * u + self.uv2.x * v,
                  self.uv0.y * w + self.uv1.y * u + self.uv2.y * v)
        return point, normal, uv


def ray_triangle(origin: Vec3, direction: Vec3, tri: Triangle,
                 t_min: float = RAY_EPS, t_max: float = math.inf
                 ) -> Optional[Tuple[float, float, float]]:
    """Moeller-Trumbore, both sides of the triangle accepted.

    Returns ``(t, u, v)`` where ``u`` weights ``p1`` and ``v`` weights ``p2``.
    The arithmetic is written out in scalars because this runs several hundred
    thousand times per image.
    """
    ox, oy, oz = origin.x, origin.y, origin.z
    dx, dy, dz = direction.x, direction.y, direction.z
    p0, p1, p2 = tri.p0, tri.p1, tri.p2
    e1x, e1y, e1z = p1.x - p0.x, p1.y - p0.y, p1.z - p0.z
    e2x, e2y, e2z = p2.x - p0.x, p2.y - p0.y, p2.z - p0.z
    pvx = dy * e2z - dz * e2y
    pvy = dz * e2x - dx * e2z
    pvz = dx * e2y - dy * e2x
    det = e1x * pvx + e1y * pvy + e1z * pvz
    if -1e-12 < det < 1e-12:
        return None
    inv_det = 1.0 / det
    tvx, tvy, tvz = ox - p0.x, oy - p0.y, oz - p0.z
    u = (tvx * pvx + tvy * pvy + tvz * pvz) * inv_det
    if u < 0.0 or u > 1.0:
        return None
    qvx = tvy * e1z - tvz * e1y
    qvy = tvz * e1x - tvx * e1z
    qvz = tvx * e1y - tvy * e1x
    v = (dx * qvx + dy * qvy + dz * qvz) * inv_det
    if v < 0.0 or u + v > 1.0:
        return None
    t = (e2x * qvx + e2y * qvy + e2z * qvz) * inv_det
    if t < t_min or t > t_max:
        return None
    return (t, u, v)


@dataclass(slots=True)
class Mesh:
    triangles: List[Triangle] = field(default_factory=list)
    material: str = "default"
    name: str = "mesh"

    def __len__(self) -> int:
        return len(self.triangles)

    def bounds(self) -> AABB:
        box = AABB.empty()
        for tri in self.triangles:
            box = box.union(tri.bounds())
        return box

    def with_material(self, material: str) -> "Mesh":
        """A copy bound to another material, leaving the geometry alone."""
        return Mesh(self.triangles, material, self.name)

    def transformed(self, matrix: Mat4) -> "Mesh":
        """Move a mesh into place, normals included.

        Normals are rotated by the same matrix: every transform in this project
        is a rigid motion or a uniform scale, so the inverse transpose is the
        matrix itself and pretending otherwise would be theatre.
        """
        moved: List[Triangle] = []
        for tri in self.triangles:
            moved.append(Triangle(
                matrix.transform_point(tri.p0),
                matrix.transform_point(tri.p1),
                matrix.transform_point(tri.p2),
                matrix.transform_direction(tri.n0).normalized(),
                matrix.transform_direction(tri.n1).normalized(),
                matrix.transform_direction(tri.n2).normalized(),
                tri.uv0, tri.uv1, tri.uv2,
            ))
        return Mesh(moved, self.material, self.name)


# -- building blocks -----------------------------------------------------
def quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, uvs: Sequence[Vec2] = (),
         normals: Sequence[Vec3] = ()) -> List[Triangle]:
    """Two triangles for the quad ``a -> b -> c -> d`` (counter-clockwise)."""
    if len(uvs) != 4:
        uvs = (Vec2(0.0, 0.0), Vec2(1.0, 0.0), Vec2(1.0, 1.0), Vec2(0.0, 1.0))
    if len(normals) != 4:
        n = (b - a).cross(c - a).normalized()
        normals = (n, n, n, n)
    return [
        Triangle(a, b, c, normals[0], normals[1], normals[2], uvs[0], uvs[1], uvs[2]),
        Triangle(a, c, d, normals[0], normals[2], normals[3], uvs[0], uvs[2], uvs[3]),
    ]


def plane(y: float = 0.0, size: float = 10.0, tiles: float = 4.0) -> Mesh:
    """A horizontal quad in XZ, with UVs that tile a checkerboard."""
    half = size / 2.0
    a = Vec3(-half, y, -half)
    b = Vec3(-half, y, half)
    c = Vec3(half, y, half)
    d = Vec3(half, y, -half)
    up = Vec3(0.0, 1.0, 0.0)
    uvs = (Vec2(0.0, 0.0), Vec2(0.0, tiles), Vec2(tiles, tiles), Vec2(tiles, 0.0))
    return Mesh(quad(a, b, c, d, uvs, (up, up, up, up)), "checker", "plane")


def cube(center: Vec3 = Vec3(0.0, 0.0, 0.0), size: float = 1.0,
         tiles: float = 1.0) -> Mesh:
    h = size / 2.0
    c = center
    corners = {
        (-1, -1, -1): Vec3(c.x - h, c.y - h, c.z - h),
        (+1, -1, -1): Vec3(c.x + h, c.y - h, c.z - h),
        (+1, +1, -1): Vec3(c.x + h, c.y + h, c.z - h),
        (-1, +1, -1): Vec3(c.x - h, c.y + h, c.z - h),
        (-1, -1, +1): Vec3(c.x - h, c.y - h, c.z + h),
        (+1, -1, +1): Vec3(c.x + h, c.y - h, c.z + h),
        (+1, +1, +1): Vec3(c.x + h, c.y + h, c.z + h),
        (-1, +1, +1): Vec3(c.x - h, c.y + h, c.z + h),
    }
    faces = (
        ((-1, -1, -1), (+1, -1, -1), (+1, +1, -1), (-1, +1, -1)),   # front (-z)
        ((+1, -1, +1), (-1, -1, +1), (-1, +1, +1), (+1, +1, +1)),   # back (+z)
        ((-1, -1, +1), (-1, -1, -1), (-1, +1, -1), (-1, +1, +1)),   # left (-x)
        ((+1, -1, -1), (+1, -1, +1), (+1, +1, +1), (+1, +1, -1)),   # right (+x)
        ((-1, +1, -1), (+1, +1, -1), (+1, +1, +1), (-1, +1, +1)),   # top (+y)
        ((-1, -1, +1), (+1, -1, +1), (+1, -1, -1), (-1, -1, -1)),   # bottom (-y)
    )
    triangles: List[Triangle] = []
    uvs = (Vec2(0.0, 0.0), Vec2(tiles, 0.0), Vec2(tiles, tiles), Vec2(0.0, tiles))
    for face in faces:
        # The corner lists above run clockwise seen from outside, so reverse
        # them: Triangle.normal uses (b - a) x (c - a), which is outward for a
        # counter-clockwise winding.
        a, b, cc, d = (corners[key] for key in reversed(face))
        normal = (b - a).cross(cc - a).normalized()
        triangles.extend(quad(a, b, cc, d, uvs, (normal,) * 4))
    return Mesh(triangles, "flat", "cube")


def uv_sphere(center: Vec3 = Vec3(0.0, 0.0, 0.0), radius: float = 1.0,
              segments: int = 32, rings: int = 16) -> Mesh:
    if segments < 3 or rings < 2:
        raise ValueError("a sphere needs at least 3 segments and 2 rings")
    grid: List[List[Vec3]] = []
    for i in range(rings + 1):
        theta = math.pi * i / rings
        row: List[Vec3] = []
        for j in range(segments + 1):
            phi = 2.0 * math.pi * j / segments
            row.append(Vec3(
                center.x + radius * math.sin(theta) * math.cos(phi),
                center.y + radius * math.cos(theta),
                center.z + radius * math.sin(theta) * math.sin(phi),
            ))
        grid.append(row)
    uvs = [[Vec2(j / segments, i / rings) for j in range(segments + 1)]
           for i in range(rings + 1)]
    triangles: List[Triangle] = []
    for i in range(rings):
        for j in range(segments):
            a, b = grid[i][j], grid[i][j + 1]
            c, d = grid[i + 1][j + 1], grid[i + 1][j]
            na = (a - center).normalized()
            nb = (b - center).normalized()
            nc = (c - center).normalized()
            nd = (d - center).normalized()
            ua, ub = uvs[i][j], uvs[i][j + 1]
            uc, ud = uvs[i + 1][j + 1], uvs[i + 1][j]
            # Skip the degenerate cap triangles at the poles.
            if i != 0:
                triangles.append(Triangle(a, b, c, na, nb, nc, ua, ub, uc))
            if i != rings - 1:
                triangles.append(Triangle(a, c, d, na, nc, nd, ua, uc, ud))
    return Mesh(triangles, "glossy", "sphere")


def torus(center: Vec3 = Vec3(0.0, 0.0, 0.0), major: float = 1.0,
          minor: float = 0.35, major_steps: int = 48, minor_steps: int = 24) -> Mesh:
    if major_steps < 3 or minor_steps < 3:
        raise ValueError("a torus needs at least 3 steps in each direction")
    points: List[List[Vec3]] = []
    normals: List[List[Vec3]] = []
    for i in range(major_steps):
        theta = 2.0 * math.pi * i / major_steps
        outer = Vec3(math.cos(theta), 0.0, math.sin(theta))
        row_p: List[Vec3] = []
        row_n: List[Vec3] = []
        for j in range(minor_steps):
            phi = 2.0 * math.pi * j / minor_steps
            normal = outer * math.cos(phi) + Vec3(0.0, 1.0, 0.0) * math.sin(phi)
            row_p.append(center + outer * major + normal * minor)
            row_n.append(normal.normalized())
        points.append(row_p)
        normals.append(row_n)
    triangles: List[Triangle] = []
    for i in range(major_steps):
        i2 = (i + 1) % major_steps
        for j in range(minor_steps):
            j2 = (j + 1) % minor_steps
            u0, u1 = i / major_steps, (i + 1) / major_steps
            v0, v1 = j / minor_steps, (j + 1) / minor_steps
            a, b = points[i][j], points[i2][j]
            c, d = points[i2][j2], points[i][j2]
            na, nb = normals[i][j], normals[i2][j]
            nc, nd = normals[i2][j2], normals[i][j2]
            triangles.append(Triangle(a, c, b, na, nc, nb,
                                      Vec2(u0, v0), Vec2(u1, v1), Vec2(u1, v0)))
            triangles.append(Triangle(a, d, c, na, nd, nc,
                                      Vec2(u0, v0), Vec2(u0, v1), Vec2(u1, v1)))
    return Mesh(triangles, "copper", "torus")


# -- acceleration --------------------------------------------------------
@dataclass(slots=True)
class BVHNode:
    bounds: AABB
    left: int = -1
    right: int = -1
    start: int = 0
    count: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.left < 0


class BVH:
    """Median-split bounding volume hierarchy over one flat triangle array.

    Built once, traversed by both the tracer and (for culling) the rasteriser's
    statistics.  Nodes live in a list; leaves point into ``order``.
    """

    LEAF_SIZE = 4

    def __init__(self, triangles: Sequence[Triangle]) -> None:
        self.triangles = list(triangles)
        self.order = list(range(len(self.triangles)))
        self.nodes: List[BVHNode] = []
        self.stats = {"nodes": 0, "leaves": 0, "depth": 0, "tests": 0}
        if self.triangles:
            self._build(0, len(self.order), 0)

    def _build(self, start: int, count: int, depth: int) -> int:
        bounds = AABB.empty()
        for index in self.order[start:start + count]:
            bounds = bounds.union(self.triangles[index].bounds())
        node_index = len(self.nodes)
        node = BVHNode(bounds)
        self.nodes.append(node)
        self.stats["depth"] = max(self.stats["depth"], depth + 1)
        if count <= self.LEAF_SIZE:
            node.start, node.count = start, count
            self.stats["leaves"] += 1
            self.stats["nodes"] = len(self.nodes)
            return node_index
        extent = bounds.extent
        axis = 0 if extent.x >= extent.y and extent.x >= extent.z else (1 if extent.y >= extent.z else 2)
        self.order[start:start + count] = sorted(
            self.order[start:start + count],
            key=lambda index: (self.triangles[index].centroid.x,
                               self.triangles[index].centroid.y,
                               self.triangles[index].centroid.z)[axis],
        )
        half = count // 2
        node.left = self._build(start, half, depth + 1)
        node.right = self._build(start + half, count - half, depth + 1)
        self.stats["nodes"] = len(self.nodes)
        return node_index

    def closest_hit(self, origin: Vec3, direction: Vec3, t_max: float = math.inf):
        """Nearest triangle as ``(index, t, u, v)``, or ``None``.

        The index points into ``self.triangles``, which is the flattened scene,
        so the caller can recover the material without a second lookup table.
        """
        if not self.nodes:
            return None
        best = None
        best_t = t_max
        stack = [0]
        tests = 0
        while stack:
            index = stack.pop()
            node = self.nodes[index]
            tests += 1
            if not node.bounds.hit(origin, direction, best_t):
                continue
            if node.is_leaf:
                for slot in range(node.start, node.start + node.count):
                    which = self.order[slot]
                    hit = ray_triangle(origin, direction, self.triangles[which],
                                       RAY_EPS, best_t)
                    if hit is not None:
                        best = (which, hit[0], hit[1], hit[2])
                        best_t = hit[0]
            else:
                stack.append(node.left)
                stack.append(node.right)
        self.stats["tests"] += tests
        return best
