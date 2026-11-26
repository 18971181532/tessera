"""Small, exact 3D arithmetic.

Everything above this module is a triangle and a ray, so the vocabulary here
stays deliberately dull: immutable values, one matrix layout, and no clever
operator tricks.  The layout is written down because every matrix bug in this
project came from guessing it: ``Mat4`` is row-major, ``m[0]`` is the first
column of the first row, and points are column vectors multiplied on the right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

EPS = 1e-9


@dataclass(frozen=True, slots=True)
class Vec2:
    x: float = 0.0
    y: float = 0.0

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, k: float) -> "Vec2":
        return Vec2(self.x * k, self.y * k)

    __rmul__ = __mul__

    def dot(self, other: "Vec2") -> float:
        return self.x * other.x + self.y * other.y

    @property
    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec2":
        n = self.length
        return self if n < EPS else Vec2(self.x / n, self.y / n)


@dataclass(frozen=True, slots=True)
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> "Vec3":
        return Vec3(-self.x, -self.y, -self.z)

    def __mul__(self, k: float) -> "Vec3":
        return Vec3(self.x * k, self.y * k, self.z * k)

    __rmul__ = __mul__

    def __truediv__(self, k: float) -> "Vec3":
        return Vec3(self.x / k, self.y / k, self.z / k)

    def mul(self, other: "Vec3") -> "Vec3":
        """Component-wise product: light colour times surface colour."""
        return Vec3(self.x * other.x, self.y * other.y, self.z * other.z)

    def dot(self, other: "Vec3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: "Vec3") -> "Vec3":
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    @property
    def length_squared(self) -> float:
        return self.dot(self)

    @property
    def length(self) -> float:
        return math.sqrt(self.dot(self))

    def normalized(self) -> "Vec3":
        n = self.length
        return self if n < EPS else Vec3(self.x / n, self.y / n, self.z / n)

    def clamp(self, low: float = 0.0, high: float = 1.0) -> "Vec3":
        return Vec3(
            min(max(self.x, low), high),
            min(max(self.y, low), high),
            min(max(self.z, low), high),
        )

    def reflect(self, normal: "Vec3") -> "Vec3":
        return self - normal * (2.0 * self.dot(normal))

    def __iter__(self):
        yield self.x
        yield self.y
        yield self.z

    @staticmethod
    def of(values: Iterable[float]) -> "Vec3":
        x, y, z = values
        return Vec3(x, y, z)


def dot(a: Vec3, b: Vec3) -> float:
    return a.dot(b)


def cross(a: Vec3, b: Vec3) -> Vec3:
    return a.cross(b)


def lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    return a + (b - a) * t


def reflect(direction: Vec3, normal: Vec3) -> Vec3:
    return direction.reflect(normal)


@dataclass(frozen=True, slots=True)
class Mat4:
    """Row-major 4x4, sixteen floats, points as column vectors."""

    m: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.m) != 16:
            raise ValueError("a 4x4 matrix needs sixteen numbers")

    # -- construction ----------------------------------------------------
    @staticmethod
    def identity() -> "Mat4":
        return Mat4((1.0, 0.0, 0.0, 0.0,
                     0.0, 1.0, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0,
                     0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def from_rows(rows: Sequence[Sequence[float]]) -> "Mat4":
        flat: list[float] = []
        for row in rows:
            if len(row) != 4:
                raise ValueError("each row needs four numbers")
            flat.extend(float(value) for value in row)
        return Mat4(tuple(flat))

    def row(self, index: int) -> Tuple[float, ...]:
        base = index * 4
        return self.m[base:base + 4]

    def column(self, index: int) -> Tuple[float, ...]:
        return tuple(self.m[index::4])

    # -- algebra ---------------------------------------------------------
    def __matmul__(self, other: "Mat4") -> "Mat4":
        """``a @ b`` applies ``b`` first, then ``a``."""
        result = [0.0] * 16
        for r in range(4):
            for c in range(4):
                total = 0.0
                for k in range(4):
                    total += self.m[r * 4 + k] * other.m[k * 4 + c]
                result[r * 4 + c] = total
        return Mat4(tuple(result))

    def transpose(self) -> "Mat4":
        return Mat4(tuple(self.m[c * 4 + r] for r in range(4) for c in range(4)))

    def transform_point(self, p: Vec3) -> Vec3:
        """Affine transform; the homogeneous divide is done and dropped."""
        point, w = self.project(p)
        if abs(w - 1.0) < EPS:
            return point
        return point / w

    def project(self, p: Vec3) -> Tuple[Vec3, float]:
        """Transform and keep ``w``, which is what the clipper needs."""
        m = self.m
        x = m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3]
        y = m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7]
        z = m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]
        w = m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15]
        return Vec3(x, y, z), w

    def transform_direction(self, d: Vec3) -> Vec3:
        m = self.m
        return Vec3(
            m[0] * d.x + m[1] * d.y + m[2] * d.z,
            m[4] * d.x + m[5] * d.y + m[6] * d.z,
            m[8] * d.x + m[9] * d.y + m[10] * d.z,
        )

    # -- placements ------------------------------------------------------
    @staticmethod
    def translate(offset: Vec3) -> "Mat4":
        return Mat4((1.0, 0.0, 0.0, offset.x,
                     0.0, 1.0, 0.0, offset.y,
                     0.0, 0.0, 1.0, offset.z,
                     0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def scale(factor: float | Vec3) -> "Mat4":
        if isinstance(factor, Vec3):
            sx, sy, sz = factor.x, factor.y, factor.z
        else:
            sx = sy = sz = float(factor)
        return Mat4((sx, 0.0, 0.0, 0.0,
                     0.0, sy, 0.0, 0.0,
                     0.0, 0.0, sz, 0.0,
                     0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def rotate_x(degrees: float) -> "Mat4":
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        return Mat4((1.0, 0.0, 0.0, 0.0,
                     0.0, c, -s, 0.0,
                     0.0, s, c, 0.0,
                     0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def rotate_y(degrees: float) -> "Mat4":
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        return Mat4((c, 0.0, s, 0.0,
                     0.0, 1.0, 0.0, 0.0,
                     -s, 0.0, c, 0.0,
                     0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def rotate_z(degrees: float) -> "Mat4":
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        return Mat4((c, -s, 0.0, 0.0,
                     s, c, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0,
                     0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def look_at(eye: Vec3, target: Vec3, up: Vec3 = Vec3(0.0, 1.0, 0.0)) -> "Mat4":
        """Camera basis with the camera looking down its own negative z."""
        forward = (target - eye).normalized()
        right = forward.cross(up).normalized()
        if right.length < EPS:  # looking straight along up: pick any right
            right = forward.cross(Vec3(1.0, 0.0, 0.0)).normalized()
        true_up = right.cross(forward)
        return Mat4((right.x, right.y, right.z, -right.dot(eye),
                     true_up.x, true_up.y, true_up.z, -true_up.dot(eye),
                     -forward.x, -forward.y, -forward.z, forward.dot(eye),
                     0.0, 0.0, 0.0, 1.0))

    @staticmethod
    def perspective(fov_y_degrees: float, aspect: float, near: float, far: float) -> "Mat4":
        """Right-handed, OpenGL conventions: clip z in [-1, 1], w is depth."""
        if not 0.0 < fov_y_degrees < 180.0:
            raise ValueError("field of view must be between 0 and 180 degrees")
        if aspect <= 0.0:
            raise ValueError("aspect ratio must be positive")
        if not 0.0 < near < far:
            raise ValueError("need 0 < near < far")
        f = 1.0 / math.tan(math.radians(fov_y_degrees) / 2.0)
        return Mat4((f / aspect, 0.0, 0.0, 0.0,
                     0.0, f, 0.0, 0.0,
                     0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far),
                     0.0, 0.0, -1.0, 0.0))


def barycentric(a: Vec2, b: Vec2, c: Vec2, p: Vec2) -> Tuple[float, float, float]:
    """Areas of the three subtriangles, normalised; negative means outside."""
    area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    if abs(area) < EPS:
        return (-1.0, -1.0, -1.0)
    w0 = ((b.x - p.x) * (c.y - p.y) - (b.y - p.y) * (c.x - p.x)) / area
    w1 = ((c.x - p.x) * (a.y - p.y) - (c.y - p.y) * (a.x - p.x)) / area
    return (w0, w1, 1.0 - w0 - w1)
