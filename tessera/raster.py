"""Scanline rasterisation with a z-buffer, in pure Python.

The pipeline is the textbook one: transform, clip against the near plane,
project to screen space, test coverage with edge functions, resolve visibility
with a depth buffer, then shade the surviving fragment.  Two details are not
textbook but make the comparison honest:

* **No back-face culling.**  The tracer accepts both sides of a triangle and
  flips the normal towards the ray, so the rasteriser must do the same or the
  two images differ wherever a surface is seen from behind (the inside of the
  cube in ``closeup``, for instance).
* **Coverage has a tolerance, and the depth buffer breaks the tie.**  A sample
  that lands on the edge shared by two triangles computes a barycentric of
  roughly ``+/-1e-17`` for one of them; the sign is rounding, not geometry.
  Testing ``w >= 0`` exactly lets both triangle reject the sample -- a
  one-pixel crack through which whatever is behind shows up.  The test is
  therefore ``w >= -COVERAGE_EPS``: both triangles claim the sample, and the
  strict ``>`` depth test keeps exactly one, so the edge is shaded once, with
  identical attributes either way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .image import Image
from .scene import Scene
from .shade import shade
from .vec import EPS, Mat4, Vec2, Vec3


def sample_offsets(spp: int) -> Tuple[Tuple[float, float], ...]:
    """A regular ``k x k`` grid of sample positions inside each pixel.

    Both renderers call this, so multisampling means the same thing on both
    sides: the same points are averaged, not just similarly many.
    """
    if spp < 1:
        raise ValueError("at least one sample per pixel")
    side = int(round(math.sqrt(spp)))
    if side * side != spp:
        raise ValueError(f"{spp} samples is not a square grid; try 1, 4, 9, 16, 25")
    step = 1.0 / side
    return tuple(((i + 0.5) * step, (j + 0.5) * step)
                 for j in range(side) for i in range(side))


@dataclass(slots=True)
class _ClipVertex:
    point: Vec3
    normal: Vec3
    uv: Vec2
    w: float


@dataclass(slots=True)
class ScreenTriangle:
    """A triangle already in pixel coordinates, with 1/w per vertex."""

    x: Tuple[float, float, float]
    y: Tuple[float, float, float]
    iw: Tuple[float, float, float]
    position: Tuple[float, ...]   # 9 floats
    normal: Tuple[float, ...]     # 9 floats
    uv: Tuple[float, ...]         # 6 floats
    material: str = "default"
    index: int = 0

    @property
    def area(self) -> float:
        (x0, x1, x2) = self.x
        (y0, y1, y2) = self.y
        return (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)


def _lerp_vertex(a: _ClipVertex, b: _ClipVertex, t: float) -> _ClipVertex:
    return _ClipVertex(
        a.point + (b.point - a.point) * t,
        a.normal + (b.normal - a.normal) * t,
        Vec2(a.uv.x + (b.uv.x - a.uv.x) * t, a.uv.y + (b.uv.y - a.uv.y) * t),
        a.w + (b.w - a.w) * t,
    )


def clip_near(vertices: Sequence[_ClipVertex], near: float) -> List[_ClipVertex]:
    """Sutherland-Hodgman against ``w >= near``.

    Without this the perspective divide turns a vertex behind the eye into a
    point on the *opposite* side of the screen, and the triangle smears across
    the frame.  The tracer needs no such thing, which is why ``closeup`` exists.
    """
    if not vertices:
        return []
    out: List[_ClipVertex] = []
    count = len(vertices)
    for i in range(count):
        current = vertices[i]
        following = vertices[(i + 1) % count]
        current_in = current.w >= near
        following_in = following.w >= near
        if current_in:
            out.append(current)
        if current_in != following_in:
            span = following.w - current.w
            if abs(span) > EPS:
                out.append(_lerp_vertex(current, following, (near - current.w) / span))
    return out


def project(scene: Scene, width: int, height: int,
            near: Optional[float] = None, clip: bool = True) -> List[ScreenTriangle]:
    """Every visible triangle in pixel space, near plane already applied."""
    matrix = scene.camera.view_projection_for(width, height)
    near = scene.camera.near if near is None else near
    screen: List[ScreenTriangle] = []
    for index, tri in enumerate(scene.triangles):
        corners = []
        for point, normal, uv in ((tri.p0, tri.n0, tri.uv0),
                                  (tri.p1, tri.n1, tri.uv1),
                                  (tri.p2, tri.n2, tri.uv2)):
            _, w = matrix.project(point)
            corners.append(_ClipVertex(point, normal, uv, w))
        polygon = corners
        if clip:
            if all(vertex.w < near for vertex in corners):
                continue
            if not all(vertex.w >= near for vertex in corners):
                polygon = clip_near(corners, near)
        if len(polygon) < 3:
            continue
        material = scene.owner(index)
        projected = []
        for vertex in polygon:
            projected_point, w = matrix.project(vertex.point)
            inv_w = 1.0 / w
            ndc_x = projected_point.x * inv_w
            ndc_y = projected_point.y * inv_w
            projected.append((
                (ndc_x * 0.5 + 0.5) * width,
                (0.5 - ndc_y * 0.5) * height,
                inv_w,
                vertex,
            ))
        for corner in range(1, len(projected) - 1):
            fan = (projected[0], projected[corner], projected[corner + 1])
            screen.append(ScreenTriangle(
                x=tuple(item[0] for item in fan),
                y=tuple(item[1] for item in fan),
                iw=tuple(item[2] for item in fan),
                position=sum((tuple(item[3].point) for item in fan), ()),
                normal=sum((tuple(item[3].normal) for item in fan), ()),
                uv=sum(((item[3].uv.x, item[3].uv.y) for item in fan), ()),
                material=material,
                index=index,
            ))
    return screen


def _edge(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


#: How far outside a triangle a sample may fall and still count as on it,
#: measured in barycentric units.  One-billionth of a triangle's width is far
#: below a pixel, and it is a hundred million times larger than the rounding
#: error in a barycentric, so an exact edge always lands inside the tolerance.
COVERAGE_EPS = 1e-9


def _render_sample(scene: Scene, screen: Sequence[ScreenTriangle],
                   width: int, height: int, sx: float, sy: float,
                   stats: Optional[Dict[str, float]] = None) -> Image:
    size = width * height
    depth = [-math.inf] * size
    position = [0.0] * (size * 3)
    normal_buffer = [0.0] * (size * 3)
    uv_buffer = [0.0] * (size * 2)
    material_buffer: List[str] = [""] * size
    covered = 0

    for tri in screen:
        area = tri.area
        if area == 0.0:
            continue
        (x0, x1, x2), (y0, y1, y2) = tri.x, tri.y
        low_x = max(0, int(math.ceil(min(x0, x1, x2) - sx)))
        high_x = min(width - 1, int(math.floor(max(x0, x1, x2) - sx)))
        low_y = max(0, int(math.ceil(min(y0, y1, y2) - sy)))
        high_y = min(height - 1, int(math.floor(max(y0, y1, y2) - sy)))
        if low_x > high_x or low_y > high_y:
            continue
        (iw0, iw1, iw2) = tri.iw
        p = tri.position
        n = tri.normal
        t = tri.uv
        material = tri.material
        for py in range(low_y, high_y + 1):
            sample_y = py + sy
            row = py * width
            for px in range(low_x, high_x + 1):
                sample_x = px + sx
                w0 = _edge(x1, y1, x2, y2, sample_x, sample_y) / area
                if w0 < -COVERAGE_EPS:
                    continue
                w1 = _edge(x2, y2, x0, y0, sample_x, sample_y) / area
                if w1 < -COVERAGE_EPS:
                    continue
                # Computed from its own edge rather than as 1 - w0 - w1: the
                # subtraction cancels catastrophically near the opposite edge.
                w2 = _edge(x0, y0, x1, y1, sample_x, sample_y) / area
                if w2 < -COVERAGE_EPS:
                    continue
                inv_w = w0 * iw0 + w1 * iw1 + w2 * iw2
                slot = row + px
                if inv_w <= depth[slot]:
                    continue
                depth[slot] = inv_w
                material_buffer[slot] = material
                scale = 1.0 / inv_w
                a0, a1, a2 = w0 * iw0 * scale, w1 * iw1 * scale, w2 * iw2 * scale
                base = slot * 3
                position[base] = p[0] * a0 + p[3] * a1 + p[6] * a2
                position[base + 1] = p[1] * a0 + p[4] * a1 + p[7] * a2
                position[base + 2] = p[2] * a0 + p[5] * a1 + p[8] * a2
                normal_buffer[base] = n[0] * a0 + n[3] * a1 + n[6] * a2
                normal_buffer[base + 1] = n[1] * a0 + n[4] * a1 + n[7] * a2
                normal_buffer[base + 2] = n[2] * a0 + n[5] * a1 + n[8] * a2
                uv_base = slot * 2
                uv_buffer[uv_base] = t[0] * a0 + t[2] * a1 + t[4] * a2
                uv_buffer[uv_base + 1] = t[1] * a0 + t[3] * a1 + t[5] * a2
                covered += 1

    image = Image.blank(width, height)
    data = image.data
    eye = scene.camera.eye
    materials = scene.materials
    for py in range(height):
        sky = scene.sky(py, height)
        row = py * width
        for px in range(width):
            slot = row + px
            base = slot * 3
            material_name = material_buffer[slot]
            if not material_name:
                data[base], data[base + 1], data[base + 2] = sky.x, sky.y, sky.z
                continue
            point = Vec3(position[base], position[base + 1], position[base + 2])
            normal = Vec3(normal_buffer[base], normal_buffer[base + 1],
                          normal_buffer[base + 2]).normalized()
            view = (point - eye).normalized()
            if normal.dot(view) > 0.0:
                normal = -normal
            uv = Vec2(uv_buffer[slot * 2], uv_buffer[slot * 2 + 1])
            colour = shade(scene, point, normal, uv, materials[material_name], view)
            data[base], data[base + 1], data[base + 2] = colour.x, colour.y, colour.z
    if stats is not None:
        stats["fragments"] = stats.get("fragments", 0) + covered
        stats["samples"] = stats.get("samples", 0) + size
        stats["triangles"] = len(screen)
    return image


def render(scene: Scene, width: int, height: int, spp: int = 1,
           stats: Optional[Dict[str, float]] = None, clip: bool = True) -> Image:
    """Rasterise ``scene`` at ``width`` by ``height``, averaging ``spp`` samples."""
    offsets = sample_offsets(spp)
    screen = project(scene, width, height, clip=clip)
    accumulator: Optional[Image] = None
    for sx, sy in offsets:
        sample = _render_sample(scene, screen, width, height, sx, sy, stats)
        if accumulator is None:
            accumulator = sample
        else:
            for i, value in enumerate(sample.data):
                accumulator.data[i] += value
    assert accumulator is not None
    if len(offsets) > 1:
        # Divided by the count rather than multiplied by its reciprocal: the
        # tracer divides too, so the two paths perform the same rounding on the
        # same sum and their images can be compared bit for bit.
        count = float(len(offsets))
        for i in range(len(accumulator.data)):
            accumulator.data[i] /= count
    return accumulator
