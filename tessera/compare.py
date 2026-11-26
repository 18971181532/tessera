"""The comparison: two images, one verdict.

The metric that matters is not "how close are they on average" -- an average
hides a single wrong pixel in a million -- but "which pixels differ, and are
they edges".  Edges are the one place the two renderers are allowed to disagree,
because a sample either lands on a silhouette or it does not; everything else
has to match to the last bit.

So the comparison reports four things: the maximum channel difference in linear
light, the count of pixels that differ at all after quantisation, the same count
restricted to non-edge pixels, and the RMSE away from edges.  A renderer bug
shows up in the last two numbers and nowhere else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .image import Image, encode_srgb
from .scene import Scene
from .vec import Vec3


@dataclass
class Comparison:
    width: int
    height: int
    max_delta: float
    rmse: float                  # sRGB units, 0..255
    differing: int               # pixels with any channel off after quantisation
    differing_gt1: int           # pixels off by more than one 8-bit step
    edge_pixels: int
    interior_pixels: int
    interior_rmse: float
    interior_max: float

    @property
    def identical(self) -> bool:
        return self.max_delta == 0.0

    @property
    def pixels(self) -> int:
        return self.width * self.height

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "pixels": self.pixels,
            "max_delta": self.max_delta,
            "rmse": self.rmse,
            "differing": self.differing,
            "differing_gt1": self.differing_gt1,
            "edge_pixels": self.edge_pixels,
            "interior_pixels": self.interior_pixels,
            "interior_rmse": self.interior_rmse,
            "interior_max": self.interior_max,
            "identical": self.identical,
        }


def _srgb8(image: Image) -> List[int]:
    return [int(round(min(max(encode_srgb(value), 0.0), 1.0) * 255.0))
            for value in image.data]


def edge_mask(depth: Sequence[float], width: int, height: int,
              objects: Optional[Sequence[int]] = None,
              tolerance: float = 0.25) -> bytearray:
    """Pixels that sit on a boundary: the neighbours see another surface.

    The primary test is identity -- a different mesh next door means a
    silhouette, whatever the depths are.  Depth is only a tie-breaker inside
    one object, with a deliberately loose threshold, because depth changes by
    several percent between neighbouring pixels on a floor seen edge-on.
    Testing depth tightly marks every grazing tile as an edge, which would
    quietly excuse most of the image.
    """
    mask = bytearray(width * height)
    for y in range(height):
        for x in range(width):
            here = depth[y * width + x]
            here_id = objects[y * width + x] if objects is not None else -1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                there = depth[ny * width + nx]
                if objects is not None and objects[ny * width + nx] != here_id:
                    mask[y * width + x] = 1
                    break
                if here == there:
                    continue
                if math.isinf(here) != math.isinf(there):
                    mask[y * width + x] = 1
                    break
                if abs(here - there) > tolerance * max(here, there, 1e-9):
                    mask[y * width + x] = 1
                    break
    return mask


def compare(a: Image, b: Image, edges: Optional[Sequence[int]] = None) -> Comparison:
    if (a.width, a.height) != (b.width, b.height):
        raise ValueError("images must share a size")
    left, right = _srgb8(a), _srgb8(b)
    pixels = a.width * a.height
    differing = 0
    differing_gt1 = 0
    total_square = 0.0
    interior_square = 0.0
    interior_count = 0
    interior_max = 0.0
    edge_pixels = 0
    max_delta = max(abs(x - y) for x, y in zip(a.data, b.data)) if a.data else 0.0
    for index in range(pixels):
        base = index * 3
        off = max(abs(left[base + c] - right[base + c]) for c in range(3))
        if off:
            differing += 1
        if off > 1:
            differing_gt1 += 1
        for c in range(3):
            delta = left[base + c] - right[base + c]
            total_square += delta * delta
        is_edge = edges is not None and edges[index]
        if is_edge:
            edge_pixels += 1
            continue
        interior_count += 1
        interior_max = max(interior_max, off / 255.0)
        for c in range(3):
            delta = left[base + c] - right[base + c]
            interior_square += delta * delta
    rmse = math.sqrt(total_square / (pixels * 3))
    interior_rmse = math.sqrt(interior_square / max(interior_count * 3, 1))
    return Comparison(
        width=a.width,
        height=a.height,
        max_delta=max_delta,
        rmse=rmse,
        differing=differing,
        differing_gt1=differing_gt1,
        edge_pixels=edge_pixels,
        interior_pixels=interior_count,
        interior_rmse=interior_rmse,
        interior_max=interior_max,
    )


def heatmap(a: Image, b: Image, threshold: int = 1) -> Image:
    """Where they differ, in red, over a dimmed copy of ``a``.

    Blue marks a difference of exactly one 8-bit step (rounding), red marks
    anything larger (a disagreement worth explaining).
    """
    left, right = _srgb8(a), _srgb8(b)
    out = Image(a.width, a.height)
    for index in range(a.width * a.height):
        base = index * 3
        off = max(abs(left[base + c] - right[base + c]) for c in range(3))
        grey = (left[base] + left[base + 1] + left[base + 2]) / (3.0 * 255.0)
        if off <= threshold:
            colour = Vec3(grey * 0.25, grey * 0.25, grey * 0.25)
        elif off == 1:
            colour = Vec3(0.05, 0.15, 0.45)
        else:
            colour = Vec3(0.6 + 0.4 * min(off / 32.0, 1.0), 0.05, 0.05)
        out.data[base], out.data[base + 1], out.data[base + 2] = colour.x, colour.y, colour.z
    return out


def fit_slope(samples: Sequence[Tuple[float, float]]) -> float:
    """Least-squares slope of ``log(y)`` against ``log(x)``.

    Used for the convergence experiment: error should fall as ``N ** -0.5``
    for edge pixels, and the exponent is measured rather than assumed.
    """
    points = [(math.log(x), math.log(y)) for x, y in samples if x > 0 and y > 0]
    if len(points) < 2:
        raise ValueError("need at least two positive samples")
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    numerator = sum((p[0] - mean_x) * (p[1] - mean_y) for p in points)
    denominator = sum((p[0] - mean_x) ** 2 for p in points)
    if denominator == 0.0:
        raise ValueError("all samples share the same x")
    return numerator / denominator


def _clip_to_half_plane(polygon: List[Tuple[float, float]],
                        ax: float, ay: float, bx: float, by: float) -> List[Tuple[float, float]]:
    """Keep the part of a convex polygon on the left of the directed line a->b."""
    if not polygon:
        return []
    out: List[Tuple[float, float]] = []
    count = len(polygon)
    for i in range(count):
        px, py = polygon[i]
        qx, qy = polygon[(i + 1) % count]
        side_p = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        side_q = (bx - ax) * (qy - ay) - (by - ay) * (qx - ax)
        if side_p >= 0.0:
            out.append((px, py))
        if (side_p > 0.0 and side_q < 0.0) or (side_p < 0.0 and side_q > 0.0):
            t = side_p / (side_p - side_q)
            out.append((px + (qx - px) * t, py + (qy - py) * t))
    return out


def _area(polygon: Sequence[Tuple[float, float]]) -> float:
    if len(polygon) < 3:
        return 0.0
    total = 0.0
    for i, (px, py) in enumerate(polygon):
        qx, qy = polygon[(i + 1) % len(polygon)]
        total += px * qy - qx * py
    return abs(total) * 0.5


def coverage(polygon: Sequence[Tuple[float, float]], width: int, height: int) -> List[float]:
    """The exact area of a convex polygon inside each pixel, in ``[0, 1]``.

    This is the ground truth the antialiasing demo measures against: for a
    scene with no lighting, the correct colour of a pixel *is* the fraction of
    its area that the polygon covers, and that fraction can be computed by
    clipping the unit square against the polygon's edges -- no sampling, no
    approximation, and no second renderer to agree with.

    ``polygon`` is in pixel coordinates, the same space ``raster.project``
    produces and the one the sample grid addresses.
    """
    truth = [0.0] * (width * height)
    if len(polygon) < 3:
        return truth
    points = [(float(x), float(y)) for x, y in polygon]
    # Normalise the winding so that "inside" is always the left-hand side.
    signed = 0.0
    for i, (px, py) in enumerate(points):
        qx, qy = points[(i + 1) % len(points)]
        signed += px * qy - qx * py
    if signed < 0.0:
        points.reverse()
    low_x = max(0, int(math.floor(min(p[0] for p in points))))
    high_x = min(width - 1, int(math.ceil(max(p[0] for p in points))))
    low_y = max(0, int(math.floor(min(p[1] for p in points))))
    high_y = min(height - 1, int(math.ceil(max(p[1] for p in points))))
    for py in range(low_y, high_y + 1):
        for px in range(low_x, high_x + 1):
            square = [(px, py), (px + 1, py), (px + 1, py + 1), (px, py + 1)]
            for i in range(len(points)):
                ax, ay = points[i]
                bx, by = points[(i + 1) % len(points)]
                square = _clip_to_half_plane(square, ax, ay, bx, by)
                if not square:
                    break
            truth[py * width + px] = _area(square)
    return truth
