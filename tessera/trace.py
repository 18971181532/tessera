"""Whitted-style ray casting: per pixel, one ray, one nearest hit.

This is the oracle.  It shares the scene, the camera, the shading function and
the sample grid with the rasteriser, and contributes exactly one thing of its
own: a different way of deciding *which surface a point sees*.  When both
renderers agree to the last bit, that decision is right.  When they disagree,
one of them is wrong, and the diff tells you where to look.

The optional shadow mode is the one thing the rasteriser cannot do, which is
why it is a separate entry point and never part of the comparison.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

from .image import Image
from .raster import sample_offsets
from .scene import Scene
from .shade import shade
from .vec import Vec3

SHADOW_BIAS = 1e-4


def occluded(scene: Scene, point: Vec3, towards: Vec3) -> bool:
    """Is anything between ``point`` and the light?"""
    origin = point + towards * SHADOW_BIAS
    if scene.bvh is None:
        return False
    return scene.bvh.closest_hit(origin, towards, math.inf) is not None


def sample(scene: Scene, x: float, y: float, width: int, height: int,
           shadows: bool = False) -> Vec3:
    """The colour of one ray, in linear light."""
    origin, direction = scene.camera.ray(x, y, width, height)
    hit = scene.intersect(origin, direction)
    if hit is None:
        return scene.sky(math.floor(y), height)
    point, normal, uv, material, _ = hit
    blocker = (lambda towards: occluded(scene, point, towards)) if shadows else None
    return shade(scene, point, normal, uv, material, direction, blocker)


def render(scene: Scene, width: int, height: int, spp: int = 1,
           stats: Optional[Dict[str, float]] = None,
           shadows: bool = False) -> Image:
    offsets = sample_offsets(spp)
    image = Image.blank(width, height)
    camera = scene.camera
    forward, right, up = camera.forward, camera.right, camera.true_up
    half_h = math.tan(math.radians(camera.fov_y) / 2.0)
    half_w = half_h * width / height
    origin = camera.eye
    fx, fy, fz = forward.x, forward.y, forward.z
    rx, ry, rz = right.x, right.y, right.z
    ux, uy, uz = up.x, up.y, up.z
    rays = 0
    hits = 0
    for py in range(height):
        sky = scene.sky(py, height)
        for px in range(width):
            total = Vec3()
            for sx, sy in offsets:
                tx = (2.0 * ((px + sx) / width) - 1.0) * half_w
                ty = (1.0 - 2.0 * ((py + sy) / height)) * half_h
                dx = fx + rx * tx + ux * ty
                dy = fy + ry * tx + uy * ty
                dz = fz + rz * tx + uz * ty
                scale = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
                direction = Vec3(dx * scale, dy * scale, dz * scale)
                hit = scene.intersect(origin, direction)
                rays += 1
                if hit is None:
                    total = total + sky
                    continue
                hits += 1
                point, normal, uv, material, _ = hit
                blocker = (lambda towards, p=point: occluded(scene, p, towards)) \
                    if shadows else None
                total = total + shade(scene, point, normal, uv, material, direction, blocker)
            image.set(px, py, total / len(offsets))
    if stats is not None:
        stats["rays"] = stats.get("rays", 0) + rays
        stats["hits"] = stats.get("hits", 0) + hits
        stats["samples"] = stats.get("samples", 0) + rays
    return image


def identity(scene: Scene, width: int, height: int) -> list:
    """The mesh index each pixel sees, or -1 for the background."""
    out = []
    for py in range(height):
        for px in range(width):
            origin, direction = scene.camera.pixel_ray(px, py, width, height)
            hit = scene.bvh.closest_hit(origin, direction) if scene.bvh else None
            out.append(-1 if hit is None else scene.mesh_of(hit[0]))
    return out


def depth(scene: Scene, width: int, height: int) -> list:
    """Distance to the first hit per pixel, used by the comparison to explain
    a disagreement rather than merely report it."""
    out = []
    for py in range(height):
        for px in range(width):
            origin, direction = scene.camera.pixel_ray(px, py, width, height)
            hit = scene.intersect(origin, direction)
            out.append(math.inf if hit is None else hit[4])
    return out
