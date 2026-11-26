"""One shading model, called from two places.

If the rasteriser and the tracer each had their own idea of what a surface
looks like, comparing them would only prove that a bug in the shading code is
present in both.  So ``shade()`` is the only place a colour is decided: it takes
a point, a normal, a texture coordinate and a view direction, and returns
linear RGB.  Both renderers are responsible for producing those four numbers
correctly and for nothing else.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .vec import Vec2, Vec3

if TYPE_CHECKING:  # pragma: no cover
    from .scene import Material, Scene


def checker(uv: Vec2) -> bool:
    """Which square of the checkerboard this coordinate lands in.

    ``floor`` on both axes, so the pattern is stable across the seam at u=1 --
    a fract() based version draws a one-pixel line of the wrong colour there,
    which is exactly the sort of thing the comparison is meant to catch.
    """
    return (math.floor(uv.x) + math.floor(uv.y)) % 2 == 0


def texture_color(material: "Material", uv: Vec2) -> Vec3:
    if material.texture == "checker":
        return material.albedo if checker(uv) else material.second
    if material.texture == "stripes":
        band = math.floor(uv.y * 8.0) % 2 == 0
        return material.albedo if band else material.second
    return material.albedo


def shade(scene: "Scene", point: Vec3, normal: Vec3, uv: Vec2,
          material: "Material", view: Vec3, occluded=None) -> Vec3:
    """Blinn-Phong, with an ambient term so the shadow side is not black.

    No distance falloff, and shadows only when the caller passes ``occluded``:
    the rasteriser never does, so the default model is one both renderers can
    evaluate from local information, which is what makes a pixel-by-pixel
    comparison possible at all.
    """
    base = texture_color(material, uv)
    colour = base * scene.ambient
    if material.specular > 0.0:
        view_dir = (-view).normalized()
    for light in scene.lights:
        towards = light.towards_light
        if occluded is not None and occluded(towards):
            continue
        lambert = normal.dot(towards)
        if lambert <= 0.0:
            continue
        colour = colour + base.mul(light.color) * (lambert * light.intensity)
        if material.specular > 0.0:
            halfway = (towards + view_dir).normalized()
            gloss = max(0.0, normal.dot(halfway)) ** material.shininess
            colour = colour + base.mul(light.color) * (material.specular * gloss * light.intensity)
    return colour.clamp(0.0, 1.0)
