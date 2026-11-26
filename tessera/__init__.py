"""tessera -- two renderers that have to agree.

A small software rasteriser and an independent ray-casting reference, over the
same triangle soup, compared pixel by pixel.
"""

from __future__ import annotations

from . import compare, geom, image, png, raster, scene, shade, text, trace
from .image import Image
from .scene import Camera, Light, Material, Scene

__version__ = "1.0.0"

__all__ = [
    "Camera",
    "Image",
    "Light",
    "Material",
    "Scene",
    "compare",
    "geom",
    "image",
    "png",
    "raster",
    "scene",
    "shade",
    "text",
    "trace",
    "__version__",
]
