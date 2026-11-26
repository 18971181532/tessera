"""Build a scene by hand, render it two ways, and check that they agree.

Nothing here is imported from the shipped scenes: the geometry, the camera and
the materials are made up on the spot, which is the point of the exercise --
the two renderers are a library, not a demo.

    python examples/helix.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tessera import compare, geom, png, raster, scene, trace, vec

OUT = os.path.join(os.path.dirname(__file__), "..", "out")


def helix(steps=26, radius=1.15, rise=0.24, size=0.42):
    """A staircase that spirals upwards, one cube per step."""
    meshes = []
    for i in range(steps):
        angle = i * math.radians(28.0)
        centre = vec.Vec3(radius * math.cos(angle), 0.1 + i * rise, radius * math.sin(angle))
        meshes.append(geom.cube(centre, size).with_material("jade" if i % 2 else "copper"))
    return meshes


def main():
    world = scene.Scene(
        camera=scene.Camera(eye=vec.Vec3(4.6, 4.4, 6.0),
                            target=vec.Vec3(0.0, 3.0, 0.0),
                            fov_y=40.0),
        ambient=0.10,
    )
    world.meshes = [geom.plane(y=0.0, size=16.0, tiles=8.0)] + helix()
    world.build()

    width, height = 192, 144
    fast = raster.render(world, width, height, spp=4)
    slow = trace.render(world, width, height, spp=4)
    edges = compare.edge_mask(trace.depth(world, width, height), width, height,
                              trace.identity(world, width, height))
    verdict = compare.compare(fast, slow, edges)

    os.makedirs(OUT, exist_ok=True)
    for name, image in (("helix-raster.png", fast), ("helix-trace.png", slow),
                        ("helix-diff.png", compare.heatmap(fast, slow))):
        data = png.encode(image.width, image.height, image.srgb8())
        with open(os.path.join(OUT, name), "wb") as handle:
            handle.write(data)

    print(f"{len(world.triangles):,} triangles, {width}x{height}, 4 samples per pixel")
    print(f"  max channel delta   {verdict.max_delta:.2e}")
    print(f"  pixels differing    {verdict.differing:,} of {verdict.pixels:,}")
    print(f"  edge pixels         {verdict.edge_pixels:,}")
    print(f"  interior pixels     {verdict.interior_pixels:,}")
    print(f"  interior RMSE       {verdict.interior_rmse:.3f} / 255")
    print("  wrote out/helix-raster.png, out/helix-trace.png, out/helix-diff.png")
    return 0 if verdict.differing_gt1 == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
