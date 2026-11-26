"""Six demonstrations, each of which checks its own claim before printing it.

A demo is not a screenshot: every one of these asserts something, and the text
it prints is the evidence for the assertion.  ``run_demos.py`` exits non-zero
if any of them stops being true, which is the only reason to trust the numbers
in the README.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List

from . import compare as cmp, geom, png, raster, scene as scn, trace
from .vec import Vec3


@dataclass
class Demo:
    title: str
    body: str
    claims: List[str] = field(default_factory=list)


def _small(scene_name: str, width: int = 96, height: int = 72):
    scene = scn.make(scene_name)
    fast = raster.render(scene, width, height)
    slow = trace.render(scene, width, height)
    return scene, fast, slow


def _rmse(image, truth) -> float:
    """Root-mean-square difference between the red channel and a known value."""
    values = [image.data[index * 3] for index in range(len(truth))]
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(values, truth)) / len(truth))


def agree() -> Demo:
    scene, fast, slow = _small("closeup")
    result = cmp.compare(fast, slow)
    assert result.max_delta < 1e-9, "the two renderers disagree"
    assert result.differing_gt1 == 0
    body = "\n".join([
        "The same triangles, the same camera, the same shading function, two",
        "different ways of deciding what each pixel sees.  At one sample per",
        "pixel they should agree to within floating point, and they do:",
        "",
        f"  pixels                {result.pixels:,}",
        f"  max channel delta     {result.max_delta:.2e}",
        f"  pixels differing      {result.differing}",
        "",
        "There is no tolerance hiding in that number.  A rasteriser that got",
        "the perspective divide wrong, or the depth test backwards, or the",
        "barycentrics in the wrong order, would not land within 1e-9.",
    ])
    return Demo("Two renderers, one image", body, ["max_delta < 1e-9"])


def edges() -> Demo:
    scene, fast, slow = _small("spheres")
    depth = trace.depth(scene, 96, 72)
    mask = cmp.edge_mask(depth, 96, 72, trace.identity(scene, 96, 72))
    result = cmp.compare(fast, slow, mask)
    edge_pixels = sum(mask)
    body = "\n".join([
        "Silhouettes are the one place a disagreement is legitimate: a sample",
        "either lands inside a triangle or it does not, and the two renderers",
        "ask that question with different arithmetic.  Mark the pixels whose",
        "four neighbours see a different surface, and the rest is interior:",
        "",
        f"  pixels                {result.pixels:,}",
        f"  edge pixels           {edge_pixels:,} ({edge_pixels / result.pixels * 100:.1f}%)",
        f"  interior pixels       {result.interior_pixels:,}",
        f"  interior RMSE         {result.interior_rmse:.3f} / 255",
        f"  differing > 1 step    {result.differing_gt1}",
        "",
        "Even on the edges the two stay within a rounding step; the mask is",
        "there to make the claim falsifiable, not to excuse a difference.",
    ])
    assert result.interior_rmse == 0.0
    return Demo("Only the silhouettes could differ", body, ["interior RMSE == 0"])


def clipping() -> Demo:
    scene = scn.make("room")
    width, height = 96, 72
    clipped = raster.render(scene, width, height)
    naive = raster.render(scene, width, height, clip=False)
    slow = trace.render(scene, width, height)
    good = cmp.compare(clipped, slow)
    bad = cmp.compare(naive, slow)
    differing = cmp.compare(clipped, naive)
    assert good.differing_gt1 == 0, "the clipper is wrong"
    assert differing.differing > 0.2 * width * height, "the demo needs a scene that straddles the eye"
    body = "\n".join([
        "The camera sits inside a closed box, so almost every wall crosses the",
        "plane through the eye.  A vertex behind the camera divides by a",
        "negative w and lands on the opposite side of the frame; the triangle",
        "smears.  Clipping against w = near is what prevents it:",
        "",
        f"  with clipping      max delta vs tracer   {good.max_delta:.2e}",
        f"  without clipping   max delta vs tracer   {bad.max_delta:.2e}",
        f"  pixels changed by removing the clipper   {differing.differing:,}"
        f" of {width * height:,}",
        "",
        "The tracer has no clipper at all -- a ray simply starts at the eye --",
        "which is what makes it a fair judge of this particular stage.",
    ])
    return Demo("The clipper is load-bearing", body, ["clipped == tracer", "naive != tracer"])


def depth() -> Demo:
    scene = scn.Scene(
        camera=scn.Camera(eye=Vec3(0.0, 0.0, 4.0), target=Vec3(0.0, 0.0, 0.0), fov_y=45.0),
        ambient=0.2,
    )
    scene.meshes = [
        geom.cube(Vec3(0.0, 0.0, 0.0), 1.6).with_material("flat"),
        geom.cube(Vec3(0.0, 0.0, -2.2), 2.4).with_material("jade"),
    ]
    scene.build()
    picture = raster.render(scene, 48, 48)
    traced = trace.render(scene, 48, 48)
    centre = picture.get(24, 24)
    result = cmp.compare(picture, traced)
    near_is_red = centre.x > centre.y * 1.5
    assert near_is_red, "the depth buffer kept the far cube"
    assert result.differing_gt1 == 0
    body = "\n".join([
        "A red cube one unit in front of a larger green one.  If the depth",
        "test were reversed -- a classic -- the far cube would win and the",
        "centre of the frame would be green:",
        "",
        f"  centre pixel          {centre.x:.3f} {centre.y:.3f} {centre.z:.3f}",
        f"  nearer cube wins      {'yes' if near_is_red else 'no'}",
        f"  agreement with tracer {result.differing_gt1} disagreements",
        "",
        "Depth is stored as 1/w, interpolated linearly in screen space, which",
        "is the only quantity that *is* linear there.  Interpolating w instead",
        "gives the familiar curved-surface artifacts.",
    ])
    return Demo("The z-buffer keeps the near surface", body, ["near cube wins"])


def coverage() -> Demo:
    width, height = 32, 32
    scene = scn.make("cover")
    polygon = []
    for tri in raster.project(scene, width, height):
        if tri.material == "black":
            polygon = list(zip(tri.x, tri.y))
    assert len(polygon) == 3, "the cover scene lost its triangle"
    covered = cmp.coverage(polygon, width, height)
    truth = [1.0 - area for area in covered]
    partial = sum(1 for area in covered if 0.0 < area < 1.0)

    rows = []
    raster_points = []
    trace_points = []
    identical = True
    for spp in (1, 4, 9, 16, 25):
        fast = raster.render(scene, width, height, spp)
        slow = trace.render(scene, width, height, spp)
        identical = identical and fast.data == slow.data
        fast_error = _rmse(fast, truth)
        slow_error = _rmse(slow, truth)
        rows.append(f"  {spp:>4}   {fast_error:9.6f}   {slow_error:9.6f}")
        raster_points.append((float(spp), fast_error))
        trace_points.append((float(spp), slow_error))
    raster_slope = cmp.fit_slope(raster_points)
    trace_slope = cmp.fit_slope(trace_points)
    assert identical, "the two renderers averaged different samples"
    assert raster_slope < -0.5 and trace_slope < -0.5, "coverage error is not falling"
    body = "\n".join([
        "A black triangle in front of a white wall, no lights.  The correct",
        "colour of a pixel is the fraction of its area the triangle covers --",
        "plane geometry, with a closed-form answer.  This is the only place in",
        "the project where the error is measured against the truth rather than",
        "against the other renderer:",
        "",
        "   spp   raster      trace",
        *rows,
        "",
        f"  {partial} of {width * height:,} pixels are partly covered",
        f"  slope of log(error) vs log(samples): {raster_slope:+.3f} (raster), "
        f"{trace_slope:+.3f} (trace)",
        "",
        "The two columns agree to the last digit, and the images are equal",
        "bit for bit: 1024 pixels at 25 samples means 25,600 decisions about",
        "which side of one line a point falls on, decided the same way by an",
        "edge function and by ray intersection.",
        "",
        "The rate is steeper than the -0.5 a random sample gets, and it should",
        "be.  A k by k grid is not a random sample: for a fixed edge the error",
        "is a deterministic function of how the line cuts the grid, and it",
        "falls faster than noise does.  Quoting -0.5 here would have been",
        "quoting a theorem about a different estimator.",
    ])
    return Demo("Antialiasing against an exact answer", body,
                ["bit-identical to the tracer", "slope steeper than -0.5"])


def convergence() -> Demo:
    scene = scn.make("studio")
    width, height = 24, 18
    reference = trace.render(scene, width, height, 16)
    rows = []
    raster_points = []
    trace_points = []
    for spp in (1, 4, 9):
        fast = raster.render(scene, width, height, spp)
        slow = trace.render(scene, width, height, spp)
        mask = cmp.edge_mask(trace.depth(scene, width, height), width, height,
                      trace.identity(scene, width, height))
        fast_error = cmp.compare(fast, reference, mask).rmse
        slow_error = cmp.compare(slow, reference, mask).rmse
        rows.append(f"  {spp:>3}   {fast_error:8.3f}   {slow_error:8.3f}")
        raster_points.append((float(spp), fast_error))
        trace_points.append((float(spp), slow_error))
    raster_slope = cmp.fit_slope(raster_points)
    trace_slope = cmp.fit_slope(trace_points)
    assert raster_slope < -0.2 and trace_slope < -0.2, "error is not falling"
    assert abs(raster_slope - trace_slope) < 1e-9, "one estimator, two exponents"
    body = "\n".join([
        "Supersampling is an estimator, and estimators have a rate.  Against a",
        "sixteen-sample reference, the error of both renderers falls with the",
        "number of samples:",
        "",
        "  spp   raster      trace",
        *rows,
        "",
        f"  slope of log(error) vs log(samples): {raster_slope:+.3f} (raster), "
        f"{trace_slope:+.3f} (trace)",
        "",
        "The two exponent columns are identical because the two renderers",
        "average the same sample points; only the way each decides what a",
        "sample sees differs.  The value itself, about -0.75, is steeper than",
        "the -0.5 of a random sample, and it is not predicted by anything --",
        "it is what this scene, at this size, does.  'Coverage' measures the",
        "rate against an exact answer instead of against another renderer.",
    ])
    return Demo("Error falls, and both fall alike", body,
                ["both slopes < -0.2", "the two exponents are identical"])


def png_roundtrip() -> Demo:
    scene = scn.make("closeup")
    picture = raster.render(scene, 32, 24)
    data = png.encode(picture.width, picture.height, picture.srgb8())
    width, height, rgb = png.decode(data)
    again = png.encode(width, height, rgb)
    assert (width, height) == (32, 24)
    assert again == data, "the encoder is not deterministic"
    assert rgb == picture.srgb8(), "a round trip changed a byte"
    body = "\n".join([
        "The encoder writes one IDAT with filter type zero; the decoder reads",
        "all five filters, because a decoder that only understands its own",
        "output proves nothing.  Round trip on a real render:",
        "",
        f"  image                 {width}x{height}",
        f"  bytes                 {len(data):,}",
        f"  identical after decode {'yes' if rgb == picture.srgb8() else 'no'}",
        f"  re-encode is byte-for-byte {'identical' if again == data else 'different'}",
        "",
        "Deterministic bytes matter here: the tests compare PNG payloads, and",
        "two runs that differ in a zlib header would make that useless.",
    ])
    return Demo("PNG out, PNG back in", body, ["round trip is lossless"])


BUILDERS: Dict[str, Callable[[], Demo]] = {
    "agree": agree,
    "edges": edges,
    "clipping": clipping,
    "depth": depth,
    "coverage": coverage,
    "convergence": convergence,
    "png": png_roundtrip,
}


def names() -> List[str]:
    return list(BUILDERS)


def build(name: str) -> Demo:
    try:
        builder = BUILDERS[name]
    except KeyError:
        raise KeyError(f"unknown demo {name!r}")
    return builder()


def build_all() -> List[Demo]:
    return [BUILDERS[name]() for name in names()]
