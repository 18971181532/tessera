# tessera

[![tests](https://github.com/18971181532/tessera/actions/workflows/tests.yml/badge.svg)](https://github.com/18971181532/tessera/actions/workflows/tests.yml)

**Two renderers, one scene.** A scanline rasteriser and a ray caster, written
from scratch in pure Python, sharing the same geometry, the same camera, the
same shading function and the same sample grid — so that every pixel they
produce can be compared, and the comparison means something.

![The hero scene, rasterised](docs/hero.png)

The point is not that this program draws a sphere. The point is that a
renderer's correctness should not rest on whether the sphere *looks* right.
The rasteriser decides what a pixel sees with edge functions and a depth
buffer; the ray caster decides with triangle intersection and a BVH. Two
independent answers to the same question, cross-checked 10,800 pixels at a
time, to the last bit of a float:

```
$ python run.py compare spheres --width 120 --height 90
spheres: 120x90, 1 samples per pixel, 6,318 triangles
pixels                      10,800
max channel delta           1.17e-14
pixels differing at all     0
  ...by more than one step  0
edge pixels                 905
interior pixels             9,895
interior RMSE               0.000 / 255
raster time                 0.18 s
trace time                  0.42 s
verdict: the two renderers agree everywhere they are allowed to
```

Zero differing pixels, no tolerance, on every scene in the box:

| scene | triangles | edge px | interior px | max channel delta | pixels differing |
|---|---:|---:|---:|---:|---:|
| `closeup` | 14 | 0 | 10,800 | 2.78e-17 | 0 |
| `cover` | 3 | 446 | 10,354 | 0 | 0 |
| `room` | 2,072 | 312 | 10,488 | 1.15e-14 | 0 |
| `studio` | 4,930 | 576 | 10,224 | 7.99e-15 | 0 |
| `spheres` | 6,318 | 905 | 9,895 | 1.17e-14 | 0 |
| `grid` | 10,978 | 2,434 | 8,366 | 2.43e-14 | 0 |

All six at 120×90, one sample per pixel, `--edges` on. The interior RMSE is
0.000/255 in every row.

---

## What the two paths share, and where they part

Sharing everything would prove nothing — one implementation written twice.
Sharing nothing would produce differences that say nothing about either. The
split is drawn at the one question the whole project is about: **what does
this pixel see?**

| stage | rasteriser (`raster.py`) | ray caster (`trace.py`) |
|---|---|---|
| geometry | shared `geom.Triangle` | shared `geom.Triangle` |
| camera | `view_projection_for()` → matrix | `pixel_ray()` → origin + direction |
| near plane | Sutherland–Hodgman clip on `w >= near` | not needed: a ray starts at the eye |
| what a pixel sees | edge functions over projected triangles | Möller–Trumbore over a BVH |
| visibility | z-buffer of `1/w`, strict `>` | nearest `t` along the ray |
| attributes | perspective-correct barycentrics | exact barycentrics of the hit |
| shading | shared `shade.shade()` | shared `shade.shade()` |
| antialiasing | shared `sample_offsets(spp)` | shared `sample_offsets(spp)` |
| output | shared `Image` → shared `png.py` | shared `Image` → shared `png.py` |

The shading function is shared on purpose. If each path had its own idea of
what a surface looks like, a pixel comparison would only prove that a shading
bug is present in both. `shade()` takes a point, a normal, a texture
coordinate and a view direction, and that is the entire contract.

The sample grid is shared for the same reason: at 4 samples per pixel both
renderers average the *same four points*, so "supersampling" means the same
thing on both sides rather than "similarly many rays".

![The two pipelines, and where they share code](docs/architecture.svg)

## The one place they are allowed to disagree

A sample either lands inside a triangle or it does not, and the two sides ask
that question with different arithmetic. Pixels on a silhouette can therefore
legitimately differ. Everything else cannot.

So the comparison needs a mask, and the mask has to be built without asking
either renderer what it thinks is an edge — it comes from the ray caster's
depth and object identity, marking any pixel whose four neighbours see a
different mesh or a depth that jumps. On the hero scene at 96×72 that flags
726 of 6,912 pixels (10.5%); on `room` it flags 312; on `closeup`, where the
camera is buried in a flat wall, it flags none.

The mask is not a place to hide differences. It only excuses a pixel after the
comparison has already reported how many pixels disagree at all, and on all six
scenes that number is zero — edge pixels included. The mask exists to make the
claim falsifiable, not to make it true.

## Seven demos that check themselves

`python run_demos.py` runs seven demonstrations; each one asserts its claim
before printing it, and the script exits non-zero if any claim stops being
true. The numbers below are its output, not a wish list.

**Agreement.** `closeup` at 96×72, one sample per pixel: max channel delta
2.78e-17, 0 pixels differing out of 6,912.

**Edge mask.** `spheres`: 726 edge pixels (10.5%), 6,186 interior, interior
RMSE 0.000/255, 0 disagreements by more than one step — even on the edges.

**The clipper is load-bearing.** The camera sits inside a closed box, so
nearly every wall crosses the plane through the eye. With the clipper,
max delta against the tracer is 7.66e-15; without it, 5.78e-01 — 1,850 of
6,912 pixels change when the clipper is removed. A vertex behind the camera
divides by a negative `w` and lands on the far side of the frame, and the
triangle smears across it. The tracer has no clipper at all, which is what
makes it a fair judge of this stage.

**The z-buffer keeps the near surface.** A small red cube one unit in front of
a larger green one: the centre pixel is red (`0.351 0.105 0.092`) and agrees
with the tracer to 0 disagreements. Depth is stored as `1/w`, the only
quantity that is linear in screen space.

**Antialiasing against an exact answer.** The one scene whose correct image
needs no renderer: a black triangle in front of a white wall, no lights. A
pixel's true colour is the fraction of its area the triangle covers, which is
a clipping problem with a closed-form answer (`compare.coverage`).

```
   spp   raster      trace
     1    0.074810    0.074810
     4    0.023769    0.023769
     9    0.011936    0.011936
    16    0.007121    0.007121
    25    0.004668    0.004668

  98 of 1,024 pixels are partly covered
  slope of log(error) vs log(samples): -0.858 (raster), -0.858 (trace)
```

The columns are identical because the images are identical **bit for bit**:
1,024 pixels at 25 samples is 25,600 decisions about which side of one line a
point falls on, and the edge function and the ray intersection make the same
decision every time. The measured exponent is −0.858, steeper than the −0.5 a
random sample would get, because a k×k grid is not a random sample: for a fixed
edge the error is a deterministic function of how the line cuts the grid.

**Error falls, and both fall alike.** On `studio` at 24×18 against a 16-sample
reference, both renderers drop from 14.267 to 2.644 (units of 255) between 1
and 9 samples, and both fit −0.757. Identical exponents: they are one
estimator, written twice.

**PNG out, PNG back in.** A 32×24 render encodes to 107 bytes, decodes to the
same pixels, and re-encodes to the same bytes. The encoder writes filter 0; the
decoder implements all five filters, because a decoder that only understands
its own output proves nothing.

## Install and run

No dependencies. Python 3.10 or newer; nothing else.

```bash
git clone https://github.com/18971181532/tessera.git
cd tessera
python run.py demo agree          # no install step needed
```

Or install the command:

```bash
python -m pip install .
tessera compare spheres --width 160 --height 120
```

### Commands

| command | what it does |
|---|---|
| `render <scene>` | rasterise to a PNG |
| `trace <scene>` | ray cast to a PNG |
| `compare <scene>` | render both ways and diff the pixels; exit 1 if they disagree |
| `converge <scene>` | error against samples per pixel, and the fitted exponent |
| `bench <scene>` | timings for both, and the BVH statistics |
| `preview <scene>` | the scene as ASCII, for a terminal with no image viewer |
| `scenes` | what is in the box, with triangle counts |
| `demo [name]` | the seven self-checking demonstrations |

Common flags: `--width`, `--height`, `--spp` (must be a square grid: 1, 4, 9,
16, 25), `-o` for output paths, `--json` for machine-readable output,
`--no-edges` to compare without the edge mask, `--shadows` for shadow rays in
the tracer only.

Exit codes: `0` success, `1` the two renderers disagree, `2` bad usage. That
makes `compare` usable as a test in a pipeline.

### Text preview

For a machine with no image viewer, `preview` renders to characters. Here are
the first seven of its sixteen rows, at 56 columns:

```
$ python run.py preview spheres --columns 56 --rows 16
--------------------------------------------------------
-------------------==++++++==---------------------------
================+**###########*+========================
==============+**#######%%%######*======================
==============***######%%%%#######*=+++++++++===========
***###****++=++*****############***********###*++=======
#********++===+++*****************+======+++*******+++++
```

## Use it as a library

Everything the CLI does is a few function calls. `examples/helix.py` (66 lines)
builds a scene by hand — 26 cubes spiralling upwards, no shipped scene
involved — renders it both ways and diffs the result:

```python
from tessera import compare, geom, png, raster, scene, trace, vec

world = scene.Scene(
    camera=scene.Camera(eye=vec.Vec3(4.6, 4.4, 6.0), target=vec.Vec3(0.0, 3.0, 0.0), fov_y=40.0),
    ambient=0.10,
)
world.meshes = [geom.plane(y=0.0, size=16.0, tiles=8.0)] + helix()
world.build()

fast = raster.render(world, 192, 144, spp=4)
slow = trace.render(world, 192, 144, spp=4)
edges = compare.edge_mask(trace.depth(world, 192, 144), 192, 144,
                          trace.identity(world, 192, 144))
verdict = compare.compare(fast, slow, edges)
```

```
$ python examples/helix.py
314 triangles, 192x144, 4 samples per pixel
  max channel delta   3.33e-16
  pixels differing    0 of 27,648
  edge pixels         1,986
  interior pixels     25,662
  interior RMSE       0.000 / 255
```

It writes `out/helix-raster.png`, `out/helix-trace.png` and
`out/helix-diff.png` — the third being a heatmap that comes out uniformly grey,
which is the point.

## Bugs this project found

These are the reasons to write the second implementation. Every one of them
produced a picture that looked fine.

**Every cube face and every torus triangle was wound backwards.** `cube()`
built its faces clockwise seen from outside, so the geometric normal pointed
inwards. The shading code flips normals towards the viewer, so the image was
unchanged — but back-face culling would have deleted the whole model, and the
comparison against the tracer was the only thing that noticed. Fixed by
reversing the corner lists and swapping the torus triangles.

**A pixel on a shared edge could fall through the mesh.** A sample landing
exactly on the diagonal that splits a cube face computes a barycentric of
`+1e-17` for one triangle and `-1e-17` for the other. Testing `w >= 0`
exactly, *both* triangles rejected the sample, and the depth buffer showed the
face *behind*: a one-pixel hole, 0.069 too bright on two pixels of a 48×48
image. The fix is a coverage tolerance of 1e-9 in barycentric units plus a
strict `>` depth test, so both triangles claim the sample and exactly one
shades it. The regression test is `test_no_pixel_falls_through_a_shared_edge`.

**The sky gradient was upside down.** `sky_top + (bottom - top) * t` with
`t = 0` at the top row gives the bottom colour at the top of the frame. Both
renderers call the same `sky()`, so the comparison could never have found it;
looking at the picture did.

**Half the frame was once "edge".** The first edge mask marked any pixel whose
neighbour's depth differed at all, which on a scene of tilted floor tiles
flagged 66.9% of the image and excused almost everything. Marking by *object
identity*, with a deliberately loose in-object depth threshold, brings it to
10.5% on `spheres`, 3.6% on `room` and 0% on `closeup`.

**The perspective-correct interpolation test was measuring the wrong thing.**
A checkerboard floor disagreed with the tracer on 29 pixels. That looked like
an interpolation bug; the actual cause is that a checker cell boundary can fall
between the two sample points, so the two renderers are asked different
questions. Making the interpolation deliberately screen-linear instead of
perspective-correct raised the count from 29 to 889 — which is the evidence
that the interpolation itself was right.

**A convergence demo that divided by zero.** `closeup` is flat enough that one
sample per pixel already matches a nine-sample reference exactly, so every
error was 0.0 and `log(0)` has no slope. The command reported a usage error for
what is the best possible outcome; it now says "not measurable".

## Performance

Pure Python, one thread, no numpy. The point is comparability, not speed, but
the numbers are real:

```
$ python run.py bench grid --width 160 --height 120
grid: 160x120, 10,978 triangles, 8191 bvh nodes, depth 13
raster           0.37 s   51.4 kpixel/s
trace            0.98 s   19.5 kray/s
ratio            2.6x slower to trace
box tests / ray  214.5
```

The 640×480 image at the top of this file is 4 samples per pixel, 6,318
triangles: 43.74 s, 28.1 ksample/s through the rasteriser.

The ray caster's hot spot is the BVH traversal — 214.5 box tests per ray on
`grid`. The AABB test is three scalar slab comparisons with no temporary
objects, and a ray parallel to an axis is treated as an infinite slab rather
than being multiplied by infinity, which in Python would produce a NaN.

The ratio is not a constant. The same scene at 320×240 takes 1.15 s to
rasterise and 11.48 s to trace — 9.9× — because the tracer's throughput per ray
falls from 19.5 to 6.7 kray/s between 76,800 pixels and 19,200, while the
rasteriser's per-pixel rate *improves* (51.4 → 66.6 kpixel/s). I have not
isolated the cause; both numbers reproduce. Reporting the 2.6× without that
sentence would have been cherry-picking.

## Limits and non-goals

* **No shadows in the rasteriser.** A depth-buffer renderer without shadow maps
  cannot reproduce shadow rays, so the shared shading model has no distance
  falloff and no shadows by default. `trace --shadows` exists, and is
  deliberately outside the comparison.
* **No textures.** Two procedural patterns (checker, stripes) and a flat
  albedo. No image sampling, no mipmaps, so no minification aliasing to get
  right.
* **No back-face culling.** The tracer accepts both sides of a triangle and
  flips the normal towards the ray; the rasteriser must do the same or the two
  disagree wherever a surface is seen from behind.
* **No acceleration for the rasteriser.** It projects every triangle every
  frame. A real rasteriser would bin triangles into tiles; that would be a
  second thing to get wrong before the first thing is verified.
* **Linear light, sRGB at the edge.** Shading happens in linear RGB, and
  conversion happens once, when a PNG is written.
* **One sample of geometry, one material model.** Blinn–Phong with three
  directional lights. This is a testbed for the *pipeline*, not a renderer to
  ship a game with.
* **Speed.** Roughly 19,000 rays per second. The tracer is 2.6× slower than
  the rasteriser on 11,000 triangles, and both are Python.

## Project layout

```
tessera/
  vec.py        285  Vec3, Vec2, Mat4, barycentrics, look_at, perspective
  geom.py       465  Triangle, Mesh, AABB, BVH, and the shape builders
  scene.py      345  Camera, Material, Light, Scene, the six scenes
  shade.py       66  the only place a colour is decided
  raster.py     286  near-plane clip, projection, coverage, z-buffer, shading
  trace.py      112  camera rays, BVH queries, depth and identity passes
  compare.py    261  metrics, edge mask, diff heatmap, exact coverage, slopes
  png.py        153  encoder (filter 0) and decoder (all five filters)
  image.py      166  linear-light framebuffer and sRGB conversion
  text.py       136  tables, ASCII preview, number formatting
  cli.py        410  eight subcommands, JSON output, exit codes
  demos.py      296  the seven self-checking demonstrations
tests/        1,992  286 tests
examples/        66  helix.py
run*.py          47  thin entry points
```

`tessera` is 3,012 lines; the tests are 1,992; `wc -l` over everything gives
5,117.

## Tests

```bash
python run_tests.py          # or: python -m unittest discover
```

286 tests, no dependencies, about 65 seconds (the demos do real rendering).

| file | tests | covers |
|---|---:|---|
| `test_vec.py` | 43 | exact arithmetic, matrix order, `look_at`, `perspective` |
| `test_geom.py` | 41 | intersection identities, winding, AABB slabs, BVH vs brute force |
| `test_scene.py` | 21 | projection and ray agreement, materials, every shipped scene |
| `test_raster.py` | 31 | coverage, depth, orientation, clipping, shared edges |
| `test_trace.py` | 17 | rays, hits, depth, identity, shadows |
| `test_compare.py` | 26 | metrics, edge mask, exact coverage, slope fitting |
| `test_png.py` | 19 | round trip, all five filters, CRC, malformed input |
| `test_image.py` | 24 | accumulation, sRGB, clamping, resampling |
| `test_text.py` | 33 | tables, alignment, pluralisation, preview |
| `test_cli.py` | 22 | every subcommand, JSON, exit codes |
| `test_demos.py` | 9 | each demo holds its claim; the exact-answer scene |

The strongest single test is `test_projection_and_rays_agree` in
`test_scene.py`: it takes a point, projects it through the camera matrix to a
pixel, generates that pixel's ray, and checks the point lies on it to within
1e-6. If that stops being true, every comparison in this README is
meaningless.

## References

* Foley, van Dam, Feiner, Hughes — *Computer Graphics: Principles and Practice*.
* Akenine-Möller, Haines, Hoffman — *Real-Time Rendering*, 4th ed. (§23 for the
  rasterisation pipeline, §16 for acceleration structures.)
* Shirley — *Ray Tracing in One Weekend* (the `ray_triangle` parameterisation
  follows the same convention).
* Pineda, J. — *A Parallel Algorithm for Polygon Rasterization*, SIGGRAPH 1988.
  (The edge-function formulation used here.)
* Sutherland, I., Hodgman, G. — *Reentrant Polygon Clipping*, CACM 1974.
* Möller, T., Trumbore, B. — *Fast, Minimum Storage Ray/Triangle
  Intersection*, Journal of Graphics Tools, 1997.
* W3C — *PNG (Portable Network Graphics) Specification*, 2nd ed., and
  *A Standard Default Color Space for the Internet: sRGB*.

## License

MIT. See `LICENSE`.
