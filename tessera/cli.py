"""The command line: render, compare, converge, bench, preview, demo."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Optional, Sequence

from . import __version__, compare as cmp, demos, image as img, raster, scene as scn, text, trace
from .image import Image

EXIT_OK = 0
EXIT_BROKEN = 1
EXIT_USAGE = 2

DEFAULT_SIZES = (1, 4, 9, 16)


def _time(function, *args, **kwargs):
    started = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - started


def _load(name: str):
    try:
        return scn.make(name)
    except KeyError as problem:
        raise ValueError(str(problem).strip("\"'"))


def _slope(samples):
    """Fit the convergence exponent, or ``None`` when there is nothing to fit.

    A scene can converge to exactly zero error at every sample count -- every
    interior pixel then agrees bit for bit and ``log(0)`` has no answer. That
    is the best possible outcome, not a failure, so it is reported as "no
    measurable error" instead of an argument error.
    """
    try:
        return cmp.fit_slope(samples)
    except ValueError:
        return None


def _format_slope(slope) -> str:
    return "not measurable" if slope is None else f"{slope:+.3f}"


def _save(image: Image, path: str) -> str:
    folder = os.path.dirname(os.path.abspath(path))
    if folder and not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    image.save(path)
    return path


def rate(count: float, what: str = "sample") -> str:
    """Per-second figures that stay readable below a million."""
    if count >= 1e6:
        return f"{count / 1e6:.2f} M{what}/s"
    if count >= 1e3:
        return f"{count / 1e3:.1f} k{what}/s"
    return f"{count:.0f} {what}/s"


def _size(args) -> tuple:
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be positive")
    return args.width, args.height


# -- commands ------------------------------------------------------------
def cmd_render(args) -> int:
    scene = _load(args.scene)
    width, height = _size(args)
    picture, seconds = _time(raster.render, scene, width, height, args.spp)
    path = _save(picture, args.out or f"out/{args.scene}.png")
    summary = {
        "scene": args.scene,
        "width": width,
        "height": height,
        "spp": args.spp,
        "triangles": len(scene.triangles),
        "seconds": seconds,
        "megapixels_per_second": (width * height / seconds / 1e6) if seconds else 0.0,
        "file": path,
        "mean": [picture.mean().x, picture.mean().y, picture.mean().z],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
        return EXIT_OK
    print(f"{args.scene}: {width}x{height}, {args.spp} samples, "
          f"{text.plural(len(scene.triangles), 'triangle')}")
    print(text.pairs([
        ("wrote", path),
        ("time", f"{seconds:.2f} s"),
        ("throughput", rate(width * height * args.spp / seconds)),
        ("mean", f"{picture.mean().x:.3f} {picture.mean().y:.3f} {picture.mean().z:.3f}"),
    ]))
    return EXIT_OK


def cmd_trace(args) -> int:
    scene = _load(args.scene)
    width, height = _size(args)
    picture, seconds = _time(trace.render, scene, width, height, args.spp,
                             None, args.shadows)
    path = _save(picture, args.out or f"out/{args.scene}-trace.png")
    summary = {
        "scene": args.scene,
        "width": width,
        "height": height,
        "spp": args.spp,
        "shadows": args.shadows,
        "triangles": len(scene.triangles),
        "seconds": seconds,
        "rays_per_second": (width * height * args.spp / seconds) if seconds else 0.0,
        "file": path,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
        return EXIT_OK
    print(f"{args.scene} by ray casting: {width}x{height}, {args.spp} samples"
          + (", shadows" if args.shadows else ""))
    print(text.pairs([
        ("wrote", path),
        ("time", f"{seconds:.2f} s"),
        ("rays", rate(width * height * args.spp / seconds, "ray")),
    ]))
    return EXIT_OK


def cmd_compare(args) -> int:
    scene = _load(args.scene)
    width, height = _size(args)
    fast, raster_seconds = _time(raster.render, scene, width, height, args.spp)
    slow, trace_seconds = _time(trace.render, scene, width, height, args.spp)
    if args.edges:
        depth = trace.depth(scene, width, height)
        mask = cmp.edge_mask(depth, width, height, trace.identity(scene, width, height))
    else:
        mask = None
    result = cmp.compare(fast, slow, mask)
    passed = result.differing_gt1 == 0
    if args.json:
        payload = result.as_dict()
        payload["scene"] = args.scene
        payload["raster_seconds"] = raster_seconds
        payload["trace_seconds"] = trace_seconds
        print(json.dumps(payload, indent=2))
        return EXIT_OK if passed else EXIT_BROKEN
    print(f"{args.scene}: {width}x{height}, {args.spp} samples per pixel, "
          f"{text.plural(len(scene.triangles), 'triangle')}")
    rows = [
        ("pixels", f"{result.pixels:,}"),
        ("max channel delta", f"{result.max_delta:.3g}"),
        ("pixels differing at all", f"{result.differing:,}"),
        ("  ...by more than one step", f"{result.differing_gt1:,}"),
        ("edge pixels", f"{result.edge_pixels:,}" if mask else "not computed"),
        ("interior pixels", f"{result.interior_pixels:,}"),
        ("interior RMSE", f"{result.interior_rmse:.3f} / 255"),
        ("raster time", f"{raster_seconds:.2f} s"),
        ("trace time", f"{trace_seconds:.2f} s"),
    ]
    print(text.pairs(rows))
    if passed:
        print("verdict: the two renderers agree everywhere they are allowed to")
        return EXIT_OK
    print(f"verdict: {result.differing_gt1} pixels disagree away from edges")
    return EXIT_BROKEN


def cmd_converge(args) -> int:
    scene = _load(args.scene)
    width, height = _size(args)
    sizes: List[int] = list(args.spp)
    for value in sizes:
        if value < 1:
            raise ValueError("sample counts start at one")
    if len(sizes) < 2:
        raise ValueError("a slope needs at least two sample counts")
    reference, reference_seconds = _time(trace.render, scene, width, height, args.reference)
    rows = []
    raster_samples = []
    trace_samples = []
    for spp in sizes:
        fast = raster.render(scene, width, height, spp)
        slow = trace.render(scene, width, height, spp)
        depth = trace.depth(scene, width, height)
        mask = cmp.edge_mask(depth, width, height)
        fast_result = cmp.compare(fast, reference, mask)
        slow_result = cmp.compare(slow, reference, mask)
        agreement = cmp.compare(fast, slow, mask)
        rows.append({
            "spp": spp,
            "raster_rmse": fast_result.rmse,
            "trace_rmse": slow_result.rmse,
            "agreement": agreement.differing_gt1,
        })
        raster_samples.append((float(spp), fast_result.rmse))
        trace_samples.append((float(spp), slow_result.rmse))
    raster_slope = _slope(raster_samples)
    trace_slope = _slope(trace_samples)
    if args.json:
        print(json.dumps({
            "scene": args.scene,
            "width": width,
            "height": height,
            "reference_spp": args.reference,
            "reference_seconds": reference_seconds,
            "rows": rows,
            "raster_slope": raster_slope,
            "trace_slope": trace_slope,
        }, indent=2))
        return EXIT_OK
    print(f"{args.scene}: {width}x{height}, reference is the tracer at "
          f"{args.reference} samples ({reference_seconds:.1f} s)")
    print()
    print(text.table(
        ["spp", "raster RMSE", "trace RMSE", "disagreements"],
        [[str(row["spp"]), f"{row['raster_rmse']:.3f}", f"{row['trace_rmse']:.3f}",
          str(row["agreement"])] for row in rows],
        ["right", "right", "right", "right"],
    ))
    print()
    if raster_slope is None and trace_slope is None:
        print("slope of log(RMSE) against log(samples): not measurable -- "
              "every interior pixel already matches the reference exactly")
    else:
        print(f"slope of log(RMSE) against log(samples): "
              f"raster {_format_slope(raster_slope)}, "
              f"trace {_format_slope(trace_slope)}")
    return EXIT_OK


def cmd_bench(args) -> int:
    scene = _load(args.scene)
    width, height = _size(args)
    stats = {}
    fast, raster_seconds = _time(raster.render, scene, width, height, args.spp, stats)
    slow, trace_seconds = _time(trace.render, scene, width, height, args.spp)
    depth = trace.depth(scene, width, height)
    mask = cmp.edge_mask(depth, width, height, trace.identity(scene, width, height))
    result = cmp.compare(fast, slow, mask)
    bvh = scene.bvh
    payload = {
        "scene": args.scene,
        "width": width,
        "height": height,
        "triangles": len(scene.triangles),
        "raster_seconds": raster_seconds,
        "trace_seconds": trace_seconds,
        "megapixels_per_second": width * height / raster_seconds / 1e6,
        "rays_per_second": width * height * args.spp / trace_seconds,
        "ratio": trace_seconds / raster_seconds,
        "bvh_nodes": bvh.stats["nodes"] if bvh else 0,
        "bvh_depth": bvh.stats["depth"] if bvh else 0,
        "bvh_tests_per_ray": (bvh.stats["tests"] / (width * height * args.spp)) if bvh else 0.0,
        "disagreements": result.differing_gt1,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return EXIT_OK
    print(f"{args.scene}: {width}x{height}, {text.plural(len(scene.triangles), 'triangle')}, "
          f"{payload['bvh_nodes']} bvh nodes, depth {payload['bvh_depth']}")
    print(text.pairs([
        ("raster", f"{raster_seconds:.2f} s   {rate(width * height / raster_seconds, 'pixel')}"),
        ("trace", f"{trace_seconds:.2f} s   {rate(payload['rays_per_second'], 'ray')}"),
        ("ratio", f"{payload['ratio']:.1f}x slower to trace"),
        ("box tests / ray", f"{payload['bvh_tests_per_ray']:.1f}"),
        ("disagreements", f"{result.differing_gt1}"),
    ]))
    return EXIT_OK


def cmd_preview(args) -> int:
    scene = _load(args.scene)
    picture = raster.render(scene, args.width, args.height, args.spp)
    print(text.preview(picture, args.columns, args.rows))
    return EXIT_OK


def cmd_scenes(args) -> int:
    rows = []
    for name in sorted(scn.SCENES):
        scene = scn.make(name)
        bounds = scene.bounds()
        rows.append([
            name,
            f"{len(scene.triangles):,}",
            f"{bounds.extent.x:.1f}x{bounds.extent.y:.1f}x{bounds.extent.z:.1f}",
            ", ".join(sorted({mesh.material for mesh in scene.meshes})),
        ])
    if args.json:
        print(json.dumps([{"scene": row[0], "triangles": row[1]} for row in rows], indent=2))
        return EXIT_OK
    print(text.table(["scene", "triangles", "extent", "materials"], rows,
                     ["left", "right", "right", "left"]))
    return EXIT_OK


def cmd_demo(args) -> int:
    available = demos.names()
    if args.name and args.name not in available:
        raise ValueError(f"unknown demo {args.name!r}; try one of {', '.join(available)}")
    selected = [args.name] if args.name else available
    for name in selected:
        demo = demos.build(name)
        if not args.json:
            print(demo.title)
            print("=" * len(demo.title))
            print()
            print(demo.body)
            print()
        else:
            print(json.dumps({"demo": name, "title": demo.title, "claims": demo.claims}))
    return EXIT_OK


# -- plumbing ------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tessera",
        description="Two renderers, one scene: a rasteriser checked against ray casting.",
    )
    parser.add_argument("--version", action="version", version=f"tessera {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    def add_render_options(sub, spp: int = 1) -> None:
        sub.add_argument("--width", type=int, default=480)
        sub.add_argument("--height", type=int, default=360)
        sub.add_argument("--spp", type=int, default=spp, help="samples per pixel")
        sub.add_argument("--json", action="store_true")

    render = subparsers.add_parser("render", help="rasterise a scene to a PNG")
    render.add_argument("scene", nargs="?", default="spheres")
    render.add_argument("-o", "--out")
    add_render_options(render)
    render.set_defaults(func=cmd_render, spp=4)

    tracer = subparsers.add_parser("trace", help="ray cast a scene to a PNG")
    tracer.add_argument("scene", nargs="?", default="spheres")
    tracer.add_argument("-o", "--out")
    tracer.add_argument("--shadows", action="store_true",
                        help="add shadow rays; the rasteriser cannot match this")
    add_render_options(tracer)
    tracer.set_defaults(func=cmd_trace)

    comp = subparsers.add_parser("compare", help="render both ways and diff the pixels")
    comp.add_argument("scene", nargs="?", default="spheres")
    add_render_options(comp)
    comp.add_argument("--edges", action="store_true", default=True,
                      help="exclude silhouettes from the verdict (default)")
    comp.add_argument("--no-edges", dest="edges", action="store_false")
    comp.set_defaults(func=cmd_compare)

    converge = subparsers.add_parser("converge", help="error against samples per pixel")
    converge.add_argument("scene", nargs="?", default="room")
    converge.add_argument("--width", type=int, default=96)
    converge.add_argument("--height", type=int, default=72)
    converge.add_argument("--reference", type=int, default=36)
    converge.add_argument("--spp", type=int, nargs="+", default=list(DEFAULT_SIZES))
    converge.add_argument("--json", action="store_true")
    converge.set_defaults(func=cmd_converge)

    bench = subparsers.add_parser("bench", help="timings for both renderers")
    bench.add_argument("scene", nargs="?", default="grid")
    add_render_options(bench)
    bench.set_defaults(func=cmd_bench)

    preview = subparsers.add_parser("preview", help="a scene as text")
    preview.add_argument("scene", nargs="?", default="spheres")
    preview.add_argument("--width", type=int, default=240)
    preview.add_argument("--height", type=int, default=180)
    preview.add_argument("--columns", type=int, default=64)
    preview.add_argument("--rows", type=int, default=24)
    preview.add_argument("--spp", type=int, default=1)
    preview.set_defaults(func=cmd_preview)

    scenes = subparsers.add_parser("scenes", help="what is in the box")
    scenes.add_argument("--json", action="store_true")
    scenes.set_defaults(func=cmd_scenes)

    demo = subparsers.add_parser("demo", help="self-checking demonstrations")
    demo.add_argument("name", nargs="?")
    demo.add_argument("--json", action="store_true")
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_OK
    try:
        return args.func(args)
    except (ValueError, KeyError) as problem:
        print(f"error: {problem}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
