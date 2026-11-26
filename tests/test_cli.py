"""The command line: every subcommand, JSON, and the exit codes."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from tessera import cli, png


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Basics(unittest.TestCase):
    def test_version_exits_zero(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as raised:
                cli.main(["--version"])
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("tessera 1.0.0", buffer.getvalue())

    def test_no_command_prints_help(self):
        code, out, _ = run()
        self.assertEqual(code, 0)
        self.assertIn("usage", out)

    def test_an_unknown_scene_is_a_usage_error(self):
        code, _, err = run("render", "nope", "--width", "8", "--height", "8")
        self.assertEqual(code, 2)
        self.assertIn("unknown scene", err)

    def test_a_zero_size_is_a_usage_error(self):
        code, _, err = run("render", "closeup", "--width", "0", "--height", "8")
        self.assertEqual(code, 2)
        self.assertIn("positive", err)


class RenderTests(unittest.TestCase):
    def test_render_writes_a_png(self):
        handle, path = tempfile.mkstemp(suffix=".png")
        os.close(handle)
        try:
            code, out, _ = run("render", "closeup", "--width", "24", "--height", "18",
                               "-o", path)
            self.assertEqual(code, 0)
            self.assertIn("wrote", out)
            width, height, _ = png.read(path)
            self.assertEqual((width, height), (24, 18))
        finally:
            os.unlink(path)

    def test_render_json(self):
        handle, path = tempfile.mkstemp(suffix=".png")
        os.close(handle)
        try:
            code, out, _ = run("render", "closeup", "--width", "16", "--height", "12",
                               "--json", "-o", path)
            payload = json.loads(out)
            self.assertEqual(code, 0)
            self.assertEqual(payload["width"], 16)
            self.assertEqual(payload["triangles"], len(payload and cli._load("closeup").triangles))
            self.assertTrue(payload["megapixels_per_second"] > 0)
        finally:
            os.unlink(path)

    def test_trace_writes_a_png(self):
        handle, path = tempfile.mkstemp(suffix=".png")
        os.close(handle)
        try:
            code, _, _ = run("trace", "closeup", "--width", "16", "--height", "12",
                             "-o", path)
            self.assertEqual(code, 0)
            self.assertEqual(png.read(path)[:2], (16, 12))
        finally:
            os.unlink(path)

    def test_trace_shadows_flag(self):
        code, out, _ = run("trace", "closeup", "--width", "16", "--height", "12",
                           "--json", "--shadows", "-o", os.devnull)
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["shadows"])


class CompareTests(unittest.TestCase):
    def test_compare_passes(self):
        code, out, _ = run("compare", "closeup", "--width", "32", "--height", "24")
        self.assertEqual(code, 0)
        self.assertIn("agree", out)
        self.assertIn("interior RMSE", out)

    def test_compare_json(self):
        code, out, _ = run("compare", "closeup", "--width", "24", "--height", "18", "--json")
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(payload["differing_gt1"], 0)
        self.assertTrue(payload["identical"] is False or payload["max_delta"] == 0.0)

    def test_without_the_edge_mask(self):
        code, out, _ = run("compare", "closeup", "--width", "24", "--height", "18",
                           "--no-edges")
        self.assertEqual(code, 0)
        self.assertIn("not computed", out)


class ConvergeTests(unittest.TestCase):
    def test_it_reports_a_negative_slope(self):
        code, out, _ = run("converge", "spheres", "--width", "32", "--height", "24",
                           "--reference", "16", "--spp", "1", "4", "9")
        self.assertEqual(code, 0)
        self.assertIn("slope", out)
        self.assertIn("-", out)

    def test_json_has_rows(self):
        code, out, _ = run("converge", "spheres", "--width", "24", "--height", "18",
                           "--reference", "16", "--spp", "1", "4", "--json")
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(len(payload["rows"]), 2)
        self.assertLess(payload["raster_slope"], 0.0)
        self.assertEqual(payload["rows"][0]["agreement"], 0)

    def test_a_scene_that_starts_exact_says_so_instead_of_failing(self):
        # closeup is flat enough that one sample per pixel already matches the
        # reference bit for bit; log(0) has no slope, but that is not an error.
        code, out, _ = run("converge", "closeup", "--width", "20", "--height", "16",
                           "--reference", "9", "--spp", "1", "4")
        self.assertEqual(code, 0)
        self.assertIn("not measurable", out)

    def test_one_sample_count_is_a_usage_error(self):
        code, _, err = run("converge", "closeup", "--spp", "4")
        self.assertEqual(code, 2)
        self.assertIn("at least two", err)


class OtherCommands(unittest.TestCase):
    def test_scenes(self):
        code, out, _ = run("scenes")
        self.assertEqual(code, 0)
        for name in ("spheres", "room", "closeup", "grid"):
            self.assertIn(name, out)

    def test_scenes_json(self):
        code, out, _ = run("scenes", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(any(item["scene"] == "spheres" for item in json.loads(out)))

    def test_preview(self):
        code, out, _ = run("preview", "closeup", "--width", "32", "--height", "24",
                           "--columns", "16", "--rows", "6")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.strip().splitlines()), 6)

    def test_bench(self):
        code, out, _ = run("bench", "closeup", "--width", "20", "--height", "16")
        self.assertEqual(code, 0)
        self.assertIn("raster", out)
        self.assertIn("trace", out)

    def test_bench_json(self):
        code, out, _ = run("bench", "closeup", "--width", "16", "--height", "12", "--json")
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertGreater(payload["bvh_nodes"], 0)
        self.assertGreater(payload["ratio"], 0.0)

    def test_a_demo_can_be_listed_and_run(self):
        code, out, _ = run("demo", "agree")
        self.assertEqual(code, 0)
        self.assertIn("Two renderers", out)

    def test_an_unknown_demo_is_a_usage_error(self):
        code, _, err = run("demo", "nope")
        self.assertEqual(code, 2)
        self.assertIn("unknown demo", err)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
