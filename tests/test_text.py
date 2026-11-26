"""Terminal formatting."""

import unittest

from tessera import text
from tessera.image import Image
from tessera.vec import Vec3


class WidthTests(unittest.TestCase):
    def test_ascii_is_one_column(self):
        self.assertEqual(text.width("abc"), 3)

    def test_cjk_is_two_columns(self):
        self.assertEqual(text.width("中文"), 4)

    def test_combining_marks_are_free(self):
        self.assertEqual(text.width("e\u0301"), 1)

    def test_mixed_text(self):
        self.assertEqual(text.width("a中b"), 4)


class PadTests(unittest.TestCase):
    def test_right_padding(self):
        self.assertEqual(text.pad("ab", 4), "ab  ")

    def test_left_padding(self):
        self.assertEqual(text.pad("ab", 4, "right"), "  ab")

    def test_centred(self):
        self.assertEqual(text.pad("ab", 4, "center"), " ab ")

    def test_no_truncation(self):
        self.assertEqual(text.pad("abcdef", 3), "abcdef")

    def test_padding_counts_display_width(self):
        self.assertEqual(text.pad("中", 4), "中  ")


class TableTests(unittest.TestCase):
    def test_every_line_is_the_same_width(self):
        rendered = text.table(["name", "n"], [["a", "1"], ["bbbb", "22"]])
        widths = {text.width(line) for line in rendered.splitlines()}
        self.assertEqual(len(widths), 1)

    def test_numbers_are_right_aligned(self):
        rendered = text.table(["item", "n"], [["a", "1"], ["b", "100"]])
        header, rule, first, second = rendered.splitlines()
        # The last column is right-aligned, so both numbers end in the same
        # place; after rstrip that place is the end of the line.
        self.assertTrue(first.endswith("1"))
        self.assertTrue(second.endswith("100"))
        self.assertEqual(len(first), len(second))

    def test_there_is_a_rule(self):
        rendered = text.table(["a"], [["1"]])
        self.assertIn("─", rendered.splitlines()[1])

    def test_the_rule_can_be_switched_off(self):
        rendered = text.table(["a"], [["1"]], rule=False)
        self.assertEqual(len(rendered.splitlines()), 2)

    def test_no_trailing_spaces(self):
        for line in text.table(["a", "b"], [["1", "2"]]).splitlines():
            self.assertEqual(line, line.rstrip())


class NumberTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(text.number(0.0), "0")

    def test_two_places_below_ten(self):
        self.assertEqual(text.number(1.234), "1.23")

    def test_one_place_in_the_tens(self):
        self.assertEqual(text.number(12.34), "12.3")

    def test_thousands_separator(self):
        self.assertEqual(text.number(1234.0), "1,234")

    def test_percent(self):
        self.assertEqual(text.percent(0.1234), "12.34%")

    def test_millis(self):
        self.assertEqual(text.millis(0.05), "50 ms")

    def test_plural(self):
        self.assertEqual(text.plural(1, "triangle"), "1 triangle")
        self.assertEqual(text.plural(2, "triangle"), "2 triangles")
        self.assertEqual(text.plural(3, "box", "boxes"), "3 boxes")


class BarTests(unittest.TestCase):
    def test_full_and_empty(self):
        self.assertEqual(text.bar(1.0, 1.0, 4), "████")
        self.assertEqual(text.bar(0.0, 1.0, 4), "····")

    def test_half(self):
        self.assertEqual(text.bar(0.5, 1.0, 4), "██··")

    def test_a_zero_ceiling_does_not_divide_by_zero(self):
        self.assertEqual(text.bar(1.0, 0.0, 3), "···")

    def test_it_clamps_above_the_ceiling(self):
        self.assertEqual(text.bar(5.0, 1.0, 3), "███")


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.blank(64, 48, Vec3(0.5, 0.5, 0.5))

    def test_it_has_the_requested_number_of_rows(self):
        self.assertEqual(len(text.preview(self.image, 30, 10).splitlines()), 10)

    def test_no_line_is_wider_than_requested(self):
        for line in text.preview(self.image, 30, 10).splitlines():
            self.assertLessEqual(text.width(line), 30)

    def test_black_and_white_differ(self):
        dark = text.preview(Image.blank(8, 8, Vec3(0, 0, 0)), 4, 2)
        light = text.preview(Image.blank(8, 8, Vec3(1, 1, 1)), 4, 2)
        self.assertNotEqual(dark, light)

    def test_a_uniform_image_gives_a_uniform_preview(self):
        lines = text.preview(self.image, 6, 3).splitlines()
        self.assertEqual(len(set(lines)), 1)


class MiscTests(unittest.TestCase):
    def test_pairs_align_the_values(self):
        rendered = text.pairs([("a", "1"), ("long key", "2")])
        lines = rendered.splitlines()
        self.assertEqual(lines[0].index("1"), lines[1].index("2"))

    def test_wrap_respects_the_limit(self):
        for line in text.wrap("word " * 40, limit=30).splitlines():
            self.assertLessEqual(text.width(line), 30)

    def test_wrap_keeps_the_indent(self):
        self.assertTrue(text.wrap("one two three", limit=20, indent="  ").startswith("  "))

    def test_wrap_does_not_break_a_long_word(self):
        self.assertEqual(text.wrap("supercalifragilistic", limit=5), "supercalifragilistic")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
