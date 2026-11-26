"""The PNG encoder and decoder, including the filters the encoder never writes."""

import struct
import unittest
import zlib

from tessera import png


def chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return (struct.pack(">I", len(payload)) + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))


def paeth(a: int, b: int, c: int) -> int:
    """Independent implementation, so the decoder is not its own witness."""
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def filtered(rows, bpp: int, kind: int) -> bytes:
    out = bytearray()
    previous = bytes(len(rows[0]))
    for row in rows:
        out.append(kind)
        for i, value in enumerate(row):
            left = row[i - bpp] if i >= bpp else 0
            up = previous[i]
            up_left = previous[i - bpp] if i >= bpp else 0
            if kind == 0:
                predictor = 0
            elif kind == 1:
                predictor = left
            elif kind == 2:
                predictor = up
            elif kind == 3:
                predictor = (left + up) >> 1
            else:
                predictor = paeth(left, up, up_left)
            out.append((value - predictor) & 0xFF)
        previous = row
    return bytes(out)


def build(width: int, height: int, colour_type: int, raw: bytes,
          depth: int = 8, interlace: int = 0) -> bytes:
    header = struct.pack(">IIBBBBB", width, height, depth, colour_type, 0, 0, interlace)
    return (png.SIGNATURE + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class EncoderTests(unittest.TestCase):
    def test_the_signature_comes_first(self):
        self.assertTrue(png.encode(2, 2, bytes(12)).startswith(png.SIGNATURE))

    def test_it_ends_with_iend(self):
        data = png.encode(2, 2, bytes(12))
        self.assertEqual(data[-12:], chunk(b"IEND", b""))

    def test_the_wrong_number_of_bytes_is_refused(self):
        with self.assertRaises(ValueError):
            png.encode(2, 2, bytes(11))

    def test_a_zero_size_is_refused(self):
        with self.assertRaises(ValueError):
            png.encode(0, 4, b"")

    def test_the_bytes_are_deterministic(self):
        rgb = bytes(range(36))
        self.assertEqual(png.encode(3, 4, rgb), png.encode(3, 4, rgb))

    def test_a_bigger_level_is_not_larger_for_flat_colour(self):
        rgb = bytes([7, 7, 7] * 64 * 64)
        self.assertLessEqual(len(png.encode(64, 64, rgb, level=9)),
                             len(png.encode(64, 64, rgb, level=1)))


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.width, self.height = 5, 4
        self.rgb = bytes((x * 13 + y * 7) % 256
                         for y in range(self.height)
                         for x in range(self.width)
                         for _ in range(3))

    def test_round_trip(self):
        width, height, rgb = png.decode(png.encode(self.width, self.height, self.rgb))
        self.assertEqual((width, height), (self.width, self.height))
        self.assertEqual(rgb, self.rgb)

    def test_every_filter_is_decoded(self):
        rows = [bytearray(self.rgb[y * self.width * 3:(y + 1) * self.width * 3])
                for y in range(self.height)]
        for kind in range(5):
            data = build(self.width, self.height, 2, filtered(rows, 3, kind))
            _, _, rgb = png.decode(data)
            self.assertEqual(rgb, self.rgb, f"filter {kind}")

    def test_alpha_is_dropped(self):
        rgba = bytes([10, 20, 30, 255, 40, 50, 60, 128])
        _, _, rgb = png.decode(build(2, 1, 6, b"\x00" + rgba))
        self.assertEqual(rgb, bytes([10, 20, 30, 40, 50, 60]))

    def test_greyscale_is_replicated(self):
        _, _, rgb = png.decode(build(2, 1, 0, b"\x00" + bytes([9, 200])))
        self.assertEqual(rgb, bytes([9, 9, 9, 200, 200, 200]))

    def test_greyscale_with_alpha_is_replicated(self):
        _, _, rgb = png.decode(build(1, 1, 4, b"\x00" + bytes([77, 0])))
        self.assertEqual(rgb, bytes([77, 77, 77]))

    def test_a_bad_signature_is_refused(self):
        with self.assertRaises(png.PNGError):
            png.decode(b"not a png at all")

    def test_a_corrupted_chunk_is_caught_by_its_crc(self):
        data = bytearray(png.encode(2, 2, bytes(12)))
        data[-8] ^= 0xFF
        with self.assertRaises(png.PNGError):
            png.decode(bytes(data))

    def test_an_unknown_filter_is_refused(self):
        with self.assertRaises(png.PNGError):
            png.decode(build(2, 1, 2, b"\x07" + bytes(6)))

    def test_sixteen_bit_is_refused(self):
        with self.assertRaises(png.PNGError):
            png.decode(build(1, 1, 2, b"\x00" + bytes(6), depth=16))

    def test_interlacing_is_refused(self):
        with self.assertRaises(png.PNGError):
            png.decode(build(1, 1, 2, b"\x00" + bytes(3), interlace=1))

    def test_a_file_without_a_header_is_refused(self):
        data = png.SIGNATURE + chunk(b"IEND", b"")
        with self.assertRaises(png.PNGError):
            png.decode(data)

    def test_a_truncated_row_is_refused(self):
        with self.assertRaises(png.PNGError):
            png.decode(build(4, 2, 2, b"\x00" + bytes(6)))


class FileTests(unittest.TestCase):
    def test_writing_then_reading_gives_the_same_pixels(self):
        import os
        import tempfile
        rgb = bytes([1, 2, 3] * 4)
        handle, path = tempfile.mkstemp(suffix=".png")
        os.close(handle)
        try:
            png.write(path, 2, 2, rgb)
            width, height, again = png.read(path)
            self.assertEqual((width, height, again), (2, 2, rgb))
        finally:
            os.unlink(path)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
