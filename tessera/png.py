"""A 32-bit PNG encoder and decoder, written against the specification.

Why not a library: the point of this project is that both renderers write the
*same bytes*, so the file format has to be inspectable, not trusted.  The
encoder emits one IDAT with filter type 0 (the honest one), the decoder handles
all five filters because a decoder that only reads its own output proves
nothing.  Colour type 2 (RGB) and 6 (RGBA), eight bits per channel, no
interlacing.
"""

from __future__ import annotations

import struct
import zlib
from typing import List, Tuple

SIGNATURE = b"\x89PNG\r\n\x1a\n"


class PNGError(ValueError):
    """Raised when the bytes are not a PNG this decoder can justify."""


def _chunk(kind: bytes, payload: bytes) -> bytes:
    if len(kind) != 4:
        raise ValueError("chunk types are four bytes")
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode(width: int, height: int, rgb: bytes, level: int = 9) -> bytes:
    """Encode eight-bit RGB (``width * height * 3`` bytes) as a PNG."""
    if width <= 0 or height <= 0:
        raise ValueError("an image needs a positive size")
    expected = width * height * 3
    if len(rgb) != expected:
        raise ValueError(f"expected {expected} bytes of RGB, got {len(rgb)}")
    stride = width * 3
    raw = bytearray()
    for row in range(height):
        raw.append(0)  # filter: none
        raw += rgb[row * stride:(row + 1) * stride]
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (SIGNATURE
            + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(bytes(raw), level))
            + _chunk(b"IEND", b""))


def write(path: str, width: int, height: int, rgb: bytes, level: int = 9) -> None:
    with open(path, "wb") as handle:
        handle.write(encode(width, height, rgb, level))


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _unfilter(raw: bytes, width: int, height: int, bpp: int) -> bytes:
    stride = width * bpp
    out = bytearray(height * stride)
    previous = bytearray(stride)
    pos = 0
    for row in range(height):
        if pos >= len(raw):
            raise PNGError("image data ended early")
        kind = raw[pos]
        pos += 1
        line = bytearray(raw[pos:pos + stride])
        if len(line) != stride:
            raise PNGError("row is shorter than the image width")
        pos += stride
        if kind == 0:
            pass
        elif kind == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif kind == 2:
            for i in range(stride):
                line[i] = (line[i] + previous[i]) & 0xFF
        elif kind == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif kind == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                up_left = previous[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, previous[i], up_left)) & 0xFF
        else:
            raise PNGError(f"unknown filter type {kind}")
        out[row * stride:(row + 1) * stride] = line
        previous = line
    return bytes(out)


def decode(data: bytes) -> Tuple[int, int, bytes]:
    """Decode to ``(width, height, rgb)``; alpha is dropped if present."""
    if not data.startswith(SIGNATURE):
        raise PNGError("not a PNG file")
    pos = len(SIGNATURE)
    width = height = None
    color_type = None
    depth = None
    interlace = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        if zlib.crc32(kind + payload) & 0xFFFFFFFF != crc:
            raise PNGError(f"CRC mismatch in chunk {kind!r}")
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            idat += payload
        elif kind == b"IEND":
            break
    if width is None or height is None:
        raise PNGError("missing IHDR")
    if depth != 8:
        raise PNGError(f"only eight bits per channel is supported, not {depth}")
    if interlace != 0:
        raise PNGError("interlaced images are not supported")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise PNGError(f"unsupported colour type {color_type}")
    raw = zlib.decompress(bytes(idat))
    flat = _unfilter(raw, width, height, channels)
    if channels == 3:
        return width, height, flat
    rgb = bytearray(width * height * 3)
    for i in range(width * height):
        pixel = flat[i * channels:(i + 1) * channels]
        if channels == 1:
            rgb[i * 3:i * 3 + 3] = bytes((pixel[0],) * 3)
        elif channels == 2:
            value = pixel[0]
            rgb[i * 3:i * 3 + 3] = bytes((value, value, value))
        elif channels == 4:
            rgb[i * 3:i * 3 + 3] = pixel[:3]
    return width, height, bytes(rgb)


def read(path: str) -> Tuple[int, int, bytes]:
    with open(path, "rb") as handle:
        return decode(handle.read())
