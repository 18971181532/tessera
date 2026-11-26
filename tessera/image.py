"""A linear-light float image, the sRGB conversion, and the file round trip.

Rendering happens in linear light because that is what the shading equation
produces.  The conversion to sRGB happens once, at the edge, and is the same
function for both renderers -- otherwise the two paths would differ by a
per-channel gamma curve and the comparison would be measuring that instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

from . import png
from .vec import Vec3


def encode_srgb(value: float) -> float:
    """Linear light to sRGB (IEC 61966-2-1)."""
    if value <= 0.0:
        return 0.0
    if value <= 0.0031308:
        return 12.92 * value
    return 1.055 * (value ** (1.0 / 2.4)) - 0.055


def decode_srgb(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


@dataclass
class Image:
    width: int
    height: int
    data: List[float] = field(default_factory=list)   # linear RGB, row-major

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("an image needs a positive size")
        expected = self.width * self.height * 3
        if not self.data:
            self.data = [0.0] * expected
        elif len(self.data) != expected:
            raise ValueError(f"expected {expected} channel values, got {len(self.data)}")

    @classmethod
    def blank(cls, width: int, height: int, colour: Vec3 = Vec3(0.0, 0.0, 0.0)) -> "Image":
        flat: List[float] = []
        for _ in range(width * height):
            flat.extend((colour.x, colour.y, colour.z))
        return cls(width, height, flat)

    @classmethod
    def from_srgb8(cls, width: int, height: int, rgb: bytes) -> "Image":
        data = [decode_srgb(value / 255.0) for value in rgb]
        return cls(width, height, data)

    # -- pixels ----------------------------------------------------------
    def index(self, x: int, y: int) -> int:
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError(f"pixel ({x}, {y}) is outside {self.width}x{self.height}")
        return (y * self.width + x) * 3

    def get(self, x: int, y: int) -> Vec3:
        base = self.index(x, y)
        return Vec3(self.data[base], self.data[base + 1], self.data[base + 2])

    def set(self, x: int, y: int, colour: Vec3) -> None:
        base = self.index(x, y)
        self.data[base] = colour.x
        self.data[base + 1] = colour.y
        self.data[base + 2] = colour.z

    def pixels(self) -> Iterable[Tuple[int, int, Vec3]]:
        for y in range(self.height):
            for x in range(self.width):
                yield x, y, self.get(x, y)

    # -- output ----------------------------------------------------------
    def srgb8(self) -> bytes:
        out = bytearray(len(self.data))
        for i, value in enumerate(self.data):
            out[i] = int(round(min(max(encode_srgb(value), 0.0), 1.0) * 255.0))
        return bytes(out)

    def save(self, path: str, level: int = 9) -> None:
        png.write(path, self.width, self.height, self.srgb8(), level)

    @classmethod
    def load(cls, path: str) -> "Image":
        width, height, rgb = png.read(path)
        return cls.from_srgb8(width, height, rgb)

    def mean(self) -> Vec3:
        total = Vec3()
        count = self.width * self.height
        for i in range(0, len(self.data), 3):
            total = total + Vec3(self.data[i], self.data[i + 1], self.data[i + 2])
        return total / count

    def downsample(self, factor: int) -> "Image":
        """Box filter, used for the ASCII previews and the contact sheets."""
        if factor < 1:
            raise ValueError("the factor must be at least one")
        width = max(1, self.width // factor)
        height = max(1, self.height // factor)
        out = Image(width, height)
        area = float(factor * factor)
        for y in range(height):
            for x in range(width):
                total = Vec3()
                for dy in range(factor):
                    for dx in range(factor):
                        sx = min(self.width - 1, x * factor + dx)
                        sy = min(self.height - 1, y * factor + dy)
                        total = total + self.get(sx, sy)
                out.set(x, y, total / area)
        return out


def difference(a: Image, b: Image) -> Image:
    if (a.width, a.height) != (b.width, b.height):
        raise ValueError("images must share a size")
    data = [abs(x - y) for x, y in zip(a.data, b.data)]
    return Image(a.width, a.height, data)


def compose(images: Sequence[Image], gap: int = 0,
            background: Vec3 = Vec3(0.0, 0.0, 0.0)) -> Image:
    """Place images side by side, top-aligned."""
    if not images:
        raise ValueError("nothing to compose")
    height = max(image.height for image in images)
    width = sum(image.width for image in images) + gap * (len(images) - 1)
    out = Image.blank(width, height, background)
    x_offset = 0
    for image in images:
        for y in range(image.height):
            source = image.index(0, y)
            target = out.index(x_offset, y)
            out.data[target:target + image.width * 3] = image.data[source:source + image.width * 3]
        x_offset += image.width + gap
    return out


def stack(images: Sequence[Image], gap: int = 0,
          background: Vec3 = Vec3(0.0, 0.0, 0.0)) -> Image:
    """Place images one above another, left-aligned."""
    if not images:
        raise ValueError("nothing to stack")
    width = max(image.width for image in images)
    height = sum(image.height for image in images) + gap * (len(images) - 1)
    out = Image.blank(width, height, background)
    y_offset = 0
    for image in images:
        for y in range(image.height):
            source = image.index(0, y)
            target = out.index(0, y + y_offset)
            out.data[target:target + image.width * 3] = image.data[source:source + image.width * 3]
        y_offset += image.height + gap
    return out
