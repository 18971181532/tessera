"""Terminal output that stays readable in a README.

Nothing here knows about rendering.  The rules are the ones this project keeps
repeating: numbers carry their unit, columns line up by display width (CJK
counts double), and a chart beats a column of digits when the shape is the
point.
"""

from __future__ import annotations

import unicodedata
from typing import Iterable, List, Sequence, Tuple

from .image import Image

RAMP = " .:-=+*#%@"


def width(text: str) -> int:
    total = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        total += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return total


def pad(text: str, size: int, align: str = "left") -> str:
    gap = max(size - width(text), 0)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def table(headers: Sequence[str], rows: Iterable[Sequence[str]],
          align: Sequence[str] = (), rule: bool = True) -> str:
    rows = [list(row) for row in rows]
    if not align:
        align = ["left"] + ["right"] * (len(headers) - 1)
    widths = [width(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], width(str(cell)))
    lines = ["  ".join(pad(str(h), widths[i], align[i]) for i, h in enumerate(headers))]
    if rule:
        lines.append("  ".join("─" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  ".join(pad(str(cell), widths[i], align[i])
                               for i, cell in enumerate(row)))
    return "\n".join(line.rstrip() for line in lines)


def number(value: float, places: int = 2) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.{max(places - 1, 0)}f}"
    return f"{value:.{places}f}"


def percent(fraction: float, places: int = 2) -> str:
    return f"{fraction * 100:.{places}f}%"


def millis(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms"


def plural(count: int, word: str, many: str = "") -> str:
    return f"{count:,} {word if count == 1 else (many or word + 's')}"


def bar(value: float, ceiling: float, cells: int = 28, fill: str = "█",
        empty: str = "·") -> str:
    if ceiling <= 0:
        return empty * cells
    filled = int(round(min(max(value / ceiling, 0.0), 1.0) * cells))
    return fill * filled + empty * (cells - filled)


def preview(image: Image, columns: int = 60, rows: int = 24) -> str:
    """A luminance thumbnail in text.

    Each character is the *average* of the pixels it covers, not one of them:
    point sampling a checkerboard at a third of its resolution produces noise
    that looks like a bug in the renderer.
    """
    lines: List[str] = []
    for row in range(rows):
        top = row * image.height // rows
        bottom = max(top + 1, (row + 1) * image.height // rows)
        line = []
        for column in range(columns):
            left = column * image.width // columns
            right = max(left + 1, (column + 1) * image.width // columns)
            total = 0.0
            count = 0
            for y in range(top, min(bottom, image.height)):
                for x in range(left, min(right, image.width)):
                    colour = image.get(x, y)
                    total += 0.2126 * colour.x + 0.7152 * colour.y + 0.0722 * colour.z
                    count += 1
            luminance = total / max(count, 1)
            level = int(round((max(luminance, 0.0) ** (1.0 / 2.2)) * (len(RAMP) - 1)))
            line.append(RAMP[min(level, len(RAMP) - 1)])
        lines.append("".join(line).rstrip())
    return "\n".join(lines)


def pairs(rows: Sequence[Tuple[str, str]], indent: int = 0) -> str:
    if not rows:
        return ""
    key_width = max(width(key) for key, _ in rows)
    leader = " " * indent
    return "\n".join(f"{leader}{pad(key, key_width)}  {value}" for key, value in rows)


def wrap(text: str, limit: int = 78, indent: str = "") -> str:
    words = text.split()
    lines: List[str] = []
    current = indent
    for word in words:
        candidate = f"{current} {word}" if current.strip() else current + word
        if width(candidate) > limit and current.strip():
            lines.append(current)
            current = indent + word
        else:
            current = candidate
    if current.strip():
        lines.append(current)
    return "\n".join(lines)
