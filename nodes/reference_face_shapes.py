"""Conservative shape checks for exaggerated expressions in close-up portraits."""

from itertools import combinations
from typing import NamedTuple

import numpy as np
from PIL import Image


class _Shape(NamedTuple):
    x: int
    y: int
    width: int
    height: int
    pixels: np.ndarray


def _shapes(mask):
    from scipy import ndimage

    labels, _ = ndimage.label(mask)
    for label, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        w, h = cols.stop - cols.start, rows.stop - rows.start
        if w >= 5 and h >= 2:
            yield _Shape((cols.start + cols.stop) // 2, (rows.start + rows.stop) // 2,
                         w, h, labels[rows, cols] == label)


def _paired(shapes):
    """Two features of similar size and height on opposite sides of a portrait."""
    for first, second in combinations(shapes, 2):
        x, y, w, h, _ = first
        u, v, a, b, _ = second
        if (min(x, u) < 96 < max(x, u) and abs(x - u) > max(28, w, a) and abs(y - v) < 14
                and 0.65 < w / a < 1.55 and 0.6 < h / b < 1.65):
            return True
    return False


def _cat_mouth(ink):
    # Three crests and two dips distinguish the little W from a single curved smile.
    strokes = list(_shapes(ink))
    for x, y, w, h, mask in strokes:
        if not (65 < x < 127 and 84 < y < 150 and 12 <= w <= 45 and 1.4 < w / h < 4):
            continue
        line = h - np.argmax(mask[::-1], axis=0)
        line = line - np.linspace(line[0], line[-1], w)
        left, right = np.split(line, [w // 2])
        middle = min(line[(w - 1) // 2], line[w // 2])
        if min(left.max(), right.max()) - max(0, middle) < h * .22:
            continue
        # Require repeated short whisker strokes on both cheeks, separate from the mouth.
        sides = [u - x for u, v, a, b, _ in strokes if w * .65 < abs(u - x) < w * 2.5
                 and abs(v - y) < w and w * .3 < a < w and a > 1.5 * b]
        if sum(d < 0 for d in sides) >= 2 and sum(d > 0 for d in sides) >= 2:
            return True
    return False


def inspect_face(image):
    """Supplement a readable face only. Never infer identity, global style or a new emotion."""
    if min(image.size) < 96 or not .72 <= image.width / image.height <= 1.4:
        return {}
    # Use one small RGB grid so the geometric tests are independent of input resolution.
    rgb = np.asarray(image.resize((192, 192), Image.Resampling.BICUBIC), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    ink = (r < 150) & (g < 95) & (b < 87)
    if _cat_mouth(ink):
        return {"anime_mouth": "tiny W-shaped cat mouth", "anime_symbol": "drawn whisker marks"}

    blue = list(_shapes((b > 185) & (b > r + 55) & (b > g + 18)))
    if _paired(s for s in blue if 90 < s.y < 152 and s.height > 44 and s.height > s.width
               and .2 < s.pixels.mean() < .72):
        return {"anime_symbol": "twin waterfalls of tears"}
    for x, y, w, h, mask in blue:
        if (abs(x - 96) > 30 and 18 < y < 85 and 21 < h < 65 and 1.2 < h / w < 2.6
                and .32 < mask.mean() < .78 and mask[:h // 3].sum() < mask[-h // 3:].sum() * .65):
            return {"anime_symbol": "oversized sweat drop at the temple"}

    bright = list(_shapes((rgb.min(2) > 208) & (rgb.max(2) - rgb.min(2) < 43)))

    def outlined_circle(shape):
        x, y, w, h, mask = shape
        if not (40 < x < 152 and 54 < y < 122 and 10 <= w <= 42 and .8 < w / h < 1.25):
            return False
        dx, dy = w * 2 // 3, h * 2 // 3
        rim = ink[y - dy:y + dy + 1, x - dx:x + dx + 1]
        return .68 < mask.mean() < .86 and rim.mean() > .25

    if _paired(filter(outlined_circle, bright)):
        return {"anime_eyes": "blank white circular eyes"}
    triangles = (s for s in bright if 55 < s.y < 110 and 18 < s.width < 48
                 and 1 <= s.width / s.height < 1.8 and .36 < s.pixels.mean() < .57)
    if _paired(triangles):
        return {"anime_eyes": "white triangular eyes"}
    return {}
