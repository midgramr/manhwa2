"""Fitting translated text into bubble masks and rendering the patched pages."""

import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely import Polygon

from manhwa2.config import DEFAULT_FONT_SIZE, FONT_PATH, PDF_PATH, SHRINK_FACTOR
from manhwa2.helpers import UnionFind
from manhwa2.types import Section


def shrink_polygon(points, factor=SHRINK_FACTOR):
    cx = sum(x for x, _ in points) / len(points)
    cy = sum(y for _, y in points) / len(points)
    return [(cx + (x - cx) * factor, cy + (y - cy) * factor) for x, y in points]


def _row_spans(mask: Image.Image) -> list[tuple[int, int] | None]:
    """For each row, the [x0, x1) extent of the mask, or None if empty."""
    inside = np.array(mask) > 127
    spans = []
    for row in inside:
        xs = np.flatnonzero(row)
        spans.append((int(xs[0]), int(xs[-1]) + 1) if len(xs) else None)
    return spans


def _wrap_line(draw, words, start, width, space, font):
    """Greedily fit words onto one line; return (next_index, words, used_width)."""
    j, line, used = start, [], 0.0
    while j < len(words):
        w = draw.textlength(words[j], font=font)
        needed = used + (space if line else 0) + w
        if needed > width:
            break
        line.append((words[j], w))
        used = needed
        j += 1
    return j, line, used


def _find_first_drawable_y(image, spans, words, font) -> int | None:
    """First row at which all words can be laid out, or -1 if impossible."""
    draw = ImageDraw.Draw(image)
    height = len(spans)
    line_h = sum(font.getmetrics())
    space = draw.textlength(" ", font=font)

    i, y = 0, 0
    first_y = None
    while i < len(words) and y + line_h <= height:
        top, bot = spans[y], spans[y + line_h - 1]
        if not top or not bot:
            y += 1
            continue

        x0 = max(top[0], bot[0])
        x1 = min(top[1], bot[1])

        j, line, _ = _wrap_line(draw, words, i, x1 - x0, space, font)
        if not line:
            y += 1
            continue

        if first_y is None:
            first_y = y

        i = j
        y += line_h

    return first_y if i >= len(words) else None


def _draw_words(image, spans, words, font, min_y, fill=(0, 0, 0), dry_run=False) -> bool:
    """Draw words starting at min_y, centred per line. Returns False if they
    do not fit inside the mask."""
    draw = ImageDraw.Draw(image)
    height = len(spans)
    line_h = sum(font.getmetrics())
    space = draw.textlength(" ", font=font)

    i, y = 0, min_y
    while i < len(words) and y + line_h <= height:
        top, bot = spans[y], spans[y + line_h - 1]
        if not top or not bot:
            return False

        x0 = max(top[0], bot[0])
        x1 = min(top[1], bot[1])

        j, line, width = _wrap_line(draw, words, i, x1 - x0, space, font)
        if not line:
            return False

        x = x0 + (x1 - x0 - width) / 2.0
        for word, w in line:
            if not dry_run:
                draw.text((x, y), word, font=font, fill=fill)
            x += w + space

        i = j
        y += line_h

    return i >= len(words)


def _vertical_offset_cost(image, spans, points, words, font, min_y) -> float:
    """Squared distance between the drawn text's midpoint and the centre of the
    bubble's maximum inscribed circle. Minimised by ternary search."""
    draw = ImageDraw.Draw(image)
    height = len(spans)
    line_h = sum(font.getmetrics())
    space = draw.textlength(" ", font=font)

    poly = Polygon(points)
    mic = shapely.maximum_inscribed_circle(poly)
    center = list(mic.coords)[0]
    radius = mic.length
    first_row, last_row = center[1] - radius, center[1] + radius

    i, y = 0, min_y
    while i < len(words) and y + line_h <= height:
        top, bot = spans[y], spans[y + line_h - 1]
        if not top or not bot:
            return float("inf")

        x0 = max(top[0], bot[0])
        x1 = min(top[1], bot[1])

        j, line, _ = _wrap_line(draw, words, i, x1 - x0, space, font)
        if not line:
            return float("inf")

        i = j
        y += line_h

    if i < len(words):
        return float("inf")

    mid = (y + min_y) // 2
    return (mid - first_row) ** 2 + (last_row - mid) ** 2


def _fit_font_size(image, spans, words, default=DEFAULT_FONT_SIZE) -> int:
    """Try `default`. If it doesn't fit, binary search the largest that can fit."""
    font = ImageFont.truetype(str(FONT_PATH), default)
    if _find_first_drawable_y(image, spans, words, font) is not None:
        return default

    lo, hi = 1, default - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        font = ImageFont.truetype(str(FONT_PATH), mid)
        if _find_first_drawable_y(image, spans, words, font) is not None:
            lo = mid
        else:
            hi = mid - 1

    return min(int(lo), default)


def _largest_fitting_font(image, spans, words, max_size) -> int:
    """Binary-search the largest font size in [1, max_size] that fits `words`."""
    lo, hi = 1, max_size
    while lo < hi:
        mid = (lo + hi + 1) // 2
        font = ImageFont.truetype(str(FONT_PATH), mid)
        if _find_first_drawable_y(image, spans, words, font) is not None:
            lo = mid
        else:
            hi = mid - 1
    return lo


def search_default_font_size(
    sections: list[Section],
    translations: list[str],
    sample: int = 10,
    max_size: int = 100,
) -> int:
    """Estimate a default font size by sampling the chapter's bubbles.

    Up to `sample` bubbles are taken evenly across the chapter. Each one is
    fitted with the largest font size (up to `max_size`) that can hold its
    translated text; the median of those sizes, scaled by 0.5, becomes the
    default.
    """
    samples: list[tuple[Image.Image, dict, list[str]]] = []
    pointer = 0
    for section in sections:
        for item in section.bubbles:
            samples.append((section.image, item, translations[pointer].split()))
            pointer += 1

    if not samples:
        return DEFAULT_FONT_SIZE

    if len(samples) > sample:
        step = len(samples) / sample
        samples = [samples[int(i * step)] for i in range(sample)]

    sizes: list[int] = []
    for image, item, words in samples:
        box = item["box"]
        crop = image.crop((box["x1"], box["y1"], box["x2"], box["y2"]))
        points = [
            (x - box["x1"], py - box["y1"])
            for x, py in zip(item["segments"]["x"], item["segments"]["y"])
        ]

        mask = Image.new("L", crop.size, 0)
        ImageDraw.Draw(mask).polygon(shrink_polygon(points), fill=255)
        sizes.append(_largest_fitting_font(crop, _row_spans(mask), words, max_size))

    return max(1, int(statistics.median(sizes) * 0.75))


def text_color(r, g, b):
    """Pick black or white text for a background, whichever has more contrast.

    Channels are linearised, weighted by human sensitivity, then run through the
    WCAG contrast-ratio formula.
    """
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    luminance = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)

    white = 1.05 / (luminance + 0.05)
    black = (luminance + 0.05) / 0.05
    return (255, 255, 255) if white > black else (0, 0, 0)


def get_bubble_colors(crop, points):
    """Return the (background, text) colours of a bubble crop.

    `points` is the bubble polygon in crop coordinates. The background is the
    largest connected region of equal-coloured pixels inside the polygon, so
    text and anti-aliased edges fall out as smaller regions.
    """
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    inside = np.array(mask) > 127

    px = list(crop.convert("RGB").getdata())
    w, h = crop.size
    dsu = UnionFind(w * h)
    for row in range(h):
        for col in range(w):
            if not inside[row][col]:
                continue
            i = row * w + col
            if row > 0 and px[i] == px[i - w]:
                dsu.union(i, i - w)
            if col > 0 and px[i] == px[i - 1]:
                dsu.union(i, i - 1)

    flat = inside.ravel()
    roots = Counter(dsu.find(i) for i in range(w * h) if flat[i])
    bg = px[roots.most_common(1)[0][0]]
    return bg, text_color(*bg)


def draw_text(
    words: list[str],
    image: Image.Image,
    points: list[tuple[float, float]],
    font_size: int = DEFAULT_FONT_SIZE,
) -> Image.Image:
    """Erase the original text inside `points` and draw `words` in its place.

    `points` is the bubble polygon in `image` coordinates. `font_size` is the
    preferred size, shrunk per bubble if it doesn't fit. Picks the y-level by
    binary-searching the largest offset at which the text still fits, then
    ternary-searching the offset that centres it vertically.
    """
    points = shrink_polygon(points)
    background, fill = get_bubble_colors(image, points)

    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    reverse_mask = Image.new("L", image.size, 255)
    ImageDraw.Draw(reverse_mask).polygon(points, fill=0)

    # Original art with the text region blanked out to the bubble colour
    canvas = Image.new("RGBA", image.size, (*background, 255))
    canvas.paste(image.convert("RGBA"), (0, 0), reverse_mask)

    spans = _row_spans(mask)
    font = ImageFont.truetype(str(FONT_PATH), _fit_font_size(image, spans, words, font_size))

    lo = _find_first_drawable_y(image, spans, words, font)
    if lo is None:
        return canvas

    # Largest offset at which the words still fit
    l, r = 0, image.size[1]
    while l < r:
        m = l + (r - l) // 2
        if _draw_words(image, spans, words, font, min_y=m, dry_run=True):
            l = m + 1
        else:
            r = m
    hi = l - 1

    # Within that range, find the most vertically-centred offset
    l, r = lo, hi
    while l < r:
        third = (r - l) // 3
        m1, m2 = l + third, l + 2 * third
        a = _vertical_offset_cost(image, spans, points, words, font, m1)
        b = _vertical_offset_cost(image, spans, points, words, font, m2)
        if a <= b:
            r = m2 - 1
        else:
            l = m1 + 1

    _draw_words(canvas, spans, words, font, min_y=l, fill=fill)
    return canvas


def patch_sections(sections: list[Section], translations: list[str]) -> list[Image.Image]:
    """Draw the translated text into each bubble, walking the chapter with a
    single pointer so bubble and translation order stay aligned.

    Returns one patched image per section; the caller decides where to save.
    """
    font_size = search_default_font_size(sections, translations)
    pointer = 0
    patched_sections = []
    for section in sections:
        patched = section.image.copy()
        for item in section.bubbles:
            box = item["box"]
            crop = section.image.crop((box["x1"], box["y1"], box["x2"], box["y2"]))
            points = [
                (x - box["x1"], py - box["y1"])
                for x, py in zip(item["segments"]["x"], item["segments"]["y"])
            ]

            words = translations[pointer].split()
            pointer += 1

            patched.paste(
                draw_text(words, crop, points, font_size),
                (int(box["x1"]), int(box["y1"])),
            )

        patched_sections.append(patched)

    return patched_sections


def save_pdf(sections: list[Image.Image], path: Path = PDF_PATH) -> None:
    """Write every patched section into a single PDF, one page per section, in order."""
    if not sections:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sections[0].save(
        path,
        format="PDF",
        save_all=True,
        append_images=sections[1:],
        resolution=150.0,
    )
