"""Fitting translated text into bubble masks and rendering the patched pages."""

import base64
import statistics
import textwrap
from io import BytesIO
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely import Polygon

from manhwa2 import config
from manhwa2.config import (
    BANGERS_FONT_PATH,
    COVER_SHRINK_FACTOR,
    DEFAULT_FONT_SIZE,
    FONT_PADDING_FACTOR,
    FONT_PATH,
    HTML_PATH,
    TEXT_SHRINK_FACTOR,
)
from manhwa2.helpers import punctuation_only
from manhwa2.types import Section


def shrink_polygon(points, factor):
    centroid = Polygon(points).centroid
    cx, cy = centroid.x, centroid.y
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


def _place_lines(image, spans, words, font, min_y) -> list[tuple[int, float, list]] | None:
    """Lay `words` out from row `min_y`, wrapping each line to the mask width.

    Returns every line as (y, x, [(word, width), ...]), or None if the words do
    not fit inside the mask at that offset. Nothing is drawn.
    """
    draw = ImageDraw.Draw(image)
    height = len(spans)
    line_h = sum(font.getmetrics())
    space = draw.textlength(" ", font=font)

    i, y = 0, min_y
    lines = []
    while i < len(words) and y + line_h <= height:
        top, bot = spans[y], spans[y + line_h - 1]
        if not top or not bot:
            return None

        x0 = max(top[0], bot[0])
        x1 = min(top[1], bot[1])

        j, line, width = _wrap_line(draw, words, i, x1 - x0, space, font)
        if not line:
            return None

        lines.append((y, x0 + (x1 - x0 - width) / 2.0, line))
        i = j
        y += line_h

    return lines if i >= len(words) else None


def _find_first_drawable_y(image, spans, words, font) -> int | None:
    """First row at which all words can be laid out, or None if impossible."""
    for y in range(len(spans)):
        if _place_lines(image, spans, words, font, y) is not None:
            return y
    return None


def _draw_words(image, lines, font, fill=(0, 0, 0)) -> None:
    """Draw laid-out lines, centred horizontally per line."""
    draw = ImageDraw.Draw(image)
    space = draw.textlength(" ", font=font)
    for y, x, line in lines:
        for word, w in line:
            draw.text((x, y), word, font=font, fill=fill)
            x += w + space


def _best_layout(image, spans, points, words, font) -> list | None:
    """The layout whose midpoint sits closest to the bubble's inscribed circle.

    Bubble masks are star-shaped, so both the fitting offsets and the offsets
    that centre the text well are scattered: every offset is tried and the
    cheapest fitting one wins.
    """
    circle = shapely.maximum_inscribed_circle(Polygon(points))
    centre_y = circle.coords[0][1]
    first_row, last_row = centre_y - circle.length, centre_y + circle.length
    line_h = sum(font.getmetrics())

    best, best_cost = None, float("inf")
    for y in range(len(spans)):
        lines = _place_lines(image, spans, words, font, y)
        if not lines:
            continue

        mid = (y + lines[-1][0] + line_h) / 2.0
        # cost = (mid - first_row) ** 2 + (last_row - mid) ** 2
        cost = abs((mid - first_row) - (last_row - mid))
        if cost < best_cost:
            best, best_cost = lines, cost

    return best


def _fit_font_size(image, spans, words, default=DEFAULT_FONT_SIZE) -> int:
    """Try `default`. If it doesn't fit with some padding, binary search the largest that can fit."""
    font = ImageFont.truetype(str(FONT_PATH), round(default * FONT_PADDING_FACTOR))
    if _find_first_drawable_y(image, spans, words, font) is not None:
        return default

    lo, hi = 1, round(default // FONT_PADDING_FACTOR)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        font = ImageFont.truetype(str(FONT_PATH), mid)
        if _find_first_drawable_y(image, spans, words, font) is not None:
            lo = mid
        else:
            hi = mid - 1

    return min(int(lo), default)


def _largest_fitting_size(image, spans, words, font_path, max_size) -> int:
    """Binary-search the largest font size in [1, max_size] that fits `words`."""
    lo, hi = 1, max_size
    while lo < hi:
        mid = (lo + hi + 1) // 2
        font = ImageFont.truetype(str(font_path), mid)
        if _find_first_drawable_y(image, spans, words, font) is not None:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _largest_fitting_font(image, spans, words, max_size) -> int:
    """Largest fitting font size, adjusted for the default text padding."""
    return round(
        _largest_fitting_size(image, spans, words, FONT_PATH, max_size)
        // FONT_PADDING_FACTOR
    )


def search_default_font_size(
    sections: list[Section],
    translations: list[str],
    sample: int = 20,
    max_size: int = 100,
) -> int:
    """Estimate a default font size by sampling the chapter's bubbles.

    Up to `sample` bubbles are taken evenly across the chapter. Each one is
    fitted with the largest font size (up to `max_size`) that can hold its
    translated text; the median of those sizes, scaled by 0.5, becomes the
    default.
    """
    samples: list[tuple[Image.Image, tuple, list[str]]] = []
    pointer = 0
    for section in sections:
        for item in section.bubbles:
            translation = translations[pointer]
            pointer += 1
            if punctuation_only(translation):
                continue
            samples.append((section.image, item, translation.split()))

    if not samples:
        return DEFAULT_FONT_SIZE

    if len(samples) > sample:
        step = len(samples) / sample
        samples = [samples[int(i * step)] for i in range(sample)]

    sizes: list[int] = []
    for image, item, words in samples:
        box, polygon, _ = item
        x1, y1, x2, y2 = (float(value) for value in box)
        crop = image.crop((x1, y1, x2, y2))
        points = [(x - x1, py - y1) for x, py in polygon]

        mask = Image.new("L", crop.size, 0)
        ImageDraw.Draw(mask).polygon(shrink_polygon(points, TEXT_SHRINK_FACTOR), fill=255)
        sizes.append(_largest_fitting_font(crop, _row_spans(mask), words, max_size))

    return max(1, int(statistics.median(sizes) * 0.65))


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

    `points` is the bubble polygon in crop coordinates. Taking the per-channel
    median ignores text and anti-aliased edges as long as they cover less than
    half the bubble, and lands in the middle of a gradient fill.
    """
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    inside = np.array(mask) > 127

    pixels = np.asarray(crop.convert("RGB"))[inside]
    bg = tuple(int(v) for v in np.median(pixels, axis=0))
    return bg, text_color(*bg)


def draw_text(
    words: list[str],
    image: Image.Image,
    points: list[tuple[float, float]],
    font_size: int = DEFAULT_FONT_SIZE,
) -> Image.Image:
    """Erase the original text inside `points` and draw `words` in its place.

    `points` is the bubble polygon in `image` coordinates. `font_size` is the
    preferred size, shrunk per bubble if it doesn't fit. The y-level is the
    fitting offset that centres the text on the bubble's inscribed circle.
    """
    # Two polygons: the larger one whites out the original text, the smaller
    # one is the mask the translated text must stay inside.
    cover = shrink_polygon(points, COVER_SHRINK_FACTOR)
    text_polygon = shrink_polygon(points, TEXT_SHRINK_FACTOR)
    background, fill = get_bubble_colors(image, cover)

    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(text_polygon, fill=255)
    reverse_mask = Image.new("L", image.size, 255)
    ImageDraw.Draw(reverse_mask).polygon(cover, fill=0)

    # Original art with the text region blanked out to the bubble colour
    canvas = Image.new("RGBA", image.size, (*background, 255))
    canvas.paste(image.convert("RGBA"), (0, 0), reverse_mask)

    spans = _row_spans(mask)
    if len(words) <= 5 and any("!" in word for word in words):
        font_path = BANGERS_FONT_PATH
        largest = _largest_fitting_size(
            image, spans, words, font_path, max(image.size)
        )
        size = max(1, round(largest * 0.65))
    else:
        font_path = FONT_PATH
        size = _fit_font_size(image, spans, words, font_size)
    font = ImageFont.truetype(str(font_path), size)

    lines = _best_layout(image, spans, text_polygon, words, font)
    if lines is not None:
        _draw_words(canvas, lines, font, fill=fill)
    return canvas


def _save_patch_debug(
    crop: Image.Image,
    patched_crop: Image.Image,
    section_index: int,
    bubble_index: int,
) -> None:
    """Write a bubble's source crop next to its patched result for inspection."""
    config.PATCH_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{section_index:03d}_{bubble_index:03d}"
    crop.save(config.PATCH_DEBUG_DIR / f"crop_{stem}.png")
    patched_crop.save(config.PATCH_DEBUG_DIR / f"patched_{stem}.png")


def patch_sections(
    sections: list[Section], translations: list[str], debug: bool = False
) -> list[Image.Image]:
    """Draw the translated text into each bubble, walking the chapter with a
    single pointer so bubble and translation order stay aligned.

    Returns one patched image per section; the caller decides where to save.
    In debug mode each bubble crop and its patched version are also written to
    debug/patched, so the fit can be checked without opening the whole HTML page.
    """
    font_size = search_default_font_size(sections, translations)
    pointer = 0
    patched_sections = []
    for section_index, section in enumerate(sections):
        patched = section.image.copy()
        for bubble_index, item in enumerate(section.bubbles):
            box, polygon, _ = item
            x1, y1, x2, y2 = (float(value) for value in box)
            crop = section.image.crop((x1, y1, x2, y2))
            points = [(x - x1, py - y1) for x, py in polygon]

            translation = translations[pointer]
            pointer += 1
            if punctuation_only(translation):
                continue
            words = translation.split()

            patched_crop = draw_text(words, crop, points, font_size)
            if debug:
                _save_patch_debug(crop, patched_crop, section_index, bubble_index)

            # Only paste inside this bubble's cover polygon: overlapping bubble
            # boxes would otherwise copy original art back over an earlier patch.
            cover_mask = Image.new("L", crop.size, 0)
            ImageDraw.Draw(cover_mask).polygon(
                shrink_polygon(points, COVER_SHRINK_FACTOR), fill=255
            )
            patched.paste(patched_crop, (int(x1), int(y1)), cover_mask)

        patched_sections.append(patched)

    return patched_sections


def save_html(sections: list[Image.Image], path: Path = HTML_PATH) -> None:
    """Write every patched section into a single HTML page, top to bottom, in order."""
    if not sections:
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    images = []
    for section in sections:
        buffer = BytesIO()
        section.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        images.append(f'<img src="data:image/png;base64,{encoded}" alt="">')

    document = textwrap.dedent(
        f"""\
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>{path.stem}</title>
        <style>
          body {{ margin: 0; background: #111; }}
          img {{ display: block; width: 100%; max-width: 900px; margin: 0 auto; }}
        </style>
        </head>
        <body>
        {"".join(images)}
        </body>
        </html>
        """
    )
    path.write_text(document, encoding="utf-8")
