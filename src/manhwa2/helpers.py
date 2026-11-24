"""Comic-bubble OCR and text-replacement pipeline."""

import base64
import os
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
import shapely
import torch
from openrouter import OpenRouter
from PIL import Image, ImageDraw, ImageFont
from shapely import Polygon
from ultralytics import YOLO
from ultralytics.engine.results import Results

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
FONT_PATH = ROOT / "fonts" / "animeace2_reg.ttf"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "patched_inputs"

# model1: bounding boxes on arbitrarily tall panels
# model2: exact pixel masks, only accurate at ~1280px tall inputs
BOX_MODEL = "comic-speech-bubble-detector"
MASK_MODEL = "comic-panels-and-text-detect"

SECTION_HEIGHT = 1280
BOX_CONF = 0.75
BOX_IMGSZ = 1024
MASK_CONF = 0.75
MASK_IMGSZ = 1280

# best available accelerator
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print("Inference device:", DEVICE)

VLM_MODEL = "deepseek/deepseek-v4.1-flash"
VLM_PROMPT = (
    "Parse the text inside the comic bubble(s). "
    "Respond with only the translated text."
)

DEFAULT_FONT_SIZE = 24
SHRINK_FACTOR = 0.90

_MODEL_CACHE: dict[str, YOLO] = {}


def load_model(name: str) -> YOLO:
    """Load YOLO weights from models/<name>.pt, caching the result."""
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = YOLO(str(MODELS_DIR / f"{name}.pt"))
    return _MODEL_CACHE[name]


def segment_panel(image: Image.Image) -> list[Image.Image]:
    """Split a panel into ~1280px vertical sections without cutting a bubble.

    Bubble y-intervals from the box model become open/close events; the sweep
    tracks how many bubbles are open and extends a section past its target
    height until no bubble straddles the boundary.
    """
    model = load_model(BOX_MODEL)
    result = cast(
        list[Results],
        model.predict(source=image, conf=BOX_CONF, imgsz=BOX_IMGSZ, device=DEVICE)
    )[0]
    boxes = [item["box"] for item in result.summary()]

    events = []
    for box in boxes:
        events.append((box["y1"], 1))
        events.append((box["y2"], -1))
    events.sort()

    height = image.size[1]
    prev_y, y = 0.0, 0.0
    i, open_bubbles = 0, 0
    sections = []
    while y < height:
        need = SECTION_HEIGHT - (y - prev_y)
        target = y + need

        # Extend the current segment past the target if a bubble straddles it
        if i < len(events) and target > events[i][0]:
            while i < len(events):
                open_bubbles += events[i][1]
                y = events[i][0]
                i += 1
                if open_bubbles == 0 and y >= target:
                    break

        y = max(y, min(target, height))
        sections.append(image.crop((0, prev_y, image.size[0], y)))
        prev_y = y

    return sections


def crop_bubbles(segment: Image.Image) -> list[dict]:
    """Run the mask model on a section and return its text detections."""
    model = load_model(MASK_MODEL)
    result = cast(
        list[Results],
        model.predict(source=segment, conf=MASK_CONF, imgsz=MASK_IMGSZ, device=DEVICE)
    )[0]
    return [item for item in result.summary() if item["name"] == "text"]


def parse_text(image: Image.Image) -> str:
    """Send a bubble crop to the VLM and return the parsed text."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    image_url = f"data:image/png;base64,{b64}"

    with OpenRouter(api_key=os.environ["OPENROUTER_API_KEY"]) as client:
        response = client.chat.send(
            model=VLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": VLM_PROMPT},
                    ],
                }
            ],
        )
    return cast(str, response.choices[0].message.content)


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


def _draw_words(image, spans, words, font, min_y, dry_run=False) -> bool:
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
                draw.text((x, y), word, font=font, fill="black")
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


def _fit_font_size(image, spans, words) -> int:
    """Try the default font size. If it doesn't fit, binary search the largest that can fit."""
    font = ImageFont.truetype(str(FONT_PATH), DEFAULT_FONT_SIZE)
    if _find_first_drawable_y(image, spans, words, font) is not None:
        return DEFAULT_FONT_SIZE

    lo, hi = 1, DEFAULT_FONT_SIZE - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        font = ImageFont.truetype(str(FONT_PATH), mid)
        if _find_first_drawable_y(image, spans, words, font) is not None:
            lo = mid
        else:
            hi = mid - 1

    return min(int(lo), DEFAULT_FONT_SIZE)


def draw_text(words: list[str], image: Image.Image, points: list[tuple[float, float]]) -> Image.Image:
    """Erase the original text inside `points` and draw `words` in its place.

    `points` is the bubble polygon in `image` coordinates. Picks the y-level by
    binary-searching the largest offset at which the text still fits, then
    ternary-searching the offset that centres it vertically.
    """
    points = shrink_polygon(points)

    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    reverse_mask = Image.new("L", image.size, 255)
    ImageDraw.Draw(reverse_mask).polygon(points, fill=0)

    # Original art with the text region blanked out to white
    # TODO: handle when the bubble background isn't white
    canvas = Image.new("RGBA", image.size, (255, 255, 255, 255))
    canvas.paste(image.convert("RGBA"), (0, 0), reverse_mask)

    spans = _row_spans(mask)
    font = ImageFont.truetype(str(FONT_PATH), _fit_font_size(image, spans, words))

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

    _draw_words(canvas, spans, words, font, min_y=l)
    return canvas


def patch_segment(segment: Image.Image) -> Image.Image:
    """Replace every text bubble in a panel section with its translation."""
    patched = segment.copy()
    for item in crop_bubbles(segment):
        box = item["box"]
        crop = segment.crop((box["x1"], box["y1"], box["x2"], box["y2"]))

        words = parse_text(crop).split()
        points = [
            (x - box["x1"], y - box["y1"])
            for x, y in zip(item["segments"]["x"], item["segments"]["y"])
        ]

        patched.paste(draw_text(words, crop, points), (int(box["x1"]), int(box["y1"])))

    return patched


def patch_panel(path: str | Path) -> Path:
    """Patch a comic panel end-to-end and save it to patched_inputs/."""
    path = Path(path)
    image = Image.open(path)

    patched = Image.new(image.mode, image.size)
    y = 0
    for section in segment_panel(image):
        section = patch_segment(section)
        patched.paste(section, (0, y))
        y += section.size[1]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{path.stem}-patched{path.suffix}"
    patched.save(out_path)
    return out_path
