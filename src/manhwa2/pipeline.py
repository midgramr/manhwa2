"""Comic-bubble OCR and text-replacement pipeline."""

import base64
import json
import os
import statistics
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
import shapely
import torch
import Vision
from ocrmac import ocrmac
from openrouter import OpenRouter
from openrouter.components import ChatFormatJSONSchemaConfig, ChatJSONSchemaConfig
from PIL import Image, ImageDraw, ImageFont
from shapely import Polygon
from ultralytics import YOLO
from ultralytics.engine.results import Results

from manhwa2.helpers import UnionFind
from manhwa2.types import BubbleResult, ParseResult, Section, TranslationResult

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
FONT_PATH = ROOT / "fonts" / "animeace2_reg.ttf"
PROMPT_PATH = ROOT / "prompts" / "translate.txt"
VERIFY_PROMPT_PATH = ROOT / "prompts" / "verify.txt"
LANGUAGE_PROMPT_PATH = ROOT / "prompts" / "language.txt"
DATA_DIR = ROOT / "data"
CROP_DIR = DATA_DIR / "crops"
DEBUG_DIR = DATA_DIR / "debug"
PDF_PATH = DATA_DIR / "chapter.pdf"

# testing: dump the box and segment model inferences as annotated PNGs
SAVE_INFERENCES = True

# model1: bounding boxes on arbitrarily tall panels, drives sectioning
BOX_MODEL = "comic-speech-bubble-detector"
# model2: YOLO11n-seg bubble boxes + pixel masks, trained at 1600x1600
SEG_MODEL = "manga109-segmentation-bubble"

SECTION_HEIGHT = 1600
BOX_CONF = 0.75
BOX_IMGSZ = 1024
SEG_CONF = 0.75
SEG_IMGSZ = 1280
MASK_BATCH = 16

# best available accelerator
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print("Inference device:", DEVICE)

OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1017"

def _supported_language_codes() -> tuple[str, ...]:
    """Languages Apple Vision's accurate recogniser supports on this machine."""
    request = Vision.VNRecognizeTextRequest.alloc().init()
    languages, _ = request.supportedRecognitionLanguagesAndReturnError_(None)
    return tuple(languages)


# These are the exact strings ocrmac accepts for language_preference.
LANGUAGE_CODES = _supported_language_codes()


DEFAULT_FONT_SIZE = 20
SHRINK_FACTOR = 0.90

_MODEL_CACHE: dict[str, YOLO] = {}


def load_model(name: str) -> YOLO:
    """Load YOLO weights from models/<name>.pt, caching the result."""
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = YOLO(str(MODELS_DIR / f"{name}.pt"))
    return _MODEL_CACHE[name]


def download_panels(urls: list[str]) -> list[BytesIO]:
    """Download every URL in parallel, preserving the input order."""

    def fetch(url: str) -> BytesIO:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request) as response:
            return BytesIO(response.read())

    with ThreadPoolExecutor() as pool:
        return list(pool.map(fetch, urls))


def _crop_span(
    images: list[Image.Image], offsets: list[int], top: float, bottom: float
) -> Image.Image:
    """Crop one global [top, bottom) span, stitching across image boundaries."""
    span = Image.new("RGB", (images[0].size[0], round(bottom - top)))
    y = 0
    for image, offset in zip(images, offsets):
        image_bottom = offset + image.size[1]
        start = max(top, offset)
        end = min(bottom, image_bottom)
        if start >= end:
            continue
        piece = image.crop((0, round(start - offset), image.size[0], round(end - offset)))
        span.paste(piece, (0, y))
        y += piece.size[1]
    return span


def _save_inference_image(result: Results, path: Path) -> None:
    """Render a model result over its source image and write it to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    result.plot(pil=True).save(path)


def section_panel(images: list[Image.Image]) -> list[Image.Image]:
    """Split a chapter into fixed-height vertical sections without cutting a bubble.

    The images are treated as one continuous strip: a section that runs past
    the bottom of an image continues into the top of the next. The sweep starts
    each section at the fixed target height, then extends the cut to the
    furthest end of every bubble that starts before it, so no bubble is split.
    """
    if not images:
        return []

    model = load_model(BOX_MODEL)
    boxes = []
    offsets = []
    offset = 0
    for index, image in enumerate(images):
        offsets.append(offset)
        result = cast(
            list[Results],
            model.predict(source=image, conf=BOX_CONF, imgsz=BOX_IMGSZ, device=DEVICE, rect=True, verbose=False)
        )[0]
        if SAVE_INFERENCES:
            _save_inference_image(result, DEBUG_DIR / f"boxes_{index:03d}.png")
        for item in result.summary():
            box = item["box"]
            boxes.append(
                {**box, "y1": box["y1"] + offset, "y2": box["y2"] + offset}
            )
        offset += image.size[1]
    height = offset

    boxes.sort(key=lambda box: box["y1"])

    prev_y = 0.0
    i = 0
    sections = []
    while prev_y < height:
        # Start from the fixed-height target, then extend it to the furthest
        # end of every bubble starting before the cut, so none is split open.
        cut = min(prev_y + SECTION_HEIGHT, height)
        while i < len(boxes) and boxes[i]["y1"] < cut:
            cut = max(cut, min(boxes[i]["y2"], height))
            i += 1

        sections.append(_crop_span(images, offsets, prev_y, cut))
        prev_y = cut

    return sections


def crop_bubbles(sections: list[Image.Image], base_index: int = 0) -> list[list[dict]]:
    """Run the segmentation model on a batch of sections and return bubble detections per section."""
    model = load_model(SEG_MODEL)
    results = cast(
        list[Results],
        model.predict(source=sections, conf=SEG_CONF, imgsz=SEG_IMGSZ, device=DEVICE, rect=True, verbose=False)
    )
    batches = []
    for index, result in enumerate(results):
        if SAVE_INFERENCES:
            _save_inference_image(result, DEBUG_DIR / f"segments_{base_index + index:03d}.png")
        bubbles = result.summary()
        bubbles.sort(key=lambda item: (item["box"]["y1"], item["box"]["x1"]))
        batches.append(bubbles)
    return batches


def _image_data_url(image: Image.Image) -> str:
    """Encode a crop as a base64 PNG data URL for a vision request."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


def _request_language(client: OpenRouter, image: Image.Image) -> str:
    """Ask the model for the language of a single bubble crop."""
    response = client.chat.send(
        model=OPENROUTER_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": LANGUAGE_PROMPT_PATH.read_text()},
                {"type": "image_url", "image_url": {"url": _image_data_url(image)}},
            ],
        }],
        presence_penalty=1.5,
        provider={"require_parameters": True},
        reasoning_effort="low",
        temperature=0.0,
        response_format=ChatFormatJSONSchemaConfig(
            type="json_schema",
            json_schema=ChatJSONSchemaConfig(
                name="language_detection",
                strict=True,
                schema_={
                    "type": "object",
                    "properties": {
                        "language": {
                            "type": "string",
                            "enum": [*LANGUAGE_CODES, "unknown"],
                        }
                    },
                    "required": ["language"],
                    "additionalProperties": False,
                },
            ),
        ),
    )
    content = cast(str, response.choices[0].message.content)
    language = json.loads(content)["language"]
    if language not in LANGUAGE_CODES and language != "unknown":
        raise ValueError(f"Model returned unsupported language code: {language!r}")
    return language


def detect_language(crops: list[Image.Image]) -> str:
    """Detect the chapter language from up to five bubble crops.

    One request per crop runs concurrently; the result with a strict majority
    wins. Raises if the votes are split or if "unknown" wins.
    """
    with OpenRouter(api_key=os.environ["OPENROUTER_API_KEY"]) as client:
        with ThreadPoolExecutor(max_workers=len(crops)) as pool:
            votes = list(pool.map(lambda crop: _request_language(client, crop), crops))

    language, count = Counter(votes).most_common(1)[0]
    if count * 2 <= len(votes):
        raise ValueError(f"No majority language from votes: {votes}")
    if language == "unknown":
        raise ValueError(f"Could not determine the chapter language: {votes}")
    return language


def parse_text(
    image: Image.Image,
    language: str,
    points: list[tuple[float, float]] | None = None,
) -> BubbleResult:
    """OCR a bubble crop with Apple's Vision framework and return its verdict and text.

    When `points` is given, pixels outside that text polygon are painted white
    first, so neighbouring art or bubble edges cannot confuse the OCR model.

    Every recognised line counts, regardless of Vision's confidence; a crop with
    no text at all is reported as not a bubble.
    """
    if points:
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).polygon(points, fill=255)
        isolated = Image.new("RGB", image.size, "white")
        isolated.paste(image.convert("RGB"), mask=mask)
        image = isolated

    lines = ocrmac.OCR(image, detail=False, language_preference=[language]).recognize()
    text = " ".join(lines).strip()
    return BubbleResult(is_bubble=bool(text), parsed_text=text)


def parse_bubbles(images: list[Image.Image]) -> ParseResult:
    """Segment the chapter into sections and OCR every bubble without drawing anything.

    Returns the parsed text of every bubble in reading order, plus the Section
    objects patch_sections consumes: each Section keeps its image and the raw
    crop_bubbles detections for it.
    """
    texts: list[str] = []

    # Segment the whole chapter first, then run the mask model over flat batches
    # of sections; detections stay aligned with the section list.
    sections = section_panel(images)

    detections: list[list[dict]] = []
    for start in range(0, len(sections), MASK_BATCH):
        detections.extend(crop_bubbles(sections[start:start + MASK_BATCH], base_index=start))

    # Collect every candidate crop in reading order before OCR, so the language
    # can be detected from the first five bubbles and reused for the whole chapter.
    candidates: list[tuple[int, Image.Image, list[tuple[float, float]], dict]] = []
    for section_index, section in enumerate(sections):
        for item in detections[section_index]:
            box = item["box"]
            crop = section.crop((box["x1"], box["y1"], box["x2"], box["y2"]))

            # Bubble mask coordinates are in section space; shift them into crop space
            segments = item["segments"]
            points = [
                (x - box["x1"], y - box["y1"])
                for x, y in zip(segments["x"], segments["y"])
            ]
            candidates.append((section_index, crop, points, item))

    language = detect_language([crop for _, crop, _, _ in candidates[:5]])

    selected = [Section(image=section, bubbles=[]) for section in sections]
    for section_index, crop, points, item in candidates:
        verdict = parse_text(crop, language, points)
        if verdict.is_bubble:
            texts.append(verdict.parsed_text)
            selected[section_index].bubbles.append(item)

    return ParseResult(texts=texts, sections=selected)


def translate_chapter(texts: list[str]) -> list[str]:
    """Translate a whole chapter in one request, one bubble per line.

    The chapter is sent as a JSON object with a single `lines` array; the
    response schema fixes minItems/maxItems to the input length so the model
    returns exactly the same number of lines, in the same order.
    """
    template = PROMPT_PATH.read_text()
    prompt = template.format(text=json.dumps({"lines": texts}, ensure_ascii=False))

    schema = TranslationResult.model_json_schema()
    lines = schema["properties"]["lines"]
    lines["minItems"] = len(texts)
    lines["maxItems"] = len(texts)

    with OpenRouter(api_key=os.environ["OPENROUTER_API_KEY"]) as client:
        response = client.chat.send(
            model=OPENROUTER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            provider={"require_parameters": True},
            reasoning_effort="low",
            presence_penalty=1.5,
            temperature=0.3,
            top_p=0.95,
            response_format=ChatFormatJSONSchemaConfig(
                type="json_schema",
                json_schema=ChatJSONSchemaConfig(
                    name="chapter_translation",
                    strict=True,
                    schema_=schema,
                ),
            ),
        )
    content = cast(str, response.choices[0].message.content)
    result = TranslationResult.model_validate_json(content)

    translation = [line.translation for line in result.lines]

    # print("raw:", "\n\n".join(texts), sep='\n')
    # print("translated:", "\n\n".join(translation), sep='\n')
    return translation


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
