"""Turning downloaded panels into sections, bubble crops and parsed text."""

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import cast

from ocrmac import ocrmac
from PIL import Image, ImageDraw
from ultralytics.engine.results import Results

from manhwa2.config import (
    BOX_CONF,
    BOX_IMGSZ,
    BOX_MODEL,
    DEBUG_DIR,
    DEVICE,
    MASK_BATCH,
    SECTION_HEIGHT,
    SECTIONS_DIR,
    SEG_BUBBLE_CLASS,
    SEG_CONF,
    SEG_IMGSZ,
    SEG_IOU,
    SEG_MODEL,
)
from manhwa2.models import load_model
from manhwa2.translation import detect_language
from manhwa2.types import BubbleResult, ParseResult, Section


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


def _save_sections(sections: list[Image.Image]) -> None:
    """Write each cropped section as a plain PNG, without model overlays."""
    SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for index, section in enumerate(sections):
        section.save(SECTIONS_DIR / f"section_{index:03d}.png")


def section_panel(images: list[Image.Image], debug: bool = False) -> list[Image.Image]:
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
        if debug:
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

    if debug:
        _save_sections(sections)

    return sections


def crop_bubbles(
    sections: list[Image.Image], base_index: int = 0, debug: bool = False
) -> list[list[dict]]:
    """Run the segmentation model on a batch of sections and return bubble detections per section."""
    model = load_model(SEG_MODEL)
    results = cast(
        list[Results],
        model.predict(
            source=sections,
            conf=SEG_CONF,
            iou=SEG_IOU,
            imgsz=SEG_IMGSZ,
            device=DEVICE,
            rect=True,
            retina_masks=True,
            verbose=False,
        )
    )
    batches = []
    for index, result in enumerate(results):
        if debug:
            _save_inference_image(result, DEBUG_DIR / f"segments_{base_index + index:03d}.png")
        bubbles = [item for item in result.summary() if item["class"] == SEG_BUBBLE_CLASS]
        bubbles.sort(key=lambda item: (item["box"]["y1"], item["box"]["x1"]))
        batches.append(bubbles)
    return batches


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


def parse_bubbles(images: list[Image.Image], debug: bool = False) -> ParseResult:
    """Segment the chapter into sections and OCR every bubble without drawing anything.

    Returns the parsed text of every bubble in reading order, plus the Section
    objects patch_sections consumes: each Section keeps its image and the raw
    crop_bubbles detections for it.

    In debug mode only the bubble inferences and sectioning run; the saved
    artifacts are the point, so language detection and OCR are skipped and an
    empty result is returned.
    """
    texts: list[str] = []

    # Segment the whole chapter first, then run the mask model over flat batches
    # of sections; detections stay aligned with the section list.
    sections = section_panel(images, debug=debug)

    detections: list[list[dict]] = []
    for start in range(0, len(sections), MASK_BATCH):
        detections.extend(
            crop_bubbles(sections[start:start + MASK_BATCH], base_index=start, debug=debug)
        )

    if debug:
        return ParseResult(texts=[], sections=[])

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
