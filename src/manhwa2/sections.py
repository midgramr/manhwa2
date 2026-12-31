"""Downloading panels and splitting chapters into bubble-safe sections."""

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from PIL import Image

from manhwa2 import config
from manhwa2.models import load_model

# Pixels from an image edge that count as touching it: a bubble this close to
# the bottom seam was cut off by the image boundary, not finished.
EDGE_MARGIN = 5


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


def _save_inference_image(result, path: Path) -> None:
    """Write a model result's built-in annotated image to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(path))


def _save_sections(sections: list[Image.Image]) -> None:
    """Write each cropped section as a plain PNG, without model overlays."""
    config.SECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for index, section in enumerate(sections):
        section.save(config.SECTIONS_DIR / f"section_{index:03d}.png")


def _predict(model, images: list[Image.Image], batch: int, **kwargs) -> list:
    """Run predict in explicit batches.

    Required because ultralytics puts a whole list of PIL images into one batch.
    """
    results = []
    for start in range(0, len(images), batch):
        results.extend(model.predict(images[start : start + batch], **kwargs))
    return results


def _split_panel(image: Image.Image) -> list[Image.Image]:
    """Slice a panel into SECTION_HEIGHT-tall chunks; the last chunk may be shorter."""
    return [
        image.crop(
            (0, top, image.size[0], min(top + config.SECTION_HEIGHT, image.size[1]))
        )
        for top in range(0, image.size[1], config.SECTION_HEIGHT)
    ]


def section_panel(images: list[Image.Image], debug: bool = False) -> list[Image.Image]:
    """Split a chapter into SECTION_HEIGHT-tall vertical sections, extending cuts
    so no detected bubble is split in half.

    If a cut lands near a chunk seam where a bubble ends flush against the seam,
    the cut continues past that bubble instead of stopping mid-bubble.
    """
    if not images:
        return []

    images = [chunk for image in images for chunk in _split_panel(image)]

    model = load_model(config.SEG_MODEL)
    results = _predict(
        model,
        images,
        batch=config.MASK_BATCH,
        conf=config.SEG_CONF,
        iou=config.SEG_IOU,
        imgsz=config.SEG_IMGSZ,
        device=config.DEVICE,
        rect=True,
        retina_masks=True,
        verbose=False,
    )
    boxes = []
    offsets = []
    offset = 0
    for index, (image, result) in enumerate(zip(images, results)):
        offsets.append(offset)
        if debug:
            _save_inference_image(result, config.DETECTIONS_DIR / f"boxes_{index:03d}.png")
        for xyxy, cls in zip(result.boxes.xyxy, result.boxes.cls):
            if int(cls) != config.SEG_BUBBLE_CLASS:
                continue
            x1, y1, x2, y2 = xyxy.tolist()
            boxes.append((x1, y1 + offset, x2, y2 + offset))
        offset += image.size[1]
    height = offset
    # Strip coordinates of every chunk's bottom edge, i.e. of each seam.
    seams = [offset + image.size[1] for offset, image in zip(offsets, images)]

    boxes.sort(key=lambda box: box[1])

    prev_y = 0.0
    i = 0
    sections = []
    while prev_y < height:
        # Start from the fixed-height target, then extend it to the furthest
        # end of every bubble starting before the cut, so none is split open.
        cut = min(prev_y + config.SECTION_HEIGHT, height)
        while i < len(boxes) and boxes[i][1] < cut:
            cut = max(cut, min(boxes[i][3], height))
            i += 1

        # A cut landing on a seam with a bubble ending flush against it means
        # the seam split that bubble, so the rest of it sits in the next image.
        # Carry the cut over the seam and past that bubble, so it stays whole.
        seam = next((edge for edge in seams if abs(edge - cut) <= EDGE_MARGIN), None)
        if seam is not None and any(
            abs(box[3] - seam) <= EDGE_MARGIN for box in boxes
        ):
            while i < len(boxes) and boxes[i][1] <= seam + EDGE_MARGIN:
                cut = max(cut, min(boxes[i][3], height))
                i += 1

        sections.append(_crop_span(images, offsets, prev_y, cut))
        prev_y = cut

    if debug:
        _save_sections(sections)

    return sections


def crop_bubbles(
    sections: list[Image.Image],
    base_index: int = 0,
    debug: bool = False,
    batch: int = config.MASK_BATCH,
) -> list[list[tuple]]:
    """Detect bubbles in each section and return `(box, polygon, confidence)`
    detections per section, sorted in reading order."""
    model = load_model(config.SEG_MODEL)
    results = _predict(
        model,
        sections,
        batch=batch,
        conf=config.SEG_CONF,
        iou=config.SEG_IOU,
        imgsz=config.SEG_IMGSZ,
        device=config.DEVICE,
        rect=True,
        retina_masks=True,
        verbose=False,
    )
    batches = []
    for index, result in enumerate(results):
        if debug:
            _save_inference_image(
                result,
                config.DETECTIONS_DIR / f"segments_{base_index + index:03d}.png",
            )
        boxes = result.boxes
        masks = result.masks
        bubbles = []
        for index in range(len(boxes)):
            if int(boxes.cls[index]) != config.SEG_BUBBLE_CLASS:
                continue
            box = boxes.xyxy[index].cpu().numpy()
            if masks is not None:
                polygon = masks.xy[index]
            else:
                x1, y1, x2, y2 = box
                polygon = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            bubbles.append((box, polygon, float(boxes.conf[index])))
        bubbles.sort(key=lambda item: (item[0][1], item[0][0]))
        batches.append(bubbles)
    return batches
