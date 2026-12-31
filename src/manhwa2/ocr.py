"""Reading bubble text and chapter language with Apple's Vision OCR and an OpenRouter model."""

import base64
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import cast

import Vision
from openrouter import OpenRouter
from openrouter.components import ChatFormatJSONSchemaConfig, ChatJSONSchemaConfig
from PIL import Image, ImageDraw
from ocrmac import ocrmac

from manhwa2 import config
from manhwa2.config import LANGUAGE_DETECTION_MODEL, LANGUAGE_PROMPT_PATH
from manhwa2.sections import crop_bubbles, section_panel
from manhwa2.types import BubbleResult, ParseResult, Section


def parse_text(
    image: Image.Image,
    language: str,
    points: list[tuple[float, float]] | None = None,
) -> BubbleResult:
    """OCR a bubble crop with Apple's Vision framework and return whether it
    contains a bubble plus its text.

    `points`, when given, is the bubble's text polygon; pixels outside it are
    blanked so surrounding art can't confuse the OCR.
    """
    if points:
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).polygon(points, fill=255)
        isolated = Image.new("RGB", image.size, "white")
        isolated.paste(image.convert("RGB"), mask=mask)
        image = isolated

    lines = ocrmac.OCR(image, detail=False, language_preference=[language]).recognize()
    if not lines:
        enlarged = image.resize((image.width * 3, image.height * 3), Image.LANCZOS)
        lines = ocrmac.OCR(
            enlarged, detail=False, language_preference=[language]
        ).recognize()
    text = " ".join(lines).strip()
    return BubbleResult(is_bubble=bool(text), parsed_text=text)


def _supported_language_codes() -> tuple[str, ...]:
    """Languages Apple Vision's accurate recogniser supports on this machine."""
    request = Vision.VNRecognizeTextRequest.alloc().init()
    languages, _ = request.supportedRecognitionLanguagesAndReturnError_(None)
    return tuple(languages)


# These are the exact strings ocrmac accepts for language_preference.
LANGUAGE_CODES = _supported_language_codes()


def _image_data_url(image: Image.Image) -> str:
    """Encode a crop as a base64 PNG data URL for a vision request."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


def _request_language(client: OpenRouter, image: Image.Image) -> str:
    """Ask the model for the language of a single bubble crop."""
    response = client.chat.send(
        model=LANGUAGE_DETECTION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": LANGUAGE_PROMPT_PATH.read_text()},
                {"type": "image_url", "image_url": {"url": _image_data_url(image)}},
            ],
        }],
        provider={"require_parameters": True},
        reasoning_effort="low",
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
    """Detect the chapter language from bubble crops.

    Returns the strict-majority vote, raising if the vote is split or wins
    with "unknown".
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


def parse_bubbles(images: list[Image.Image], debug: bool = False) -> ParseResult:
    """Segment the chapter, OCR every bubble, and return the bubble texts in
    reading order plus the sections `patch_sections` consumes.

    Each returned Section keeps its image and the raw bubble detections that
    contained text. In debug mode bubble inferences, sections and OCR text are
    also saved.
    """
    texts: list[str] = []

    # Segment the whole chapter first, then run the mask model over all
    # sections; detections stay aligned with the section list.
    sections = section_panel(images, debug=debug)
    detections = crop_bubbles(sections, debug=debug)

    # Collect every candidate crop in reading order before OCR, so the language
    # can be detected from the first five bubbles and reused for the whole chapter.
    candidates: list[tuple[int, Image.Image, list[tuple[float, float]], tuple]] = []
    for section_index, section in enumerate(sections):
        for item in detections[section_index]:
            box, polygon, _ = item
            x1, y1, x2, y2 = (float(value) for value in box)
            crop = section.crop((x1, y1, x2, y2))

            # Bubble mask coordinates are in section space; shift them into crop space
            points = [(x - x1, y - y1) for x, y in polygon]
            candidates.append((section_index, crop, points, item))

    language = detect_language([crop for _, crop, _, _ in candidates[:5]])

    selected = [Section(image=section, bubbles=[]) for section in sections]
    ocr_lines: list[str] = []
    for section_index, crop, points, item in candidates:
        verdict = parse_text(crop, language, points)
        if verdict.is_bubble:
            texts.append(verdict.parsed_text)
            selected[section_index].bubbles.append(item)
            ocr_lines.append(f"[{section_index:03d}] {verdict.parsed_text}")

    if debug:
        config.TEXT_DIR.mkdir(parents=True, exist_ok=True)
        (config.TEXT_DIR / "ocr.txt").write_text("\n".join(ocr_lines))

    return ParseResult(texts=texts, sections=selected)
