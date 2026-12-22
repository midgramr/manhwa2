"""Chapter language detection and translation via OpenRouter vision/text models."""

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
from PIL import Image

from manhwa2 import config
from manhwa2.config import LANGUAGE_PROMPT_PATH, OPENROUTER_MODEL, PROMPT_PATH
from manhwa2.types import TranslationResult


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
        reasoning_effort="medium",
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


def _write_translation_pairs(texts: list[str], translations: list[str]) -> None:
    """Write each source text next to its translation for eyeballing in debug runs."""
    config.TEXT_DIR.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"[{index:03d}]\n  src: {text}\n  dst: {translation}"
        for index, (text, translation) in enumerate(zip(texts, translations))
    ]
    (config.TEXT_DIR / "translation.txt").write_text("\n\n".join(blocks) + "\n")


def translate_chapter(texts: list[str], debug: bool = False) -> list[str]:
    """Translate a whole chapter in one request, one bubble per line.

    The chapter is sent as a JSON object with a single `lines` array; the
    response schema fixes minItems/maxItems to the input length so the model
    returns exactly the same number of lines, in the same order.

    In debug mode the source/translation pairs are also written to
    data/debug/translation.txt, so a run can be inspected without patching.
    """
    template = PROMPT_PATH.read_text()
    prompt = template.format(text=json.dumps({"lines": texts}, ensure_ascii=False))

    schema = TranslationResult.model_json_schema()
    lines = schema["properties"]["lines"]
    lines["minItems"] = len(texts)
    lines["maxItems"] = len(texts)

    with OpenRouter(api_key=os.environ["OPENROUTER_API_KEY"]) as client:
        for attempt in range(2):
            attempt_prompt = prompt
            if attempt:
                attempt_prompt += (
                    "\n\nYour previous reply had an empty translation or did not "
                    "contain exactly one entry per input line. Return exactly "
                    f"{len(texts)} entries in the same order, each with a non-empty "
                    "English translation, including short or unaccented OCR variants."
                )
            response = client.chat.send(
                model=OPENROUTER_MODEL,
                messages=[{"role": "user", "content": attempt_prompt}],
                provider={"require_parameters": True},
                reasoning_effort="medium",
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
            invalid = [
                index
                for index, line in enumerate(translation)
                if not line.strip()
            ]
            if len(translation) == len(texts) and not invalid:
                break
            if attempt == 1:
                if len(translation) != len(texts):
                    raise ValueError(
                        f"Expected {len(texts)} translations, got {len(translation)}"
                    )
                raise ValueError(
                    f"Empty translation for input lines {invalid}: "
                    f"{[texts[index] for index in invalid]!r}"
                )

    if debug:
        _write_translation_pairs(texts, translation)

    return translation
