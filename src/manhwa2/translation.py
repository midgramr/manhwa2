"""Chapter language detection and translation via OpenRouter vision/text models."""

import base64
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import cast

import Vision
from openrouter import OpenRouter
from openrouter.components import ChatFormatJSONSchemaConfig, ChatJSONSchemaConfig
from PIL import Image

from manhwa2.config import DEBUG_DIR, LANGUAGE_PROMPT_PATH, OPENROUTER_MODEL, PROMPT_PATH
from manhwa2.types import Section, StoryContext, TranslationResult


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


def _translation_pair_block(index: int, text: str, translation: str) -> str:
    """Format one source/translation pair for eyeballing in debug runs."""
    return f"[{index:03d}]\n  src: {text}\n  dst: {translation}\n\n"


def _story_context_block(section_index: int, context: StoryContext) -> str:
    """Format one section's updated story context for eyeballing in debug runs."""
    body = json.dumps(context.model_dump(), ensure_ascii=False, indent=2)
    return f"[section {section_index:03d}]\n{body}\n\n"


def _parse_translation_result(content: str) -> TranslationResult:
    """Parse the model's JSON reply, tolerating extra fields and markdown fences."""
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end < start:
        raise ValueError(f"Model returned no JSON object: {content!r}")
    data = json.loads(content[start:end + 1])

    # Models occasionally emit null for empty lists; normalise before validation.
    context = data.get("story_context")
    if isinstance(context, dict):
        for key in ("characters", "recent_speakers", "open_threads"):
            if context.get(key) is None:
                context[key] = []
        if context.get("scene") is None:
            context["scene"] = ""
    for line in data.get("lines", []):
        if isinstance(line, dict) and line.get("translation") is None:
            line["translation"] = ""

    return TranslationResult.model_validate(data, extra="ignore")


def translate_chapter(sections: list[Section], debug: bool = False) -> list[str]:
    """Translate a chapter section by section, carrying story context forward.

    Each request sends the current section image, its parsed text lines and the
    story context from the previous section. The response holds the section's
    translations and an updated context block for the next request. Sections
    with no bubbles are skipped so the context is not disturbed by empty pages.

    In debug mode each completed section is appended immediately to
    data/debug/translation.txt and data/debug/story_context.txt, so partial
    runs can be inspected even if a later section fails.
    """
    template = PROMPT_PATH.read_text()
    context = StoryContext(
        scene="",
        characters=[],
        recent_speakers=[],
        open_threads=[],
    )

    translations: list[str] = []
    next_line = 0

    translation_file = context_file = None
    if debug:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        translation_file = (DEBUG_DIR / "translation.txt").open("w")
        context_file = (DEBUG_DIR / "story_context.txt").open("w")

    try:
        with OpenRouter(api_key=os.environ["OPENROUTER_API_KEY"]) as client:
            for section_index, section in enumerate(sections):
                if not section.texts:
                    continue

                values = {
                    "context": json.dumps(context.model_dump(), ensure_ascii=False),
                    "text": json.dumps({"lines": section.texts}, ensure_ascii=False),
                }
                prompt = re.sub(
                    r"\{(context|text)\}", lambda match: values[match.group(1)], template
                )

                schema = TranslationResult.model_json_schema()
                lines = schema["properties"]["lines"]
                lines["minItems"] = len(section.texts)
                lines["maxItems"] = len(section.texts)

                response = client.chat.send(
                    model=OPENROUTER_MODEL,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": _image_data_url(section.image)},
                            },
                        ],
                    }],
                    provider={"require_parameters": True},
                    reasoning_effort="low",
                    presence_penalty=1.5,
                    temperature=0.3,
                    top_p=0.95,
                    response_format=ChatFormatJSONSchemaConfig(
                        type="json_schema",
                        json_schema=ChatJSONSchemaConfig(
                            name="section_translation",
                            strict=True,
                            schema_=schema,
                        ),
                    ),
                )
                content = cast(str, response.choices[0].message.content)
                result = _parse_translation_result(content)

                context = result.story_context
                section_translations = [line.translation for line in result.lines]
                translations.extend(section_translations)

                if debug:
                    assert translation_file is not None and context_file is not None
                    for text, translation in zip(section.texts, section_translations):
                        translation_file.write(
                            _translation_pair_block(next_line, text, translation)
                        )
                        next_line += 1
                    translation_file.flush()
                    context_file.write(_story_context_block(section_index, context))
                    context_file.flush()
    finally:
        if translation_file is not None:
            translation_file.close()
        if context_file is not None:
            context_file.close()

    return translations
