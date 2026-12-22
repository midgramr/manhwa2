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

from manhwa2 import config
from manhwa2.config import (
    LANGUAGE_PROMPT_PATH,
    OPENROUTER_MODEL,
    OPENROUTER_PROVIDER,
    PROMPT_PATH,
    RETRY_PROMPT_PATH,
    SUMMARY_PROMPT_PATH,
    TRANSLATION_BATCH_SIZE,
    VERIFY_PROMPT_PATH,
)
from manhwa2.helpers import punctuation_only
from manhwa2.types import (
    ChapterFacts,
    CorrectionResult,
    Section,
    StoryContext,
    TranslationResult,
)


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
        provider=OPENROUTER_PROVIDER,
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


def _translation_pair_block(index: int, text: str, translation: str) -> str:
    """Format one source/translation pair for eyeballing in debug runs."""
    return f"[{index:03d}]\n  src: {text}\n  dst: {translation}\n\n"


def _story_context_block(section_index: int, context: StoryContext) -> str:
    """Format one section's updated story context for eyeballing in debug runs."""
    body = json.dumps(context.model_dump(), ensure_ascii=False, indent=2)
    return f"[section {section_index:03d}]\n{body}\n\n"


def _summarize_context(
    client: OpenRouter,
    context_blocks: list[tuple[int, StoryContext]],
    template: str,
) -> ChapterFacts:
    """Condense the forward pass's context blocks into chapter facts."""
    if not context_blocks:
        return ChapterFacts(characters=[], relationships=[], summary="")

    blocks = [
        {"section": section_index, "story_context": context.model_dump()}
        for section_index, context in context_blocks
    ]
    prompt = template.replace(
        "{context_blocks}",
        json.dumps({"blocks": blocks}, ensure_ascii=False),
    )
    response = client.chat.send(
        model=OPENROUTER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        provider=OPENROUTER_PROVIDER,
        reasoning_effort="low",
        presence_penalty=1.5,
        top_p=0.95,
        response_format=ChatFormatJSONSchemaConfig(
            type="json_schema",
            json_schema=ChatJSONSchemaConfig(
                name="chapter_facts",
                strict=True,
                schema_=ChapterFacts.model_json_schema(),
            ),
        ),
    )
    content = cast(str, response.choices[0].message.content)
    return ChapterFacts.model_validate_json(content)


def translate_chapter(sections: list[Section], debug: bool = False) -> list[str]:
    """Translate a chapter in batches of consecutive sections, carrying story context forward.

    Punctuation-only source lines are removed with their bubbles before any
    request is built, so they are never sent to the model and stay untouched
    when patching. Each request sends up to TRANSLATION_BATCH_SIZE section
    images, their parsed text lines and the story context from the previous
    batch. The response holds the batch's translations and an updated context
    block for the next request. Sections with no remaining text are skipped so
    the context is not disturbed by empty pages.

    In debug mode each completed batch is appended immediately to
    debug/text/translation.txt and debug/text/story_context.txt, so partial
    runs can be inspected even if a later batch fails.
    """
    template = PROMPT_PATH.read_text()
    summary_template = SUMMARY_PROMPT_PATH.read_text()
    verify_prompt = VERIFY_PROMPT_PATH.read_text()
    retry_prompt = RETRY_PROMPT_PATH.read_text()
    context = StoryContext(
        scene="",
        characters=[],
        recent_speakers=[],
        open_threads=[],
    )

    translations: list[str] = []
    context_blocks: list[tuple[int, StoryContext]] = []
    next_line = 0

    translation_file = context_file = None
    if debug:
        config.TEXT_DIR.mkdir(parents=True, exist_ok=True)
        translation_file = (config.TEXT_DIR / "translation.txt").open("w")
        context_file = (config.TEXT_DIR / "story_context.txt").open("w")

    for section in sections:
        original_texts = section.texts
        keep = [
            index
            for index, text in enumerate(original_texts)
            if not punctuation_only(text) and not text.strip().isdigit()
        ]
        if len(keep) != len(original_texts):
            section.texts = [original_texts[index] for index in keep]
            if len(section.bubbles) == len(original_texts):
                section.bubbles = [section.bubbles[index] for index in keep]

    numbered_sections = [
        (section_index, section)
        for section_index, section in enumerate(sections)
        if section.texts
    ]

    try:
        with OpenRouter(api_key=os.environ["OPENROUTER_API_KEY"]) as client:
            for batch_start in range(0, len(numbered_sections), TRANSLATION_BATCH_SIZE):
                batch = numbered_sections[
                    batch_start:batch_start + TRANSLATION_BATCH_SIZE
                ]
                all_sources = [
                    text for _, section in batch for text in section.texts
                ]

                indexed_sections = []
                line_index = 0
                for _, section in batch:
                    indexed_lines = []
                    for text in section.texts:
                        indexed_lines.append({"index": line_index, "text": text})
                        line_index += 1
                    indexed_sections.append({"lines": indexed_lines})

                values = {
                    "context": json.dumps(context.model_dump(), ensure_ascii=False),
                    "text": json.dumps(
                        {"sections": indexed_sections},
                        ensure_ascii=False,
                    ),
                }
                prompt = re.sub(
                    r"\{(context|text)\}",
                    lambda match: values[match.group(1)],
                    template,
                )

                schema = TranslationResult.model_json_schema()
                lines = schema["properties"]["lines"]
                lines["minItems"] = len(all_sources)
                lines["maxItems"] = len(all_sources)

                for attempt in range(2):
                    attempt_prompt = prompt
                    if attempt:
                        attempt_prompt += "\n\n" + retry_prompt
                    image_parts = [
                        {
                            "type": "image_url",
                            "image_url": {"url": _image_data_url(section.image)},
                        }
                        for _, section in batch
                    ]
                    response = client.chat.send(
                        model=OPENROUTER_MODEL,
                        messages=[{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": attempt_prompt},
                                *image_parts,
                            ],
                        }],
                        provider=OPENROUTER_PROVIDER,
                        reasoning_effort="medium",
                        presence_penalty=1.5,
                        # temperature=0.3,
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
                    result = TranslationResult.model_validate_json(content)
                    expected_indices = list(range(len(all_sources)))
                    indices_valid = (
                        len(result.lines) == len(all_sources)
                        and sorted(line.index for line in result.lines)
                        == expected_indices
                    )
                    if indices_valid:
                        by_index = {line.index: line.translation for line in result.lines}
                        batch_translations = [
                            by_index[index] for index in expected_indices
                        ]
                    else:
                        batch_translations = []
                    invalid = [
                        index
                        for index, translation in enumerate(batch_translations)
                        if punctuation_only(translation)
                    ]
                    if indices_valid and not invalid:
                        break
                    if attempt == 1:
                        if not indices_valid:
                            raise ValueError(
                                f"Line indices did not match batch ending at "
                                f"section {batch[-1][0]}: got "
                                f"{[line.index for line in result.lines]!r}, expected "
                                f"{expected_indices!r}"
                            )
                        raise ValueError(
                            f"Punctuation-only translation for batch ending at "
                            f"section {batch[-1][0]} lines {invalid}: "
                            f"{batch_translations!r}"
                        )

                context = result.story_context
                context_blocks.append((batch[-1][0], context))
                translations.extend(batch_translations)

                if debug:
                    assert translation_file is not None and context_file is not None
                    pointer = 0
                    for _, section in batch:
                        section_translations = batch_translations[
                            pointer:pointer + len(section.texts)
                        ]
                        pointer += len(section.texts)
                        for text, translation in zip(
                            section.texts, section_translations
                        ):
                            translation_file.write(
                                _translation_pair_block(next_line, text, translation)
                            )
                            next_line += 1
                    translation_file.flush()
                    context_file.write(
                        _story_context_block(batch[-1][0], context)
                    )
                    context_file.flush()

            summary = _summarize_context(client, context_blocks, summary_template)
            if debug:
                assert config.TEXT_DIR.is_dir()
                (config.TEXT_DIR / "summary.json").write_text(
                    json.dumps(summary.model_dump(), ensure_ascii=False, indent=2)
                )

            # Correct forward-pass mistakes using the full-chapter summary.
            summary_json = json.dumps(summary.model_dump(), ensure_ascii=False)
            offset = 0
            for batch_start in range(0, len(numbered_sections), TRANSLATION_BATCH_SIZE):
                batch = numbered_sections[
                    batch_start:batch_start + TRANSLATION_BATCH_SIZE
                ]
                batch_sources = [text for _, section in batch for text in section.texts]
                batch_translations = translations[offset:offset + len(batch_sources)]

                verify_lines = [
                    {"index": index, "text": text, "translation": translation}
                    for index, (text, translation) in enumerate(
                        zip(batch_sources, batch_translations)
                    )
                ]
                values = {
                    "summary": summary_json,
                    "lines": json.dumps({"lines": verify_lines}, ensure_ascii=False),
                }
                prompt = re.sub(
                    r"\{(summary|lines)\}",
                    lambda match: values[match.group(1)],
                    verify_prompt,
                )

                schema = CorrectionResult.model_json_schema()
                lines_schema = schema["properties"]["lines"]
                lines_schema["minItems"] = len(batch_sources)
                lines_schema["maxItems"] = len(batch_sources)

                for attempt in range(2):
                    attempt_prompt = prompt
                    if attempt:
                        attempt_prompt += "\n\n" + retry_prompt
                    image_parts = [
                        {
                            "type": "image_url",
                            "image_url": {"url": _image_data_url(section.image)},
                        }
                        for _, section in batch
                    ]
                    response = client.chat.send(
                        model=OPENROUTER_MODEL,
                        messages=[{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": attempt_prompt},
                                *image_parts,
                            ],
                        }],
                        provider=OPENROUTER_PROVIDER,
                        reasoning_effort="low",
                        presence_penalty=1.5,
                        top_p=0.95,
                        response_format=ChatFormatJSONSchemaConfig(
                            type="json_schema",
                            json_schema=ChatJSONSchemaConfig(
                                name="section_verification",
                                strict=True,
                                schema_=schema,
                            ),
                        ),
                    )
                    content = cast(str, response.choices[0].message.content)
                    result = CorrectionResult.model_validate_json(content)
                    expected_indices = list(range(len(batch_sources)))
                    indices_valid = (
                        len(result.lines) == len(batch_sources)
                        and sorted(line.index for line in result.lines)
                        == expected_indices
                    )
                    if indices_valid:
                        by_index = {line.index: line.translation for line in result.lines}
                        corrected = [by_index[index] for index in expected_indices]
                    else:
                        corrected = []
                    invalid = [
                        index
                        for index, translation in enumerate(corrected)
                        if punctuation_only(translation)
                    ]
                    if indices_valid and not invalid:
                        break
                    if attempt == 1:
                        if not indices_valid:
                            raise ValueError(
                                f"Verification line indices did not match batch ending "
                                f"at section {batch[-1][0]}: got "
                                f"{[line.index for line in result.lines]!r}, expected "
                                f"{expected_indices!r}"
                            )
                        raise ValueError(
                            f"Punctuation-only verification translation for batch ending "
                            f"at section {batch[-1][0]} lines {invalid}: {corrected!r}"
                        )

                translations[offset:offset + len(batch_sources)] = corrected
                offset += len(batch_sources)

            if debug:
                verified_file = config.TEXT_DIR / "translation_verified.txt"
                with verified_file.open("w") as handle:
                    pointer = 0
                    for _, section in numbered_sections:
                        for text in section.texts:
                            translation = translations[pointer]
                            pointer += 1
                            handle.write(
                                _translation_pair_block(pointer - 1, text, translation)
                            )
    finally:
        if translation_file is not None:
            translation_file.close()
        if context_file is not None:
            context_file.close()

    return translations
