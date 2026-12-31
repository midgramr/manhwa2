"""Chapter translation via an OpenRouter text model."""

import json
import os
from typing import cast

from openrouter import OpenRouter
from openrouter.components import ChatFormatJSONSchemaConfig, ChatJSONSchemaConfig

from manhwa2 import config
from manhwa2.config import TRANSLATION_MODEL, PROMPT_PATH
from manhwa2.types import TranslationResult


def _write_translation_pairs(texts: list[str], translations: list[str]) -> None:
    """Write each source text next to its translation for eyeballing in debug runs."""
    config.TEXT_DIR.mkdir(parents=True, exist_ok=True)
    blocks = [
        f"[{index:03d}]\n  src: {text}\n  dst: {translation}"
        for index, (text, translation) in enumerate(zip(texts, translations))
    ]
    (config.TEXT_DIR / "translation.txt").write_text("\n\n".join(blocks) + "\n")


def translate_chapter(texts: list[str], debug: bool = False) -> list[str]:
    """Translate a whole chapter and return one translation per input text, in
    the same order.

    In debug mode the source/translation pairs are written to the debug text
    directory for inspection.
    """
    translation = _translate_lines(texts)
    if debug:
        _write_translation_pairs(texts, translation)
    return translation


def _translate_lines(texts: list[str]) -> list[str]:
    """Translate one batch of lines, splitting it in half if the reply is cut off
    and retrying once if the reply is incomplete."""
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
                model=TRANSLATION_MODEL,
                messages=[{"role": "user", "content": attempt_prompt}],
                provider={"require_parameters": True},
                reasoning_effort="medium",
                response_format=ChatFormatJSONSchemaConfig(
                    type="json_schema",
                    json_schema=ChatJSONSchemaConfig(
                        name="chapter_translation",
                        strict=True,
                        schema_=schema,
                    ),
                ),
            )
            choice = response.choices[0]
            content = cast(str, choice.message.content)
            if choice.finish_reason == "length":
                if len(texts) < 2:
                    raise ValueError(
                        f"Translation reply was truncated for a single line: {texts[0]!r}"
                    )
                middle = len(texts) // 2
                return _translate_lines(texts[:middle]) + _translate_lines(texts[middle:])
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

    return translation
