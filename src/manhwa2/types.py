"""In-memory carriers for the parse and patch passes."""

from dataclasses import dataclass

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


@dataclass
class Segment:
    """A ~1280px slice of a panel plus every text bubble detected in it."""

    image: Image.Image
    bubbles: list[dict]


@dataclass
class Panel:
    """A downloaded chapter image, split into non-bubble-splitting segments."""

    segments: list[Segment]


@dataclass
class ParseResult:
    """Output of the parse pass: bubble text in reading order plus its panels."""

    texts: list[str]
    panels: list[Panel]


class BubbleResult(BaseModel):
    """Structured VLM reply: whether the crop is a bubble and its parsed text."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    is_bubble: bool = Field(description="Whether the crop contains a speech bubble")
    parsed_text: str = Field(description="The text read from the bubble, empty if none")


class TranslatedLine(BaseModel):
    """Structured VLM reply for one bubble: its translation."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    translation: str = Field(description="The translated text for this bubble")


class TranslationResult(BaseModel):
    """Structured VLM reply: one translated line per input line."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    lines: list[TranslatedLine] = Field(
        description="One translated line per input line, in the same order"
    )

