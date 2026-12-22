"""In-memory carriers for the parse and patch passes."""

from dataclasses import dataclass

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


@dataclass
class Section:
    """A fixed-height slice of a chapter plus every text bubble detected in it."""

    image: Image.Image
    bubbles: list[tuple]
    texts: list[str]


@dataclass
class ParseResult:
    """Output of the parse pass: bubble text in reading order plus its sections."""

    texts: list[str]
    sections: list[Section]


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

    index: int = Field(description="The index of the input line this translates")
    translation: str = Field(
        min_length=1,
        description="The non-empty translated text for this bubble",
    )


class Character(BaseModel):
    """One character worth remembering for future translations."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(description="The character's name")
    description: str = Field(
        description="Short physical description: hair, clothing, distinguishing features"
    )
    notes: str = Field(
        description="Who they are, relationships, aliases and relevant traits"
    )


class Relationship(BaseModel):
    """One relationship or honorific used between two characters."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    from_character: str = Field(description="The character who speaks or relates")
    to_character: str = Field(description="The character being referred to or addressed")
    description: str = Field(
        description="Their relationship and any honorifics, titles, or speech register used"
    )


class ChapterFacts(BaseModel):
    """Condensed chapter facts derived from translation context blocks."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    characters: list[Character] = Field(description="Characters appearing in the chapter")
    relationships: list[Relationship] = Field(
        description="Relationships and honorifics between characters"
    )
    summary: str = Field(description="One-paragraph summary of the full chapter")


class StoryContext(BaseModel):
    """Compact story state carried between section translations."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    scene: str = Field(description="One or two sentences describing the current scene")
    characters: list[Character] = Field(
        description="Recurring characters and the context needed to translate them"
    )
    recent_speakers: list[str] = Field(
        description="Names of the most recent speakers, most recent first"
    )
    open_threads: list[str] = Field(
        description="Short descriptions of unresolved events or facts"
    )


class TranslationResult(BaseModel):
    """Structured VLM reply: one translated line per input line plus updated context."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    lines: list[TranslatedLine] = Field(
        description="One translated line per input line, in the same order"
    )
    story_context: StoryContext = Field(
        description="Updated compact story state for the next section"
    )



class CorrectionResult(BaseModel):
    """Structured VLM reply: one corrected translation per input line."""

    # extra="forbid" emits additionalProperties: false; strict enforces types locally
    model_config = ConfigDict(extra="forbid", strict=True)

    lines: list[TranslatedLine] = Field(
        description="One translated line per input line, in the same order"
    )
