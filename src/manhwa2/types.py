"""In-memory carriers for the parse and patch passes."""

from dataclasses import dataclass

from PIL import Image
from pydantic import BaseModel, ConfigDict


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

    is_bubble: bool
    parsed_text: str

