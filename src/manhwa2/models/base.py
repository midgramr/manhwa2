"""The shared detection shape and one checkpoint's inference configuration.

Every stage of the pipeline wants the same thing back from a model: bubble
detections in image coordinates. A detection is a plain dict, the same shape
ultralytics' ``Results.summary()`` already used: ``class`` (int index), ``name``,
``confidence``, ``box`` with ``x1``/``y1``/``x2``/``y2``, and ``segments`` with
``x``/``y`` point lists. Detection-only checkpoints get a rectangular polygon
back, so downstream code can always treat ``segments`` as a real polygon.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

Detection = dict[str, Any]


@dataclass(frozen=True)
class ModelConfig:
    """Inference and provenance settings for one checkpoint.

    ``bubble_class`` is the class index that means "speech bubble" for this
    model (``None`` when the checkpoint has no bubble class). ``imgsz`` is the
    resolution the checkpoint was trained at. ``source``/``file`` describe where
    to fetch the weights when they are missing.
    """

    name: str
    task: str
    bubble_class: int | None
    imgsz: int
    conf: float = 0.25
    iou: float = 0.7
    note: str = ""
    source: str = ""
    file: str = ""


def repo_id(source: str) -> str:
    """Hugging Face repo id from a model card URL."""
    marker = "huggingface.co/"
    if marker not in source:
        raise ValueError(f"unsupported source URL: {source}")
    return source.split(marker, 1)[1].strip("/")


def download(repo: str, filename: str) -> Path:
    """Fetch one file from a repo into the shared Hugging Face cache."""
    return Path(hf_hub_download(repo_id=repo, filename=filename))


def box_polygon(box: dict) -> dict[str, list[float]]:
    """A box as a rectangular polygon, for models that return boxes but no masks."""
    return {
        "x": [box["x1"], box["x2"], box["x2"], box["x1"]],
        "y": [box["y1"], box["y1"], box["y2"], box["y2"]],
    }


def detection(
    class_id: int,
    name: str,
    confidence: float,
    box: dict,
    segments: dict | None = None,
) -> Detection:
    """Build one normalised detection; `segments` falls back to the box rectangle."""
    clean = {key: float(box[key]) for key in ("x1", "y1", "x2", "y2")}
    return {
        "class": int(class_id),
        "name": name,
        "confidence": float(confidence),
        "box": clean,
        "segments": segments if segments and segments.get("x") else box_polygon(clean),
    }
