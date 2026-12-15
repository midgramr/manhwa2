"""Ultralytics checkpoints: ``.pt`` files and ONNX exports, detect or segment."""

import shutil
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

from manhwa2.config import MODELS_BIN_DIR
from manhwa2.models.base import Detection, ModelConfig, detection, download, repo_id

_PALETTE = [(0, 200, 0), (0, 120, 255), (255, 60, 60), (255, 200, 0), (200, 0, 255)]


def fetch(cfg: ModelConfig) -> Path:
    """Make the checkpoint available under models/bin/ and return its path."""
    dest = MODELS_BIN_DIR / cfg.name
    if dest.exists():
        return dest
    if not cfg.source or not cfg.file:
        raise FileNotFoundError(f"{dest} is missing and {cfg.name} has no source configured")

    repo = repo_id(cfg.source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {cfg.name} from {repo}:{cfg.file}")
    shutil.copyfile(download(repo, cfg.file), dest)

    return dest


class YoloModel:
    """A loaded ultralytics `YOLO`; masks come from `retina_masks` when the task is segment.

    Detection-only checkpoints have no masks, so their detections carry the
    rectangular box outline as their polygon.
    """

    def __init__(self, cfg: ModelConfig, path: Path):
        self.cfg = cfg
        self.path = path
        self.model = YOLO(str(path))

    def predict(
        self,
        images: list[Image.Image],
        *,
        conf: float,
        iou: float,
        imgsz: int,
        device: str,
    ) -> list[list[Detection]]:
        """Detections per input image, in that image's pixel coordinates."""
        results = self.model.predict(
            source=images,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            rect=True,
            retina_masks=True,
            verbose=False,
        )
        return [[_from_summary(item) for item in result.summary()] for result in results]

    def render(self, image: Image.Image, detections: list[Detection]) -> Image.Image:
        """Draw detections over a copy of the image, for debug artifacts."""
        canvas = image.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        for item in detections:
            colour = _PALETTE[item["class"] % len(_PALETTE)]
            points = list(zip(item["segments"]["x"], item["segments"]["y"]))
            if len(points) >= 3:
                draw.polygon(points, outline=colour)
            box = item["box"]
            draw.rectangle((box["x1"], box["y1"], box["x2"], box["y2"]), outline=colour)
            draw.text(
                (box["x1"] + 3, box["y1"] + 1),
                f"{item['name']} {item['confidence']:.2f}",
                fill=colour,
            )
        return canvas


def _from_summary(item: dict) -> Detection:
    """Convert one ultralytics summary entry into the shared detection shape."""
    box = item["box"]
    return detection(
        item["class"],
        item["name"],
        item["confidence"],
        {"x1": box["x1"], "y1": box["y1"], "x2": box["x2"], "y2": box["y2"]},
        item.get("segments"),
    )
