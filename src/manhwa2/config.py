"""Paths, model choices and inference hyperparameters shared across the pipeline."""

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
MODELS_BIN_DIR = MODELS_DIR / "bin"
CONFIG_DIR = MODELS_DIR / "configs"
FONT_PATH = ROOT / "fonts" / "animeace2_reg.ttf"
PROMPT_PATH = ROOT / "prompts" / "translate.txt"
VERIFY_PROMPT_PATH = ROOT / "prompts" / "verify.txt"
LANGUAGE_PROMPT_PATH = ROOT / "prompts" / "language.txt"
DEBUG_DIR = ROOT / "debug"
DETECTIONS_DIR = DEBUG_DIR / "detections"
TEXT_DIR = DEBUG_DIR / "text"
CROP_DIR = DEBUG_DIR / "crops"
SECTIONS_DIR = DEBUG_DIR / "sections"
PATCH_DEBUG_DIR = DEBUG_DIR / "patched"
TRAINING_DIR = ROOT / "training"
TRAINING_RAW_DIR = TRAINING_DIR / "raw"
PATCHED_DIR = ROOT / "patched"
PDF_PATH = PATCHED_DIR / "chapter.pdf"


def set_debug_story(story: str) -> None:
    """Point the debug output dirs at a subdirectory for one story/chapter."""
    global DETECTIONS_DIR, TEXT_DIR, SECTIONS_DIR, PATCH_DEBUG_DIR
    DETECTIONS_DIR = DEBUG_DIR / "detections" / story
    TEXT_DIR = DEBUG_DIR / "text" / story
    SECTIONS_DIR = DEBUG_DIR / "sections" / story
    PATCH_DEBUG_DIR = DEBUG_DIR / "patched" / story


def apply_model_config(name: str, prefix: str) -> None:
    """Set the ``<prefix>_*`` inference globals from ``models/configs/<name>.json``.

    ``name`` is a checkpoint or config name; the config's ``model``, ``conf``,
    ``iou``, ``imgsz`` and ``bubble_class`` become ``<prefix>_MODEL``,
    ``<prefix>_CONF``, ``<prefix>_IOU``, ``<prefix>_IMGSZ`` and
    ``<prefix>_BUBBLE_CLASS``. The JSON is the single source of truth, so a
    model's inference parameters are never repeated here.
    """
    fields = json.loads((CONFIG_DIR / f"{Path(name).stem}.json").read_text())
    module = globals()
    module[f"{prefix}_MODEL"] = fields["model"]
    module[f"{prefix}_CONF"] = fields["conf"]
    module[f"{prefix}_IOU"] = fields["iou"]
    module[f"{prefix}_IMGSZ"] = fields["imgsz"]
    module[f"{prefix}_BUBBLE_CLASS"] = fields.get("bubble_class")


# Which config drives each stage: BOX detects bubbles on arbitrarily tall panels
# and drives sectioning; SEG segments the bubbles inside each section.
BOX_MODEL = "comic-speech-bubble-detector.pt"
SEG_MODEL = "speech-bubble-seg-manhwa-v2.pt"
apply_model_config(BOX_MODEL, "BOX")
apply_model_config(SEG_MODEL, "SEG")

SECTION_HEIGHT = 1600
MASK_BATCH = 16
# Panels above PANEL_MAX_HEIGHT are sliced into PANEL_SLICE_HEIGHT bands before
# sectioning, so the box model never runs on one very tall image.
PANEL_MAX_HEIGHT = 6400
PANEL_SLICE_HEIGHT = 3200

# best available accelerator
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

TRANSLATION_MODEL = "meta/muse-spark-1.3"
LANGUAGE_DETECTION_MODEL = "meta/muse-ember-1.1"

DEFAULT_FONT_SIZE = 24
# Text is first tried at DEFAULT_FONT_SIZE * FONT_PADDING_FACTOR to leave the
# bubble some breathing room, then shrunk until it fits without the padding.
FONT_PADDING_FACTOR = 1
# Bubble polygons are shrunk towards their centroid: the cover polygon whites
# out the original text, the smaller text polygon is what translated text is
# fitted and drawn inside.
COVER_SHRINK_FACTOR = 0.95
TEXT_SHRINK_FACTOR = 0.8
