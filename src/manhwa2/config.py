"""Paths, model choices and inference hyperparameters shared across the pipeline."""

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
DATA_DIR = ROOT / "data"
CROP_DIR = DATA_DIR / "crops"
DEBUG_DIR = DATA_DIR / "debug"
SECTIONS_DIR = DATA_DIR / "sections"
PDF_PATH = DATA_DIR / "chapter.pdf"

# model1: bounding boxes on arbitrarily tall panels, drives sectioning
BOX_MODEL = "comic-speech-bubble-detector.pt"
# model2: YOLO11m-seg character/frame/speech-bubble boxes + pixel masks
SEG_MODEL = "speech-bubble-seg.pt"
# Only the speech_bubble class is a candidate for the rest of the pipeline;
# character and frame detections are discarded.
SEG_BUBBLE_CLASS = 0

SECTION_HEIGHT = 1600
BOX_CONF = 0.75
BOX_IMGSZ = 1024
SEG_CONF = 0.25
SEG_IOU = 0.7
SEG_IMGSZ = 640
MASK_BATCH = 16

# best available accelerator
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1017"

DEFAULT_FONT_SIZE = 24
SHRINK_FACTOR = 0.92
