"""Fetching, converting and caching the YOLO checkpoints the pipeline uses."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from manhwa2.config import CONFIG_DIR, MODELS_BIN_DIR

_MODEL_CACHE: dict[str, YOLO] = {}


@dataclass(frozen=True)
class ModelConfig:
    """Inference and provenance configuration for one checkpoint.

    ``bubble_class`` is the class index that means "speech bubble" for this
    model (``None`` when the checkpoint has no bubble class). ``imgsz`` is the
    resolution the checkpoint was trained at. ``source``/``file``/``arch``
    describe where to fetch the weights when they are missing.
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
    arch: str = ""


def load_model_configs(config_dir: Path = CONFIG_DIR) -> dict[str, ModelConfig]:
    """Read the per-model config files, keyed by checkpoint filename."""
    configs: dict[str, ModelConfig] = {}
    for path in sorted(config_dir.glob("*.json")):
        fields = json.loads(path.read_text())
        name = fields.pop("model")
        configs[name] = ModelConfig(name=name, **fields)
    return configs


def _repo_id(source: str) -> str:
    """Hugging Face repo id from a model card URL."""
    marker = "huggingface.co/"
    if marker not in source:
        raise ValueError(f"unsupported source URL: {source}")
    return source.split(marker, 1)[1].strip("/")


def _convert_safetensors(weights_path: str, arch_path: str, dest: Path) -> None:
    """Rebuild an Ultralytics .pt checkpoint from safetensors weights + arch yaml."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    model = YOLO(arch_path, task="segment")
    model.model.load_state_dict(load_file(weights_path), strict=True)
    with safe_open(weights_path, framework="pt", device="cpu") as handle:
        model.model.names = {
            int(key): name for key, name in json.loads(handle.metadata()["names"]).items()
        }
    torch.save({"model": model.model}, dest)


def ensure_model_exists(cfg: ModelConfig) -> Path:
    """Return the checkpoint path, fetching it from the configured source if absent."""
    dest = MODELS_BIN_DIR / cfg.name
    if dest.exists():
        return dest
    if not cfg.source or not cfg.file:
        raise FileNotFoundError(f"{dest} is missing and {cfg.name} has no source configured")

    repo = _repo_id(cfg.source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {cfg.name} from {repo}:{cfg.file}")

    if cfg.file.endswith(".safetensors"):
        if not cfg.arch:
            raise ValueError(f"{cfg.name}: safetensors source needs an 'arch' yaml to convert")
        weights = hf_hub_download(repo_id=repo, filename=cfg.file)
        arch = hf_hub_download(repo_id=repo, filename=cfg.arch)
        _convert_safetensors(weights, arch, dest)
    else:
        fetched = hf_hub_download(repo_id=repo, filename=cfg.file)
        shutil.copyfile(fetched, dest)

    return dest


def ensure_model(name: str) -> Path:
    """Fetch models/bin/<name> if missing, using its entry in models/configs/."""
    dest = MODELS_BIN_DIR / name
    if dest.exists():
        return dest
    cfg = load_model_configs().get(name)
    if cfg is None:
        raise FileNotFoundError(f"{dest} is missing and no config exists in {CONFIG_DIR}")
    return ensure_model_exists(cfg)


def load_model(name: str) -> YOLO:
    """Load YOLO weights from models/bin/<name>, fetching them if missing, caching the result."""
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = YOLO(str(ensure_model(name)))
    return _MODEL_CACHE[name]
