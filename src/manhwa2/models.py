"""Model configs, checkpoint downloads, and loading through ultralytics.

``models/configs/*.json`` describes each checkpoint; ``ensure_model`` fetches the
weights it names, and ``load_model`` loads them through ultralytics once per name.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from manhwa2.config import CONFIG_DIR, MODELS_BIN_DIR


@dataclass(frozen=True)
class ModelConfig:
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


def load_model_configs(config_dir: Path = CONFIG_DIR) -> dict[str, ModelConfig]:
    """Read the per-model config files, keyed by checkpoint filename."""
    configs: dict[str, ModelConfig] = {}
    for path in sorted(config_dir.glob("*.json")):
        fields = json.loads(path.read_text())
        name = fields.pop("model")
        configs[name] = ModelConfig(name=name, **fields)
    return configs


def ensure_model(name: str) -> Path:
    """Fetch models/bin/<name> if missing, using its entry in models/configs/."""
    cfg = load_model_configs().get(name)
    if cfg is None:
        raise FileNotFoundError(f"{name} is missing and no config exists in {CONFIG_DIR}")
    return fetch(cfg)


_MODEL_CACHE: dict[str, YOLO] = {}


def load_model(name: str) -> YOLO:
    """Load models/configs/<name>, fetching weights if absent and caching the instance."""
    if name not in _MODEL_CACHE:
        cfg = load_model_configs().get(name)
        if cfg is None:
            raise FileNotFoundError(f"{name} has no config in {CONFIG_DIR}")
        _MODEL_CACHE[name] = YOLO(str(fetch(cfg)))
    return _MODEL_CACHE[name]
