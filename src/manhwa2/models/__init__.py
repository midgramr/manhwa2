"""Model configs and the checkpoint cache.

``models/configs/*.json`` describes each checkpoint; ``ensure_model`` fetches the
weights it names, and ``load_model`` loads them through ultralytics once per name.
"""

import json
from pathlib import Path

from manhwa2.config import CONFIG_DIR
from manhwa2.models.base import Detection, ModelConfig
from manhwa2.models.yolo import YoloModel, fetch

__all__ = [
    "Detection",
    "ModelConfig",
    "YoloModel",
    "ensure_model",
    "load_model",
    "load_model_configs",
]

_MODEL_CACHE: dict[str, YoloModel] = {}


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


def load_model(name: str) -> YoloModel:
    """Load models/configs/<name>, fetching weights if absent and caching the instance."""
    if name not in _MODEL_CACHE:
        cfg = load_model_configs().get(name)
        if cfg is None:
            raise FileNotFoundError(f"{name} has no config in {CONFIG_DIR}")
        _MODEL_CACHE[name] = YoloModel(cfg, fetch(cfg))
    return _MODEL_CACHE[name]
