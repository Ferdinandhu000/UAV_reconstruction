"""Project-local configuration and data/output paths."""
import copy
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.json"


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=None, overrides=None):
    """Default config, optionally merged with another JSON file and a dict."""
    cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path is not None:
        _merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
    if overrides:
        _merge(cfg, copy.deepcopy(overrides))
    validate_splits(cfg)
    return cfg


def validate_splits(cfg):
    seen = {}
    for split, scenes in cfg["splits"].items():
        for scene, angles in scenes.items():
            for angle in angles:
                key = (scene, float(angle))
                if key in seen:
                    raise ValueError(f"split overlap: {scene}@{angle} in {seen[key]} and {split}")
                seen[key] = split


def resolve(path_str):
    """Paths in the config are relative to the project root."""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def data_root(cfg):
    return resolve(cfg["paths"]["data_root"])


def outputs_dir(cfg, *parts):
    d = resolve(cfg["paths"]["outputs"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d

