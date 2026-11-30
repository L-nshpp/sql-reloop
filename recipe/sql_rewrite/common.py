"""Shared configuration and run-directory handling for the recipe launchers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parent / "config"


def compose_config(name, config, runtime=None, overrides=()):
    """Find the installed verl config without importing its GPU runtime."""
    spec = importlib.util.find_spec("verl")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Install the compatible verl source; see README.md#setup")
    directory = Path(next(iter(spec.submodule_search_locations))) / "trainer/config"
    if not (directory / (name + ".yaml")).is_file():
        raise RuntimeError(f"Installed verl lacks {name}; see README.md#setup")
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name=name)
    OmegaConf.set_struct(cfg, False)
    layers = [cfg, OmegaConf.load(config)]
    if runtime:
        layers.append(OmegaConf.load(runtime))
    layers.append(OmegaConf.from_dotlist(list(overrides)))
    cfg = OmegaConf.merge(*layers)
    OmegaConf.resolve(cfg)
    return cfg


def validate_inputs(cfg):
    for key in ("train_files", "val_files"):
        paths = cfg.data.get(key)
        if paths is None:
            continue
        paths = [paths] if isinstance(paths, str) else list(paths)
        if not paths:
            raise ValueError(f"data.{key} cannot be empty")
        for path in paths:
            if not Path(path).is_file():
                raise FileNotFoundError(f"data.{key}: {path}")
    model_path = cfg.model.path if "model" in cfg else cfg.actor_rollout_ref.model.path
    if not model_path:
        raise ValueError("A model path or Hugging Face model ID is required")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_config(cfg, output, name):
    output.mkdir(parents=True, exist_ok=True)
    path = output / (name + ".yaml")
    OmegaConf.save(cfg, path, resolve=True)
    return path
