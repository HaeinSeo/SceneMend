"""YAML config loader.

Reads `configs/default.yaml` as the base, then applies `configs/profiles/<profile>.yaml` and
command-line `key=value` overrides in order.
Every experiment script saves the final config verbatim to its result folder to guarantee reproducibility.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """dict with dot (.) access. Nested dicts are wrapped as Config automatically."""

    def __getattribute__(self, key: str) -> Any:
        # Config keys take precedence even when they collide with dict method names (update, items, …).
        if not key.startswith("_") and dict.__contains__(self, key):
            value = dict.__getitem__(self, key)
            if isinstance(value, dict) and not isinstance(value, Config):
                value = Config(value)
                dict.__setitem__(self, key, value)
            return value
        return super().__getattribute__(key)

    def __getattr__(self, key: str) -> Any:  # called only when neither a key nor an attribute exists
        raise AttributeError(f"Config key not found: {key}")

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self))


def _deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _parse_value(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def load_config(profile: str | None = None, overrides: Iterable[str] = (), path: str | None = None) -> Config:
    """Build a Config by merging the default config + profile + overrides.

    Args:
        profile: one of debug / low_vram / experiment / visualization (None = defaults only).
        overrides: list of strings of the form ``"repair.evidence_threshold=3"``.
        path: path to the base config file (default configs/default.yaml).
    """
    cfg_path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if profile:
        prof_path = REPO_ROOT / "configs" / "profiles" / f"{profile}.yaml"
        with open(prof_path, "r", encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
        cfg["profile"] = profile
    for item in overrides:
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(value)
    # Allow overriding the data root via environment variable (avoids hard-coded paths in the public repo).
    env_root = os.environ.get("SCENEMEND_DATA_ROOT")
    if env_root:
        cfg["data_root"] = env_root
    return Config(cfg)


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg)), f, allow_unicode=True, sort_keys=False)
