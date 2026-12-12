"""Common command-line handling for scripts: profile, overrides, output folder, run records."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from .config import REPO_ROOT, Config, load_config, save_config
from .gpu import get_device, seed_everything


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--profile", default=None, choices=[None, "debug", "low_vram", "experiment", "visualization"],
                   help="configs/profiles/<profile>.yaml")
    p.add_argument("--tag", default="", help="output subfolder name (empty = script default)")
    p.add_argument("overrides", nargs="*", help="config overrides: key=value (e.g. memory.voxel_size=0.03)")
    return p


def setup(args, default_tag: str) -> tuple[Config, torch.device, Path]:
    """Load the config, fix the seed, and create the output folder that records the run (config, command)."""
    cfg = load_config(args.profile, args.overrides)
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    tag = args.tag or default_tag
    run_dir = REPO_ROOT / cfg.output_root / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(dict(cfg, _command=" ".join(sys.argv), _time=time.strftime("%Y-%m-%d %H:%M:%S")), run_dir / "config.yaml")
    return cfg, device, run_dir


def out_dir(cfg, kind: str, tag: str = "") -> Path:
    """outputs/<kind>/<tag> (kind: figures | videos | pointclouds | gaussian_scenes | metrics)."""
    d = REPO_ROOT / cfg.output_root / kind
    if tag:
        d = d / tag
    d.mkdir(parents=True, exist_ok=True)
    return d
