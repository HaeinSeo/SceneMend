"""Saving and loading the trained diagnosis/policy networks."""
from __future__ import annotations

from pathlib import Path

import torch

from ..models.diagnosis.network import DiagnosisNet, RepairPolicyNet
from ..utils.config import REPO_ROOT


def _path(cfg, rel: str, suffix: str = "") -> Path:
    p = REPO_ROOT / rel
    return p.with_name(p.stem + suffix + p.suffix) if suffix else p


def save_network(net, info: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "dim": info["dim"], "depth": info["depth"], "info": info}, path)


def load_diagnosis(cfg, device, suffix: str = ""):
    path = _path(cfg, cfg.diagnosis.checkpoint, suffix)
    if not path.exists():
        raise FileNotFoundError(f"Diagnosis checkpoint not found: {path}\n  Run scripts/06_train_networks.py first.")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = DiagnosisNet(blob["dim"], blob["depth"])
    net.load_state_dict(blob["state_dict"])
    return net.to(device).eval()


def load_policy(cfg, device, suffix: str = ""):
    path = _path(cfg, cfg.repair.checkpoint, suffix)
    if not path.exists():
        raise FileNotFoundError(f"Policy checkpoint not found: {path}\n  Run scripts/06_train_networks.py first.")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = RepairPolicyNet(blob["dim"], blob["depth"])
    net.load_state_dict(blob["state_dict"])
    return net.to(device).eval()


def load_networks(cfg, device, suffix: str = "", policy: bool = True):
    """(diagnosis network, policy network). With policy=False the policy is None so the rule-based policy is used."""
    return load_diagnosis(cfg, device, suffix), (load_policy(cfg, device, suffix) if policy else None)
