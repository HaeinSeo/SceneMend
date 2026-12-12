"""Training of the diagnosis network (Module B) and the repair policy network (Module C).

Fits in 12GB: batch = 1 frame (~20k elements → a few hundred region tokens), bf16 autocast, gradient accumulation.
Losses
    Diagnosis  L = CE(state; class weights w_c ∝ 1/sqrt(freq_c))
    Policy     L = CE(action) + λ_Δ · L1(Δz | REFINE elements) + λ_cls · BCE([CLS]; does the frame contain an error)
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..evaluation.metrics import ConfusionMeter
from ..models.diagnosis.evidence import mask_feature_groups
from ..models.diagnosis.network import DiagnosisNet, RepairPolicyNet, count_parameters


def _class_weights(frames, key: str, device) -> torch.Tensor:
    cnt = torch.zeros(4)
    for f in frames:
        cnt += torch.bincount(f[key].long(), minlength=4).float()
    w = 1.0 / torch.sqrt(cnt.clamp(min=1) / cnt.sum())
    w[cnt == 0] = 0
    return (w / w[cnt > 0].mean()).to(device)


def _batch(f: dict, device, groups):
    feat = mask_feature_groups(f["feat"].to(device).float(), groups)
    return feat, f["xyz"].to(device), f["T_cw"].to(device)


@torch.no_grad()
def evaluate_diagnosis(net, frames, cfg, device, groups) -> dict:
    net.eval()
    meter = ConfusionMeter()
    for f in frames:
        feat, xyz, T = _batch(f, device, groups)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = net(feat, xyz, T, cfg.memory.region_size)["state"]
        meter.update(f["state"].to(device), logits.argmax(-1))
    return meter.summary()


def train_diagnosis(cfg, train, val, device, groups, epochs: int = 6, lr: float = 1e-3, accum: int = 4, dim: int = 128, depth: int = 3, log=print):
    net = DiagnosisNet(dim, depth).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * len(train) // accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 1), pct_start=0.1)
    w = _class_weights(train, "state", device)
    log(f"  DiagnosisNet params {count_parameters(net) / 1e6:.2f}M, training frames {len(train)}, class weights {[round(x, 2) for x in w.tolist()]}")
    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        net.train()
        order = list(range(len(train)))
        random.shuffle(order)
        tot = 0.0
        opt.zero_grad(set_to_none=True)
        for k, i in enumerate(order):
            f = train[i]
            feat, xyz, T = _batch(f, device, groups)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = net(feat, xyz, T, cfg.memory.region_size)["state"]
            loss = F.cross_entropy(logits.float(), f["state"].to(device).long(), weight=w)
            (loss / accum).backward()
            tot += loss.item()
            if (k + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                if sched.last_epoch < steps - 1:
                    sched.step()
                opt.zero_grad(set_to_none=True)
        s = evaluate_diagnosis(net, val, cfg, device, groups)
        hist.append({"epoch": ep + 1, "loss": tot / len(train), "val_macro_f1": s["macro_f1"], "val_acc": s["accuracy"]})
        log(f"  [diag {ep + 1}/{epochs}] loss {tot / len(train):.4f}  val Macro-F1 {s['macro_f1']:.4f}  acc {s['accuracy']:.4f}")
        if s["macro_f1"] > best:
            best, best_state = s["macro_f1"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    info = {"params": count_parameters(net), "best_val_macro_f1": best, "history": hist, "train_time_s": time.time() - t0,
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0,
            "epochs": epochs, "lr": lr, "accum": accum, "dim": dim, "depth": depth, "groups": list(groups)}
    return net.eval(), info


@torch.no_grad()
def _state_prob(diag_net, feat, xyz, T, cfg, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return torch.softmax(diag_net(feat, xyz, T, cfg.memory.region_size)["state"].float(), -1)


@torch.no_grad()
def evaluate_policy(net, diag_net, frames, cfg, device, groups) -> dict:
    net.eval()
    meter = ConfusionMeter(names=["KEEP", "REFINE", "REPLACE", "INSERT"])
    err, n = 0.0, 0
    for f in frames:
        feat, xyz, T = _batch(f, device, groups)
        prob = _state_prob(diag_net, feat, xyz, T, cfg, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = net(feat, prob, xyz, T, cfg.memory.region_size, f["t_norm"])
        meter.update(f["action"].to(device), out["action"].argmax(-1))
        m = f["refine"].to(device)
        if m.any():
            err += float((out["delta"][m] - f["delta"].to(device).float()[m]).abs().sum())
            n += int(m.sum())
    s = meter.summary()
    s["delta_l1_tau_r"] = err / n if n else float("nan")
    return s


def train_policy(cfg, diag_net, train, val, device, groups, epochs: int = 6, lr: float = 1e-3, accum: int = 4, dim: int = 128, depth: int = 2,
                 lambda_delta: float = 1.0, lambda_cls: float = 0.1, log=print):
    net = RepairPolicyNet(dim, depth).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * len(train) // accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 1), pct_start=0.1)
    w = _class_weights(train, "action", device)
    log(f"  RepairPolicyNet params {count_parameters(net) / 1e6:.2f}M, class weights {[round(x, 2) for x in w.tolist()]}")
    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        net.train()
        order = list(range(len(train)))
        random.shuffle(order)
        tot = 0.0
        opt.zero_grad(set_to_none=True)
        for k, i in enumerate(order):
            f = train[i]
            feat, xyz, T = _batch(f, device, groups)
            prob = _state_prob(diag_net, feat, xyz, T, cfg, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = net(feat, prob, xyz, T, cfg.memory.region_size, f["t_norm"])
            loss = F.cross_entropy(out["action"].float(), f["action"].to(device).long(), weight=w)
            m = f["refine"].to(device)
            if m.any():
                loss = loss + lambda_delta * F.l1_loss(out["delta"][m], f["delta"].to(device).float()[m])
            loss = loss + lambda_cls * F.binary_cross_entropy_with_logits(out["cls"].reshape(1), torch.tensor([float(f["has_error"])], device=device))
            (loss / accum).backward()
            tot += loss.item()
            if (k + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                if sched.last_epoch < steps - 1:
                    sched.step()
                opt.zero_grad(set_to_none=True)
        s = evaluate_policy(net, diag_net, val, cfg, device, groups)
        hist.append({"epoch": ep + 1, "loss": tot / len(train), "val_macro_f1": s["macro_f1"], "val_delta_l1": s["delta_l1_tau_r"]})
        log(f"  [policy {ep + 1}/{epochs}] loss {tot / len(train):.4f}  val action Macro-F1 {s['macro_f1']:.4f}  Δz L1 {s['delta_l1_tau_r']:.3f}τ_r")
        if s["macro_f1"] > best:
            best, best_state = s["macro_f1"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    info = {"params": count_parameters(net), "best_val_macro_f1": best, "history": hist, "train_time_s": time.time() - t0,
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0,
            "epochs": epochs, "lr": lr, "accum": accum, "dim": dim, "depth": depth}
    return net.eval(), info


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
