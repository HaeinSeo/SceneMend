"""Risk-Calibrated Revision Gate: decides whether to revise via a calibrated sequential test.

The distribution of the standardized residual s = |r| / τ_v under the null hypothesis H0 (element is fine) is collected
on clean calibration scenes; per frame, a conformal p-value is converted to an e-value and a per-element log e-process is accumulated.

    p_t = (1 + #{s_null ≥ s_t}) / (n + 1),   e_t = κ · p_t^(κ−1),   L_t = max(L_{t−1}, 0) + log e_t
    revision condition: L_t ≥ log(1/α)

* p_floor caps the evidence a single frame can contribute (a single observer alone cannot reach revision).
* The e-value mean within the same block (cell) is mixed in. The mean of e-values is an e-value regardless of dependence.
* Because of the reset at lower bound 0 (CUSUM-style), α is not a strict significance level. Agreement between nominal α and actual revision risk is checked empirically.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ...constants import KEEP, REFINE
from ...geometry.voxel import region_ids
from .policy import RepairPlan, policy_rule


class RiskGate:
    def __init__(self, null: torch.Tensor | None = None, alpha: float = 0.01, kappa: float = 0.5,
                 p_floor: float = 1e-3, cell: float = 0.12, min_pts: int = 8, max_record: int = 20000):
        self.null = None if null is None else torch.sort(null.flatten().float()).values
        self.alpha, self.kappa, self.p_floor = float(alpha), float(kappa), float(p_floor)
        self.cell, self.min_pts, self.max_record = float(cell), int(min_pts), int(max_record)
        self.records: list[torch.Tensor] = []

    @property
    def recording(self) -> bool:
        return self.null is None

    @classmethod
    def load(cls, path: str | Path, key: str = "plain", **kw) -> "RiskGate":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        return cls(blob[key], **kw)

    def pvalue(self, s: torch.Tensor) -> torch.Tensor:
        null = self.null.to(s.device)
        n = null.numel()
        ge = n - torch.searchsorted(null, s.contiguous(), right=False)
        return (1.0 + ge.float()) / (n + 1.0)

    @torch.no_grad()
    def accumulate(self, mem, ev) -> None:
        idx = torch.nonzero(ev.has_obs & ~ev.occluded, as_tuple=False)[:, 0]
        if idx.numel() == 0:
            return
        s = ev.r[idx].abs() / ev.tau_v[idx].clamp(min=1e-6)
        if self.recording:
            s = s[mem.stable[idx]]
            if s.numel() > self.max_record:
                s = s[torch.randperm(s.numel(), device=s.device)[: self.max_record]]
            self.records.append(s.cpu())
            return
        e = self.kappa * self.pvalue(s).clamp(min=self.p_floor).pow(self.kappa - 1.0)
        if self.cell > 0 and idx.numel() >= self.min_pts:
            _, inv = torch.unique(region_ids(mem.xyz[idx], self.cell), return_inverse=True)
            cnt = torch.bincount(inv).float()
            mean = torch.zeros_like(cnt).scatter_add_(0, inv, e) / cnt
            e = torch.where(cnt[inv] >= self.min_pts, 0.5 * (e + mean[inv]), e)
        mem.ev_loge[idx] = mem.ev_loge[idx].clamp(min=0) + e.log()

    @torch.no_grad()
    def plan(self, ev, diag, mem, cfg) -> RepairPlan:
        if self.recording:
            return policy_rule(ev, diag, mem, cfg, gated=True)
        plan = policy_rule(ev, diag, mem, cfg, gated=False)
        act = plan.action_mem
        passed = mem.ev_loge >= math.log(1.0 / self.alpha)
        weak_pixel = (act == REFINE) & (ev.conf_o < cfg.repair.refine_min_conf)
        act[(act != KEEP) & mem.stable & (~passed | weak_pixel)] = KEEP
        return plan

    def null_scores(self) -> torch.Tensor:
        return torch.cat(self.records) if self.records else torch.zeros(0)
