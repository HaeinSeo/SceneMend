"""Research component: competing ray explanations with per-view nuisance.

This module is independent of the production updater. It returns compatibility
logits, not calibrated probabilities or a guarantee of cause identifiability.
"""
from __future__ import annotations

import torch
from torch import nn


class ConflictHypotheses(nn.Module):
    """Compare unchanged geometry, revision, and ambiguous/occluded evidence.

    Inputs: residuals (B,V,2), validity (B,V,2), view_context (B,V,C).
    The two residual channels describe the same rays under old and candidate
    geometry. A shared view encoder predicts observation-level nuisance, while
    a shared hypothesis encoder scores both candidates with identical weights.
    Missing rays carry no evidence and never contribute to the pooled score.
    """

    def __init__(self, context_dim: int, hidden: int = 32):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(context_dim, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        self.ray = nn.Sequential(nn.Linear(3, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.ambiguous = nn.Parameter(torch.tensor(0.0))

    def forward(self, residuals: torch.Tensor, validity: torch.Tensor, view_context: torch.Tensor) -> dict:
        if residuals.ndim != 3 or residuals.shape[-1] != 2 or validity.shape != residuals.shape:
            raise ValueError("expected residuals and validity of shape (B,V,2)")
        if view_context.shape[:2] != residuals.shape[:2]:
            raise ValueError("view context must match batch and view dimensions")
        valid = validity.bool() & torch.isfinite(residuals)
        clean = torch.where(valid, residuals, torch.zeros_like(residuals))
        nuisance = self.context(view_context)
        shift = nuisance[..., 0:1]
        scale = torch.nn.functional.softplus(nuisance[..., 1:2]) + 1e-3
        normalized = (clean - shift) / scale
        ray_input = torch.stack((normalized, normalized.abs(), valid.to(clean.dtype)), dim=-1)
        scores = self.ray(ray_input).squeeze(-1)
        count = valid.sum(dim=1)
        pooled = (scores * valid).sum(dim=1) / count.clamp_min(1)
        # If either hypothesis has no evidence, only defer is permitted.
        identifiable = (count > 0).all(dim=-1)
        pooled = pooled.masked_fill(~identifiable[:, None], -1e4)
        logits = torch.cat((pooled, self.ambiguous.expand(len(pooled), 1)), dim=-1)
        return {"logits": logits, "nuisance_shift": shift.squeeze(-1),
                "nuisance_scale": scale.squeeze(-1), "identifiable": identifiable}
