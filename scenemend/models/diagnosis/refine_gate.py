"""Experimental hook: compare the same SceneMend REFINE proposal.

Only the proposed REFINE is gated. REPLACE, INSERT and normal fusion retain
their original implementation. The score model is trained offline, so a single
view at inference is a distribution shift that requires separate evaluation.
"""
from __future__ import annotations

import torch
from ...constants import KEEP, REFINE


class RefineGate:
    def __init__(self, model, threshold):
        self.model = model
        self.threshold = threshold
        self.proposed = 0
        self.rejected = 0

    @torch.no_grad()
    def gate_plan(self, mem, ev, plan, frame):
        idx = torch.nonzero((plan.action_mem == REFINE) & ev.has_obs, as_tuple=False).flatten()
        if idx.numel() == 0:
            return {}
        depth = frame['depth'].reshape(-1)[ev.pix[idx]]
        valid = (depth > 0) & torch.isfinite(depth)
        delta = torch.stack((depth - ev.z_m[idx], depth - plan.z_new[idx]), dim=-1).clamp(-.3, .3)
        ok = valid[:, None].expand_as(delta)
        features = torch.stack((delta / .3, ok.float(), (delta < -.03).float() * ok,
                                (delta.abs() < .03).float() * ok), dim=-1).unsqueeze(1)
        scores = self.model(features).reshape(-1)
        reject = idx[(~valid) | (~torch.isfinite(scores)) | (scores < self.threshold)]
        plan.action_mem[reject] = KEEP
        self.proposed += int(idx.numel())
        self.rejected += int(reject.numel())
        return {}
