"""Learned diagnosis/repair networks.

Correspondence to the presentation architecture
----------------------
* Evidence Encoding -> per-element MLP embedding
* Transformer Encoder (×N, MHSA + FFN) -> context reasoning over spatial region tokens
* Scene-State Head (MLP) -> per-element 4-state classification
* Evidence-Gated Repair: Cross-Attention (Q = F_t region tokens, K,V = M_{t-1} memory tokens)
  + Spatial-Temporal Transformer -> per-element 4-action classification, depth correction Δz, [CLS] summary

12GB-friendly design (added at implementation time)
-----------------------------------
Self-attention cannot be applied directly to hundreds of thousands of elements, so elements are grouped into
region_size blocks, attention is computed only over region tokens (at most max_tokens), and the context
features are scattered back to the elements.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ...geometry.camera import transform_points
from ...geometry.voxel import region_ids
from .evidence import FEATURE_DIM, FEATURE_GROUPS, TYPE_INDEX


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class RegionTokenizer(nn.Module):
    """Groups element embeddings into region tokens (mean + max pooling, with positional embedding)."""

    def __init__(self, dim: int, max_tokens: int = 1536):
        super().__init__()
        self.max_tokens = max_tokens
        self.pool_proj = nn.Linear(2 * dim, dim)
        self.pos = _mlp(4, dim, dim)

    def forward(self, emb, xyz, T_cw, region_size):
        rid = region_ids(xyz, region_size)
        uniq, inv = torch.unique(rid, return_inverse=True)
        R = uniq.shape[0]
        ones = torch.ones(emb.shape[0], device=emb.device, dtype=emb.dtype)
        cnt = torch.zeros(R, device=emb.device, dtype=emb.dtype).index_add_(0, inv, ones).clamp(min=1)
        mean = torch.zeros(R, emb.shape[1], device=emb.device, dtype=emb.dtype).index_add_(0, inv, emb) / cnt[:, None]
        mx = torch.full((R, emb.shape[1]), -1e4, device=emb.device, dtype=emb.dtype).scatter_reduce(
            0, inv[:, None].expand_as(emb), emb, reduce="amax", include_self=True
        )
        cen = torch.zeros(R, 3, device=emb.device, dtype=torch.float32).index_add_(0, inv, xyz.float()) / cnt[:, None].float()
        cen_cam = transform_points(T_cw.float(), cen)
        pos_in = torch.cat([cen_cam / 4.0, torch.log1p(cnt.float())[:, None] / 8.0], -1).to(emb.dtype)
        tok = self.pool_proj(torch.cat([mean, mx], -1)) + self.pos(pos_in)
        keep = None
        if R > self.max_tokens:  # token budget: regions with more elements first
            keep = torch.topk(cnt.float(), self.max_tokens).indices
        return tok, inv, keep


class DiagnosisNet(nn.Module):
    """Scene-State Diagnosis network (lightweight Transformer Encoder + MLP Head)."""

    def __init__(self, dim: int = 128, depth: int = 3, heads: int = 4, max_tokens: int = 1536, dropout: float = 0.0):
        super().__init__()
        self.embed = _mlp(FEATURE_DIM, dim, dim)
        self.tokenizer = RegionTokenizer(dim, max_tokens)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = _mlp(2 * dim, dim, 4)

    def encode(self, feat, xyz, T_cw, region_size):
        emb = self.embed(feat.to(self.embed[0].weight.dtype))
        tok, inv, keep = self.tokenizer(emb, xyz, T_cw, region_size)
        if keep is None:
            ctx = self.encoder(tok[None])[0]
        else:
            ctx = torch.zeros_like(tok)
            ctx[keep] = self.encoder(tok[keep][None])[0].to(ctx.dtype)
        return emb, ctx, inv

    def forward(self, feat, xyz, T_cw, region_size):
        emb, ctx, inv = self.encode(feat, xyz, T_cw, region_size)
        logits = self.head(torch.cat([emb, ctx[inv]], -1)).float()
        is_obs = feat[:, TYPE_INDEX] > 0.5
        # Structural constraint: memory points cannot be NEW, observation points cannot be STALE.
        mask = torch.zeros_like(logits)
        mask[~is_obs, 1] = -1e4
        mask[is_obs, 3] = -1e4
        return {"state": logits + mask, "emb": emb, "ctx": ctx, "inv": inv}


class RepairPolicyNet(nn.Module):
    """Evidence-Gated Adaptive Repair policy network.

    Q = region tokens of the current evidence F_t, K/V = region tokens of the previous memory M_{t-1} (memory evidence group only).
    Outputs: per-element action logits (KEEP/REFINE/REPLACE/INSERT), depth correction Δz (in units of τ_r), frame summary [CLS].
    """

    def __init__(self, dim: int = 128, depth: int = 2, heads: int = 4, max_tokens: int = 1536):
        super().__init__()
        self.embed_q = _mlp(FEATURE_DIM + 4, dim, dim)      # evidence + diagnosis probabilities
        self.embed_m = _mlp(FEATURE_DIM, dim, dim)          # memory tokens (memory group + geometric position)
        self.tok_q = RegionTokenizer(dim, max_tokens)
        self.tok_m = RegionTokenizer(dim, max_tokens)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.time = _mlp(1, dim, dim)                       # temporal embedding
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, 0.0, activation="gelu", batch_first=True, norm_first=True)
        self.st = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head_action = _mlp(2 * dim, dim, 4)
        self.head_delta = _mlp(2 * dim, dim, 1)
        self.head_cls = nn.Linear(dim, 1)

    def forward(self, feat, state_prob, xyz, T_cw, region_size, t_norm: float = 0.0):
        dt = self.embed_q[0].weight.dtype
        feat = feat.to(dt)
        emb = self.embed_q(torch.cat([feat, state_prob.to(dt)], -1))
        q, inv, keep = self.tok_q(emb, xyz, T_cw, region_size)
        # Memory tokens: keep only memory points (type=0) and only the memory evidence group.
        is_mem = feat[:, TYPE_INDEX] < 0.5
        fm = torch.zeros_like(feat)
        fm[:, FEATURE_GROUPS["memory"]] = feat[:, FEATURE_GROUPS["memory"]]
        if is_mem.any():
            m_tok, _, m_keep = self.tok_m(self.embed_m(fm[is_mem]), xyz[is_mem], T_cw, region_size)
            if m_keep is not None:
                m_tok = m_tok[m_keep]
        else:
            m_tok = torch.zeros(1, emb.shape[1], device=emb.device, dtype=emb.dtype)
        sel = keep if keep is not None else torch.arange(q.shape[0], device=q.device)
        x = q[sel][None]
        attn, _ = self.cross(self.norm_q(x), m_tok[None], m_tok[None], need_weights=False)
        x = x + attn + self.time(torch.full((1, 1, 1), float(t_norm), device=x.device, dtype=x.dtype))
        x = self.st(torch.cat([self.cls.to(x.dtype), x], 1))[0]
        ctx = torch.zeros_like(q)
        ctx[sel] = x[1:].to(ctx.dtype)
        h = torch.cat([emb, ctx[inv]], -1)
        logits = self.head_action(h).float()
        is_obs = ~is_mem
        mask = torch.zeros_like(logits)
        mask[~is_obs, 3] = -1e4      # memory points have no INSERT
        mask[is_obs, 1] = -1e4       # observation points have no REFINE/REPLACE
        mask[is_obs, 2] = -1e4
        return {
            "action": logits + mask,
            "delta": torch.tanh(self.head_delta(h).float()[:, 0]),   # Δz / τ_r ∈ (-1, 1)
            "cls": self.head_cls(x[0].float()),
        }


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
