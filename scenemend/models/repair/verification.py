"""Counterfactual Evidence-Verified Revision (CEVR): verifies revision candidates built from proposal views on independent verification views.

Observation energy of block b (over the set of verification views V)

    E_b(M, V) = (# violating memory points + # unexplained observation points) / (# unoccluded observed memory points + # observation points)

Evidence gain of candidate M': G_b = E_b(M, V) − E_b(M', V). Only blocks with G_b ≥ margin and sufficient support accept M'.
Blocks not reached by verification views are deferred (DEFER) and keep M. GT is never used.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ...geometry.voxel import region_ids
from ..diagnosis.evidence import compute_evidence
from ..memory.point_memory import PointMemory, prepare_observation

ACCEPT, REJECT, DEFER = 0, 1, 2


@dataclass
class Verification:
    keys: torch.Tensor        # (B,) block keys
    gain: torch.Tensor        # (B,) evidence gain
    support: torch.Tensor     # (B,) verification support (denominator)
    decision: torch.Tensor    # (B,) ACCEPT / REJECT / DEFER
    changed: torch.Tensor     # (B,) did the candidate actually change this block


def home_keys(mem: PointMemory, base: PointMemory, cell: float) -> torch.Tensor:
    """Home block of each point. Points present in base use their base position (so moving does not change the block)."""
    keys = region_ids(mem.xyz, cell)
    order = torch.argsort(base.uid)
    uid_sorted = base.uid[order]
    pos = torch.searchsorted(uid_sorted, mem.uid).clamp(max=len(base) - 1)
    hit = uid_sorted[pos] == mem.uid
    keys[hit] = region_ids(base.xyz[order[pos[hit]]], cell)
    return keys


@torch.no_grad()
def block_energy(mem: PointMemory, keys: torch.Tensor, frames: list[dict], cfg, cell: float):
    """(block keys, numerator, denominator) — accumulated over all frames."""
    k_all, n_all, d_all = [], [], []
    min_conf = cfg.repair.insert_min_conf
    for t, fd in enumerate(frames):
        obs = prepare_observation(fd, cfg.diagnosis, float(t + 1))
        ev = compute_evidence(mem, obs, cfg, float(t + 1))
        seen = ev.has_obs & ~ev.occluded
        viol = seen & (ev.minor | ev.see_through)
        pts = ev.obs_pts
        ok = pts["conf"] >= min_conf
        k_all += [keys[seen], region_ids(pts["xyz"][ok], cell)]
        n_all += [viol[seen].float(), (~ev.supported[ok]).float()]
        d_all += [torch.ones(int(seen.sum()), device=keys.device), torch.ones(int(ok.sum()), device=keys.device)]
    k, n, d = torch.cat(k_all), torch.cat(n_all), torch.cat(d_all)
    uk, inv = torch.unique(k, return_inverse=True)
    num = torch.zeros(uk.numel(), device=k.device).scatter_add_(0, inv, n)
    den = torch.zeros(uk.numel(), device=k.device).scatter_add_(0, inv, d)
    return uk, num, den


def _lookup(keys: torch.Tensor, table_keys: torch.Tensor, values: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
    out = torch.full((keys.numel(),), fill, device=keys.device, dtype=values.dtype)
    if table_keys.numel() == 0:
        return out
    pos = torch.searchsorted(table_keys, keys).clamp(max=table_keys.numel() - 1)
    hit = table_keys[pos] == keys
    out[hit] = values[pos[hit]]
    return out


@torch.no_grad()
def score_revision(base: PointMemory, cand: PointMemory, frames: list[dict], cfg, cell: float = 0.25,
                   move_eps: float = 0.005) -> dict:
    """Per-block evidence gain and support. Separated from the decision so it can be re-judged with a different threshold."""
    kb = region_ids(base.xyz, cell)
    kc = home_keys(cand, base, cell)
    ub, nb, db = block_energy(base, kb, frames, cfg, cell)
    uc, nc, dc = block_energy(cand, kc, frames, cfg, cell)
    keys = torch.unique(torch.cat([kb, kc, ub, uc]))
    e_base = _lookup(keys, ub, nb) / _lookup(keys, ub, db).clamp(min=1)
    e_cand = _lookup(keys, uc, nc) / _lookup(keys, uc, dc).clamp(min=1)
    support = torch.maximum(_lookup(keys, ub, db), _lookup(keys, uc, dc))

    order = torch.argsort(base.uid)
    uid_sorted = base.uid[order]
    pos = torch.searchsorted(uid_sorted, cand.uid).clamp(max=len(base) - 1)
    kept = uid_sorted[pos] == cand.uid
    moved = torch.zeros(len(cand), dtype=torch.bool, device=cand.xyz.device)
    moved[kept] = (cand.xyz[kept] - base.xyz[order[pos[kept]]]).norm(dim=-1) > move_eps
    touched = torch.cat([kc[~kept | moved], kb[~torch.isin(base.uid, cand.uid)]])
    return {"keys": keys, "gain": e_base - e_cand, "support": support, "changed": torch.isin(keys, touched),
            "kb": kb, "kc": kc, "cell": cell}


def gain_threshold(score: dict, margin: float, min_support: int, adaptive_k: float | None) -> float:
    """Acceptance threshold. If adaptive_k is given, the gain shared by the whole scene is treated as observation-side bias and subtracted.

    Most blocks touched by the candidate are fine, so the median and MAD of their gains serve as this scene's null distribution.
    threshold = max(margin, median + k · 1.4826 · MAD)
    """
    if adaptive_k is None:
        return margin
    g = score["gain"][score["changed"] & (score["support"] >= min_support)]
    if g.numel() < 8:
        return margin
    med = g.median()
    mad = (g - med).abs().median() * 1.4826
    return max(margin, float(med + adaptive_k * mad))


@torch.no_grad()
def apply_revision(base: PointMemory, cand: PointMemory, score: dict, margin: float = 0.05, min_support: int = 40,
                   adaptive_k: float | None = None, fallback: PointMemory | None = None) -> tuple[PointMemory, Verification]:
    """If fallback is given, non-accepted blocks take the state of fallback instead of base."""
    keys, gain, support = score["keys"], score["gain"], score["support"]
    thr = gain_threshold(score, margin, min_support, adaptive_k)
    decision = torch.full((keys.numel(),), REJECT, dtype=torch.long, device=keys.device)
    decision[support < min_support] = DEFER
    decision[(support >= min_support) & (gain >= thr)] = ACCEPT
    accept = (decision == ACCEPT).float()
    rest = base if fallback is None else fallback
    kr = score["kb"] if fallback is None else home_keys(fallback, base, score["cell"])
    out = rest.select(_lookup(kr, keys, accept) < 0.5)
    out.extend(cand.select(_lookup(score["kc"], keys, accept) > 0.5), keep_uid=True)
    out.next_uid = max(base.next_uid, cand.next_uid, rest.next_uid)
    return out, Verification(keys, gain, support, decision, score["changed"])


def verify_revision(base: PointMemory, cand: PointMemory, frames: list[dict], cfg, cell: float = 0.25,
                    margin: float = 0.05, min_support: int = 40, move_eps: float = 0.005,
                    fallback: PointMemory | None = None, adaptive_k: float | None = None) -> tuple[PointMemory, Verification]:
    score = score_revision(base, cand, frames, cfg, cell, move_eps)
    return apply_revision(base, cand, score, margin, min_support, adaptive_k, fallback)


