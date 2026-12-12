"""Evidence-Gated Adaptive Repair (Module C): evidence accumulation and repair action decision.

Actions
----
* KEEP    : keep (either fine, or decision deferred for lack of evidence)
* REFINE  : correct a small geometric error toward the observation
* REPLACE : remove geometry clearly inconsistent with the observation (the real geometry at that spot is filled by INSERT)
* INSERT  : add structure absent from memory

Evidence gating
---------------
Per frame, per-element evidence is accumulated in memory (decay γ).
    E_agree   <- γ·E_agree   + c · p(VALID)
    E_violate <- γ·E_violate + c · p(STALE)
    E_occl    <- γ·E_occl    + [occluded]
REPLACE/REFINE are confirmed only when  E_violate ≥ θ_E  and  E_violate / (E_violate + E_agree) ≥ ρ.
INSERT adds a tentative point, promoted to stable once re-observation yields E_agree ≥ θ_E.
With θ_E = 0 and gating off, single-frame decisions are executed immediately (B4 Diagnosis-Based Update).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ...constants import INSERT, KEEP, NEW, REFINE, REPLACE, STALE, VALID
from ..diagnosis.diagnose import Diagnosis
from ..diagnosis.evidence import Evidence


@dataclass
class RepairPlan:
    action_mem: torch.Tensor      # (N,) long
    action_obs: torch.Tensor      # (P,) long
    conf_mem: torch.Tensor        # (N,) action confidence
    conf_obs: torch.Tensor        # (P,)
    z_new: torch.Tensor           # (N,) target depth after REFINE (camera z)


@torch.no_grad()
def accumulate_evidence(mem, ev: Evidence, diag: Diagnosis, cfg, use_obs_conf: bool = True, coherence: bool | None = None) -> None:
    """Fold the current frame's diagnosis into the memory's evidence accumulators."""
    g = cfg.repair.evidence_decay
    iv = ev.in_view
    c = ev.conf_o.clamp(min=0.2) if use_obs_conf else torch.ones_like(ev.conf_o)
    c = c * ev.has_obs
    # Seen-through points count as strong evidence regardless of background depth noise
    c_v = torch.where(ev.see_through, c.clamp(min=0.6), c)
    coherence = cfg.diagnosis.coherence if coherence is None else coherence
    if coherence and ev.coherence is not None:
        # If a whole patch is offset in the same direction, a single frame's evidence counts more
        fl = cfg.diagnosis.coherence_floor
        c_eff = ((ev.coherence - fl) / (1.0 - fl)).clamp(0, 1)
        c_v = c_v * (1.0 + cfg.diagnosis.coherence_gain * c_eff)
    mem.ev_agree = torch.where(iv, mem.ev_agree * g + c * diag.prob_mem[:, VALID], mem.ev_agree)
    mem.ev_violate = torch.where(iv, mem.ev_violate * g + c_v * diag.prob_mem[:, STALE], mem.ev_violate)
    mem.ev_occl = torch.where(iv, mem.ev_occl * g + ev.occluded.float(), mem.ev_occl)
    if coherence and ev.coherence is not None and cfg.repair.evidence_pooling:
        pool_evidence(mem, ev, cfg)


@torch.no_grad()
def pool_evidence(mem, ev: Evidence, cfg) -> None:
    """Coherent Evidence Pooling: points within a jointly offset block share accumulated violation evidence.

    In blocks with high spatial coherence (c ≥ pool_min_coherence), raise the E_violate of points observed as violating in this frame
    up to the block's upper quantile (pool_quantile). Points of the same surface patch share the same error, so points with
    few observations (view edges, low-confidence pixels) also reach a repair decision via evidence gathered by their neighbors.
    Agreement evidence E_agree is untouched, so the evidence ratio condition (ρ) still applies.
    """
    from ...geometry.voxel import region_ids

    viol = (ev.minor | ev.see_through) & ev.has_obs & (ev.coherence >= cfg.repair.pool_min_coherence)
    idx = torch.nonzero(viol, as_tuple=False)[:, 0]
    if idx.numel() < 8:
        return
    _, inv = torch.unique(region_ids(mem.xyz[idx], cfg.diagnosis.coherence_cell), return_inverse=True)
    R = int(inv.max()) + 1
    e = mem.ev_violate[idx]
    # Per-block quantile
    order = torch.argsort(inv * 1e3 + e.clamp(max=999.0) / 1e3 * 0 + 0, stable=True)
    order = order[torch.argsort((inv[order].float() * 1e4 + e[order].clamp(max=99.0)), stable=True)]
    cnt = torch.bincount(inv, minlength=R)
    start = torch.cumsum(cnt, 0) - cnt
    q = (start + ((cnt - 1).float() * cfg.repair.pool_quantile).long()).clamp(max=idx.numel() - 1)
    target = e[order][q]                       # (R,) upper-quantile evidence of each block
    ok = cnt >= 8
    new = torch.where(ok[inv], torch.maximum(e, target[inv]), e)
    mem.ev_violate[idx] = new


@torch.no_grad()
def policy_rule(ev: Evidence, diag: Diagnosis, mem, cfg, gated: bool, theta: float | None = None) -> RepairPlan:
    """Rule-based repair policy."""
    theta = cfg.repair.evidence_threshold if theta is None else theta
    N = ev.in_view.shape[0]
    dev = ev.in_view.device
    stale = diag.state_mem == STALE
    small = stale & ev.minor            # small error -> refine candidate
    large = stale & ~ev.minor           # large inconsistency -> removal candidate
    ratio = mem.ev_violate / (mem.ev_violate + mem.ev_agree + 1e-6)
    if gated:
        strong = (mem.ev_violate >= theta) & (ratio >= cfg.repair.evidence_ratio)
        # Tentative points are not yet verified, so they are dropped immediately if inconsistent
        replace = large & (strong | ~mem.stable)
        # REFINE also checks pixel confidence (excludes edges and grazing surfaces)
        rg = cfg.repair.refine_gate
        ok_now = ev.conf_o >= cfg.repair.refine_min_conf
        if cfg.repair.evidence_pooling and ev.coherence is not None:   # in coherent blocks relax the pixel-confidence condition (the whole block is the witness)
            ok_now = ok_now | (ev.coherence >= cfg.repair.pool_min_coherence)
        refine = small & ((mem.ev_violate >= rg * theta) & (ratio >= cfg.repair.evidence_ratio) & ok_now | ~mem.stable)
    else:
        replace, refine = large, small
    action = torch.full((N,), KEEP, dtype=torch.long, device=dev)
    action[refine] = REFINE
    action[replace] = REPLACE
    conf = torch.where(action == KEEP, 1 - ratio.clamp(0, 1) * ev.has_obs, ratio.clamp(0.3, 1))

    a_obs = torch.full_like(diag.state_obs, KEEP)
    a_obs[diag.state_obs == NEW] = INSERT
    return RepairPlan(action, a_obs, conf, diag.prob_obs.max(-1).values, ev.z_target.clone())


@torch.no_grad()
def policy_learned(net, ev: Evidence, diag: Diagnosis, mem, obs: dict, cfg, gated: bool, t_norm: float = 0.0, theta: float | None = None) -> RepairPlan:
    """Predict actions with the learned policy network (Cross-Attention + Spatial-Temporal Transformer).

    REPLACE/REFINE proposed by the network must still pass evidence gating to be executed.
    """
    theta = cfg.repair.evidence_threshold if theta is None else theta
    N = ev.in_view.shape[0]
    dev = ev.in_view.device
    idx = torch.nonzero(ev.in_view, as_tuple=False)[:, 0]
    feat = torch.cat([ev.feat_mem[idx], ev.feat_obs], 0)
    prob = torch.cat([diag.prob_mem[idx], diag.prob_obs], 0)
    xyz = torch.cat([mem.xyz[idx], ev.obs_pts["xyz"]], 0)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        out = net(feat, prob, xyz, obs["T_cw"], cfg.memory.region_size, t_norm)
    p = torch.softmax(out["action"].float(), -1)
    n_in = idx.shape[0]
    action = torch.full((N,), KEEP, dtype=torch.long, device=dev)
    conf = torch.ones(N, device=dev)
    action[idx] = p[:n_in].argmax(-1)
    conf[idx] = p[:n_in].max(-1).values
    z_new = ev.z_m.clone()
    z_new[idx] = ev.z_m[idx] + out["delta"][:n_in].float() * ev.tau_r[idx]
    if gated:
        ratio = mem.ev_violate / (mem.ev_violate + mem.ev_agree + 1e-6)
        strong = (mem.ev_violate >= theta) & (ratio >= cfg.repair.evidence_ratio)
        weak = (mem.ev_violate >= cfg.repair.refine_gate * theta) & (ratio >= cfg.repair.evidence_ratio) & (ev.conf_o >= cfg.repair.refine_min_conf)
        action[(action == REPLACE) & ~(strong | ~mem.stable)] = KEEP
        action[(action == REFINE) & ~(weak | ~mem.stable)] = KEEP
    a_obs = p[n_in:].argmax(-1)
    return RepairPlan(action, a_obs, conf, p[n_in:].max(-1).values, z_new)


@torch.no_grad()
def gt_actions(ev: Evidence, mem, s_mem: torch.Tensor, s_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expected Repair Action of the benchmark.

    Memory points labeled STALE get the action defined by their corruption type (mem.gt_action: REFINE or REPLACE),
    observation points labeled NEW get INSERT, everything else KEEP.
    """
    a_mem = torch.full_like(s_mem, KEEP)
    st = s_mem == STALE
    a_mem[st] = mem.gt_action[st].long()
    a_obs = torch.full_like(s_obs, KEEP)
    a_obs[s_obs == NEW] = INSERT
    return a_mem, a_obs
