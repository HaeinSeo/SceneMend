"""Scene-State Diagnosis (Module B): rule-based diagnosis, learned diagnosis, GT label definition.

State definitions (element = memory point or observation point)
------------------------------------------
* VALID     : memory point consistent with the current observation / observation point already explained by memory
* NEW       : reliable observation point with no corresponding geometry in memory
* UNCERTAIN : element whose decision must be deferred due to insufficient observation (out of view, occluded, invalid depth, low-confidence observation)
* STALE     : memory point truly inconsistent with the observation (free-space violation or small geometric error)

Principle: 'not visible' is never evidence for STALE. Occluded or out-of-view points are UNCERTAIN.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ...constants import NEW, STALE, UNCERTAIN, VALID
from ...geometry.voxel import VoxelIndex
from .evidence import FEATURE_GROUPS, Evidence, mask_feature_groups

ALL_GROUPS = tuple(FEATURE_GROUPS)


@dataclass
class Diagnosis:
    state_mem: torch.Tensor   # (N,) long
    prob_mem: torch.Tensor    # (N,4)
    state_obs: torch.Tensor   # (P,) long
    prob_obs: torch.Tensor    # (P,4)


def _one_hot_soft(state: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
    """State and confidence -> probability-like vector (confidence c on the given state, the rest spread evenly)."""
    p = ((1 - conf) / 3)[:, None].repeat(1, 4)
    p.scatter_(1, state[:, None], conf[:, None])
    return p


@torch.no_grad()
def diagnose_rule(ev: Evidence, mem, cfg, groups=ALL_GROUPS, coherence: bool | None = None) -> Diagnosis:
    """Rule-based diagnosis. `groups` restricts which evidence types are used (Ablation A).

    * geometry only     : looks only at the unsigned residual -> occluded points are misjudged as STALE.
    * + visibility      : distinguishes residual sign (seen-through/occluded) and field of view -> occluded/out-of-view are UNCERTAIN.
    * + observation     : evidence from low-confidence pixels (edges, far range, grazing surfaces) is deferred.
    * + memory          : a single small inconsistency of a stable, long-agreeing point is treated as noise.
    """
    use_vis = "visibility" in groups
    use_obs = "observation" in groups
    use_mem = "memory" in groups
    dcfg = cfg.diagnosis
    N = ev.in_view.shape[0]
    dev = ev.in_view.device

    inconsistent = ev.has_obs & ~ev.agree
    if use_vis:
        state = torch.full((N,), UNCERTAIN, dtype=torch.long, device=dev)
        stale = ev.see_through | ev.minor
    else:
        # Without a notion of visibility, 'no evidence' and 'fine' cannot be distinguished -> default VALID
        state = torch.full((N,), VALID, dtype=torch.long, device=dev)
        stale = inconsistent
    conf = torch.full((N,), 0.6, device=dev)
    state[ev.agree] = VALID
    reliable = ev.conf_o >= 0.15 if use_obs else torch.ones_like(ev.agree)
    if use_mem:
        # Stable, long-agreeing point: one small inconsistency is treated as sensor/pose noise
        trusted = mem.stable & (mem.ev_agree >= 2.0) & (mem.ev_violate < 0.5)
        stale = stale & ~(ev.minor & trusted & (ev.r.abs() < 1.5 * ev.tau_v))
    coherence = dcfg.coherence if coherence is None else coherence
    if coherence and use_vis and ev.coherence is not None:
        # Spatial coherence: an 'isolated small inconsistency' not shared by its neighbors is treated as noise and excluded from STALE.
        isolated = ev.minor & (ev.coherence < dcfg.coherence_low)
        stale = stale & ~isolated
        state[isolated] = VALID
    state[stale & reliable] = STALE
    if use_obs:
        state[stale & ~reliable] = UNCERTAIN
    c_obs = ev.conf_o if use_obs else ev.has_obs.float()
    conf = torch.where(state == VALID, 0.5 + 0.5 * c_obs * (1 - (ev.r.abs() / ev.tau_v).clamp(max=1)), conf)
    conf = torch.where(state == STALE, 0.5 + 0.5 * c_obs * (ev.r.abs() / ev.tau_r).clamp(max=1), conf)

    P = ev.supported.shape[0]
    s_obs = torch.full((P,), VALID, dtype=torch.long, device=dev)
    rel_o = ev.obs_pts["conf"] >= cfg.repair.insert_min_conf if use_obs else torch.ones(P, dtype=torch.bool, device=dev)
    s_obs[~ev.supported & rel_o] = NEW
    s_obs[~ev.supported & ~rel_o] = UNCERTAIN
    c_o = torch.where(s_obs == NEW, 0.5 + 0.5 * ev.obs_pts["conf"] * (~ev.supported_wide).float(), torch.full((P,), 0.7, device=dev))
    return Diagnosis(state, _one_hot_soft(state, conf.clamp(0.25, 1)), s_obs, _one_hot_soft(s_obs, c_o.clamp(0.25, 1)))


@torch.no_grad()
def gt_states(ev: Evidence, mem, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """Benchmark GT state labels (for training/evaluation). Only usable when the corruption mask (mem.gt_error) is known.

    Memory points
        observable = in view ∧ valid depth exists nearby ∧ not occluded (r ≥ -τ_r)
        STALE      = corrupted point (gt_error) ∧ observable
        VALID      = uncorrupted point ∧ observable
        UNCERTAIN  = otherwise (insufficient observation)
    Observation points
        clean_support = an uncorrupted memory point exists within 1-2 voxels
        NEW        = ¬clean_support ∧ reliable observation (conf ≥ insert_min_conf)
        UNCERTAIN  = ¬clean_support ∧ low-confidence observation
        VALID      = clean_support
    """
    vs = cfg.memory.voxel_size
    observable = ev.has_obs & ~ev.occluded
    wrong = mem.gt_error  # at corruption time only points 'more than 1.5 voxels off the clean surface' are flagged as errors
    s_mem = torch.full((len(mem),), UNCERTAIN, dtype=torch.long, device=mem.xyz.device)
    s_mem[observable & ~wrong] = VALID
    s_mem[observable & wrong] = STALE

    pts = ev.obs_pts
    clean = VoxelIndex(mem.xyz[ev.in_view & ~wrong], vs).contains(pts["xyz"], 1)
    rel = pts["conf"] >= cfg.repair.insert_min_conf
    s_obs = torch.full((pts["xyz"].shape[0],), VALID, dtype=torch.long, device=mem.xyz.device)
    s_obs[~clean & rel] = NEW
    s_obs[~clean & ~rel] = UNCERTAIN
    return s_mem, s_obs


@torch.no_grad()
def diagnose_learned(net, ev: Evidence, mem, obs: dict, cfg, groups=ALL_GROUPS) -> Diagnosis:
    """Predict states with the learned diagnosis network. Out-of-view memory points are UNCERTAIN by definition."""
    N = ev.in_view.shape[0]
    dev = ev.in_view.device
    idx = torch.nonzero(ev.in_view, as_tuple=False)[:, 0]
    feat = torch.cat([ev.feat_mem[idx], ev.feat_obs], 0)
    xyz = torch.cat([mem.xyz[idx], ev.obs_pts["xyz"]], 0)
    feat = mask_feature_groups(feat, groups)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits = net(feat, xyz, obs["T_cw"], cfg.memory.region_size)["state"]
    prob = torch.softmax(logits.float(), -1)
    n_in = idx.shape[0]
    prob_mem = torch.zeros(N, 4, device=dev)
    prob_mem[:, UNCERTAIN] = 1.0
    prob_mem[idx] = prob[:n_in]
    prob_obs = prob[n_in:]
    return Diagnosis(prob_mem.argmax(-1), prob_mem, prob_obs.argmax(-1), prob_obs)
