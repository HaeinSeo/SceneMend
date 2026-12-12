"""Functions that turn diagnosis/repair results into 2D maps and 3D colorings. All figures are built from real model outputs.

The 2D maps merge (1) the states of observation points and (2) the states of memory points projected into the current camera into one image.
Overlapping pixels are resolved by priority STALE > NEW > UNCERTAIN > VALID (so errors are never hidden).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..constants import ACTION_COLORS, INSERT, KEEP, NEW, REFINE, REPLACE, STALE, STATE_COLORS, UNCERTAIN, VALID
from .colors import colorize, depth_vis, label_vis

_STATE_PRIORITY = torch.tensor([1, 3, 2, 4])      # VALID, NEW, UNCERTAIN, STALE → priority
_STATE_FROM_PRI = torch.tensor([0, VALID, UNCERTAIN, NEW, STALE])
_ACTION_PRIORITY = torch.tensor([1, 2, 4, 3])     # KEEP, REFINE, REPLACE, INSERT
_ACTION_FROM_PRI = torch.tensor([0, KEEP, REFINE, INSERT, REPLACE])

VIS_COLORS = np.array([[1, 1, 1], [0.36, 0.72, 0.36], [0.25, 0.45, 0.85], [0.98, 0.76, 0.10], [0.55, 0.55, 0.55]], dtype=np.float32)
VIS_NAMES = ["no memory", "visible", "see-through", "occluded", "no valid depth"]


def _label_map(hw, pri_tables, items, dilate: int):
    """items: [(pix, label)] → label image (H,W) merged by max priority, plus a coverage mask."""
    H, W = hw
    pri, back = pri_tables
    dev = items[0][0].device
    img = torch.zeros(H * W, device=dev)
    for pix, lab in items:
        if pix.numel():
            img.scatter_reduce_(0, pix, pri.to(dev)[lab.long()].float(), reduce="amax", include_self=True)
    img = img.reshape(1, 1, H, W)
    if dilate > 0:
        img = F.max_pool2d(img, 2 * dilate + 1, 1, dilate)
    img = img[0, 0].long()
    return back.to(dev)[img], img > 0


def state_map(ev, s_mem: torch.Tensor, s_obs: torch.Tensor, dilate: int = 1) -> np.ndarray:
    """Scene-state map (RGB uint8). Pass either predicted or GT states as s_mem/s_obs."""
    m = ev.has_obs & (s_mem == STALE)   # only STALE memory points are overdrawn (the rest are represented by observation points)
    lab, cov = _label_map(ev.hw, (_STATE_PRIORITY, _STATE_FROM_PRI), [(ev.obs_pts["pix"], s_obs), (ev.pix[m], s_mem[m])], dilate)
    return label_vis(lab, STATE_COLORS, cov)


def action_map(ev, a_mem: torch.Tensor, a_obs: torch.Tensor, dilate: int = 1) -> np.ndarray:
    m = ev.has_obs & (a_mem != KEEP)
    lab, cov = _label_map(ev.hw, (_ACTION_PRIORITY, _ACTION_FROM_PRI), [(ev.obs_pts["pix"], a_obs), (ev.pix[m], a_mem[m])], dilate)
    return label_vis(lab, ACTION_COLORS, cov)


def visibility_map(ev, dilate: int = 2) -> np.ndarray:
    """Visibility of memory points: visible (match/small error) / see-through (free-space violation) / occluded / no valid depth."""
    H, W = ev.hw
    iv = ev.in_view
    lab = torch.full_like(ev.pix, 4)
    lab[ev.has_obs] = 1
    lab[ev.see_through] = 2
    lab[ev.occluded] = 3
    pri = torch.tensor([0, 1, 4, 3, 2])   # see-through > occluded > no depth > visible
    back = torch.tensor([0, 1, 4, 3, 2])
    out, _ = _label_map((H, W), (pri, back), [(ev.pix[iv], lab[iv])], dilate)
    return label_vis(out, VIS_COLORS)


def residual_map(ev, vmax: float = 0.3, dilate: int = 2) -> np.ndarray:
    """Geometric residual |r| [m] map (memory points → pixels, max)."""
    H, W = ev.hw
    img = torch.full((H * W,), -1.0, device=ev.r.device)
    m = ev.has_obs
    img.scatter_reduce_(0, ev.pix[m], ev.r.abs()[m], reduce="amax", include_self=True)
    img = img.reshape(1, 1, H, W)
    if dilate > 0:
        img = F.max_pool2d(img, 2 * dilate + 1, 1, dilate)
    img = img[0, 0]
    return colorize(img, 0, vmax, "inferno", invalid=img < 0)


def confidence_map(ev, prob_mem: torch.Tensor, prob_obs: torch.Tensor, dilate: int = 1) -> np.ndarray:
    """Diagnosis confidence (probability of the predicted state) map."""
    H, W = ev.hw
    img = torch.full((H * W,), -1.0, device=prob_obs.device)
    img[ev.obs_pts["pix"]] = prob_obs.max(-1).values
    m = ev.has_obs                      # project memory-point confidence and overwrite
    img[ev.pix[m]] = prob_mem[m].max(-1).values
    img = img.reshape(1, 1, H, W)
    if dilate > 0:
        img = F.max_pool2d(img, 2 * dilate + 1, 1, dilate)
    img = img[0, 0]
    return colorize(img, 0.25, 1.0, "viridis", invalid=img < 0)


def diagnosis_panels(obs: dict, ev, diag, plan, s_mem_gt=None, s_obs_gt=None) -> tuple[list[np.ndarray], list[str], dict[int, str]]:
    """List of diagnosis/repair 2D panels for one frame (with titles and legend positions)."""
    depth = obs["depth"]
    dmax = float(depth[depth > 0].quantile(0.99)) if (depth > 0).any() else 1.0
    rgb = (obs["rgb"].clamp(0, 1) * 255).byte().cpu().numpy()
    valid = np.repeat((obs["valid"].cpu().numpy() * 255).astype(np.uint8)[..., None], 3, -1)
    imgs = [rgb, depth_vis(depth, 0.3, dmax), valid, visibility_map(ev), residual_map(ev),
            colorize(obs["conf"], 0, 1, "viridis", invalid=~obs["valid"]), state_map(ev, diag.state_mem, diag.state_obs)]
    titles = ["RGB $I_t$", "Depth $D_t$", "Depth validity mask", "Visibility of memory $M_{t-1}$", "Geometric residual |r| (0-0.3 m)",
              "Observation confidence", "Scene-state prediction $S_t$"]
    legends = {6: "state"}
    if s_mem_gt is not None:
        imgs.append(state_map(ev, s_mem_gt, s_obs_gt))
        titles.append("GT state map")
        legends[len(imgs) - 1] = "state"
    imgs.append(confidence_map(ev, diag.prob_mem, diag.prob_obs))
    titles.append("Diagnosis confidence")
    imgs.append(action_map(ev, plan.action_mem, plan.action_obs))
    titles.append("Repair action map $A_t$")
    legends[len(imgs) - 1] = "action"
    return imgs, titles, legends

CHANGE_COLORS = np.array([[0.70, 0.70, 0.70], [0.98, 0.76, 0.10], [0.62, 0.36, 0.90]], dtype=np.float32)  # preserved / refined / inserted
CHANGE_NAMES = ["preserved", "refined", "inserted"]


@torch.no_grad()
def classify_changes(before, after, eps: float = 0.02):
    """Match memory before/after the update by uid.

    Returns: (per-point label for after: 0=preserved 1=refined (moved>eps) 2=inserted,  per-point removed flag for before)
    """
    ub, ua = before.uid, after.uid
    order = torch.argsort(ub)
    sb = ub[order]
    pos = torch.searchsorted(sb, ua).clamp(max=max(len(sb) - 1, 0))
    existed = (sb[pos] == ua) if len(sb) else torch.zeros_like(ua, dtype=torch.bool)
    lab = torch.full((len(after),), 2, dtype=torch.long, device=ua.device)
    idx_b = order[pos]
    moved = (after.xyz - before.xyz[idx_b]).norm(dim=-1) > eps
    lab[existed & ~moved] = 0
    lab[existed & moved] = 1
    alive = torch.zeros(len(before), dtype=torch.bool, device=ub.device)
    alive[idx_b[existed]] = True
    return lab, ~alive


def error_colors(xyz, ref_xyz, vmax: float = 0.10) -> np.ndarray:
    """Color by distance to the reference geometry (local geometric error)."""
    from ..evaluation.metrics import nn_dist
    from .colors import scalar_colors

    return scalar_colors(nn_dist(xyz, ref_xyz), 0, vmax, "turbo")
