"""Photometric Consistency Evidence — the 'change evidence' gate of the 3DGS backend.

Background
----
Geometric diagnosis (models/diagnosis) looks only at the residual between observed depth and memory. When depth is estimated
(VGGT etc.), noise makes even unchanged Gaussians 'suspect'/REFINE targets en masse, so a local update behaves like a full update.
Because 3DGS memory can be rendered, a second, depth-independent evidence is available:
**"Does the current memory rendered from the new viewpoint already match the new image?"**

Evidence definition (color units 0~1, pixel units px, view = training frame used for the update)
--------------------------------------------------------------------
1. Pixel error map (view v). Compute per pixel the same photometric loss the optimizer minimizes, averaged over a (2w+1)² window.
       d_v(p) = (1−λ_s)·mean_c|Î_v(p) − I_v(p)| + λ_s·(1 − SSIM_v(p))            λ_s = gaussian.lambda_ssim
       e_v(p) = box_{(2w+1)²}( d_v )(p)                                          w   = gaussian.photo_window [px]
   Unexplained pixels:
       U_v(p) = [ e_v(p) > τ_p ]  ∨  [ box( α_v < 0.5 ∧ D_v > 0 )(p) > 0.5 ]     τ_p = gaussian.photo_tau [color units]
   The second term covers pixels where 'observed depth sees a surface but memory is empty' (caught even if background and image colors coincide).
   For frames without observed depth only the first term is used.

2. Attribution to Gaussians. The rendered color of pixel p is Σ_i w_i(p)·c_i,  w_i(p) = T_i(p)·α_i(p) (the rasterizer's compositing weight).
   Compute the total contribution of Gaussian i in view v, and the part of it landing on unexplained pixels.
       C_{i,v} = Σ_p w_i(p)            [px]        V_{i,v} = Σ_p U_v(p)·w_i(p)   [px]
   Computation: render with a zero-filled 2-channel probe in place of color, and differentiate Σ_p (U_v(p)·out_0(p) + out_1(p)) w.r.t. the probe.
   Compositing is linear in color, so the gradient is exactly (V_{i,v}, C_{i,v}). The rasterizer's own occlusion/opacity handling is reused
   (no approximations such as center projection + depth comparison).

3. Per-view vote and accumulation.
       visible: C_{i,v} ≥ c_min                                      c_min = gaussian.photo_min_contrib [px]
       VIOLATE: visible ∧ V_{i,v} / C_{i,v} ≥ ρ_px                   ρ_px  = gaussian.photo_viol_frac
       AGREE  : visible ∧ V_{i,v} / C_{i,v} <  ρ_px
       n_viol(i), n_agree(i) = number of views

4. Gate.
       strong(i) = n_viol ≥ k  ∧  n_viol / (n_viol + n_agree) ≥ ρ_view      k = gaussian.photo_min_views, ρ_view = gaussian.photo_ratio
       region(i) = n_viol ≥ 1                                               (touches the union of back-projected change regions)
   * Structural actions (REPLACE / REFINE) and 'suspicion' (unfreezing) are allowed only for strong Gaussians.
   * Preservation targets around the revision (participate in optimization with the preservation loss) are only region Gaussians.
   * INSERT is allowed only for observation points originating from that frame's unexplained pixels U_v.
   * All other Gaussians are KEEP + fully frozen (gradient 0) -> values remain bit-identical.
   Gaussians inserted after the evidence was computed (uid not in the table) are not gated (always allowed).

Limitations
----
* A slightly shifted surface of uniform color (drift of a textureless wall) produces no photometric evidence -> the gate blocks such errors.
  RSR may drop in settings where sensor depth is trustworthy, so it is toggled by a flag (gaussian.photo_gate).
* Existing Gaussians occluded behind a new object contribute to 'wrongly rendered pixels' and receive a VIOLATE vote in that view.
  If they agree in other views the ρ_view condition filters them, but Gaussians occluded in every view become strong.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from gsplat import rasterization

from ..constants import INSERT, KEEP
from ..evaluation.image_metrics import ssim_map
from ..geometry.camera import invert_pose
from ..models.memory.point_memory import PointMemory
from .model import gaussian_params, render_gaussians


def _box(x: torch.Tensor, w: int) -> torch.Tensor:
    """(2w+1)² window mean (only valid pixels at the borders)."""
    return F.avg_pool2d(x[None, None].float(), 2 * w + 1, 1, w, count_include_pad=False)[0, 0]


@torch.no_grad()
def unexplained_pixels(rgb_render: torch.Tensor, alpha: torch.Tensor, rgb: torch.Tensor, depth: torch.Tensor | None, g) -> tuple[torch.Tensor, torch.Tensor]:
    """One view's (unexplained pixels U (H,W) bool, window-mean error e (H,W)). Item 1 of the module docstring."""
    d = (1 - g.lambda_ssim) * (rgb_render - rgb).abs().mean(-1) + g.lambda_ssim * (1 - ssim_map(rgb_render, rgb).mean(0))
    err = _box(d, g.photo_window)
    mask = err > g.photo_tau
    if depth is not None:
        mask = mask | (_box((alpha < 0.5) & (depth > 0), g.photo_window) > 0.5)
    return mask, err


def contribution_sums(mem: PointMemory, K: torch.Tensor, T_wc: torch.Tensor, hw, maps: torch.Tensor) -> torch.Tensor:
    """Returns per-Gaussian Σ_p maps_c(p)·w_i(p) as (N, C). maps: (H, W, C). Item 2 of the module docstring."""
    p = gaussian_params(mem)
    H, W = hw
    with torch.enable_grad():
        probe = torch.zeros(len(mem), maps.shape[-1], device=mem.device, requires_grad=True)
        out, _, _ = rasterization(p["means"].detach(), p["quats"].detach(), p["scales"].detach(), p["opacities"].detach(), probe,
                                  invert_pose(T_wc.to(mem.device))[None], K.to(mem.device)[None], W, H, near_plane=0.05, render_mode="RGB")
        (out[0] * maps).sum().backward()
    return probe.grad.detach()


def _frame_key(T_wc: torch.Tensor) -> bytes:
    return T_wc.detach().cpu().numpy().tobytes()


@dataclass
class PhotometricEvidence:
    """Result of compute_photometric_evidence. Evidence is looked up by the uid at computation time (independent of later deletions/insertions)."""
    uid: torch.Tensor                 # (N,) uid of the Gaussians the evidence was computed for
    n_viol: torch.Tensor              # (N,) number of VIOLATE views
    n_agree: torch.Tensor             # (N,) number of AGREE views
    viol_px: torch.Tensor             # (N,) Σ_v V_{i,v}  [px]
    contrib_px: torch.Tensor          # (N,) Σ_v C_{i,v}  [px]
    min_views: int
    ratio: float
    masks: dict = field(default_factory=dict)       # frame (T_wc bytes) -> unexplained pixels (H,W) bool
    stats: dict = field(default_factory=dict)

    def __post_init__(self):
        strong = (self.n_viol >= self.min_views) & (self.n_viol >= self.ratio * (self.n_viol + self.n_agree))
        n = int(self.uid.max()) + 1 if self.uid.numel() else 0
        self._strong = torch.zeros(n, dtype=torch.bool, device=self.uid.device)
        self._region = torch.zeros(n, dtype=torch.bool, device=self.uid.device)
        self._strong[self.uid] = strong
        self._region[self.uid] = self.n_viol >= 1
        self.stats.update(n_gaussians=int(self.uid.numel()), n_strong=int(strong.sum()), n_region=int((self.n_viol >= 1).sum()))

    def _lookup(self, table: torch.Tensor, uid: torch.Tensor) -> torch.Tensor:
        known = (uid >= 0) & (uid < table.shape[0])
        out = torch.ones_like(uid, dtype=torch.bool)          # uid not in table = Gaussian inserted later -> not gated
        out[known] = table[uid[known]]
        return out

    def strong(self, uid: torch.Tensor) -> torch.Tensor:
        """Is there photometric violation evidence from multiple views (allows structural actions / suspicion)."""
        return self._lookup(self._strong, uid)

    def region(self, uid: torch.Tensor) -> torch.Tensor:
        """Did it contribute to a change region in at least one view (allows joining optimization as a preservation target)."""
        return self._lookup(self._region, uid)

    def pixel_mask(self, frame: dict) -> torch.Tensor | None:
        return self.masks.get(_frame_key(frame["T_wc"]))

    @torch.no_grad()
    def gate_plan(self, mem: PointMemory, ev, plan, frame: dict) -> dict:
        """Filter the repair plan with photometric evidence (in place). Returns: number of blocked actions."""
        blocked = (plan.action_mem != KEEP) & ~self.strong(mem.uid)
        plan.action_mem[blocked] = KEEP
        n_ins = 0
        mask = self.pixel_mask(frame)
        if mask is not None:
            off = (plan.action_obs == INSERT) & ~mask.reshape(-1)[ev.obs_pts["pix"]]
            plan.action_obs[off] = KEEP
            n_ins = int(off.sum())
        return {"n_gate_blocked": int(blocked.sum()), "n_gate_insert_blocked": n_ins}


@torch.no_grad()
def compute_photometric_evidence(mem: PointMemory, frames: list[dict], cfg, background=(0.0, 0.0, 0.0)) -> PhotometricEvidence:
    """Render the current memory mem from the poses of frames (tensor dicts: rgb 0~1, K, T_wc, optionally depth) and collect photometric evidence.

    mem is not modified. Thresholds are cfg.gaussian.photo_* (configs/default.yaml); definitions in the module docstring.
    """
    g = cfg.gaussian
    dev = mem.device
    N = len(mem)
    n_viol, n_agree = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    viol_px, contrib_px = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    masks, frac = {}, []
    for f in frames:
        rgb = f["rgb"].to(dev)
        depth = f["depth"].to(dev) if "depth" in f else None
        hw = rgb.shape[:2]
        rgb_r, _, alpha = render_gaussians(mem, f["K"], f["T_wc"], hw, background)
        mask, _ = unexplained_pixels(rgb_r, alpha, rgb, depth, g)
        masks[_frame_key(f["T_wc"])] = mask
        frac.append(float(mask.float().mean()))
        if N == 0:
            continue
        s = contribution_sums(mem, f["K"], f["T_wc"], hw, torch.stack([mask.float(), torch.ones_like(alpha)], -1))
        v, c = s[:, 0], s[:, 1]
        vis = c >= g.photo_min_contrib
        bad = vis & (v >= g.photo_viol_frac * c)
        n_viol += bad
        n_agree += vis & ~bad
        viol_px += v
        contrib_px += c
    return PhotometricEvidence(uid=mem.uid.clone(), n_viol=n_viol, n_agree=n_agree, viol_px=viol_px, contrib_px=contrib_px,
                               min_views=int(g.photo_min_views), ratio=float(g.photo_ratio), masks=masks,
                               stats={"n_frames": len(frames), "unexplained_px_frac": sum(frac) / max(len(frac), 1),
                                      "n_never_visible": int(((n_viol + n_agree) == 0).sum())})
