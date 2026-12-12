"""Evidence Encoding — input of Module B.

For each point of memory M_{t-1} and each pixel (point) of the current observation I_t, four kinds of evidence are computed.

    F_t = Concat(F_geometry, F_visibility, F_observation, F_memory)

Key quantity: **robust signed residual** r (meters, camera z direction)
    Compare the depth z_m of a memory point projected into the current camera with the observed depth interval
    [d_min, d_max] of the (2w+1)^2 window around that pixel.
        r = d_min - z_m  (> 0)  : observation is 'behind' the point -> the point is seen through (free-space violation, see-through)
        r = d_max - z_m  (< 0)  : observation is 'in front of' the point -> the point is occluded
        r = 0                   : inside the interval -> agreement
    Thresholds follow the depth noise model: τ_v(z) = max(τ_min, k·σ(z)),  τ_r(z) = max(τ_refine, 2·τ_v).

There are two kinds of elements.
    * memory point       (type=0) : VALID / UNCERTAIN / STALE candidate
    * observation point  (type=1) : NEW / VALID (already explained) / UNCERTAIN candidate
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ...geometry.camera import depth_noise_sigma, project
from ...geometry.voxel import VoxelIndex, region_ids
from ..memory.point_memory import observation_to_points

FEATURE_GROUPS = {
    "geometry": slice(0, 5),
    "visibility": slice(5, 9),
    "observation": slice(9, 14),
    "memory": slice(14, 21),
    "context": slice(22, 23),     # spatial coherence score (lets the learned diagnosis use surrounding context)
}
TYPE_INDEX = 21
FEATURE_DIM = 23
FEATURE_NAMES = [
    "g_abs_r_over_tau_v", "g_abs_r_over_tau_r", "g_abs_rcenter", "g_color_diff", "g_depth_spread",
    "v_in_view", "v_signed_r", "v_cos_angle", "v_depth",
    "o_valid_center", "o_valid_frac", "o_conf", "o_edge", "o_sigma",
    "m_conf", "m_obs_count", "m_age", "m_ev_agree", "m_ev_violate", "m_ev_occl", "m_stable",
    "type_is_obs",
    "c_coherence",
]


@dataclass
class Evidence:
    in_view: torch.Tensor
    has_obs: torch.Tensor
    pix: torch.Tensor          # linear index of the projected pixel (0 if outside the image)
    z_m: torch.Tensor
    z_target: torch.Tensor     # observed depth to match on REFINE
    r: torch.Tensor            # robust signed residual
    tau_v: torch.Tensor
    tau_r: torch.Tensor
    conf_o: torch.Tensor
    agree: torch.Tensor
    minor: torch.Tensor
    see_through: torch.Tensor
    occluded: torch.Tensor
    feat_mem: torch.Tensor     # (N, FEATURE_DIM)
    obs_pts: dict
    supported: torch.Tensor
    supported_wide: torch.Tensor
    feat_obs: torch.Tensor     # (P, FEATURE_DIM)
    hw: tuple[int, int]
    calib: float = 1.0                       # self-calibrated threshold multiplier (per frame)
    coherence: torch.Tensor | None = None   # (N,) spatial coherence score 0~1 (see spatial_coherence below)


def window_stats(depth: torch.Tensor, valid: torch.Tensor, w: int):
    """Min/max valid depth and valid fraction over a (2w+1)^2 window."""
    k = 2 * w + 1
    d = depth[None, None]
    v = valid[None, None]
    inf = torch.full_like(d, float("inf"))
    dmin = -F.max_pool2d(-torch.where(v, d, inf), k, 1, w)
    dmax = F.max_pool2d(torch.where(v, d, -inf), k, 1, w)
    frac = F.avg_pool2d(v.float(), k, 1, w, count_include_pad=False)
    return dmin[0, 0], dmax[0, 0], frac[0, 0]


@torch.no_grad()
def spatial_coherence(xyz: torch.Tensor, r: torch.Tensor, violating: torch.Tensor, observed: torch.Tensor, cell: float, min_pts: int = 8) -> torch.Tensor:
    """Spatial coherence evidence (Coherent Evidence).

    Group observed memory points into blocks of size `cell`, and per block compute
        f = violating fraction = |violating| / |observed|
        s = sign consistency   = |Σ r| / Σ |r|   (1 if all violating points deviate in the same direction)
    and assign the score c = f · s to every point in that block (blocks with fewer than min_pts observed points get 0.5 = undecidable).
    Real geometric errors (drift, wrong depth, ghosts) shift a whole surface patch in the same direction, so c is large;
    sensor noise, boundary pixels and pose error are scattered or mixed in sign, so c is small.
    """
    N = xyz.shape[0]
    out = torch.full((N,), 0.5, device=xyz.device)
    idx = torch.nonzero(observed, as_tuple=False)[:, 0]
    if idx.numel() == 0:
        return out
    _, inv = torch.unique(region_ids(xyz[idx], cell), return_inverse=True)
    R = int(inv.max()) + 1
    v = violating[idx].float()
    rr = r[idx] * v
    n = torch.zeros(R, device=xyz.device).index_add_(0, inv, torch.ones_like(v))
    nv = torch.zeros(R, device=xyz.device).index_add_(0, inv, v)
    sr = torch.zeros(R, device=xyz.device).index_add_(0, inv, rr)
    sa = torch.zeros(R, device=xyz.device).index_add_(0, inv, rr.abs())
    score = (nv / n.clamp(min=1)) * (sr.abs() / sa.clamp(min=1e-6))
    score = torch.where(n >= min_pts, score, torch.full_like(score, 0.5))
    out[idx] = score[inv]
    return out


def thresholds(z: torch.Tensor, dcfg):
    sigma = depth_noise_sigma(z, dcfg.noise_a, dcfg.noise_b)
    tau_v = torch.clamp(dcfg.tau_valid_k * sigma, min=dcfg.tau_valid_min)
    tau_r = torch.clamp(2.0 * tau_v, min=dcfg.tau_refine)
    return tau_v, tau_r, sigma


@torch.no_grad()
def compute_evidence(mem, obs: dict, cfg, t: float) -> Evidence:
    """Compute evidence between memory and the current observation. mem is an object with xyz/rgb/normal/conf/... attributes."""
    dcfg = cfg.diagnosis
    depth, valid = obs["depth"], obs["valid"]
    H, W = depth.shape
    N = len(mem)
    dev = depth.device
    dmin, dmax, vfrac = window_stats(depth, valid, dcfg.window)

    u, v, z_m = project(mem.xyz, obs["T_cw"], obs["K"])
    ui, vi = torch.round(u).long(), torch.round(v).long()
    in_view = (z_m > 0.05) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    pix = torch.where(in_view, vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1), torch.zeros_like(ui))

    def at(img):
        return img.reshape(-1)[pix]

    lo, hi, frac = at(dmin), at(dmax), at(vfrac)
    has_obs = in_view & (frac > 0)
    z_c = at(depth)
    valid_c = at(valid) & in_view
    r = torch.zeros(N, device=dev)
    beyond = has_obs & (z_m < lo)
    behind = has_obs & (z_m > hi)
    r[beyond] = (lo - z_m)[beyond]
    r[behind] = (hi - z_m)[behind]
    r_center = torch.where(valid_c, z_c - z_m, torch.zeros_like(z_m))
    # REFINE target depth: the center pixel value if valid, otherwise the nearer end of the interval
    z_target = torch.where(valid_c, z_c, torch.where(beyond, lo, torch.where(behind, hi, z_m)))

    tau_v, tau_r, sigma_m = thresholds(z_m.clamp(min=0.05), dcfg)
    # Self-Calibrated Threshold: measure the residual magnitude (median) of the majority of points that roughly agree with memory in this frame,
    # and widen the thresholds if the whole frame is offset (pose/calibration error). On a clean frame the multiplier is 1, so nothing changes.
    calib = 1.0
    if dcfg.self_calibrate:
        ok = valid_c & (r_center.abs() <= tau_r)
        if int(ok.sum()) >= 500:
            mad = float(r_center[ok].abs().median())
            calib = float(min(max(dcfg.calib_k * mad / dcfg.tau_valid_min, 1.0), dcfg.calib_max))
            tau_v = tau_v * calib
            tau_r = torch.maximum(tau_r, 2.0 * tau_v)
    # Observer-Uncertainty-Marginalized Evidence: given the frame pose covariance Σ (6×6, [ω, t], center c),
    # propagate to first order how much each memory point's residual can be perturbed by pose uncertainty.
    #     Δx_i = ω × (x_i − c) + t,   s_i² = J_i Σ J_iᵀ,   J_i = [ (x_i − c) × n_i ,  n_i ]   (variance of displacement along the normal)
    # To convert to a depth (line-of-sight) residual, divide by the incidence cos θ. τ_v,i ← sqrt(τ_v² + (k·s_i/cos θ_i)²).
    # Inconsistencies explainable by pose uncertainty are not counted as evidence -> only the unidentifiable 'points' are deferred.
    if obs.get("pose_cov") is not None:
        cam = obs["T_wc"][:3, 3]
        has_nrm = mem.normal.abs().sum(-1) > 0
        ray = F.normalize(mem.xyz - cam[None], dim=-1)
        nrm = torch.where(has_nrm[:, None], mem.normal, -ray)
        xc = mem.xyz - obs["pose_center"][None]
        J = torch.cat([torch.cross(xc, nrm, dim=-1), nrm], -1)
        s2 = ((J @ obs["pose_cov"]) * J).sum(-1).clamp(min=0)
        cosi = (nrm * ray).sum(-1).abs().clamp(min=0.2)
        extra = dcfg.pose_unc_k * torch.sqrt(s2) / cosi
        tau_v = torch.sqrt(tau_v ** 2 + extra ** 2)
        tau_r = torch.maximum(tau_r, 2.0 * tau_v)
    absr = r.abs()
    agree = has_obs & (absr <= tau_v)
    minor = has_obs & (absr > tau_v) & (absr <= tau_r)
    see_through = has_obs & (r > tau_r)
    # Explained Occlusion: even if a point is slightly 'behind' the observed surface (r<0, within the small-error range),
    # if that observed surface already agrees with another memory point, this point is not wrong but a different surface occluded by a known one
    # (back of an object, under a shelf, far side of a thin structure). A drifted surface has no agreeing memory point in front, so it stays a 'small error'.
    if dcfg.explained_occlusion and bool(agree.any()):
        # The vouching side (front point agreeing with the observation) must be 'no newer' than the occluded point: a just-inserted correct surface
        # must not vouch for wrong old geometry left behind it as valid (temporal asymmetry).
        b_img = torch.full((H * W,), float("inf"), device=dev)
        b_img.scatter_reduce_(0, pix[agree], mem.born[agree], reduce="amin", include_self=True)
        k = 2 * dcfg.window + 1
        b_img = -F.max_pool2d(-b_img.reshape(1, 1, H, W), k, 1, dcfg.window).reshape(-1)
        explained = minor & (r < 0) & (b_img[pix] <= mem.born)
        minor = minor & ~explained
    occluded = has_obs & (r < -tau_r)

    cam_center = obs["T_wc"][:3, 3]
    view_dir = F.normalize(cam_center[None] - mem.xyz, dim=-1)
    has_n = mem.normal.abs().sum(-1) > 0
    cos_signed = (mem.normal * view_dir).sum(-1)
    cos_m = torch.where(has_n, cos_signed.abs(), torch.full_like(z_m, 0.5))
    # Self-Occlusion: if a point whose normal faces away from the camera (back/underside of an object) lies 'behind' the observed surface,
    # it is not a small error but occluded by the same object -> exclude from inconsistency evidence and treat as occluded.
    if dcfg.self_occlusion:
        backface = has_n & (cos_signed < dcfg.backface_cos) & has_obs & (r < -tau_v)
        minor = minor & ~backface
        occluded = occluded | backface
    conf_o = at(obs["conf"]) * in_view
    color_diff = (mem.rgb - obs["rgb"].reshape(-1, 3)[pix]).abs().mean(-1) * has_obs
    spread = torch.where(has_obs, ((hi - lo) / z_m.clamp(min=0.1)).clamp(0, 0.5) * 2, torch.zeros_like(z_m))
    ho = has_obs.float()

    fm = torch.zeros(N, FEATURE_DIM, device=dev)
    fm[:, 0] = (absr / tau_v).clamp(max=5) / 5 * ho
    fm[:, 1] = (absr / tau_r).clamp(max=3) / 3 * ho
    fm[:, 2] = (r_center.abs() / tau_r).clamp(max=3) / 3
    fm[:, 3] = color_diff
    fm[:, 4] = spread
    fm[:, 5] = in_view.float()
    fm[:, 6] = (r / tau_r).clamp(-3, 3) / 3
    fm[:, 7] = cos_m
    fm[:, 8] = (z_m / 6).clamp(0, 1) * in_view
    fm[:, 9] = valid_c.float()
    fm[:, 10] = frac * in_view
    fm[:, 11] = conf_o
    fm[:, 12] = at(obs["edge"]).float() * in_view
    fm[:, 13] = (sigma_m / 0.05).clamp(max=1) * in_view
    fm[:, 14] = mem.conf
    fm[:, 15] = (torch.log1p(mem.obs_count) / 4).clamp(max=1)
    fm[:, 16] = ((t - mem.last_seen) / 30).clamp(0, 1)
    fm[:, 17] = (mem.ev_agree / 5).clamp(max=1)
    fm[:, 18] = (mem.ev_violate / 5).clamp(max=1)
    fm[:, 19] = (mem.ev_occl / 5).clamp(max=1)
    fm[:, 20] = mem.stable.float()

    pts = observation_to_points(obs, cfg.memory.stride)
    P = pts["xyz"].shape[0]
    vs = cfg.memory.voxel_size
    mem_near = mem.xyz[in_view]
    supported = VoxelIndex(mem_near, vs).contains(pts["xyz"], 1)
    supported_wide = supported | VoxelIndex(mem_near, 3 * vs).contains(pts["xyz"], 1)

    # Memory front depth (low-res z-buffer, 3x3 cell dilation) -> signed residual against observed pixels
    g = 4
    Hg, Wg = (H + g - 1) // g, (W + g - 1) // g
    zbuf = torch.full((Hg * Wg,), float("inf"), device=dev)
    if in_view.any():
        gu, gv, gz = (ui[in_view] // g), (vi[in_view] // g), z_m[in_view]
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                cu, cv = gu + du, gv + dv
                ok = (cu >= 0) & (cu < Wg) & (cv >= 0) & (cv < Hg)
                zbuf.scatter_reduce_(0, (cv[ok] * Wg + cu[ok]), gz[ok], reduce="amin", include_self=True)
    pv, pu = pts["pix"] // W, pts["pix"] % W
    z_front = zbuf[(pv // g) * Wg + (pu // g)]
    has_front = torch.isfinite(z_front)
    r_front = torch.where(has_front, pts["z"] - z_front, torch.zeros_like(pts["z"]))
    tv_o, tr_o, sigma_o = thresholds(pts["z"], dcfg)

    def at_o(img):
        return img.reshape(-1)[pts["pix"]]

    lo_o, hi_o = at_o(dmin), at_o(dmax)
    fo = torch.zeros(P, FEATURE_DIM, device=dev)
    fo[:, 0] = (~supported).float()
    fo[:, 1] = (~supported_wide).float()
    fo[:, 2] = torch.where(has_front, (r_front.abs() / tr_o).clamp(max=3) / 3, torch.ones_like(r_front))
    fo[:, 4] = ((hi_o - lo_o) / pts["z"].clamp(min=0.1)).clamp(0, 0.5) * 2
    fo[:, 5] = 1.0
    fo[:, 6] = (r_front / tr_o).clamp(-3, 3) / 3
    fo[:, 7] = at_o(obs["cosang"])
    fo[:, 8] = (pts["z"] / 6).clamp(0, 1)
    fo[:, 9] = 1.0
    fo[:, 10] = at_o(vfrac)
    fo[:, 11] = pts["conf"]
    fo[:, 12] = at_o(obs["edge"]).float()
    fo[:, 13] = (sigma_o / 0.05).clamp(max=1)
    fo[:, TYPE_INDEX] = 1.0

    coh = spatial_coherence(mem.xyz, r, minor | see_through, has_obs & ~occluded, dcfg.coherence_cell)
    fm[:, 22] = coh * ho
    fo[:, 22] = 0.5
    return Evidence(
        in_view=in_view, has_obs=has_obs, pix=pix, z_m=z_m, z_target=z_target, r=r, tau_v=tau_v, tau_r=tau_r,
        conf_o=conf_o, agree=agree, minor=minor, see_through=see_through, occluded=occluded, feat_mem=fm,
        obs_pts=pts, supported=supported, supported_wide=supported_wide, feat_obs=fo, hw=(H, W),
        calib=calib,
        coherence=coh,
    )


def mask_feature_groups(feat: torch.Tensor, groups) -> torch.Tensor:
    """Ablation A: zero out unused evidence groups (the type flag is always kept)."""
    if set(groups) >= set(FEATURE_GROUPS):
        return feat
    out = torch.zeros_like(feat)
    for g in groups:
        out[:, FEATURE_GROUPS[g]] = feat[:, FEATURE_GROUPS[g]]
    out[:, TYPE_INDEX] = feat[:, TYPE_INDEX]
    return out
