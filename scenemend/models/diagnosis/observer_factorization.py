"""Observer–Scene Factorization and identifiability-based deferral.

Problem
----
The signed normal-direction residual e_{i,t} [m] between memory point i and the observation of frame t arises from two distinct causes.

    e_{i,t}  ≈  a_t(x_i)  +  m_i  +  ε_{i,t}

    a_t : observer (frame) component — pose/depth error of frame t. Applies to all points of that frame as a single rigid transform D_t ∈ SE(3), and differs per frame.
    m_i : scene (memory) component — geometric error of memory point i. Attached to world coordinates, so it persists across viewpoints.
    ε   : noise. (Occlusion and free-space violations are excluded at the correspondence stage.)

A single frame cannot separate a_t from m_i (both produce the same residual). Across multiple frames,
    * a_t is "shared within a frame, varying across frames",  m_i is "persistent across frames, spatially local"
so they separate. Separation conditions (identifiability):
    (C1) point i has correspondences in 2 or more frames  -> m_i can be estimated
    (C2) frame t has enough anchors (points that are not scene errors)  -> D_t can be estimated
Frames violating C2 (scene error dominates the view, dynamic objects, insufficient overlap) are **deferred** rather than clipped by a fixed cap.

Estimation (alternating robust estimation)
    Repeat:
      (a) Per frame: solve a robust point-to-plane registration using only anchors (= correspondences outside the scene-error set W) to update D_t (registration repeated R rounds to converge even under large perturbations).
          Each round applies majority-consensus trimming (drop the minority with residual > 1.5τ and re-estimate) so local scene errors are not absorbed into the pose
      (b) Collect post-registration residuals e_{i,t}, take the per-point median over frames m̂_i, and pool spatially by block (coherence_cell) mean
      (c) W <- { i : observed frames ≥ 2  ∧  |m̂_i| > τ  ∧  |block mean| > τ }      (τ = diagnosis.tau_valid_min)
    Defer: anchor count < min_anchor  ∨  anchor fraction < min_anchor_frac  ∨  post-registration anchor inlier ratio < min_inlier

Complexity: per-frame evidence computation O(N + HW), (outer + 1) × R times. The residual matrix is T × N float32 (30 frames × 200k points = 24 MB).
Relation to classical methods: (a) is ICP; the whole is in the family of local bundle adjustment with robust kernels. What this module adds is
the alternating structure that "explicitly excludes scene errors from pose estimation" and the rule "defer when not identifiable".
"""
from __future__ import annotations

import torch

from ...geometry.registration import _exp_so3, rotation_angle_deg
from ...geometry.voxel import region_ids
from ..memory.point_memory import prepare_observation
from .evidence import compute_evidence


@torch.no_grad()
def _solve_pose(q, p, n, w, huber: float, iters: int = 3, kappa: float = 0.05, sigma_e: float = 0.03, sigma_p: float = 0.05):
    """Degeneracy-aware point-to-plane rigid registration. Returns: (R (3,3), t (3,), covariance (6,6) [ω, t order, about center c], center c (3,)).

    Eigendecompose the Gauss-Newton normal equations A δ = b and do not update along directions whose eigenvalue is below κ·λ_max
    (directions the geometry barely constrains). Such directions are constrained by only a few points, so local scene errors are easily
    absorbed as a 'pose correction' along them (e.g. lateral shift in a frame seeing only a front wall + floor). Observer error along
    unconstrained directions is not identifiable anyway.
    """
    dev = q.device
    R, t = torch.eye(3, device=dev), torch.zeros(3, device=dev)
    c = q.mean(0)
    x0, y0 = q - c, p - c
    cur = x0.clone()
    for _ in range(iters):
        e = (n * (cur - y0)).sum(-1)
        a = e.abs()
        ww = w * torch.where(a <= huber, torch.ones_like(a), huber / a.clamp(min=1e-9))
        J = torch.cat([torch.cross(cur, n, dim=-1), n], -1)
        A = (J * ww[:, None]).T @ J
        b = -(J * (ww * e)[:, None]).sum(0)
        lam, V = torch.linalg.eigh(A.double())
        keep = lam >= kappa * lam.max()
        coef = torch.where(keep, (V.T @ b.double()) / lam.clamp(min=1e-12), torch.zeros_like(lam))
        d = (V @ coef).float()
        dR = _exp_so3(d[:3])
        R, t = dR @ R, dR @ t + d[3:]
        cur = x0 @ R.T + t
    # Observer uncertainty: σ_e²/λ along constrained directions, prior variance σ_p² along unconstrained (not updated) directions (unidentifiable component)
    var = torch.where(keep, sigma_e ** 2 / lam.clamp(min=1e-12), torch.full_like(lam, sigma_p ** 2))
    cov = ((V * var) @ V.T).float()
    return R, t + c - R @ c, cov, c


@torch.no_grad()
def _match(mem, fd: dict, cfg, t: float, gate_scale: float, max_pts: int = 40000):
    """Memory point <-> observed pixel projective correspondence. Returns: (memory index, observed point q, memory point p, normal n, weight w)."""
    obs = prepare_observation(fd, cfg.diagnosis, t)
    ev = compute_evidence(mem, obs, cfg, t)
    pix = ev.pix
    valid_c = obs["valid"].reshape(-1)[pix]
    z_c = obs["depth"].reshape(-1)[pix]
    m = ev.has_obs & valid_c & ((z_c - ev.z_m).abs() <= gate_scale * ev.tau_r) & (ev.conf_o >= 0.3)
    idx = torch.nonzero(m, as_tuple=False)[:, 0]
    if idx.numel() > max_pts:
        idx = idx[torch.randperm(idx.numel(), device=idx.device)[:max_pts]]
    Rwc, twc = obs["T_wc"][:3, :3], obs["T_wc"][:3, 3]
    q = obs["points_cam"].reshape(-1, 3)[pix[idx]] @ Rwc.T + twc
    n = mem.normal[idx]
    n_obs = obs["normal_cam"].reshape(-1, 3)[pix[idx]] @ Rwc.T
    n = torch.where(n.norm(dim=-1, keepdim=True) > 0.5, n, n_obs)
    w = ev.conf_o[idx] * (n.norm(dim=-1) > 0.5).float()
    return idx, q, mem.xyz[idx], n, w


@torch.no_grad()
def _align_frame(mem, fd: dict, cfg, t: float, W: torch.Tensor, rounds: int, tau: float, trim: float = 1.5):
    """Estimate the observer correction D (4,4) of one frame (anchors only). Returns: (D, post-registration residuals (idx, e), stats)."""
    dev = mem.xyz.device
    D = torch.eye(4, device=dev)
    cur = dict(fd)
    cov, cen = torch.eye(6, device=dev) * 0.05 ** 2, torch.zeros(3, device=dev)   # prior uncertainty if registration fails
    stats = {"n_match": 0, "n_anchor": 0, "anchor_frac": 0.0, "inlier": 0.0}
    for r in range(rounds):
        idx, q, p, n, w = _match(mem, cur, cfg, t, gate_scale=2.0 if r == 0 else 1.0)
        anchor = ~W[idx]
        if int(anchor.sum()) < 50:
            break
        qa, pa, na_, wa = q[anchor], p[anchor], n[anchor], w[anchor]
        R, tt, cov, cen = _solve_pose(qa, pa, na_, wa, tau)
        # Majority-consensus trimmed refit: drop the minority with large residuals w.r.t. the first solution (local scene-error candidates) and re-solve.
        # Huber still pulls on large residuals linearly, so it cannot prevent a consistently offset region from dragging the pose (absorption).
        for _ in range(2):
            e1 = (na_ * ((qa @ R.T + tt) - pa)).sum(-1).abs()
            inl = e1 <= trim * tau
            if int(inl.sum()) < max(50, int(0.5 * qa.shape[0])):      # do not trim if the consensus is not a majority
                break
            R, tt, cov, cen = _solve_pose(qa[inl], pa[inl], na_[inl], wa[inl], tau)
        step = torch.eye(4, device=dev)
        step[:3, :3], step[:3, 3] = R, tt
        D = step @ D
        cur["T_wc"] = step @ cur["T_wc"]
    idx, q, p, n, w = _match(mem, cur, cfg, t, gate_scale=1.0)
    e = (n * (q - p)).sum(-1)
    anchor = ~W[idx]
    na = int(anchor.sum())
    stats.update(n_match=int(idx.numel()), n_anchor=na, anchor_frac=na / max(int(idx.numel()), 1),
                 inlier=float((e[anchor].abs() <= tau).float().mean()) if na else 0.0)
    stats.update(cov=cov, center=cen)
    return D, idx, e, stats


@torch.no_grad()
def factorize(mem, frames: list[dict], cfg, outer: int = 2, rounds: int = 3, min_anchor: int = 500,
              min_anchor_frac: float = 0.25, min_inlier: float = 0.5, exclude_scene_error: bool = True) -> dict:
    """Jointly estimate the observer component D_t and the scene component m̂_i over the whole frame window.

    Args:
        mem: current (possibly corrupted) memory. Not modified.
        frames: list of frame tensor dicts (rgb, depth, K, T_wc).
        outer: number of outer iterations updating the scene-error set W. 0 means W = ∅ (= iterative registration only, no factorization).
        exclude_scene_error: if False, W is computed but not excluded from registration (for ablation).
    Returns:
        D (T,4,4) observer correction (world coordinates, T_wc <- D·T_wc), abstain (T,) bool, W (N,) bool, m_hat (N,), stats (list of dict)
    """
    dev, N, T = mem.xyz.device, len(mem), len(frames)
    tau = float(cfg.diagnosis.tau_valid_min)
    W = torch.zeros(N, dtype=torch.bool, device=dev)
    m_hat = torch.zeros(N, device=dev)
    rid = region_ids(mem.xyz, cfg.diagnosis.coherence_cell)
    _, inv = torch.unique(rid, return_inverse=True)
    B = int(inv.max()) + 1 if N else 0
    Ds, stats = [], []
    for it in range(outer + 1):
        E = torch.full((T, N), float("nan"), device=dev)
        Ds, stats = [], []
        for t, fd in enumerate(frames):
            D, idx, e, st = _align_frame(mem, fd, cfg, float(t + 1), W if exclude_scene_error else torch.zeros_like(W), rounds, tau)
            E[t, idx] = e
            Ds.append(D)
            stats.append(st)
        if it == outer:
            break
        cnt = (~torch.isnan(E)).sum(0)
        m_hat = torch.nan_to_num(torch.nanmedian(E, dim=0).values, nan=0.0)
        ok = cnt >= 2                                                    # (C1) only points observed in 2+ frames carry a scene component
        wsum = torch.zeros(B, device=dev).index_add_(0, inv, ok.float())
        blk = torch.zeros(B, device=dev).index_add_(0, inv, m_hat * ok.float()) / wsum.clamp(min=1)
        W = ok & (m_hat.abs() > tau) & (blk[inv].abs() > tau)
    abstain = torch.tensor([(s["n_anchor"] < min_anchor) or (s["anchor_frac"] < min_anchor_frac) or (s["inlier"] < min_inlier) for s in stats],
                           dtype=torch.bool, device=dev)
    return {"D": torch.stack(Ds) if Ds else torch.zeros(0, 4, 4, device=dev), "abstain": abstain, "W": W, "m_hat": m_hat, "stats": stats,
            "pose_cov": [st["cov"] for st in stats], "pose_center": [st["center"] for st in stats],
            "rot_deg": [float(rotation_angle_deg(D[:3, :3])) for D in Ds], "shift_m": [float(D[:3, 3].norm()) for D in Ds]}
