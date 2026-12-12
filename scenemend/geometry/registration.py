"""Point-to-plane rigid registration: solves one global transform or per-group transforms in a single pass.

Linearization: for a small rotation R ≈ I + [ω]× and translation t, aligning x to y (with normal n)
    residual  e_i = n_i · (x_i − y_i),   ∂e_i/∂(ω, t) = [x_i × n_i,  n_i]
    (JᵀWJ + λI) δ = −JᵀW e,   δ = (ω, t)
Distances in m, rotations in rad. Correspondences (x_i ↔ y_i) are decided by the caller (projective correspondence).
"""
from __future__ import annotations

import torch


def _exp_so3(w: torch.Tensor) -> torch.Tensor:
    """Axis-angle vector (…,3) → rotation matrix (…,3,3) (Rodrigues)."""
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = w / th
    K = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


def _huber(e: torch.Tensor, delta: float) -> torch.Tensor:
    a = e.abs()
    return torch.where(a <= delta, torch.ones_like(a), delta / a.clamp(min=1e-9))


@torch.no_grad()
def rigid_align_grouped(x, y, n, w, gid, G: int, iters: int = 2, huber: float = 0.03, damping: float = 1e-4, min_points: int = 12):
    """Solve a rigid transform per group that aligns x to y.

    Args:
        x, y, n: (N,3) moving points / target points / target normals.  w: (N,) weights.  gid: (N,) group index (0..G-1)
    Returns:
        R (G,3,3), t (G,3), ok (G,) — groups with ok=False had too few points or were ill-conditioned and return identity.
    """
    dev = x.device
    R = torch.eye(3, device=dev).repeat(G, 1, 1)
    t = torch.zeros(G, 3, device=dev)
    cnt = torch.zeros(G, device=dev).index_add_(0, gid, (w > 0).float())
    ok = cnt >= min_points
    cen = torch.zeros(G, 3, device=dev).index_add_(0, gid, x) / cnt.clamp(min=1)[:, None]   # solve relative to the group centroid to improve conditioning
    x0 = x - cen[gid]
    y0 = y - cen[gid]
    cur = x0.clone()
    eye6 = torch.eye(6, device=dev)
    for _ in range(iters):
        e = (n * (cur - y0)).sum(-1)
        ww = w * _huber(e, huber)
        J = torch.cat([torch.cross(cur, n, dim=-1), n], -1)                    # (N,6)
        A = torch.zeros(G, 36, device=dev).index_add_(0, gid, (ww[:, None, None] * J[:, :, None] * J[:, None, :]).reshape(-1, 36)).reshape(G, 6, 6)
        b = torch.zeros(G, 6, device=dev).index_add_(0, gid, -(ww * e)[:, None] * J)
        tr = A.diagonal(dim1=1, dim2=2).sum(-1).clamp(min=1e-9)
        A = A + (damping * tr)[:, None, None] * eye6
        d = torch.linalg.solve(A, b[..., None])[..., 0]
        d = torch.where(ok[:, None] & torch.isfinite(d).all(-1, keepdim=True), d, torch.zeros_like(d))
        dR = _exp_so3(d[:, :3])
        R = dR @ R
        t = (dR @ t[..., None])[..., 0] + d[:, 3:]
        cur = (R[gid] @ x0[..., None])[..., 0] + t[gid]
    # Centroid-relative transform → original frame: x' = R (x − c) + t + c
    t_full = t + cen - (R @ cen[..., None])[..., 0]
    return R, t_full, ok


@torch.no_grad()
def rigid_align(x, y, n, w, iters: int = 3, huber: float = 0.03) -> tuple[torch.Tensor, torch.Tensor]:
    """A single rigid transform over all points (R (3,3), t (3,))."""
    gid = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    R, t, ok = rigid_align_grouped(x, y, n, w, gid, 1, iters, huber, min_points=50)
    return R[0], t[0]


def rotation_angle_deg(R: torch.Tensor) -> torch.Tensor:
    tr = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
