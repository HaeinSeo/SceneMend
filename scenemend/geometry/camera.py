"""Camera geometry utilities.

Coordinate conventions (project-wide)
--------------------------------
* Camera frame: OpenCV convention (x→right, y→down, z→forward).
* ``T_wc``: camera-to-world 4x4 (X_w = T_wc · X_c). All dataset loaders convert to this form.
* ``T_cw``: world-to-camera 4x4 (= inverse of T_wc). VGGT's extrinsic is in this form.
* Depth: distance along the camera z axis (meters). 0 is invalid.
* Distance unit: meters.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def invert_pose(T: torch.Tensor) -> torch.Tensor:
    """Inverse of a rigid transform (…,4,4)."""
    R = T[..., :3, :3]
    t = T[..., :3, 3:]
    Tinv = torch.zeros_like(T)
    Rt = R.transpose(-1, -2)
    Tinv[..., :3, :3] = Rt
    Tinv[..., :3, 3:] = -Rt @ t
    Tinv[..., 3, 3] = 1.0
    return Tinv


def transform_points(T: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Apply a 4x4 transform to (N,3) points."""
    return pts @ T[:3, :3].T + T[:3, 3]


def pixel_grid(H: int, W: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel-center coordinates (u, v). Integer pixel index = pixel center."""
    v, u = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return u, v


def backproject(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Depth (H,W) → camera-frame points (H,W,3)."""
    H, W = depth.shape
    u, v = pixel_grid(H, W, depth.device)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return torch.stack([x, y, depth], dim=-1)


def project(pts_w: torch.Tensor, T_cw: torch.Tensor, K: torch.Tensor):
    """World points (N,3) → pixels (u,v) and camera depth z."""
    pc = transform_points(T_cw, pts_w)
    z = pc[:, 2]
    zs = z.clamp(min=1e-6)
    u = K[0, 0] * pc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * pc[:, 1] / zs + K[1, 2]
    return u, v, z


def depth_to_normals(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Estimate camera-frame normals (H,W,3) from depth. Oriented toward the camera; invalid = 0."""
    P = backproject(depth, K)
    dx = torch.zeros_like(P)
    dy = torch.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1, :] = P[2:, :] - P[:-2, :]
    n = torch.cross(dx, dy, dim=-1)
    n = F.normalize(n, dim=-1)
    valid = depth > 0
    ok = valid.clone()
    ok[:, 1:-1] &= valid[:, 2:] & valid[:, :-2]
    ok[1:-1, :] &= valid[2:, :] & valid[:-2, :]
    ok[0, :] = ok[-1, :] = False
    ok[:, 0] = ok[:, -1] = False
    # Flip so normals point against the viewing direction (toward the camera).
    view = F.normalize(P, dim=-1)
    flip = (n * view).sum(-1, keepdim=True) > 0
    n = torch.where(flip, -n, n)
    n[~ok] = 0
    return n


def depth_edge_map(depth: torch.Tensor, rel_thresh: float = 0.04) -> torch.Tensor:
    """Depth discontinuity (edge) mask. Edge pixels have many flying pixels and are thus unreliable.

    A pixel is an edge if its depth differs from a neighbor by more than ``rel_thresh × depth``.
    """
    d = depth[None, None]
    valid = (d > 0).float()
    big = torch.where(d > 0, d, torch.full_like(d, 1e6))
    small = torch.where(d > 0, d, torch.full_like(d, -1e6))
    dmax = F.max_pool2d(small, 3, 1, 1)
    dmin = -F.max_pool2d(-big, 3, 1, 1)
    edge = ((dmax - dmin) > rel_thresh * d) & (d > 0)
    # Pixels adjacent to invalid pixels are also treated as edges
    near_invalid = F.max_pool2d(1 - valid, 3, 1, 1) > 0
    return (edge | near_invalid)[0, 0]


def depth_noise_sigma(z: torch.Tensor, a: float = 0.0012, b: float = 0.0019, z0: float = 0.4) -> torch.Tensor:
    """Axial noise model for structured-light/ToF depth sensors, σ(z) = a + b (z - z0)^2 [m].

    Kinect v1 model from Nguyen et al. (3DIMPVT 2012). Used to scale all thresholds with depth.
    """
    return a + b * (z - z0).clamp(min=0) ** 2


def umeyama(src: torch.Tensor, dst: torch.Tensor, with_scale: bool = True):
    """Similarity transform (Sim3) aligning src→dst. Returns (s, R, t) such that dst ≈ s·R·src + t."""
    src64, dst64 = src.double(), dst.double()
    mu_s, mu_d = src64.mean(0), dst64.mean(0)
    xs, xd = src64 - mu_s, dst64 - mu_d
    cov = xd.T @ xs / src64.shape[0]
    U, S, Vt = torch.linalg.svd(cov)
    D = torch.eye(3, dtype=torch.float64, device=src.device)
    if torch.det(U) * torch.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var_s = (xs ** 2).sum() / src64.shape[0]
    s = (S * torch.diagonal(D)).sum() / var_s if with_scale else torch.tensor(1.0, dtype=torch.float64)
    t = mu_d - s * R @ mu_s
    return s.float(), R.float(), t.float()


def sample_nearest(img: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
    """Nearest-pixel sampling from an (H,W[,C]) image. Out-of-image samples get inside=False."""
    H, W = img.shape[:2]
    ui = torch.round(u).long()
    vi = torch.round(v).long()
    inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui = ui.clamp(0, W - 1)
    vi = vi.clamp(0, H - 1)
    return img[vi, ui], inside, ui, vi
