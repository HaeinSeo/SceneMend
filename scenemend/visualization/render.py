"""3D rendering utilities (based on the gsplat rasterizer, runs headless on the GPU).

* Point clouds are drawn as small isotropic Gaussians → high-quality rendering on WSL without an Open3D window/EGL.
* Camera trajectories/frustums are drawn as densely sampled points along line segments.
* Camera convention is the project-wide one (OpenCV, T_wc = camera-to-world).
"""
from __future__ import annotations

import numpy as np
import torch
from ..gaussian.rasterize import rasterize
from ..geometry.camera import invert_pose


def _t(x, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x) if not isinstance(x, torch.Tensor) else x, dtype=torch.float32, device=device)


@torch.no_grad()
def render_points(
    xyz,
    rgb,
    K,
    T_wc,
    hw: tuple[int, int],
    point_size: float = 0.012,
    background=(1.0, 1.0, 1.0),
    opacity: float = 0.95,
) -> np.ndarray:
    """Render a point cloud from one viewpoint. Returns: uint8 (H,W,3).

    point_size is the Gaussian standard deviation in meters (0.5~0.7 × voxel size works well).
    """
    dev = torch.device("cuda")
    xyz, rgb = _t(xyz, dev), _t(rgb, dev)
    H, W = hw
    n = xyz.shape[0]
    if n == 0:
        return np.full((H, W, 3), int(255 * background[0]), dtype=np.uint8)
    quats = torch.zeros(n, 4, device=dev)
    quats[:, 0] = 1
    size = point_size if isinstance(point_size, torch.Tensor) else torch.full((n,), float(point_size), device=dev)
    scales = size.reshape(-1, 1).expand(n, 3)
    img, _, _ = rasterize(xyz, quats, scales, torch.full((n,), opacity, device=dev), rgb.clamp(0, 1),
                          invert_pose(_t(T_wc, dev)), _t(K, dev), (H, W), background=_t(background, dev))
    return (img.clamp(0, 1) * 255).byte().cpu().numpy()


def look_at(eye, target, up=(0.0, -1.0, 0.0)) -> np.ndarray:
    """camera-to-world looking from eye toward target (OpenCV: z forward, y down)."""
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z) + 1e-12
    x = np.cross(z, up)  # with up pointing 'up', x = right
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, np.array([1.0, 0, 0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float32)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def default_intrinsics(hw: tuple[int, int], fov_deg: float = 60.0) -> np.ndarray:
    H, W = hw
    f = 0.5 * W / np.tan(np.deg2rad(fov_deg) / 2)
    return np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]], dtype=np.float32)


def scene_up(poses_wc: np.ndarray) -> np.ndarray:
    """Mean 'up' (-y axis) direction of the cameras. Used to estimate the vertical direction in world coordinates."""
    up = -np.asarray(poses_wc)[:, :3, 1].mean(0)
    return up / (np.linalg.norm(up) + 1e-12)


def overview_camera(xyz, poses_wc, elev_deg: float = 35.0, azim_deg: float = 0.0, dist_scale: float = 2.1) -> np.ndarray:
    """Bird's-eye viewpoint showing the whole scene. Calling with varying azim_deg yields an orbit video."""
    pts = xyz.detach().cpu().numpy() if isinstance(xyz, torch.Tensor) else np.asarray(xyz)
    lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo)) / 2
    up = scene_up(poses_wc)
    fwd = np.asarray(poses_wc)[:, :3, 2].mean(0)
    fwd = fwd - up * (fwd @ up)
    fwd /= np.linalg.norm(fwd) + 1e-12
    side = np.cross(up, fwd)
    a, e = np.deg2rad(azim_deg), np.deg2rad(elev_deg)
    d = -(np.cos(a) * fwd + np.sin(a) * side) * np.cos(e) + up * np.sin(e)
    eye = center + d * radius * dist_scale
    return look_at(eye, center, up)


def orbit_cameras(xyz, poses_wc, n: int = 60, elev_deg: float = 35.0, sweep_deg: float = 360.0, dist_scale: float = 2.1) -> list[np.ndarray]:
    return [overview_camera(xyz, poses_wc, elev_deg, a, dist_scale) for a in np.linspace(-sweep_deg / 2, sweep_deg / 2, n, endpoint=sweep_deg < 360)]


def _segments(a: np.ndarray, b: np.ndarray, step: float) -> np.ndarray:
    out = []
    for p, q in zip(a, b):
        k = max(2, int(np.linalg.norm(q - p) / step) + 1)
        out.append(p[None] + (q - p)[None] * np.linspace(0, 1, k)[:, None])
    return np.concatenate(out, 0) if out else np.zeros((0, 3))


def camera_geometry(poses_wc, K, hw, scale: float = 0.12, step: float = 0.006, every: int = 1, cmap: str = "plasma"):
    """Build camera trajectory + frustums as points. Returns: (xyz (M,3), rgb (M,3)). Colors follow time order."""
    import matplotlib

    poses = np.asarray(poses_wc)
    H, W = hw
    K = np.asarray(K)
    corners_px = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float64)
    rays = np.stack([(corners_px[:, 0] - K[0, 2]) / K[0, 0], (corners_px[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)], -1) * scale
    xyz, rgb = [], []
    n = len(poses)
    for i in range(0, n, every):
        T = poses[i]
        c = T[:3, 3]
        cw = rays @ T[:3, :3].T + c
        seg = _segments(np.concatenate([np.repeat(c[None], 4, 0), cw]), np.concatenate([cw, np.roll(cw, -1, 0)]), step)
        xyz.append(seg)
        rgb.append(np.repeat(np.asarray(matplotlib.colormaps[cmap](i / max(n - 1, 1))[:3])[None], len(seg), 0))
    centers = poses[:, :3, 3]
    if n > 1:
        seg = _segments(centers[:-1], centers[1:], step)
        xyz.append(seg)
        rgb.append(np.repeat(np.array([[0.1, 0.1, 0.1]]), len(seg), 0))
    return np.concatenate(xyz, 0).astype(np.float32), np.concatenate(rgb, 0).astype(np.float32)


def render_scene(xyz, rgb, T_wc, hw=(540, 720), K=None, point_size=0.012, cameras=None, cam_K=None, cam_hw=None, background=(1, 1, 1)) -> np.ndarray:
    """Render a point cloud (+ optional camera trajectory/frustums). cameras: (n,4,4) camera-to-world."""
    K = default_intrinsics(hw) if K is None else K
    xyz = xyz.detach().cpu().numpy() if isinstance(xyz, torch.Tensor) else np.asarray(xyz)
    rgb = rgb.detach().cpu().numpy() if isinstance(rgb, torch.Tensor) else np.asarray(rgb)
    size = np.full(len(xyz), point_size, dtype=np.float32)
    if cameras is not None and len(cameras):
        cx, cc = camera_geometry(cameras, cam_K, cam_hw, every=max(1, len(cameras) // 25))
        xyz, rgb = np.concatenate([xyz, cx], 0), np.concatenate([rgb, cc], 0)
        size = np.concatenate([size, np.full(len(cx), 0.004, dtype=np.float32)])
    return render_points(xyz, rgb, K, T_wc, hw, torch.from_numpy(size).cuda(), background)
