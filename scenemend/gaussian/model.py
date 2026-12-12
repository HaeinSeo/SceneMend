"""3D Gaussian Scene Memory (backend B of Module D).

Each point of PointMemory is one Gaussian. Gaussian attributes are added to the point memory fields.

    Position   = xyz              Scale    = exp(gs_scale)        Rotation = normalize(gs_quat)
    Opacity    = sigmoid(gs_opacity)   Color = rgb (SH degree 0)
    Confidence = conf             Observation Count = obs_count   Spatial Region ID = region_ids(xyz)

Hence corruption operators, diagnosis and the repair policy (KEEP/REFINE/REPLACE/INSERT) are identical for point memory and 3DGS.
What differs in 3DGS is (1) attribute initialization of new Gaussians and (2) local optimization of only the selected Gaussians.

Local optimization loss (units: color 0~1, depth/position m)
    L = (1−λ_s)·L1(Î, I) + λ_s·(1−SSIM(Î, I)) + λ_d·L1(D̂, D | valid depth ∧ α>0.5)
        + λ_pres · L_pres
    L_pres = mean_{g ∈ P} ( ‖x_g − x_g⁰‖₁ / v  +  ‖log s_g − log s_g⁰‖₁  +  |o_g − o_g⁰|  +  ‖c_g − c_g⁰‖₁ )
  P = Gaussians that participate in optimization but are diagnosed as fine (preservation targets), v = voxel size, superscript 0 = value before optimization.
  'Frozen' Gaussians outside P have their gradient zeroed and do not change at all (hard preservation).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from ..evaluation.image_metrics import ssim
from ..geometry.camera import invert_pose
from ..geometry.voxel import region_ids
from ..models.memory.point_memory import PointMemory
from .rasterize import rasterize

OPACITY_INIT = 1.386  # logit(0.8)


def _quat_from_normal(n: torch.Tensor) -> torch.Tensor:
    """Quaternion (w,x,y,z) of the minimal rotation taking the z axis to normal n. Identity if the normal is 0."""
    z = torch.tensor([0.0, 0.0, 1.0], device=n.device).expand_as(n)
    q = torch.cat([1.0 + (z * n).sum(-1, keepdim=True), torch.cross(z, n, dim=-1)], -1)
    bad = (n.norm(dim=-1) < 0.5) | (q.norm(dim=-1) < 1e-4)
    q[bad] = torch.tensor([1.0, 0, 0, 0], device=n.device)
    return F.normalize(q, dim=-1)


def uninitialized(mem: PointMemory) -> torch.Tensor:
    return mem.gs_quat.abs().sum(-1) == 0


@torch.no_grad()
def init_gaussians(mem: PointMemory, cfg, mask: torch.Tensor | None = None) -> int:
    """Set Gaussian attributes for mask (default: uninitialized points).

    Scale: proportional to the mean distance d to the 3 nearest neighbors. With a known normal, a surface-aligned disk (tangent 0.7d, normal 0.25d); otherwise a sphere (0.6d).
    """
    mask = uninitialized(mem) if mask is None else mask
    n = int(mask.sum())
    if n == 0:
        return 0
    vs = cfg.memory.voxel_size
    xyz = mem.xyz.cpu().numpy()
    d, _ = cKDTree(xyz).query(xyz[mask.cpu().numpy()], k=min(4, len(xyz)), workers=-1)
    spacing = torch.from_numpy(d[:, 1:].mean(1) if d.ndim == 2 and d.shape[1] > 1 else np.full(n, vs)).float().to(mem.device).clamp(0.5 * vs, 2.5 * vs)
    nrm = mem.normal[mask]
    has_n = nrm.norm(dim=-1) > 0.5
    s = torch.stack([0.7 * spacing, 0.7 * spacing, torch.where(has_n, 0.25 * spacing, 0.7 * spacing)], -1)
    mem.gs_scale[mask] = torch.log(s)
    mem.gs_quat[mask] = _quat_from_normal(nrm)
    mem.gs_opacity[mask] = OPACITY_INIT
    return n


@torch.no_grad()
def orient_normals_by_visibility(mem: PointMemory, frames: list[dict], rel_tol: float = 0.03) -> float:
    """Use each Gaussian's thinnest axis as its normal, with the sign chosen to face the cameras that actually see that Gaussian.

    Gives oriented normals to externally imported 3DGS (which has none). Render the scene from each frame to get depth, and treat
    Gaussians whose projected depth matches the rendered depth within rel_tol as 'visible'. The normal direction is the side agreeing
    with the sum of all visible view directions. Gaussians never seen keep normal 0 (= orientation unknown). Returns: fraction oriented.
    """
    from ..geometry.camera import invert_pose, project

    q = F.normalize(mem.gs_quat, dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)
    axis = torch.gather(R, 2, mem.gs_scale.argmin(-1)[:, None, None].expand(-1, 3, 1))[..., 0]      # thinnest axis (world coordinates)
    acc = torch.zeros_like(mem.xyz)
    for f in frames:
        K, T_wc = f["K"].to(mem.device), f["T_wc"].to(mem.device)
        H, W = f["rgb"].shape[:2]
        _, depth, alpha = render_gaussians(mem, K, T_wc, (H, W))
        u, v, zc = project(mem.xyz, invert_pose(T_wc), K)
        ui, vi = torch.round(u).long(), torch.round(v).long()
        ok = (zc > 0.05) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        d = depth[vi.clamp(0, H - 1), ui.clamp(0, W - 1)]
        a = alpha[vi.clamp(0, H - 1), ui.clamp(0, W - 1)]
        vis = ok & (a > 0.5) & ((zc - d).abs() <= rel_tol * zc)
        acc[vis] += F.normalize(T_wc[:3, 3][None] - mem.xyz[vis], dim=-1)
    seen = acc.norm(dim=-1) > 1e-6
    sign = torch.where((axis * acc).sum(-1) >= 0, 1.0, -1.0)
    mem.normal = torch.where(seen[:, None], axis * sign[:, None], torch.zeros_like(axis))
    return float(seen.float().mean())


def gaussian_params(mem: PointMemory) -> dict:
    return {"means": mem.xyz, "quats": F.normalize(mem.gs_quat, dim=-1), "scales": torch.exp(mem.gs_scale),
            "opacities": torch.sigmoid(mem.gs_opacity), "colors": mem.rgb.clamp(0, 1)}


def spatial_region_id(mem: PointMemory, cfg) -> torch.Tensor:
    return region_ids(mem.xyz, cfg.memory.region_size)


@torch.no_grad()
def render_gaussians(mem: PointMemory, K: torch.Tensor, T_wc: torch.Tensor, hw, background=(0.0, 0.0, 0.0), colors: torch.Tensor | None = None):
    """Render the Gaussian scene. Returns: (rgb (H,W,3) 0~1, depth (H,W) m, alpha (H,W)). `colors` can override the colors."""
    p = gaussian_params(mem)
    if colors is not None:
        p["colors"] = torch.as_tensor(colors, dtype=torch.float32, device=mem.device)
    bg = torch.tensor(background, dtype=torch.float32, device=mem.device)
    rgb, depth, alpha = rasterize(p["means"], p["quats"], p["scales"], p["opacities"], p["colors"],
                                  invert_pose(T_wc.to(mem.device)), K.to(mem.device), hw, bg, depth=True)
    return rgb.clamp(0, 1), depth, alpha


def optimize_gaussians(mem: PointMemory, frames: list[dict], cfg, iters: int, trainable: torch.Tensor | None = None,
                       preserve: torch.Tensor | None = None, lambda_pres: float = 0.0, seed: int = 0, log=None) -> dict:
    """Fit Gaussian attributes to the observed images (in-place update).

    Args:
        frames: list of tensor dicts (rgb 0~1, depth m, K, T_wc). CPU tensors are fine to save GPU memory.
        trainable: mask of Gaussians to optimize (None = all). Gaussians with False are frozen.
        preserve: mask of trainable Gaussians that receive the preservation loss L_pres.
    """
    g = cfg.gaussian
    dev = mem.device
    N = len(mem)
    trainable = torch.ones(N, dtype=torch.bool, device=dev) if trainable is None else trainable.to(dev)
    stats = {"iters": iters, "n_gaussians": N, "n_trainable": int(trainable.sum()), "n_preserve": int(preserve.sum()) if preserve is not None else 0}
    if iters <= 0 or N == 0 or not trainable.any():
        return dict(stats, time_s=0.0, peak_vram_mb=0.0, final_loss=float("nan"))
    P = {k: mem.data[k].detach().clone().requires_grad_(True) for k in ("xyz", "gs_scale", "gs_quat", "gs_opacity", "rgb")}
    ref = {k: v.detach().clone() for k, v in P.items()}
    opt = torch.optim.Adam([
        {"params": [P["xyz"]], "lr": g.lr_means}, {"params": [P["gs_scale"]], "lr": g.lr_scales}, {"params": [P["gs_quat"]], "lr": g.lr_quats},
        {"params": [P["gs_opacity"]], "lr": g.lr_opacities}, {"params": [P["rgb"]], "lr": g.lr_colors},
    ], eps=1e-15)
    gmask = trainable.float()
    pres = preserve.to(dev) & trainable if preserve is not None and lambda_pres > 0 else None
    vs = cfg.memory.voxel_size
    rng = np.random.default_rng(seed)
    bg = torch.zeros(3, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss_val = float("nan")
    for it in range(iters):
        f = frames[int(rng.integers(len(frames)))]
        rgb_gt, d_gt = f["rgb"].to(dev), f["depth"].to(dev)
        rgb, depth, alpha = rasterize(P["xyz"], F.normalize(P["gs_quat"], dim=-1), torch.exp(P["gs_scale"]), torch.sigmoid(P["gs_opacity"]),
                                      P["rgb"].clamp(0, 1), invert_pose(f["T_wc"].to(dev)), f["K"].to(dev), rgb_gt.shape[:2], bg, depth=True)
        loss = (1 - g.lambda_ssim) * (rgb - rgb_gt).abs().mean() + g.lambda_ssim * (1 - ssim(rgb, rgb_gt))
        m = (d_gt > 0) & (alpha.detach() > 0.5)
        if m.any():
            loss = loss + g.lambda_depth * (depth - d_gt).abs()[m].mean()
        if pres is not None and pres.any():
            lp = ((P["xyz"] - ref["xyz"]).abs().sum(-1) / vs + (P["gs_scale"] - ref["gs_scale"]).abs().sum(-1)
                  + (torch.sigmoid(P["gs_opacity"]) - torch.sigmoid(ref["gs_opacity"])).abs() + (P["rgb"] - ref["rgb"]).abs().sum(-1))
            loss = loss + lambda_pres * lp[pres].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for k, p in P.items():  # zero the gradient of frozen Gaussians -> the Adam update is exactly 0 too
            if p.grad is not None:
                p.grad.mul_(gmask.reshape(-1, *([1] * (p.dim() - 1))))
        opt.step()
        loss_val = loss.item()
        if log is not None and (it + 1) % max(iters // 5, 1) == 0:
            log(f"    iter {it + 1}/{iters}  loss {loss_val:.4f}")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    with torch.no_grad():
        for k, p in P.items():
            mem.data[k] = p.detach()
        mem.rgb = mem.rgb.clamp(0, 1)
    return dict(stats, time_s=time.perf_counter() - t0, final_loss=loss_val,
                peak_vram_mb=torch.cuda.max_memory_allocated() / 1024 ** 2 if dev.type == "cuda" else 0.0)


@torch.no_grad()
def prune_gaussians(mem: PointMemory, min_opacity: float = 0.05) -> int:
    """Remove nearly transparent (unnecessary) Gaussians. Returns the number removed."""
    keep = torch.sigmoid(mem.gs_opacity) >= min_opacity
    n = int((~keep).sum())
    if n:
        mem.keep_(keep)
    return n


def cap_gaussians(mem: PointMemory, max_gaussians: int) -> int:
    """Cap on the number of Gaussians (12GB budget): drop the lowest-confidence ones first."""
    extra = len(mem) - int(max_gaussians)
    if extra <= 0:
        return 0
    keep = torch.ones(len(mem), dtype=torch.bool, device=mem.device)
    keep[torch.argsort(mem.conf)[:extra]] = False
    mem.keep_(keep)
    return extra


def save_gaussian_ply(mem: PointMemory, path: str | Path) -> None:
    """Save as standard 3DGS PLY (Inria format: f_dc, opacity logit, log scale, quaternion wxyz) -> openable in common 3DGS viewers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(mem)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(n, dtype=[(k, "<f4") for k in names])
    xyz, nrm = mem.xyz.cpu().numpy(), mem.normal.cpu().numpy()
    fdc = ((mem.rgb.clamp(0, 1) - 0.5) / 0.28209479177387814).cpu().numpy()
    q = F.normalize(mem.gs_quat, dim=-1).cpu().numpy()
    s, o = mem.gs_scale.cpu().numpy(), mem.gs_opacity.cpu().numpy()
    for i, k in enumerate("xyz"):
        arr[k], arr["n" + k], arr[f"f_dc_{i}"], arr[f"scale_{i}"] = xyz[:, i], nrm[:, i], fdc[:, i], s[:, i]
    arr["opacity"] = o
    for i in range(4):
        arr[f"rot_{i}"] = q[:, i]
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
