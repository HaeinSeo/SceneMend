"""External baseline (E1): Open3D's official TSDF fusion (t.geometry.VoxelBlockGrid) — standard KinectFusion-style volumetric fusion.

Not our own implementation; it calls the Open3D library implementation directly. TSDF overwrites values in free space
traversed by new observations via weighted averaging (free-space carving), so it can erase old geometry — a widely used
"update" baseline.

Limitation: TSDF has no per-point IDs, so the preservation/removal metrics for this baseline are judged by
nearest-neighbor distance (the SceneMend family tracks unique IDs). See the `evaluate_against_memory` docstring for the criteria.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..evaluation.metrics import nn_dist


def tsdf_fuse(frames, voxel_size: float, max_depth: float, block_count: int = 60000):
    """Fuse frames into a TSDF in order and extract the surface point cloud (xyz, rgb). Returns: (xyz (N,3), rgb (N,3) 0~1, elapsed time s).

    Uses Open3D's tensor API `t.geometry.VoxelBlockGrid` (same calls as the official "Dense RGB-D SLAM / TSDF integration" example).
    The legacy `ScalableTSDFVolume` returns empty results in this environment (Open3D 0.20, WSL), so it is not used.
    """
    import open3d as o3d
    import open3d.core as o3c

    dev = o3c.Device("CPU:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
                                        attr_channels=((1), (1), (3)), voxel_size=float(voxel_size), block_resolution=16,
                                        block_count=int(block_count), device=dev)
    dmax = float(max_depth) if max_depth > 0 else 1000.0
    t0 = time.perf_counter()
    for f in frames:
        if f.depth is None or not np.isfinite(f.T_wc).all():
            continue
        K = o3c.Tensor(f.K.astype(np.float64))
        E = o3c.Tensor(np.linalg.inv(f.T_wc.astype(np.float64)))          # world-to-camera
        d = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(f.depth.astype(np.float32))[..., None]))
        c = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(f.rgb.astype(np.float32) / 255.0)))
        blocks = vbg.compute_unique_block_coordinates(d, K, E, 1.0, dmax)
        vbg.integrate(blocks, d, c, K, K, E, 1.0, dmax)
    pc = vbg.extract_point_cloud(weight_threshold=1.0)
    xyz = pc.point.positions.numpy().astype(np.float32)
    rgb = np.clip(pc.point.colors.numpy(), 0, 1).astype(np.float32)
    return xyz, rgb, time.perf_counter() - t0


def evaluate_against_memory(xyz_final: np.ndarray, mem0_xyz: torch.Tensor, S: torch.Tensor, V: torch.Tensor, N_xyz: torch.Tensor,
                            voxel_size: float, move_eps: float, pe_cap: float) -> dict:
    """Nearest-neighbor-based judgement for methods without point IDs.

    * Stale Removal        : a point in S counts as 'removed' if its distance to the final geometry exceeds 1.5 voxels
    * New Coverage         : distance from a point in N to the final geometry < 5 cm
    * Unnecessary Revision : distance from a point in V to the final geometry > move_eps  (vanished, or the surface moved that much)
    * PE                   : mean distance from points in V to the final geometry (capped at pe_cap)
    """
    d0 = torch.from_numpy(nn_dist(mem0_xyz, xyz_final)).to(mem0_xyz.device)
    out = {
        "stale_removal": float((d0[S] > 1.5 * voxel_size).float().mean()) if S.any() else float("nan"),
        "new_coverage": float((torch.from_numpy(nn_dist(N_xyz, xyz_final)) < 0.05).float().mean()) if len(N_xyz) else float("nan"),
        "unnecessary_revision": float((d0[V] > move_eps).float().mean()) if V.any() else float("nan"),
        "PE": float(d0[V].clamp(max=pe_cap).mean()) if V.any() else float("nan"),
    }
    return out
