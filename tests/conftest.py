"""Shared synthetic scene for tests (debugging only -- unrelated to the actual experiment results).

A room built by analytic ray casting: back wall (z=3), floor (y=1), sphere (center (0,0.3,2), radius 0.4).
The camera moves in small steps along x while looking toward +z.
"""
import numpy as np
import pytest
import torch

from scenemend.datasets.base import Frame
from scenemend.utils.config import load_config

H, W, F = 120, 160, 140.0


def synth_frame(tx: float, ty: float = 0.0, index: int = 0, with_sphere: bool = True) -> Frame:
    K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]], dtype=np.float32)
    v, u = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    d = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones_like(u, dtype=np.float64)], -1)
    o = np.array([tx, ty, 0.0])
    depth = np.full((H, W), 3.0)                                    # wall z = 3
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = (1.0 - o[1]) / d[..., 1]
    depth = np.where((d[..., 1] > 1e-6) & (t_floor < depth), t_floor, depth)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[...] = (200, 60, 60)
    rgb[depth < 3.0] = (120, 100, 80)
    if with_sphere:
        c = np.array([0.0, 0.3, 2.0]) - o
        dn = d / np.linalg.norm(d, axis=-1, keepdims=True)
        b = (dn * c).sum(-1)
        disc = b * b - (c * c).sum() + 0.4 ** 2
        tt = b - np.sqrt(np.clip(disc, 0, None))
        z = tt * dn[..., 2]
        hit = (disc > 0) & (z < depth)
        depth = np.where(hit, z, depth)
        rgb[hit] = (60, 90, 200)
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = o
    return Frame(rgb, depth.astype(np.float32), K, T, float(index), f"synth{index}", index)


@pytest.fixture(scope="session")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def cfg():
    return load_config(None, ["memory.voxel_size=0.04", "memory.stride=1", "corruption.region_radius=[0.3,0.35,0.4]",
                              "corruption.spurious_points=[300,600,900]", "gaussian.max_gaussians=50000"])


@pytest.fixture(scope="session")
def frames():
    return [synth_frame(tx, 0.0, i) for i, tx in enumerate(np.linspace(-0.5, 0.5, 9))]


@pytest.fixture(scope="session")
def revisit():
    return [synth_frame(tx, -0.1, 100 + i) for i, tx in enumerate(np.linspace(-0.4, 0.4, 12))]


@pytest.fixture(scope="session")
def clean(cfg, frames, device):
    from scenemend.models.memory.point_memory import fuse_frames

    return fuse_frames(frames, cfg, device)
