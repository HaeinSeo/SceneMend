import torch

from scenemend.geometry.camera import backproject, invert_pose, project, umeyama
from scenemend.geometry.voxel import VoxelIndex, voxel_downsample
from scenemend.utils.config import load_config


def test_backproject_project_roundtrip():
    K = torch.tensor([[100.0, 0, 31.5], [0, 100.0, 23.5], [0, 0, 1]])
    depth = torch.rand(48, 64) * 2 + 1
    pts = backproject(depth, K).reshape(-1, 3)
    u, v, z = project(pts, torch.eye(4), K)
    vv, uu = torch.meshgrid(torch.arange(48.0), torch.arange(64.0), indexing="ij")
    assert torch.allclose(u, uu.reshape(-1), atol=1e-3) and torch.allclose(v, vv.reshape(-1), atol=1e-3)
    assert torch.allclose(z, depth.reshape(-1), atol=1e-5)


def test_invert_pose():
    T = torch.eye(4)
    T[:3, :3] = torch.linalg.qr(torch.randn(3, 3))[0]
    T[:3, 3] = torch.randn(3)
    assert torch.allclose(invert_pose(T) @ T, torch.eye(4), atol=1e-5)


def test_umeyama_recovers_similarity():
    src = torch.randn(50, 3)
    R = torch.linalg.qr(torch.randn(3, 3))[0]
    if torch.det(R) < 0:
        R[:, 0] *= -1
    dst = 2.5 * src @ R.T + torch.tensor([0.3, -1.0, 2.0])
    s, R2, t = umeyama(src, dst)
    assert abs(float(s) - 2.5) < 1e-3 and torch.allclose(R2, R, atol=1e-3)
    assert torch.allclose(s * src @ R2.T + t, dst, atol=1e-3)


def test_voxel_downsample_and_index():
    xyz = torch.tensor([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [1.0, 1.0, 1.0]])
    ds, inv = voxel_downsample(xyz, 0.1)
    assert ds.shape[0] == 2 and inv.shape[0] == 3
    idx = VoxelIndex(xyz, 0.1)
    q = torch.tensor([[0.05, 0.05, 0.05], [0.5, 0.5, 0.5], [1.12, 1.0, 1.0]])
    assert idx.contains(q, 0).tolist() == [True, False, False]
    assert idx.contains(q, 1).tolist() == [True, False, True]


def test_config_keys_and_overrides():
    cfg = load_config("debug", ["repair.evidence_threshold=3"])
    assert cfg.repair.evidence_threshold == 3
    assert isinstance(cfg.update.lambda_pres, float)       # keys that collide with dict method names are still read
    assert cfg.memory.voxel_size == 0.04 and cfg.profile == "debug"
