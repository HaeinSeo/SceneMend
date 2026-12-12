"""GPU voxel hash utilities: downsampling, occupancy lookup, region IDs."""
from __future__ import annotations

import torch

# Linearizes coordinates without collision up to ±(2^20) voxels (±10 km at 1 cm voxels).
_OFFSET = 1 << 20
_BITS = 21


def voxel_keys(xyz: torch.Tensor, voxel_size: float) -> torch.Tensor:
    """Points (N,3) → integer voxel keys (N,) int64."""
    q = torch.floor(xyz / voxel_size).long() + _OFFSET
    return (q[:, 0] << (2 * _BITS)) | (q[:, 1] << _BITS) | q[:, 2]


def voxel_downsample(xyz: torch.Tensor, voxel_size: float, *attrs: torch.Tensor):
    """Voxel-mean downsampling. Averages coordinates and extra attributes per voxel.

    Returns:
        (xyz_ds, attrs_ds..., inverse) — inverse maps original point → downsampled point index.
    """
    keys = voxel_keys(xyz, voxel_size)
    uniq, inverse = torch.unique(keys, return_inverse=True)
    M = uniq.shape[0]
    count = torch.zeros(M, device=xyz.device).index_add_(0, inverse, torch.ones_like(keys, dtype=torch.float32))

    def _mean(a: torch.Tensor) -> torch.Tensor:
        a2 = a.float().reshape(a.shape[0], -1)
        out = torch.zeros(M, a2.shape[1], device=a.device).index_add_(0, inverse, a2)
        out = out / count[:, None]
        return out.reshape(M, *a.shape[1:])

    return (_mean(xyz), *[_mean(a) for a in attrs], inverse)


class VoxelIndex:
    """Sorted set of voxel keys. Fast lookup of whether a point lies near existing geometry (neighboring voxels)."""

    def __init__(self, xyz: torch.Tensor, voxel_size: float):
        self.voxel_size = voxel_size
        self.keys = torch.unique(voxel_keys(xyz, voxel_size)) if xyz.shape[0] else torch.zeros(0, dtype=torch.long, device=xyz.device)

    def contains(self, xyz: torch.Tensor, neighborhood: int = 1) -> torch.Tensor:
        """True if any of the (2n+1)^3 neighboring voxels of each point is occupied.

        neighborhood=1 means existing geometry lies within roughly 1~2 voxels of the point.
        """
        if self.keys.numel() == 0 or xyz.shape[0] == 0:
            return torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        q = torch.floor(xyz / self.voxel_size).long() + _OFFSET
        hit = torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
        r = range(-neighborhood, neighborhood + 1)
        for dx in r:
            for dy in r:
                for dz in r:
                    k = ((q[:, 0] + dx) << (2 * _BITS)) | ((q[:, 1] + dy) << _BITS) | (q[:, 2] + dz)
                    idx = torch.searchsorted(self.keys, k).clamp(max=self.keys.numel() - 1)
                    hit |= self.keys[idx] == k
        return hit


def region_ids(xyz: torch.Tensor, region_size: float) -> torch.Tensor:
    """Spatial Region ID: voxel key of a block of size region_size."""
    return voxel_keys(xyz, region_size)
