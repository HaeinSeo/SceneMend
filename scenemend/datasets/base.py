"""Common dataset interface.

All loaders return a :class:`Frame` unified under the following conventions.

* ``rgb``   : uint8 (H,W,3), RGB order
* ``depth`` : float32 (H,W), meters, 0 = invalid. None for datasets without depth
* ``K``     : float32 (3,3), intrinsics in pixels (resize applied)
* ``T_wc``  : float32 (4,4), camera-to-world, OpenCV camera convention (x right, y down, z forward)
* ``timestamp`` : seconds (frame index if unavailable)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

# OpenGL (x right, y up, z backward) camera → OpenCV camera axis conversion
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray | None
    K: np.ndarray
    T_wc: np.ndarray
    timestamp: float
    name: str
    index: int = 0
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def hw(self) -> tuple[int, int]:
        return self.rgb.shape[:2]

    def to_torch(self, device) -> dict[str, torch.Tensor]:
        """Tensor dict used by the diagnosis/repair modules (rgb as 0~1 float)."""
        out = {
            "rgb": torch.from_numpy(self.rgb).to(device).float() / 255.0,
            "K": torch.from_numpy(self.K).to(device).float(),
            "T_wc": torch.from_numpy(self.T_wc).to(device).float(),
        }
        if self.depth is not None:
            out["depth"] = torch.from_numpy(self.depth).to(device).float()
        for k, v in self.extras.items():
            if isinstance(v, np.ndarray) and v.shape[:2] == self.rgb.shape[:2]:
                out[k] = torch.from_numpy(v).to(device).float()
        return out


class RGBDSequence:
    """Base class for sequence loaders. Subclasses implement only ``_load(i)`` and ``__len__``."""

    dataset_name = "base"
    has_depth = True
    has_pose = True
    depth_scale = 1000.0  # raw integer depth / depth_scale = meters
    pose_convention = "camera-to-world, OpenCV"

    def __init__(self, root: str | Path, sequence: str, image_scale: float = 1.0, max_depth: float = 0.0):
        self.root = Path(root)
        self.sequence = sequence
        self.image_scale = float(image_scale)
        self.max_depth = float(max_depth)

    def __len__(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def _load(self, i: int) -> Frame:  # pragma: no cover
        raise NotImplementedError

    @classmethod
    def list_sequences(cls, root: str | Path) -> list[str]:  # pragma: no cover
        raise NotImplementedError

    def __getitem__(self, i: int) -> Frame:
        if i < 0:
            i += len(self)
        f = self._load(i)
        f.index = i
        if f.depth is not None:
            d = f.depth
            d[~np.isfinite(d)] = 0
            if self.max_depth > 0:
                d[d > self.max_depth] = 0
        if self.image_scale != 1.0:
            f = resize_frame(f, self.image_scale)
        return f

    def frames(self, indices):
        for i in indices:
            yield self[i]

    @property
    def meta(self) -> dict:
        return {
            "dataset": self.dataset_name,
            "sequence": self.sequence,
            "num_frames": len(self),
            "has_depth": self.has_depth,
            "has_pose": self.has_pose,
            "depth_scale": self.depth_scale,
            "pose_convention": self.pose_convention,
            "image_scale": self.image_scale,
        }


def resize_frame(f: Frame, scale: float) -> Frame:
    H, W = f.rgb.shape[:2]
    nh, nw = int(round(H * scale)), int(round(W * scale))
    sx, sy = nw / W, nh / H
    f.rgb = cv2.resize(f.rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    if f.depth is not None:
        # Interpolating depth creates spurious values at edges, so use nearest sampling
        f.depth = cv2.resize(f.depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
    for k, v in list(f.extras.items()):
        if isinstance(v, np.ndarray) and v.shape[:2] == (H, W):
            f.extras[k] = cv2.resize(v, (nw, nh), interpolation=cv2.INTER_NEAREST)
    K = f.K.copy()
    # Pixel-center convention: u' = (u + 0.5) * s - 0.5
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    f.K = K
    return f


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read RGB image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_depth_png(path: str | Path, scale: float, invalid_value: int | None = None) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"Cannot read depth image: {path}")
    if raw.ndim == 3:
        raw = raw[..., 0]
    d = raw.astype(np.float32)
    if invalid_value is not None:
        d[raw == invalid_value] = 0
    return d / scale


def quat_to_matrix(tx, ty, tz, qx, qy, qz, qw) -> np.ndarray:
    """TUM format (tx ty tz qx qy qz qw) → 4x4 transform."""
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q) + 1e-12
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    return T
