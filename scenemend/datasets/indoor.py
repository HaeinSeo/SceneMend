"""Indoor RGB-D dataset loaders: 7-Scenes, TUM RGB-D, Bonn RGB-D Dynamic, NRGBD.

All four provide RGB + sensor depth + GT camera poses, so they are used for the core SceneMend experiments.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import GL_TO_CV, Frame, RGBDSequence, quat_to_matrix, read_depth_png, read_rgb


def _unnest(path: Path) -> Path:
    """Descend through same-name nested folders created by extraction (chess/chess, seq-01/seq-01)."""
    while (path / path.name).is_dir():
        path = path / path.name
    return path

class SevenScenes(RGBDSequence):
    """Microsoft 7-Scenes.

    * Depth: uint16 millimeters, 65535 = invalid
    * Pose : frame-XXXXXX.pose.txt, camera-to-world 4x4 (KinectFusion estimate)
    * K    : officially recommended f=585, principal point=(320,240) (shared by RGB/Depth)
    * All sequences of a scene share the same world frame → suitable for revisit experiments
    * Known limitation: RGB and depth are not perfectly registered, so colors may be off by a few pixels.
    """

    dataset_name = "7scenes"
    depth_scale = 1000.0

    def __init__(self, root, sequence, **kw):
        super().__init__(root, sequence, **kw)
        scene, seq = sequence.split("/")
        self.dir = _unnest(_unnest(Path(root) / "7-Scenes" / scene) / seq)
        self.names = sorted(p.name[: -len(".color.png")] for p in self.dir.glob("*.color.png"))
        if not self.names:
            raise FileNotFoundError(f"No 7-Scenes frames found: {self.dir}")
        self.K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1]], dtype=np.float32)

    def __len__(self):
        return len(self.names)

    def _load(self, i):
        n = self.names[i]
        rgb = read_rgb(self.dir / f"{n}.color.png")
        depth = read_depth_png(self.dir / f"{n}.depth.png", self.depth_scale, invalid_value=65535)
        T = np.loadtxt(self.dir / f"{n}.pose.txt").astype(np.float32)
        return Frame(rgb, depth, self.K.copy(), T, float(i), n)

    @classmethod
    def list_sequences(cls, root):
        out = []
        base = Path(root) / "7-Scenes"
        for scene in sorted(p.name for p in base.iterdir() if p.is_dir() and p.name != "tsdf"):
            sdir = _unnest(base / scene)
            out += [f"{scene}/{p.name}" for p in sorted(sdir.glob("seq-*")) if p.is_dir()]
        return out

    @classmethod
    def split(cls, root, scene: str) -> dict[str, list[str]]:
        """Official Train/Test sequence split (TrainSplit.txt / TestSplit.txt)."""
        sdir = _unnest(Path(root) / "7-Scenes" / scene)
        out = {}
        for name in ("Train", "Test"):
            ids = [int("".join(c for c in line if c.isdigit())) for line in (sdir / f"{name}Split.txt").read_text().split() if line.strip()]
            out[name.lower()] = [f"{scene}/seq-{i:02d}" for i in ids]
        return out

def _read_list(path: Path) -> list[tuple[float, list[str]]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        rows.append((float(parts[0]), parts[1:]))
    return rows


def _associate(ref: np.ndarray, other: np.ndarray, max_dt: float) -> np.ndarray:
    """Index of the nearest ``other`` timestamp for each ``ref`` timestamp (-1 if the gap exceeds max_dt)."""
    idx = np.searchsorted(other, ref).clip(1, len(other) - 1)
    left = other[idx - 1]
    right = other[idx]
    best = np.where(np.abs(ref - left) <= np.abs(right - ref), idx - 1, idx)
    best[np.abs(other[best] - ref) > max_dt] = -1
    return best


class TUMRGBD(RGBDSequence):
    """TUM RGB-D.

    * Depth: uint16, 5000 = 1m
    * Pose : groundtruth.txt (timestamp tx ty tz qx qy qz qw), motion-capture camera-to-world
    * RGB/Depth/Pose are associated by timestamp (max allowed gap 0.03 s)
    * K: official calibration (per freiburg1/2/3)
    """

    dataset_name = "tum"
    depth_scale = 5000.0
    folder = "TUM"
    INTRINSICS = {
        "freiburg1": (517.3, 516.5, 318.6, 255.3),
        "freiburg2": (520.9, 521.0, 325.1, 249.7),
        "freiburg3": (535.4, 539.2, 320.1, 247.6),
    }
    max_dt = 0.03

    def _intrinsics(self) -> tuple[float, float, float, float]:
        for key, val in self.INTRINSICS.items():
            if key in self.sequence:
                return val
        return (525.0, 525.0, 319.5, 239.5)

    def __init__(self, root, sequence, **kw):
        super().__init__(root, sequence, **kw)
        self.dir = _unnest(Path(root) / self.folder / sequence)
        rgb = _read_list(self.dir / "rgb.txt")
        dep = _read_list(self.dir / "depth.txt")
        gt = _read_list(self.dir / "groundtruth.txt")
        t_rgb = np.array([r[0] for r in rgb])
        t_dep = np.array([r[0] for r in dep])
        t_gt = np.array([r[0] for r in gt])
        a_dep = _associate(t_rgb, t_dep, self.max_dt)
        a_gt = _associate(t_rgb, t_gt, self.max_dt)
        self.items = []
        for i in range(len(rgb)):
            if a_dep[i] < 0 or a_gt[i] < 0:
                continue
            pose = quat_to_matrix(*[float(x) for x in gt[a_gt[i]][1][:7]])
            self.items.append((t_rgb[i], rgb[i][1][0], dep[a_dep[i]][1][0], pose))
        if not self.items:
            raise FileNotFoundError(f"No associated frames found: {self.dir}")
        fx, fy, cx, cy = self._intrinsics()
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    def __len__(self):
        return len(self.items)

    def _load(self, i):
        t, rgb_p, dep_p, pose = self.items[i]
        rgb = read_rgb(self.dir / rgb_p)
        depth = read_depth_png(self.dir / dep_p, self.depth_scale)
        return Frame(rgb, depth, self.K.copy(), self._to_camera_pose(pose), float(t), Path(rgb_p).stem)

    def _to_camera_pose(self, pose: np.ndarray) -> np.ndarray:
        return pose.copy()

    @classmethod
    def list_sequences(cls, root):
        base = Path(root) / cls.folder
        return sorted(p.name for p in base.iterdir() if p.is_dir())


class BonnRGBD(TUMRGBD):
    """Bonn RGB-D Dynamic (same file format as TUM, contains dynamic objects).

    * K: official calibration (542.82, 542.58, 315.59, 237.76), Depth 5000 = 1m
    * groundtruth.txt gives the pose of the motion-capture marker, not the camera. The official documented transform is applied:
          T_wc = T_ROS^{-1} · T_gt · T_ROS · T_m
      T_m (sensor↔marker calibration matrix) is not an exact rigid transform in the official values, so its rotation part is orthogonalized via SVD.
      (multi-view depth consistency verified with scripts/01b_check_pose_convention.py)
    """

    dataset_name = "bonn"
    folder = "Bonn"
    pose_convention = "camera-to-world, OpenCV (official T_ROS, T_m applied)"
    T_ROS = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    T_M = np.array(
        [
            [1.0157, 0.1828, -0.2389, 0.0113],
            [0.0009, -0.8431, -0.6413, -0.0098],
            [-0.3009, 0.6147, -0.8085, 0.0111],
            [0, 0, 0, 1.0],
        ],
        dtype=np.float64,
    )

    def _intrinsics(self):
        return (542.822841, 542.576870, 315.593520, 237.756098)

    @classmethod
    def _marker_to_camera(cls) -> np.ndarray:
        Tm = cls.T_M.copy()
        U, _, Vt = np.linalg.svd(Tm[:3, :3])
        Tm[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        return cls.T_ROS @ Tm

    def _to_camera_pose(self, pose: np.ndarray) -> np.ndarray:
        return (np.linalg.inv(self.T_ROS) @ pose.astype(np.float64) @ self._marker_to_camera()).astype(np.float32)

class NRGBD(RGBDSequence):
    """Neural RGB-D (synthetic indoor scenes).

    * images/img{i}.png, depth/depth{i}.png (uint16, 1000 = 1m), focal.txt (single focal length)
    * poses.txt: 4 rows per frame of camera-to-world, OpenGL camera convention → converted to OpenCV
    * depth_variant: "depth" (clean GT) / "depth_with_noise" / "depth_filtered"
    * GT geometry evaluation is possible with gt_meshes/<scene>/gt_mesh.ply
    """

    dataset_name = "nrgbd"
    depth_scale = 1000.0

    def __init__(self, root, sequence, depth_variant: str = "depth", **kw):
        super().__init__(root, sequence, **kw)
        self.dir = Path(root) / "NRGBD" / "dataset" / sequence
        self.depth_variant = depth_variant
        focal = float((self.dir / "focal.txt").read_text().split()[0])
        vals = np.array((self.dir / "poses.txt").read_text().split(), dtype=np.float64)
        self.poses = vals.reshape(-1, 4, 4)
        n_img = len(list((self.dir / "images").glob("img*.png")))
        self.n = min(n_img, len(self.poses))
        self.focal = focal
        self._K = None

    def __len__(self):
        return self.n

    def _load(self, i):
        rgb = read_rgb(self.dir / "images" / f"img{i}.png")
        depth = read_depth_png(self.dir / self.depth_variant / f"depth{i}.png", self.depth_scale)
        H, W = rgb.shape[:2]
        K = np.array([[self.focal, 0, (W - 1) / 2], [0, self.focal, (H - 1) / 2], [0, 0, 1]], dtype=np.float32)
        T = (self.poses[i] @ GL_TO_CV).astype(np.float32)
        if not np.isfinite(T).all():
            T = np.full((4, 4), np.nan, dtype=np.float32)
        return Frame(rgb, depth, K, T, float(i), f"img{i}")

    @classmethod
    def list_sequences(cls, root):
        base = Path(root) / "NRGBD" / "dataset"
        return sorted(p.name for p in base.iterdir() if p.is_dir())
