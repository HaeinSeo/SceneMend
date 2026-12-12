"""Auxiliary dataset loaders: ScanNet++ (iPhone), KITTI Odometry, DL3DV, YCBMultiTrack.

* KITTI / DL3DV have no sensor depth (RGB + pose). SceneMend uses VGGT-estimated depth as the observation.
* ScanNet++ uses the iPhone stream (rgb.mkv + LiDAR depth.bin + ARKit pose).
* YCBMultiTrack is a fixed-camera, object-centric sequence (for occlusion/re-appearance analysis); object 6D poses go into extras.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import cv2
import numpy as np

from .base import GL_TO_CV, Frame, RGBDSequence, read_depth_png, read_rgb

class ScanNetPPiPhone(RGBDSequence):
    """ScanNet++ iPhone stream.

    * rgb.mkv: 1920x1440 video (accessed by frame index)
    * depth.bin: per-frame compressed 256x192 LiDAR depth (decoded the same way as the official toolkit)
    * pose_intrinsic_imu.json: frame_XXXXXX → intrinsic, aligned_pose (c2w in the mesh-aligned frame, OpenCV axes; ARKit estimate, so long-range drift exists)
    * RGB is downscaled to ``rgb_size``; depth is nearest-upsampled to the same size.
    """

    dataset_name = "scannetpp"
    depth_scale = 1000.0
    DEPTH_HW = (192, 256)

    def __init__(self, root, sequence, rgb_size=(640, 480), pose_key: str = "aligned_pose", **kw):
        super().__init__(root, sequence, **kw)
        self.dir = Path(root) / "scannet++" / "data" / sequence / "iphone"
        with open(self.dir / "pose_intrinsic_imu.json", "r") as f:
            self.meta_json = json.load(f)
        self.keys = sorted(self.meta_json.keys())
        self.rgb_size = rgb_size
        self.pose_key = pose_key
        self._cap = None
        self._depth_index = None

    def __len__(self):
        return len(self.keys)

    # depth.bin: repeated [uint32 size][compressed block], or a single whole-file zlib stream
    def _build_depth_index(self):
        path = self.dir / "depth.bin"
        offsets = []
        size_total = path.stat().st_size
        with open(path, "rb") as f:
            pos = 0
            while pos < size_total:
                head = f.read(4)
                if len(head) < 4:
                    break
                size = int.from_bytes(head, "little")
                if size <= 0 or pos + 4 + size > size_total:
                    offsets = []
                    break
                offsets.append((pos + 4, size))
                f.seek(size, 1)
                pos += 4 + size
        self._depth_index = offsets
        self._depth_all = None
        if not offsets:  # legacy format: the whole file is one zlib stream (float32, meters)
            data = zlib.decompress(path.read_bytes(), wbits=-zlib.MAX_WBITS)
            self._depth_all = np.frombuffer(data, dtype=np.float32).reshape(-1, *self.DEPTH_HW)

    def _read_depth(self, i: int) -> np.ndarray:
        if self._depth_index is None:
            self._build_depth_index()
        H, W = self.DEPTH_HW
        if self._depth_all is not None:
            return self._depth_all[i].astype(np.float32).copy()
        off, size = self._depth_index[i]
        with open(self.dir / "depth.bin", "rb") as f:
            f.seek(off)
            data = f.read(size)
        try:
            import lz4.block

            raw = lz4.block.decompress(data, uncompressed_size=H * W * 2)
            return np.frombuffer(raw, dtype=np.uint16).reshape(H, W).astype(np.float32) / 1000.0
        except Exception:
            raw = zlib.decompress(data, wbits=-zlib.MAX_WBITS)
            return np.frombuffer(raw, dtype=np.float32).reshape(H, W).copy()

    def _read_rgb(self, i: int) -> np.ndarray:
        if self._cap is None:
            self._cap = cv2.VideoCapture(str(self.dir / "rgb.mkv"))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self._cap.read()
        if not ok:
            raise IOError(f"Cannot read rgb.mkv frame {i}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _load(self, i):
        m = self.meta_json[self.keys[i]]
        rgb = self._read_rgb(i)
        H0, W0 = rgb.shape[:2]
        W, H = self.rgb_size
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(self._read_depth(i), (W, H), interpolation=cv2.INTER_NEAREST)
        K = np.array(m["intrinsic"], dtype=np.float32)
        K[0] *= W / W0
        K[1] *= H / H0
        T = np.array(m[self.pose_key], dtype=np.float64)
        T[3] = [0, 0, 0, 1]
        # pose / aligned_pose are already camera-to-world with OpenCV camera axes
        # (verified with scripts/01b_check_pose_convention.py: consistency is highest without any axis conversion).
        T = T.astype(np.float32)
        return Frame(rgb, depth, K, T, float(m.get("timestamp", i)), self.keys[i])

    @classmethod
    def list_sequences(cls, root):
        base = Path(root) / "scannet++" / "data"
        return sorted(p.name for p in base.iterdir() if (p / "iphone" / "pose_intrinsic_imu.json").exists())

class KITTIOdometry(RGBDSequence):
    """KITTI Odometry (left color camera image_2). No sensor depth.

    * poses/XX.txt: 3x4 camera-to-world (relative to the first frame) of the left grayscale camera (cam0)
    * image_2 (cam2) is translated along x from cam0 → corrected with calib P2
    * GT poses exist only for sequences 00~10.
    """

    dataset_name = "kitti"
    has_depth = False

    def __init__(self, root, sequence, **kw):
        super().__init__(root, sequence, **kw)
        base = Path(root) / "KITTI"
        self.img_dir = base / "data_odometry_color" / "dataset" / "sequences" / sequence / "image_2"
        calib_path = base / "data_odometry_color" / "dataset" / "sequences" / sequence / "calib.txt"
        if not calib_path.exists():
            calib_path = base / "extracted" / "dataset" / "sequences" / sequence / "calib.txt"
        calib = {}
        for line in calib_path.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                calib[k.strip()] = np.array(v.split(), dtype=np.float64)
        P2 = calib["P2"].reshape(3, 4)
        self.K = P2[:, :3].astype(np.float32)
        # P2 = K [I | t], t_x = P2[0,3] / fx  → translation from cam0 coordinates to cam2 coordinates
        T_c2_c0 = np.eye(4)
        T_c2_c0[0, 3] = P2[0, 3] / P2[0, 0]
        self.T_c0_c2 = np.linalg.inv(T_c2_c0)
        self.files = sorted(self.img_dir.glob("*.png"))
        pose_path = base / "extracted" / "dataset" / "poses" / f"{sequence}.txt"
        if not pose_path.exists():
            pose_path = base / "data_odometry_poses" / "dataset" / "poses" / f"{sequence}.txt"
        self.has_pose = pose_path.exists()
        if self.has_pose:
            P = np.loadtxt(pose_path).reshape(-1, 3, 4)
            self.poses = np.tile(np.eye(4), (len(P), 1, 1))
            self.poses[:, :3] = P
        self.n = min(len(self.files), len(self.poses)) if self.has_pose else len(self.files)

    def __len__(self):
        return self.n

    def _load(self, i):
        rgb = read_rgb(self.files[i])
        T = (self.poses[i] @ self.T_c0_c2).astype(np.float32) if self.has_pose else np.eye(4, dtype=np.float32)
        return Frame(rgb, None, self.K.copy(), T, float(i), self.files[i].stem)

    @classmethod
    def list_sequences(cls, root):
        base = Path(root) / "KITTI" / "data_odometry_color" / "dataset" / "sequences"
        return sorted(p.name for p in base.iterdir() if (p / "image_2").is_dir())

class DL3DV(RGBDSequence):
    """DL3DV (nerfstudio-format transforms.json). No sensor depth.

    * transform_matrix: camera-to-world, OpenGL convention → converted to OpenCV
    * Scale is arbitrary COLMAP scale (not meters) → Sim3 alignment needed when used with VGGT depth
    * images_4 (960x540) is used by default
    """

    dataset_name = "dl3dv"
    has_depth = False
    pose_convention = "camera-to-world, OpenCV (arbitrary COLMAP scale)"

    def __init__(self, root, sequence, image_dir: str = "images_4", **kw):
        super().__init__(root, sequence, **kw)
        base = Path(root) / "DL3DV" / "images_tar" / sequence
        while (base / base.name).is_dir():
            base = base / base.name
        self.dir = base / "nerfstudio"
        with open(self.dir / "transforms.json", "r") as f:
            self.tf = json.load(f)
        self.image_dir = image_dir
        self.frames_meta = sorted(self.tf["frames"], key=lambda fr: fr["file_path"])

    def __len__(self):
        return len(self.frames_meta)

    def _load(self, i):
        fr = self.frames_meta[i]
        name = Path(fr["file_path"]).name
        rgb = read_rgb(self.dir / self.image_dir / name)
        H, W = rgb.shape[:2]
        sx, sy = W / self.tf["w"], H / self.tf["h"]
        K = np.array(
            [[self.tf["fl_x"] * sx, 0, self.tf["cx"] * sx], [0, self.tf["fl_y"] * sy, self.tf["cy"] * sy], [0, 0, 1]],
            dtype=np.float32,
        )
        T = (np.array(fr["transform_matrix"], dtype=np.float64) @ GL_TO_CV).astype(np.float32)
        return Frame(rgb, None, K, T, float(i), Path(name).stem)

    @classmethod
    def list_sequences(cls, root):
        base = Path(root) / "DL3DV" / "images_tar"
        return sorted(p.name for p in base.iterdir() if p.is_dir())

class YCBMultiTrack(RGBDSequence):
    """YCBMultiTrack (Real / Sim). Fixed camera + moving objects.

    * rgb/XXXXXX.png, depth/XXXXXX.png (uint16 millimeters), cam_K.txt
    * annotated_poses/<object>/XXXXXX.txt: object→camera 4x4 → extras["object_poses"]
    * The camera is fixed, so T_wc = I (camera frame = world frame)
    """

    dataset_name = "ycb_multitrack"
    pose_convention = "fixed camera (T_wc = I); object poses are object-to-camera"

    def __init__(self, root, sequence, **kw):
        super().__init__(root, sequence, **kw)
        self.dir = Path(root) / "YCBMultiTrack" / sequence
        self.K = np.loadtxt(self.dir / "cam_K.txt").astype(np.float32).reshape(3, 3)
        self.files = sorted((self.dir / "rgb").glob("*.png"))
        pdir = self.dir / "annotated_poses"
        self.objects = sorted(p.name for p in pdir.iterdir() if p.is_dir()) if pdir.is_dir() else []

    def __len__(self):
        return len(self.files)

    def _load(self, i):
        stem = self.files[i].stem
        rgb = read_rgb(self.files[i])
        depth = read_depth_png(self.dir / "depth" / f"{stem}.png", self.depth_scale)
        poses = {}
        for obj in self.objects:
            p = self.dir / "annotated_poses" / obj / f"{stem}.txt"
            if p.exists():
                poses[obj] = np.loadtxt(p).astype(np.float32).reshape(4, 4)
        return Frame(rgb, depth, self.K.copy(), np.eye(4, dtype=np.float32), float(i), stem, extras={"object_poses": poses})

    @classmethod
    def list_sequences(cls, root):
        out = []
        base = Path(root) / "YCBMultiTrack"
        for split in ("YCBMultiTrack-Real", "YCBMultiTrack-Sim"):
            if (base / split).is_dir():
                out += [f"{split}/{p.name}" for p in sorted((base / split).iterdir()) if (p / "rgb").is_dir()]
        return out
