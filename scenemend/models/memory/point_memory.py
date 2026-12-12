"""Point Cloud Scene Memory (backend A of Module D).

Represents the persistent memory M_t as a 'set of points with attributes'. Each point keeps a unique ID (uid),
so how much the same point moved / whether it was deleted across an update can be tracked exactly
(the basis for URR and PE computation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ...constants import UNCERTAIN
from ...geometry.camera import backproject, depth_edge_map, depth_noise_sigma, depth_to_normals, transform_points
from ...geometry.voxel import voxel_keys

# Field definitions: name -> (dtype, trailing shape, default)
FIELDS: dict[str, tuple[torch.dtype, tuple, float]] = {
    "xyz": (torch.float32, (3,), 0.0),         # world position [m]
    "rgb": (torch.float32, (3,), 0.5),         # color 0~1
    "normal": (torch.float32, (3,), 0.0),      # world normal (0 if none)
    "origin": (torch.float32, (3,), 0.0),      # camera center of first observation (world)
    "conf": (torch.float32, (), 0.5),          # memory confidence 0~1
    "weight": (torch.float32, (), 1.0),        # fusion weight (accumulated observation confidence)
    "obs_count": (torch.float32, (), 1.0),     # observation count
    "last_seen": (torch.float32, (), 0.0),     # time of the last agreeing observation
    "born": (torch.float32, (), 0.0),          # insertion time
    "stable": (torch.bool, (), 1.0),           # False = tentative point
    "ev_agree": (torch.float32, (), 0.0),      # accumulated agreement evidence
    "ev_violate": (torch.float32, (), 0.0),    # accumulated inconsistency (free-space violation) evidence
    "ev_occl": (torch.float32, (), 0.0),       # accumulated occlusion count
    "ev_loge": (torch.float32, (), 0.0),       # log e-process (RiskGate)
    "state": (torch.uint8, (), float(UNCERTAIN)),  # latest diagnosis state
    "action": (torch.uint8, (), 0.0),          # latest applied action
    "uid": (torch.int64, (), -1.0),            # unique ID
    "gs_scale": (torch.float32, (3,), -4.6),   # log scale (default about 1cm)
    "gs_quat": (torch.float32, (4,), 0.0),     # rotation quaternion (w, x, y, z)
    "gs_opacity": (torch.float32, (), 2.0),    # opacity logit
    "gt_error": (torch.bool, (), 0.0),         # is this point corrupted
    "gt_type": (torch.uint8, (), 0.0),         # corruption type ID
    "gt_action": (torch.uint8, (), 0.0),       # expected repair action
    "gt_xyz": (torch.float32, (3,), 0.0),      # original position before corruption
}


class PointMemory:
    def __init__(self, n: int = 0, device="cpu"):
        self.device = torch.device(device)
        self.data: dict[str, torch.Tensor] = {}
        for name, (dtype, tail, default) in FIELDS.items():
            self.data[name] = torch.full((n, *tail), default, dtype=dtype, device=self.device)
        self.next_uid = 0
        if n:
            self.assign_uids()

    def __len__(self) -> int:
        return self.data["xyz"].shape[0]

    def __getattr__(self, name: str) -> torch.Tensor:
        data = self.__dict__.get("data")
        if data is not None and name in data:
            return data[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in FIELDS and "data" in self.__dict__:
            self.data[name] = value
        else:
            super().__setattr__(name, value)

    def assign_uids(self, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            mask = self.data["uid"] < 0
        k = int(mask.sum())
        self.data["uid"][mask] = torch.arange(self.next_uid, self.next_uid + k, device=self.device)
        self.next_uid += k

    def clone(self) -> "PointMemory":
        out = PointMemory(0, self.device)
        out.data = {k: v.clone() for k, v in self.data.items()}
        out.next_uid = self.next_uid
        return out

    def to(self, device) -> "PointMemory":
        self.device = torch.device(device)
        self.data = {k: v.to(self.device) for k, v in self.data.items()}
        return self

    def select(self, mask: torch.Tensor) -> "PointMemory":
        out = PointMemory(0, self.device)
        out.data = {k: v[mask] for k, v in self.data.items()}
        out.next_uid = self.next_uid
        return out

    def keep_(self, mask: torch.Tensor) -> None:
        """Keep only points where mask is True (in place)."""
        self.data = {k: v[mask] for k, v in self.data.items()}

    def append(self, **fields: torch.Tensor) -> torch.Tensor:
        """Append new points and assign fresh uids. Returns the uids of the appended points."""
        n = fields["xyz"].shape[0]
        new = PointMemory(n, self.device)
        new.data["uid"][:] = -1
        for k, v in fields.items():
            new.data[k] = v.to(self.device, FIELDS[k][0])
        new.next_uid = self.next_uid
        new.assign_uids()
        self.next_uid = new.next_uid
        self.data = {k: torch.cat([self.data[k], new.data[k]], 0) for k in FIELDS}
        return new.data["uid"]

    def extend(self, other: "PointMemory", keep_uid: bool = False) -> None:
        d = {k: v.clone() for k, v in other.data.items()}
        if not keep_uid:
            d["uid"] = torch.arange(self.next_uid, self.next_uid + len(other), device=self.device)
            self.next_uid += len(other)
        self.data = {k: torch.cat([self.data[k], d[k].to(self.device)], 0) for k in FIELDS}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"data": {k: v.cpu() for k, v in self.data.items()}, "next_uid": self.next_uid}, path)

    @classmethod
    def load(cls, path: str | Path, device="cpu") -> "PointMemory":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        out = cls(0, device)
        n = blob["data"]["xyz"].shape[0]
        fresh = cls(n, "cpu").data  # fields missing from older files are filled with defaults
        out.data = {k: blob["data"].get(k, fresh[k]).to(out.device) for k in FIELDS}
        out.next_uid = blob["next_uid"]
        return out

    def save_ply(self, path: str | Path, colors: np.ndarray | torch.Tensor | None = None, mask: torch.Tensor | None = None) -> None:
        """Save as standard binary PLY. If colors is given, use them (e.g. state/action coloring)."""
        from ...utils.io import write_ply

        xyz = self.xyz if mask is None else self.xyz[mask]
        rgb = self.rgb if colors is None else torch.as_tensor(colors)
        if mask is not None and colors is None:
            rgb = rgb[mask]
        write_ply(path, xyz.cpu().numpy(), rgb.cpu().numpy() if isinstance(rgb, torch.Tensor) else rgb)

def observation_to_points(obs: dict, stride: int = 2, min_conf: float = 0.0) -> dict:
    """Convert a preprocessed observation (obs) into world-coordinate points.

    Returns dict: xyz, rgb, normal, origin, conf, z, pix (linear v,u index)
    """
    depth = obs["depth"]
    H, W = depth.shape
    sel = torch.zeros_like(depth, dtype=torch.bool)
    sel[stride // 2 :: stride, stride // 2 :: stride] = True
    sel &= obs["valid"] & (obs["conf"] >= min_conf)
    pc = obs["points_cam"][sel]
    xyz = transform_points(obs["T_wc"], pc)
    R = obs["T_wc"][:3, :3]
    return {
        "xyz": xyz,
        "rgb": obs["rgb"][sel],
        "normal": obs["normal_cam"][sel] @ R.T,
        "origin": obs["T_wc"][:3, 3].expand_as(xyz),
        "conf": obs["conf"][sel],
        "z": depth[sel],
        "pix": torch.nonzero(sel.reshape(-1), as_tuple=False)[:, 0],
    }


def prepare_observation(frame: dict, dcfg, t: float = 0.0) -> dict:
    """Frame tensor dict -> observation structure needed for diagnosis/update.

    Observation confidence c ∈ [0,1]:
        c = valid · c_noise(z) · c_angle · c_edge · c_ext
      * c_noise = (σ_ref/σ(z))^{1/4}  — depth noise model (lower when farther)
      * c_angle = clamp(cos θ / 0.5)   — angle between view ray and surface normal (lower when grazing)
      * c_edge  = 0.25 (depth-discontinuity pixels), 1 (otherwise)
      * c_ext   = external confidence (e.g. VGGT depth confidence), 1 if absent
    """
    depth = frame["depth"]
    K = frame["K"]
    valid = depth > 0
    edge = depth_edge_map(depth, dcfg.edge_rel_thresh)
    normal_cam = depth_to_normals(depth, K)
    P = backproject(depth, K)
    ray = torch.nn.functional.normalize(P, dim=-1)
    has_normal = normal_cam.abs().sum(-1) > 0
    cosang = (-(normal_cam * ray).sum(-1)).clamp(0, 1)
    cosang = torch.where(has_normal, cosang, torch.full_like(cosang, 0.3))
    sigma = depth_noise_sigma(depth, dcfg.noise_a, dcfg.noise_b)
    sigma_ref = dcfg.noise_a + dcfg.noise_b * 0.36
    c_noise = (sigma_ref / sigma).clamp(max=1.0) ** 0.25
    c_angle = (cosang / 0.5).clamp(0, 1)
    conf = valid.float() * c_noise * c_angle * torch.where(edge, 0.25, 1.0)
    if "conf_ext" in frame:
        conf = conf * frame["conf_ext"].clamp(0, 1)
    T_wc = frame["T_wc"]
    from ...geometry.camera import invert_pose

    return {
        "rgb": frame["rgb"],
        "depth": depth,
        "valid": valid,
        "edge": edge,
        "normal_cam": normal_cam,
        "points_cam": P,
        "cosang": cosang,
        "sigma": sigma,
        "conf": conf,
        "K": K,
        "T_wc": T_wc,
        "T_cw": invert_pose(T_wc),
        "t": float(t),
    }


@torch.no_grad()
def fuse_frames(frames, cfg, device, t0: float = 0.0, chunk: int = 16, progress: bool = False) -> PointMemory:
    """Fuse multiple frames with GT/estimated depth and pose into a clean point memory.

    Confidence-weighted voxel-mean (voxel_size) fusion. Edge and low-confidence pixels are excluded.
    """
    vs = cfg.memory.voxel_size
    acc: dict[str, list[torch.Tensor]] = {k: [] for k in ("xyz", "rgb", "normal", "origin", "w", "n")}
    merged: dict[str, torch.Tensor] | None = None

    def _merge():
        nonlocal merged
        cat = {k: torch.cat(v, 0) for k, v in acc.items()}
        if merged is not None:
            cat = {k: torch.cat([merged[k], cat[k]], 0) for k in cat}
        _, inv = torch.unique(voxel_keys(cat["xyz"], vs), return_inverse=True)
        M = int(inv.max()) + 1
        w = cat["w"].clamp(min=1e-4)
        wsum = torch.zeros(M, device=w.device).index_add_(0, inv, w)

        def wmean(a):
            return torch.zeros(M, 3, device=w.device).index_add_(0, inv, a * w[:, None]) / wsum[:, None]

        merged = {
            "xyz": wmean(cat["xyz"]),
            "rgb": wmean(cat["rgb"]),
            "normal": torch.nn.functional.normalize(wmean(cat["normal"]), dim=-1),
            "origin": wmean(cat["origin"]),
            "w": wsum,
            "n": torch.zeros(M, device=w.device).index_add_(0, inv, cat["n"]),
        }
        for v in acc.values():
            v.clear()

    it = enumerate(frames)
    if progress:
        from tqdm import tqdm

        it = tqdm(it, desc="fuse")
    k = 0
    for k, fr in it:
        if not np.isfinite(fr.T_wc).all() or fr.depth is None:
            continue
        obs = prepare_observation(fr.to_torch(device), cfg.diagnosis, t0)
        pts = observation_to_points(obs, cfg.memory.stride, min_conf=cfg.repair.insert_min_conf)
        acc["xyz"].append(pts["xyz"])
        acc["rgb"].append(pts["rgb"])
        acc["normal"].append(pts["normal"])
        acc["origin"].append(pts["origin"])
        acc["w"].append(pts["conf"])
        acc["n"].append(torch.ones_like(pts["conf"]))
        if (k + 1) % chunk == 0:
            _merge()
    if acc["xyz"]:
        _merge()
    if merged is None:
        return PointMemory(0, device)
    n = merged["xyz"].shape[0]
    mem = PointMemory(n, device)
    mem.xyz, mem.rgb, mem.normal, mem.origin = merged["xyz"], merged["rgb"].clamp(0, 1), merged["normal"], merged["origin"]
    mem.weight = merged["w"].clamp(max=cfg.update.max_weight)
    mem.obs_count = merged["n"]
    mem.conf = (1 - torch.exp(-merged["w"] / 2.0)).clamp(0.05, 1.0)
    mem.last_seen[:] = t0
    mem.born[:] = t0
    # Points already observed consistently several times during mapping carry that much prior evidence.
    mem.ev_agree = merged["w"].clamp(max=1.0)
    mem.gt_xyz = mem.xyz.clone()
    return mem
