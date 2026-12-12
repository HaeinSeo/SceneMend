"""Module A — VGGT-based geometry estimation (official code facebookresearch/vggt, weights facebook/VGGT-1B).

12GB considerations
---------
* bf16 autocast, frozen encoder (inference only), at most ``vggt.num_frames`` images per pass.
* Long sequences are split into "chunks sharing the anchor frame (first frame)". VGGT uses the first input
  frame as the reference coordinate system, so all chunks share the same frame. Scale between chunks is
  matched by the (median) ratio of the anchor frame's predicted depths.
* Results are cached as npz, and the model is unloaded after inference to free VRAM.

Coordinates and scale
-------------
* VGGT output: extrinsic = world-to-camera (OpenCV), world = first-frame camera, scale in arbitrary units.
* ``align_to_gt`` aligns the result so it can be compared with GT.
    - scale s: median(D_gt / D_pred) over valid pixels
    - pose: T_wc = T_wc_gt[anchor] · S(s) · inv(T_cw_pred)   (anchor frame pinned to the GT pose)
  The Umeyama Sim(3) alignment of camera centers (ATE) is reported as well.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...datasets.base import Frame
from ...geometry.camera import umeyama
from ...utils.config import REPO_ROOT
from ...utils.gpu import free_gpu, oom_guard

PATCH = 14


@dataclass
class VGGTResult:
    depth: np.ndarray        # (S,H,W) original resolution, VGGT units (before alignment)
    conf: np.ndarray         # (S,H,W) depth confidence (>= 1, higher is more reliable)
    K: np.ndarray            # (S,3,3) estimated intrinsics at original resolution
    T_wc: np.ndarray         # (S,4,4) camera-to-world, relative to the first frame, VGGT units
    hw_model: tuple
    stats: dict


def _preprocess(frames: list[Frame], size: int):
    """RGB -> (S,3,h,w) in 0~1. Width is set to `size`, height to a multiple of 14 (aspect change is reflected in K)."""
    H, W = frames[0].hw
    w = size
    h = max(PATCH, int(round(H * size / W / PATCH)) * PATCH)
    imgs = torch.stack([torch.from_numpy(f.rgb).permute(2, 0, 1).float() / 255.0 for f in frames])
    imgs = F.interpolate(imgs, (h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    return imgs, (h, w)


def load_vggt(cfg, device):
    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(cfg.vggt.weights).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def _forward(model, imgs: torch.Tensor, device, dtype) -> dict:
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    x = imgs.to(device)[None]
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        out = model(x)
    extr, intr = pose_encoding_to_extri_intri(out["pose_enc"].float(), x.shape[-2:])
    return {
        "depth": out["depth"][0, ..., 0].float().cpu(),
        "conf": out["depth_conf"][0].float().cpu(),
        "extr": extr[0].float().cpu(),   # (S,3,4) world-to-camera
        "intr": intr[0].float().cpu(),
    }


def _cache_path(cfg, frames: list[Frame], key: str) -> Path:
    blob = f"{key}|{[f.index for f in frames]}|{cfg.vggt.image_size}|{cfg.vggt.num_frames}|{cfg.vggt.weights}|{frames[0].hw}"
    return REPO_ROOT / cfg.vggt.cache_dir / f"{key}_{hashlib.md5(blob.encode()).hexdigest()[:10]}.npz"


def run_vggt(cfg, frames: list[Frame], device, key: str = "seq", model=None, use_cache: bool = True) -> VGGTResult:
    """Run VGGT on a list of frames (cache first). `key` is the sequence identifier used in the cache file name."""
    path = _cache_path(cfg, frames, key)
    if use_cache and path.exists():
        z = np.load(path, allow_pickle=True)
        return VGGTResult(z["depth"].astype(np.float32), z["conf"].astype(np.float32), z["K"], z["T_wc"],
                          tuple(z["hw_model"]), dict(z["stats"].item(), from_cache=True))

    own = model is None
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.vggt.dtype]
    imgs, (h, w) = _preprocess(frames, cfg.vggt.image_size)
    H, W = frames[0].hw
    S = len(frames)
    n = max(2, int(cfg.vggt.num_frames))
    chunks = [list(range(S))] if S <= n else [[0] + list(range(i, min(i + n - 1, S))) for i in range(1, S, n - 1)]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with oom_guard("vggt_inference", REPO_ROOT / cfg.output_root / "metrics" / "oom_log.jsonl",
                   "Reduce vggt.num_frames (e.g. 8) or lower vggt.image_size (e.g. 392)"):
        if own:
            model = load_vggt(cfg, device)
        t1 = time.perf_counter()
        depth, conf = torch.zeros(S, h, w), torch.zeros(S, h, w)
        extr, intr = torch.zeros(S, 3, 4), torch.zeros(S, 3, 3)
        anchor_depth = None
        for ci, ids in enumerate(chunks):
            o = _forward(model, imgs[ids], device, dtype)
            s = 1.0
            if anchor_depth is None:
                anchor_depth = o["depth"][0]
            else:  # match this chunk's scale to the first chunk via the anchor frame depth ratio
                s = float(torch.median(anchor_depth / o["depth"][0].clamp(min=1e-6)))
            for j in range(0 if ci == 0 else 1, len(ids)):
                k = ids[j]
                depth[k], conf[k], intr[k] = o["depth"][j] * s, o["conf"][j], o["intr"][j]
                extr[k] = o["extr"][j]
                extr[k, :, 3] *= s
        if device.type == "cuda":
            torch.cuda.synchronize()
    t2 = time.perf_counter()
    stats = {
        "num_frames": S, "chunks": len(chunks), "frames_per_chunk": min(n, S), "model_hw": [h, w], "dtype": cfg.vggt.dtype,
        "load_time_s": t1 - t0, "inference_time_s": t2 - t1, "time_per_frame_s": (t2 - t1) / S,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0,
    }
    if own:
        del model
        free_gpu()

    # Restore original resolution. Depth via bilinear interpolation, K via per-axis scaling (pixel-center convention).
    depth_o = F.interpolate(depth[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0].numpy()
    conf_o = F.interpolate(conf[:, None], (H, W), mode="bilinear", align_corners=False)[:, 0].numpy()
    sx, sy = W / w, H / h
    K = intr.numpy().copy()
    K[:, 0, 0] *= sx
    K[:, 1, 1] *= sy
    K[:, 0, 2] = (K[:, 0, 2] + 0.5) * sx - 0.5
    K[:, 1, 2] = (K[:, 1, 2] + 0.5) * sy - 0.5
    T_cw = np.tile(np.eye(4, dtype=np.float32), (S, 1, 1))
    T_cw[:, :3] = extr.numpy()
    res = VGGTResult(depth_o, conf_o, K, np.linalg.inv(T_cw).astype(np.float32), (h, w), stats)
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, depth=res.depth.astype(np.float32), conf=res.conf.astype(np.float16), K=res.K, T_wc=res.T_wc,
                            hw_model=np.array(res.hw_model), stats=np.array(stats, dtype=object))
    return res

def depth_scale(res: VGGTResult, frames: list[Frame], ids=None, conf_percentile: float = 20.0) -> float:
    """s = median(D_gt / D_pred). `ids` can restrict the frames used for scale estimation (anchors with known depth)."""
    ratios = []
    for i in (range(len(frames)) if ids is None else ids):
        gt = frames[i].depth
        if gt is None:
            continue
        m = (gt > 0) & (res.depth[i] > 1e-6) & (res.conf[i] >= np.percentile(res.conf[i], conf_percentile))
        if m.any():
            ratios.append(gt[m] / res.depth[i][m])
    return float(np.median(np.concatenate(ratios))) if ratios else 1.0


def align_to_gt(res: VGGTResult, frames: list[Frame], scale: float | None = None, anchor: int = 0) -> dict:
    """Move the VGGT result into the GT world frame (meters). Returns: depth (m), T_wc, K, scale."""
    s = depth_scale(res, frames) if scale is None else scale
    T = res.T_wc.astype(np.float64).copy()
    T[:, :3, 3] *= s
    A = frames[anchor].T_wc.astype(np.float64) @ np.linalg.inv(T[anchor])
    return {"depth": res.depth * s, "T_wc": (A[None] @ T).astype(np.float32), "K": res.K, "scale": s}


def evaluate_vggt(res: VGGTResult, frames: list[Frame], aligned: dict) -> dict:
    """Depth (AbsRel, RMSE, δ<1.25) and pose (ATE, rotation error) metrics. Units: m, deg."""
    absrel, sq, d1, n = 0.0, 0.0, 0.0, 0
    for i, f in enumerate(frames):
        if f.depth is None:
            continue
        m = (f.depth > 0) & (aligned["depth"][i] > 0)
        g, p = f.depth[m], aligned["depth"][i][m]
        absrel += float((np.abs(g - p) / g).sum())
        sq += float(((g - p) ** 2).sum())
        d1 += float((np.maximum(g / p, p / g) < 1.25).sum())
        n += int(m.sum())
    gt_c = np.stack([f.T_wc[:3, 3] for f in frames])
    pr_c = aligned["T_wc"][:, :3, 3]
    src = torch.from_numpy(res.T_wc[:, :3, 3].copy())
    s, R, t = umeyama(src, torch.from_numpy(gt_c))
    pr_u = (s * src @ R.T + t).numpy()
    rot = []
    for i, f in enumerate(frames):
        dR = f.T_wc[:3, :3].T @ aligned["T_wc"][i, :3, :3]
        rot.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    f_gt = np.array([f.K[0, 0] for f in frames])
    return {
        "depth_absrel": absrel / max(n, 1), "depth_rmse_m": float(np.sqrt(sq / max(n, 1))), "depth_delta1": d1 / max(n, 1),
        "scale_depth_median": aligned["scale"], "scale_umeyama": float(s),
        "ate_rmse_m_anchor_aligned": float(np.sqrt(((gt_c - pr_c) ** 2).sum(-1).mean())),
        "ate_rmse_m_umeyama": float(np.sqrt(((gt_c - pr_u) ** 2).sum(-1).mean())),
        "rot_err_deg_mean": float(np.mean(rot)), "rot_err_deg_max": float(np.max(rot)),
        "focal_rel_err": float(np.mean(np.abs(aligned["K"][:, 0, 0] - f_gt) / f_gt)),
    }


def to_frames(frames: list[Frame], aligned: dict, res: VGGTResult, pose: str = "gt", intrinsics: str = "gt",
              conf_percentile: float = 20.0, max_depth: float = 0.0) -> list[Frame]:
    """Convert VGGT geometry into SceneMend input frames (RGB-only observation path).

    depth = aligned VGGT depth, conf_ext = within-frame confidence rank (0.3~1). The bottom conf_percentile % pixels are invalidated.
    pose / intrinsics are "gt" (dataset values) or "vggt" (estimated).
    """
    out = []
    for i, f in enumerate(frames):
        d = aligned["depth"][i].astype(np.float32).copy()
        c = res.conf[i]
        lo = np.percentile(c, conf_percentile)
        d[c < lo] = 0
        if max_depth > 0:
            d[d > max_depth] = 0
        rank = np.clip((c - lo) / max(np.percentile(c, 90) - lo, 1e-6), 0, 1).astype(np.float32)
        out.append(Frame(
            rgb=f.rgb, depth=d,
            K=(f.K if intrinsics == "gt" else aligned["K"][i]).astype(np.float32),
            T_wc=(f.T_wc if pose == "gt" else aligned["T_wc"][i]).astype(np.float32),
            timestamp=f.timestamp, name=f.name, index=f.index,
            extras={"conf_ext": 0.3 + 0.7 * rank},
        ))
    return out
