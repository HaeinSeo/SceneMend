from __future__ import annotations

import argparse
import importlib.util
import json
import os
import math
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

import scenemend.gaussian.model as gs_model
from scenemend.datasets.base import Frame
from scenemend.evaluation.experiments import summarize
from scenemend.evaluation.image_metrics import image_metrics, psnr
from scenemend.gaussian.model import cap_gaussians, init_gaussians, optimize_gaussians, prune_gaussians, render_gaussians, save_gaussian_ply
from scenemend.gaussian.pipeline import photometric_gate, repair_masks, touched_by_id
from scenemend.models.geometry.vggt_runner import run_vggt
from scenemend.models.memory.point_memory import PointMemory
from scenemend.models.memory.update import SceneUpdater, finalize_memory
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import free_gpu, get_device, seed_everything
from scenemend.utils.io import save_csv
from scenemend.visualization.panels import classify_changes

CLS_ROOT = Path(os.environ.get("CLSPLATS_ROOT", REPO_ROOT.parent / "third_party" / "cl-splats"))
DATA = CLS_ROOT / "data" / "Blender-Levels"
RUNS = "Level-1:add,Level-1:delete,Level-1:move,Level-1:multi,Level-2:add,Level-2:delete,Level-2:move,Level-2:multi"
WHITE = (1.0, 1.0, 1.0)
TARGET_DEPTH = 2.0     # unit normalization: median t0 rendered depth is mapped to this value (m)
BG_LEVEL = 250 / 255   # background (pure white) candidate if all channels are >= this
BG_FAR = 1.5           # depth assigned to background pixels = BG_FAR × (99th percentile of that frame's t0 rendered depth)
BG_CONF = 0.5          # external confidence of background pixels (below the 0.4 insertion threshold; free-space violation evidence still accumulates)
TAU_SCALE = 2.0        # threshold scale for VGGT depth (default of 08_vggt_observation.py)
CONF_PCT = 20.0        # pixels in the bottom N% of VGGT confidence are invalid
DEV_SAMPLE = ("Level-1", "add")   # the only sample looked at when choosing the photometric gate threshold (the rest are held-out)
POS_TOL = 1e-5         # position tolerance for n_added / n_removed (scene units)
ATTR_TOL = 1e-4        # attribute tolerance for n_modified_id (log scale, quaternion, opacity, color)
COLS = ["scene", "change", "variant", "iters", "psnr", "ssim", "lpips", "psnr_changed", "psnr_unchanged",
        "n_gaussians", "n_added", "n_removed", "n_removed_id", "n_added_id", "n_modified_id", "n_identical_id", "frac_identical", "frac_touched",
        "n_trainable", "time_s", "peak_vram_mb"]
KEYS = COLS[4:]

_spec = importlib.util.spec_from_file_location("clsplats_eval15", REPO_ROOT / "scripts" / "15_clsplats_eval.py")
_m15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m15)
ply_to_memory, read_ply = _m15.ply_to_memory, _m15.read_ply

# ---- White background: wrap the existing rasterizer wrapper to force a white background (optimize_gaussians passes black) ----
_rasterize = gs_model.rasterize


def _rasterize_white(means, quats, scales, opacities, colors, T_cw, K, hw, background=None, **kw):
    return _rasterize(means, quats, scales, opacities, colors, T_cw, K, hw, torch.ones(3, device=means.device), **kw)


gs_model.rasterize = _rasterize_white


# ------------------------------------------------------------------------------ Data
def load_blender(root: Path, split: str, every: int = 1) -> list[Frame]:
    """Reads with the same conventions as CL-Splats' readCamerasFromTransforms.

    Pose: flip the sign of the y, z axes of transform_matrix (OpenGL c2w) → OpenCV c2w.  Intrinsics: fx = fy = W / (2 tan(fovx/2)),
    principal point = ((W-1)/2, (H-1)/2) (same as clsplats.dataset.cameras.Camera).  Images: RGBA composited on white (uint8).
    """
    js = json.loads((root / f"transforms_{split}.json").read_text())
    out = []
    for i, fr in enumerate(js["frames"][::every]):
        p = fr["file_path"]
        arr = np.asarray(Image.open(root / (p if p.endswith(".png") else p + ".png")).convert("RGBA"), dtype=np.float64) / 255.0
        rgb = ((arr[..., :3] * arr[..., 3:] + (1 - arr[..., 3:])) * 255.0).astype(np.uint8)
        H, W = rgb.shape[:2]
        f = 0.5 * W / math.tan(0.5 * js["camera_angle_x"])
        K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]], dtype=np.float32)
        T = np.array(fr["transform_matrix"], dtype=np.float64)
        T[:3, 1:3] *= -1
        out.append(Frame(rgb=rgb, depth=None, K=K, T_wc=T.astype(np.float32), timestamp=float(i), name=Path(p).stem, index=i))
    return out


def scaled(mem: PointMemory, s: float) -> PointMemory:
    """Rescale the scene (positions and scales). Returns a copy scaled by s."""
    out = mem.clone()
    out.xyz = out.xyz * s
    out.origin = out.origin * s
    out.gs_scale = out.gs_scale + math.log(s)
    return out


def render(mem: PointMemory, f: Frame):
    return render_gaussians(mem, torch.from_numpy(f.K), torch.from_numpy(f.T_wc), f.hw, WHITE)


def box(x: torch.Tensor, k: int, mode: str) -> torch.Tensor:
    x = x[None, None].float()
    return (F.avg_pool2d(x, k, 1, k // 2) if mode == "avg" else F.max_pool2d(x, k, 1, k // 2))[0, 0]


# ------------------------------------------------------------------------------ Building RGB-only observations
@torch.no_grad()
def self_consistency(t0: PointMemory, f: Frame, d0: torch.Tensor, a0: torch.Tensor, tau: float, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Checks whether t0 Gaussian centers agree with the depth rendered by the t0 scene itself at this view (independent of new observations; scene units).

    Uses the same window residual as the diagnosis (evidence.py): for the rendered depth range [lo, hi] over a (2w+1)^2 window,
        consistent  lo − τ <= z <= hi + τ      floating in front  z < lo − τ      (z > hi + τ is occluded, hence no information)
    Returns: (consistent, floating in front) — both False if out of view or the pixel's t0 alpha <= 0.5.
    """
    dev = t0.device
    T_cw = torch.linalg.inv(torch.from_numpy(f.T_wc).to(dev).double()).float()
    K = torch.from_numpy(f.K).to(dev)
    pc = t0.xyz @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = pc[:, 2]
    u = torch.round(K[0, 0] * pc[:, 0] / z.clamp(min=1e-6) + K[0, 2]).long()
    v = torch.round(K[1, 1] * pc[:, 1] / z.clamp(min=1e-6) + K[1, 2]).long()
    H, W = d0.shape
    inv = (z > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    pix = torch.where(inv, v.clamp(0, H - 1) * W + u.clamp(0, W - 1), torch.zeros_like(u))
    vis = a0 > 0.5
    k = 2 * w + 1
    inf = torch.full_like(d0, float("inf"))
    lo = -F.max_pool2d(-torch.where(vis, d0, inf)[None, None], k, 1, w)[0, 0].reshape(-1)[pix]
    hi = F.max_pool2d(torch.where(vis, d0, -inf)[None, None], k, 1, w)[0, 0].reshape(-1)[pix]
    seen = inv & vis.reshape(-1)[pix]
    return (seen & (z >= lo - tau) & (z <= hi + tau)).float(), (seen & (z < lo - tau)).float()


def build_observations(cfg, t0: PointMemory, train: list[Frame], key: str, dev, log) -> tuple[list[Frame], list[Frame], float, dict, torch.Tensor]:
    """t1 training images → (frames with background free-space observations, frames with background depth invalid, normalization scale s, stats, surface-consistent Gaussian mask).

    Surface-consistent Gaussian = when the t0 scene is rendered at the t1 training poses, the number of views where the center agrees
    with the rendered surface exceeds the number of views where it floats in front (see self_consistency). Only the scenemend_sc variant uses this mask.

    Depth = VGGT depth × per-frame scale (item 1 of the module docstring).
    The former is used for the SceneMend structural update. The latter is used for full's structural update (fusion inserts regardless of confidence, so a background plane must not enter).
    All returned frames are in normalized units (depth and pose translation multiplied by s).
    """
    res = run_vggt(cfg, train, dev, key=key)
    t_a = time.perf_counter()
    raw, stats = [], {"absrel": [], "bg_in_t0": [], "valid_frac": [], "scale": [], "inlier_frac": []}
    n_ok, n_front = torch.zeros(len(t0), device=dev), torch.zeros(len(t0), device=dev)
    for i, f in enumerate(train):
        _, d0, a0 = render(t0, f)
        if (a0 > 0.5).any():   # convert the threshold τ_valid (normalized units) to this frame's scene units and check self-consistency
            ok_i, front_i = self_consistency(t0, f, d0, a0, cfg.diagnosis.tau_valid_min * float(d0[a0 > 0.5].median()) / TARGET_DEPTH, cfg.diagnosis.window)
            n_ok += ok_i
            n_front += front_i
        img = torch.from_numpy(f.rgb).to(dev).float() / 255.0
        white = img.min(-1).values >= BG_LEVEL
        bg = box(white, 5, "avg") > 0.999          # background only where the entire 5x5 window is pure white
        fg = ~white
        dv, cf = torch.from_numpy(res.depth[i]).to(dev), torch.from_numpy(res.conf[i].astype(np.float32)).to(dev)
        lo = torch.quantile(cf[fg], CONF_PCT / 100) if fg.any() else cf.min()
        hi = torch.quantile(cf[fg], 0.9) if fg.any() else cf.max()
        ok = fg & (cf >= lo) & (dv > 1e-6)
        m = ok & (a0 > 0.5)
        sc, inl = float("nan"), m
        if int(m.sum()) > 100:
            ratio = d0 / dv.clamp(min=1e-6)
            sc = float(torch.median(ratio[m]))
            inl = m & ((ratio / sc - 1).abs() < 0.10)       # re-estimate using only pixels consistent with the first-pass scale
            if int(inl.sum()) > 100:
                sc = float(torch.median(ratio[inl]))
        depth = torch.where(ok, dv * sc, torch.zeros_like(dv)) if sc == sc else torch.zeros_like(dv)
        rank = ((cf - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)
        vis = a0 > 0.5
        dmax = float(torch.quantile(d0[vis][::7], 0.99)) if vis.any() else float("nan")
        raw.append((depth, 0.3 + 0.7 * rank, bg, dmax, d0[m]))
        stats["absrel"].append(float(((depth - d0).abs() / d0.clamp(min=1e-6))[inl].mean()) if inl.any() else float("nan"))
        stats["inlier_frac"].append(float(inl.sum() / m.sum().clamp(min=1)))
        stats["bg_in_t0"].append(float((bg & (a0 > 0.9)).sum() / (a0 > 0.9).sum().clamp(min=1)))
        stats["valid_frac"].append(float(ok.float().mean()))
        stats["scale"].append(sc)
    s = TARGET_DEPTH / float(torch.cat([r[4] for r in raw]).median())
    geo = (n_ok > n_front) & (n_ok >= 1)
    upd, plain = [], []
    for f, (depth, conf, bg, dmax, _) in zip(train, raw):
        T = f.T_wc.copy()
        T[:3, 3] *= s
        d_plain = (depth * s).cpu().numpy()
        d_upd = torch.where(bg, torch.full_like(depth, BG_FAR * dmax), depth) * s
        c_upd = torch.where(bg, torch.full_like(conf, BG_CONF), conf)
        upd.append(Frame(rgb=f.rgb, depth=d_upd.cpu().numpy(), K=f.K, T_wc=T, timestamp=f.timestamp, name=f.name, index=f.index, extras={"conf_ext": c_upd.cpu().numpy()}))
        plain.append(Frame(rgb=f.rgb, depth=d_plain, K=f.K, T_wc=T, timestamp=f.timestamp, name=f.name, index=f.index, extras={"conf_ext": conf.cpu().numpy()}))
    info = {"vggt_time_s": float(res.stats["inference_time_s"]), "vggt_peak_vram_mb": float(res.stats["peak_vram_mb"]), "align_time_s": time.perf_counter() - t_a,
            "norm_scale": s, "n_surface_consistent": int(geo.sum()), "n_never_surface": int(((n_ok + n_front) == 0).sum()),
            **{k: float(np.nanmean(v)) for k, v in stats.items()}, "scale_std_rel": float(np.nanstd(stats["scale"]) / np.nanmean(stats["scale"]))}
    log(f"    VGGT {len(train)} images {info['vggt_time_s']:.1f}s, aligned AbsRel (vs. t0 rendered depth, inlier pixels) {info['absrel']:.4f}, inlier pixel fraction {info['inlier_frac']:.3f}, "
        f"per-frame scale std {info['scale_std_rel']:.3f}, normalization scale {s:.3f}, valid pixels {info['valid_frac']:.3f}, pure-white pixels within opaque t0 region {info['bg_in_t0']:.4f}, "
        f"surface-consistent Gaussians {info['n_surface_consistent']:,}/{len(t0):,} (neither consistent nor floating: {info['n_never_surface']:,})")
    return upd, plain, s, info, geo


# ------------------------------------------------------------------------------ Our methods
def run_own(cfg, t0n: PointMemory, upd: list[Frame], plain: list[Frame], method: str, iters: int, dev, log,
            geo: torch.Tensor | None = None) -> tuple[PointMemory, dict, torch.Tensor]:
    """Same procedure as scenemend.gaussian.pipeline.run_gs_method (only the stream is run directly without SceneData). Inputs and outputs are in normalized units.

    Returns: (final Gaussian memory, run info, uids of frozen Gaussians)
    """
    g = cfg.gaussian
    opt_frames = [f.to_torch("cpu") for f in plain]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_s = time.perf_counter()
    # Photometric evidence gate (only variants with cfg.gaussian.photo_gate on): render the t0 scene at the t1 training views to collect change evidence.
    photo = photometric_gate(cfg, t0n, opt_frames, WHITE) if method != "full" else None
    updater = SceneUpdater(cfg, "fusion" if method == "full" else "scenemend", photo=photo)
    mem = t0n.clone()
    totals: dict[str, int] = {}
    for t, f in enumerate(plain if method == "full" else upd):
        out = updater.step(mem, f.to_torch(dev), float(t + 1))
        for k, v in out.stats.items():
            if k.startswith("n_") and k != "n_points":
                totals[k] = totals.get(k, 0) + v
    final = finalize_memory(mem)
    nongeo_uid = t0n.uid[:0]
    if method == "scenemend_sc":
        # For non-surface-consistent t0 Gaussians (floating, semi-transparent, inside the surface) the center position does not represent geometry
        # → do not apply the diagnosis results (deletion, refinement, evidence); restore them to the t0 state.
        nongeo_uid = t0n.uid[~geo]
        final.keep_(~torch.isin(final.uid, nongeo_uid))
        final.extend(t0n.select(~geo), keep_uid=True)
    # Position and color of KEEP'd t0 Gaussians (moved <= move_eps) stay at the t0 values. t0 uids are 0..N0-1.
    lab, removed = classify_changes(t0n, final, cfg.eval.move_eps)
    kept = lab == 0
    final.xyz[kept] = t0n.xyz[final.uid[kept]]
    final.rgb[kept] = t0n.rgb[final.uid[kept]]
    torch.cuda.synchronize()
    t_u = time.perf_counter() - t_s
    peak_u = torch.cuda.max_memory_allocated() / 2 ** 20
    n_new = init_gaussians(final, cfg)
    cap_gaussians(final, g.max_gaussians)
    if method == "full":
        frozen_uid = final.uid[:0]
        o = optimize_gaussians(final, opt_frames, cfg, iters, log=log)
        n_pruned = prune_gaussians(final, 0.05)
        n_suspect = 0
    else:
        trainable, preserve, changed, suspect = repair_masks(cfg, t0n, final, photo)
        if method == "scenemend_sc":
            # Inconsistent Gaussians near revised locations cannot be judged geometrically, so mark them 'suspect' and let the photometric loss decide.
            suspect = suspect | (torch.isin(final.uid, nongeo_uid) & preserve)
            trainable, preserve = trainable | suspect, preserve & ~suspect
        frozen_uid = final.uid[~trainable].clone()
        o = optimize_gaussians(final, opt_frames, cfg, iters, trainable, preserve, g.lambda_pres, log=log)
        drop = suspect & (torch.sigmoid(final.gs_opacity) < 0.05)
        n_pruned, n_suspect = int(drop.sum()), int(suspect.sum())
        final.keep_(~drop)
    info = {"update_time_s": t_u, "opt_time_s": o["time_s"], "peak_vram_mb": max(peak_u, o["peak_vram_mb"]), "n_trainable": o["n_trainable"], "n_preserve": o["n_preserve"],
            "uid_deleted": int(removed.sum()), "uid_refined": int((lab == 1).sum()), "uid_inserted": int((lab == 2).sum()), "n_init": n_new,
            "n_suspect": n_suspect, "n_pruned_after_opt": n_pruned, "final_loss": o["final_loss"], **totals}
    if photo is not None:
        info["photo"] = dict(photo.stats)
        log(f"    {method}: photometric evidence — strong {photo.stats['n_strong']:,} / region {photo.stats['n_region']:,} / t0 {len(t0n):,}, unexplained pixels {photo.stats['unexplained_px_frac']:.4f}, "
            f"blocked structural actions {totals.get('n_gate_blocked', 0):,}, blocked insertions {totals.get('n_gate_insert_blocked', 0):,}")
    log(f"    {method}: structural update {t_u:.1f}s — deleted {info['uid_deleted']}, refined {info['uid_refined']}, inserted {info['uid_inserted']} (t0 {len(t0n):,}) | "
        f"optimized {o['n_trainable']:,} (preservation loss {o['n_preserve']:,}, suspect {n_suspect:,}) {o['time_s']:.1f}s, pruned after optimization {n_pruned}")
    return final, info, frozen_uid


# ------------------------------------------------------------------------------ Evaluation
@torch.no_grad()
def evaluate(mem: PointMemory, test: list[Frame], masks: list[torch.Tensor], dev) -> tuple[dict, list[torch.Tensor]]:
    """The single evaluation path every variant goes through."""
    acc: dict[str, list[float]] = {}
    renders = []
    for f, ch in zip(test, masks):
        gt = torch.from_numpy(f.rgb).to(dev).float() / 255.0
        rgb = render(mem, f)[0]
        renders.append(rgb)
        m = image_metrics(rgb, gt)
        m["psnr_unchanged"] = psnr(rgb, gt, ~ch) if (~ch).any() else float("nan")
        m["psnr_changed"] = psnr(rgb, gt, ch) if ch.any() else float("nan")
        m["changed_px_frac"] = float(ch.float().mean())
        for k, v in m.items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for k, v in acc.items()}, renders


def id_free_counts(t0: PointMemory, mem: PointMemory) -> dict:
    """Change counts by position only, without Gaussian IDs (applies directly to external methods' outputs)."""
    a, b = t0.xyz.cpu().numpy().astype(np.float64), mem.xyz.cpu().numpy().astype(np.float64)
    d_ab = cKDTree(b).query(a, k=1, workers=-1)[0]
    d_ba = cKDTree(a).query(b, k=1, workers=-1)[0]
    return {"n_removed": int((d_ab > POS_TOL).sum()), "n_added": int((d_ba > POS_TOL).sum())}


def id_counts(t0: PointMemory, mem: PointMemory, has_uid: bool) -> dict:
    """Change counts by uid (touched_by_id). For external outputs without uid, 't0 Gaussians with position within POS_TOL' are treated as the same ID."""
    if not has_uid:
        mem = mem.clone()
        d, j = cKDTree(t0.xyz.cpu().numpy().astype(np.float64)).query(mem.xyz.cpu().numpy().astype(np.float64), k=1, workers=-1)
        ok = d <= POS_TOL
        _, first = np.unique(np.where(ok, j, -1), return_index=True)      # match only one result Gaussian per t0 Gaussian
        once = np.zeros(len(d), dtype=bool)
        once[first] = True
        ok &= once
        uid = np.where(ok, t0.uid.cpu().numpy()[j], len(t0) + np.arange(len(d)))
        mem.uid = torch.from_numpy(uid).to(mem.device)
    return touched_by_id(t0, mem, POS_TOL, ATTR_TOL)


def clsplats_cli_stats(run_dir: Path, iters: int) -> dict:
    """Reads CL-Splats' own evaluation values and the t1 span time from train.log, and the nvidia-smi max over that span from gpu_poll.txt."""
    log = (run_dir / "train.log").read_text(errors="replace")
    ts = lambda line: datetime.fromisoformat(re.sub(r" (\+\d\d:\d\d)$", r"\1", line.split(" | ")[0].strip())).timestamp()
    start = next(ts(x) for x in log.splitlines() if "Optimizing observations at time 1" in x)
    end = next(ts(x) for x in log.splitlines() if f"[time=1 it={iters}/{iters}]" in x)
    ev = re.search(r"\[eval t=1\] Mean PSNR=([\d.]+) dB\s+Mean SSIM=([\d.]+)", log)
    poll = np.loadtxt(run_dir / "gpu_poll.txt")
    win = poll[(poll[:, 0] >= start) & (poll[:, 0] <= end), 1]
    return {"time_s": end - start, "peak_vram_mb": float(win.max()), "own_psnr": float(ev.group(1)), "own_ssim": float(ev.group(2))}


def to_u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1) * 255).round().byte().cpu().numpy()


# ------------------------------------------------------------------------------ One scene × type
def run_one(cfg, level: str, ctype: str, iters: int, cli_iters: int, dev, out_root: Path, log, variants=("scenemend", "scenemend_nogate", "full")) -> list[dict]:
    name = f"{level}_{ctype}"
    run_dir = CLS_ROOT / "_agent" / "fair" / f"{name}_i{cli_iters}"
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    log(f"\n== {name}  (t1 iters {iters}, t0 trained by CLI for {cli_iters} iters) ==")
    t0_path = run_dir / "outputs" / "gaussians_time_0000.ply"
    props = read_ply(t0_path)
    n_rest = sum(k.startswith("f_rest") for k in props)
    assert n_rest == 0, f"a PLY with SH degree > 0 cannot be represented by this evaluation path (SH degree 0): {n_rest} f_rest coefficients"
    over = float(((0.5 + _m15.SH_C0 * np.stack([props[f"f_dc_{i}"] for i in range(3)], -1)) > 1).any(-1).mean())
    t0 = ply_to_memory(t0_path, dev)
    t0.conf[:] = 1.0
    t0.weight[:] = float(cfg.update.max_weight)
    train, test = load_blender(DATA / level / ctype, "train"), load_blender(DATA / level / ctype, "test")
    # Give t0 Gaussians oriented normals (the side actually visible from the t0 training views) → used by the diagnosis for self-occlusion checks.
    from scenemend.gaussian.model import orient_normals_by_visibility
    frac_n = orient_normals_by_visibility(t0, [f.to_torch(dev) for f in load_blender(DATA / level, "train", every=4)])
    log(f"    t0 normal orientation resolved for {frac_n:.3f} of Gaussians")

    # ---- Renderer agreement check: CL-Splats' own renderer values (ref_eval.json) vs. ours ----
    ref = json.loads((run_dir / "ref_eval.json").read_text())
    t0_train = load_blender(DATA / level, "train", every=8)
    mine_train = float(np.mean([psnr(render(t0, f)[0], torch.from_numpy(f.rgb).to(dev).float() / 255.0) for f in t0_train]))
    del t0_train
    t0_renders = [render(t0, f)[0] for f in test]
    gts = [torch.from_numpy(f.rgb).to(dev).float() / 255.0 for f in test]
    mine_test = float(np.mean([psnr(r, g) for r, g in zip(t0_renders, gts)]))
    check = {"sh_rest_coeffs": n_rest, "frac_dc_color_above_1": over, "n_t0": len(t0), "n_train": len(train), "n_test": len(test),
             "t0_train_psnr_ours": mine_train, "t0_train_psnr_clsplats": ref["t0_on_t0_train_every8"]["psnr"],
             "t0_test_psnr_ours": mine_test, "t0_test_psnr_clsplats": ref["t0_on_t1_test"]["psnr"]}
    log(f"    renderer check: t0@t0-train ours {mine_train:.3f} / CL-Splats {check['t0_train_psnr_clsplats']:.3f} dB,  t0@t1-test ours {mine_test:.3f} / CL-Splats {check['t0_test_psnr_clsplats']:.3f} dB,"
        f"  Gaussians with DC color > 1: {over:.4f}, t0 Gaussians {len(t0):,}")
    assert abs(mine_train - check["t0_train_psnr_clsplats"]) < 0.3 and abs(mine_test - check["t0_test_psnr_clsplats"]) < 0.3, check

    # ---- Changed-region masks (test views): t0 render vs. t1 GT ----
    masks = [box(box((r - g).abs().max(-1).values, 9, "avg") > 0.08, 21, "max") > 0.5 for r, g in zip(t0_renders, gts)]

    rows, shown = [], {}

    def add(variant: str, it: int, mem: PointMemory, extra: dict):
        m, rend = evaluate(mem, test, masks, dev)
        cnt = id_free_counts(t0, mem) if variant != "no_update" else {"n_removed": 0, "n_added": 0}
        cnt.update(id_counts(t0, mem, variant != "clsplats"))
        row = {"scene": level, "change": ctype, "variant": variant, "iters": it, **m, **cnt, "n_gaussians": len(mem), "n_trainable": 0, "time_s": 0.0, "peak_vram_mb": 0.0, **extra}
        rows.append(row)
        shown[variant] = rend
        log(f"  {name} {variant:12s} i{it:<5d} PSNR {row['psnr']:.2f} SSIM {row['ssim']:.4f} LPIPS {row['lpips']:.4f} | changed {row['psnr_changed']:.2f} unchanged {row['psnr_unchanged']:.2f} "
            f"(mask {row['changed_px_frac']:.3f}) | N {len(mem):,} +{row['n_added']:,} -{row['n_removed']:,} | ID: -{row['n_removed_id']:,} +{row['n_added_id']:,} ~{row['n_modified_id']:,} "
            f"identical {row['frac_identical']:.4f} touched {row['frac_touched']:.4f} | t {row['time_s']:.1f}s VRAM {row['peak_vram_mb']:.0f}MB")
        return row

    add("no_update", 0, t0, {})
    if iters == cli_iters:
        cl = ply_to_memory(run_dir / "outputs" / "gaussians_time_0001.ply", dev)
        st = clsplats_cli_stats(run_dir, iters)
    else:
        js = json.loads((run_dir / "outputs" / f"t1_from_ply_i{iters}.json").read_text())
        cl = ply_to_memory(run_dir / "outputs" / f"t1_from_ply_i{iters}.ply", dev)
        st = {"time_s": js["total_s"], "peak_vram_mb": js["peak_torch_mb"], "own_psnr": js["psnr_own_renderer"], "own_ssim": js["ssim_own_renderer"]}
    r = add("clsplats", iters, cl, {"time_s": st["time_s"], "peak_vram_mb": st["peak_vram_mb"]})
    check["clsplats_psnr_own_renderer"] = st["own_psnr"]
    check["clsplats_psnr_ours_minus_own"] = r["psnr"] - st["own_psnr"]
    log(f"    renderer check: CL-Splats t1 result ours {r['psnr']:.3f} / own {st['own_psnr']:.3f} dB")
    del cl

    upd, plain, s, obs_info, geo = build_observations(cfg, t0, train, f"clsfair_{name}", dev, log)
    t0n = scaled(t0, s)
    cfg_nb = type(cfg)(cfg.to_dict())        # scenemend_nb: remove the REFINE band → τ_r = 2·τ_v (otherwise identical)
    cfg_nb.diagnosis.tau_refine = 0.0
    cfg_nb.gaussian.photo_gate = False
    cfg_gate = type(cfg)(cfg.to_dict())      # scenemend: enable the photometric evidence gate (otherwise identical)
    cfg_gate.gaussian.photo_gate = True
    cfg_off = type(cfg)(cfg.to_dict())       # other variants: gate off (whatever the default config says)
    cfg_off.gaussian.photo_gate = False
    cfgs = {"scenemend": cfg_gate, "scenemend_nb": cfg_nb}
    for method in variants:
        seed_everything(cfg.seed)
        final_n, info, frozen_uid = run_own(cfgs.get(method, cfg_off), t0n, upd, plain, method, iters, dev, log, geo)
        final = scaled(final_n, 1.0 / s)
        # Frozen Gaussians are mathematically unchanged → remove the floating-point error of the scale round-trip and use the t0 values as-is.
        fz = torch.isin(final.uid, frozen_uid)
        final.xyz[fz], final.gs_scale[fz] = t0.xyz[final.uid[fz]], t0.gs_scale[final.uid[fz]]
        save_gaussian_ply(final, out / f"{method}_i{iters}.ply")
        add(method, iters, final, {"n_trainable": info["n_trainable"], "time_s": obs_info["vggt_time_s"] + obs_info["align_time_s"] + info["update_time_s"] + info["opt_time_s"],
                                   "peak_vram_mb": max(obs_info["vggt_peak_vram_mb"], info["peak_vram_mb"])})
        check[f"{method}_info"] = info
        del final_n, final
        free_gpu()
    check["obs"] = obs_info

    # ---- For the figure: the single test view where the changed region is largest ----
    v = int(np.argmax([float(m.float().mean()) for m in masks]))
    ys, xs = torch.nonzero(masks[v], as_tuple=True)
    crop = [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())] if len(ys) else [0, test[v].hw[0] - 1, 0, test[v].hw[1] - 1]
    panel = {"view": test[v].name, "crop": crop, "gt": to_u8(gts[v]), "mask": masks[v].cpu().numpy(), **{k: to_u8(r[v]) for k, r in shown.items()}}
    np.savez_compressed(out / f"panel_i{iters}.npz", **{k: np.asarray(x) for k, x in panel.items()})
    (out / f"rows_i{iters}.json").write_text(json.dumps({"rows": rows, "check": check}, indent=1))
    return rows


def make_figure(out_root: Path, names: list[str], iters: int, path: Path) -> None:
    """Rows = samples, columns = GT t1 / no update / CL-Splats / SceneMend / error maps of the three methods (channel mean of |render − GT|, 0~0.25).

    Shows a 16:9 crop around the changed region at the same test view (where the changed region is largest). All are actual renderings.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [("gt", "GT (t1 test view)"), ("no_update", "No update (t0 scene)"), ("clsplats", f"CL-Splats ({iters})"), ("scenemend", f"SceneMend + photometric gate ({iters})"),
            ("scenemend_nogate", f"SceneMend, gate off ({iters})")]
    errs = [("no_update", "Error: no update"), ("clsplats", "Error: CL-Splats"), ("scenemend", "Error: SceneMend + gate"), ("scenemend_nogate", "Error: SceneMend, gate off")]
    fig, axes = plt.subplots(len(names), 9, figsize=(27, 1.85 * len(names) + 0.4), squeeze=False)
    for r, name in enumerate(names):
        z = np.load(out_root / name / f"panel_i{iters}.npz")
        y0, y1, x0, x1 = (int(c) for c in z["crop"])
        H, W = z["gt"].shape[:2]
        cy, cx, hh = (y0 + y1) // 2, (x0 + x1) // 2, max(y1 - y0, int((x1 - x0) * 9 / 16), 150) // 2 + 30
        hh = min(hh, H // 2)
        hw = hh * 16 // 9
        cy, cx = min(max(cy, hh), H - hh), min(max(cx, hw), W - hw)
        ya, yb, xa, xb = cy - hh, cy + hh, cx - hw, cx + hw
        gt = z["gt"][ya:yb, xa:xb].astype(np.float32) / 255
        for c, (k, title) in enumerate(cols):
            ax = axes[r, c]
            if k in z.files:
                ax.imshow(z[k][ya:yb, xa:xb])
            if r == 0:
                ax.set_title(title, fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{name.replace('_', ' / ')}\nview {z['view']}", fontsize=9)
        for c, (k, title) in enumerate(errs, start=5):
            ax = axes[r, c]
            if k in z.files:
                d = z[k][ya:yb, xa:xb].astype(np.float32) / 255 - gt
                ax.imshow(np.abs(d).mean(-1), cmap="magma", vmin=0, vmax=0.25)
                ax.text(0.02, 0.04, f"{-10 * np.log10(max(float((d ** 2).mean()), 1e-10)):.1f} dB (crop)", transform=ax.transAxes, color="w", fontsize=8)
            if r == 0:
                ax.set_title(title, fontsize=11)
        for ax in axes[r]:
            ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=RUNS, help="list of Level:type")
    p.add_argument("--iters", default="3000,400", help="list of t1 update iteration counts (common to all methods). The figure uses the first value")
    p.add_argument("--cli-iters", type=int, default=3000, help="iters_per_timestep of the official CLI run (also the t0 training iteration count)")
    p.add_argument("--force", action="store_true", help="ignore saved rows_i<N>.json and re-run")
    p.add_argument("--variants", default="scenemend,scenemend_nogate,full", help="our variants to run (scenemend, scenemend_nogate, scenemend_nb, scenemend_sc, full)")
    p.add_argument("--set", default="", help="config overrides as key=value (comma-separated; for development — e.g. gaussian.photo_tau=0.1)")
    p.add_argument("--tag", default="", help="suffix appended to output folder/file names (for experiments)")
    args = p.parse_args()
    cfg = load_config(None, [x for x in args.set.split(",") if x])
    seed_everything(cfg.seed)
    dev = get_device(cfg.device)
    cfg.memory.voxel_size = cfg.gaussian.voxel_size
    cfg.diagnosis.tau_valid_min *= TAU_SCALE
    cfg.diagnosis.tau_refine *= TAU_SCALE
    cfg.gaussian.lambda_depth = 0.0          # photometric loss only
    out_root = REPO_ROOT / cfg.output_root / f"clsplats_fair{args.tag}"
    met = REPO_ROOT / cfg.output_root / "metrics" / "external"
    logf = REPO_ROOT / cfg.output_root / "logs" / f"16_clsplats_fair{args.tag}.log"
    logf.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    log(f"\n######## {datetime.now().isoformat(timespec='seconds')}  runs={args.runs} iters={args.iters}")
    rows, names = [], []
    iters_list = [int(x) for x in args.iters.split(",")]
    for item in args.runs.split(","):
        level, ctype = item.split(":")
        names.append(f"{level}_{ctype}")
        for k, it in enumerate(iters_list):
            saved = out_root / names[-1] / f"rows_i{it}.json"
            new = json.loads(saved.read_text())["rows"] if saved.exists() and not args.force else run_one(cfg, level, ctype, it, args.cli_iters, dev, out_root, log, tuple(args.variants.split(",")))
            rows += [r for r in new if r["variant"] != "no_update" or k == 0]      # no_update only once per sample
            free_gpu()
    rows = [{c: r.get(c, float("nan")) for c in COLS} for r in rows]      # results saved in the old format lack some columns
    save_csv(rows, met / f"clsplats_fair{args.tag}.csv")
    summary = [{"variant": s["variant"], "iters": s["iters"], "n": s["n"], **{k: s[k] for k in KEYS}} for s in summarize(rows, ("variant", "iters"), KEYS)]
    save_csv(summary, met / f"clsplats_fair{args.tag}_summary.csv")
    by_scene = [{"scene": s["scene"], "variant": s["variant"], "iters": s["iters"], "n": s["n"], **{k: s[k] for k in KEYS}} for s in summarize(rows, ("scene", "variant", "iters"), KEYS)]
    save_csv(by_scene, met / f"clsplats_fair{args.tag}_summary_by_scene.csv")     # mean per Level (see the caveats on Level-2 in the docs)
    make_figure(out_root, names, iters_list[0], REPO_ROOT / cfg.output_root / "figures" / "paper" / f"clsplats_fair{args.tag}.png")

    def table(title: str, rs: list[dict]) -> None:
        log(f"\n[{title}]\n{'variant':16s} {'iters':>5s} {'n':>2s} {'PSNR':>6s} {'SSIM':>7s} {'LPIPS':>7s} {'changed':>7s} {'unchgd':>7s} {'N':>8s} {'added':>7s} {'removed':>7s} "
            f"{'-id':>6s} {'+id':>6s} {'~id':>6s} {'ident':>6s} {'touch':>6s} {'train':>7s} {'time s':>7s} {'VRAM':>6s}")
        for r in summarize(rs, ("variant", "iters"), KEYS):
            log(f"{r['variant']:16s} {r['iters']:5d} {r['n']:2d} {r['psnr']:6.2f} {r['ssim']:7.4f} {r['lpips']:7.4f} {r['psnr_changed']:7.2f} {r['psnr_unchanged']:7.2f} "
                f"{r['n_gaussians']:8.0f} {r['n_added']:7.0f} {r['n_removed']:7.0f} {r['n_removed_id']:6.0f} {r['n_added_id']:6.0f} {r['n_modified_id']:6.0f} "
                f"{r['frac_identical']:6.3f} {r['frac_touched']:6.3f} {r['n_trainable']:7.0f} {r['time_s']:7.1f} {r['peak_vram_mb']:6.0f}")

    table("overall mean", rows)
    for lv in sorted({r["scene"] for r in rows}):
        table(f"{lv} mean", [r for r in rows if r["scene"] == lv])
    # The photometric gate threshold was chosen by looking at Level-1 add only → report the dev sample and the rest (held-out) separately.
    dev_rows = [r for r in rows if (r["scene"], r["change"]) == DEV_SAMPLE]
    held = [r for r in rows if r["scene"] == DEV_SAMPLE[0] and r["change"] != DEV_SAMPLE[1]]
    if dev_rows and held:
        table(f"dev sample {DEV_SAMPLE[0]} {DEV_SAMPLE[1]}", dev_rows)
        table(f"held-out (the other {len({r['change'] for r in held})} of {DEV_SAMPLE[0]})", held)
        split = [{"split": name, "variant": s["variant"], "iters": s["iters"], "n": s["n"], **{k: s[k] for k in KEYS}}
                 for name, rs in (("dev", dev_rows), ("heldout", held), ("all", dev_rows + held)) for s in summarize(rs, ("variant", "iters"), KEYS)]
        save_csv(split, met / f"clsplats_fair{args.tag}_summary_dev_heldout.csv")


if __name__ == "__main__":
    main()
