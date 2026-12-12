"""3DGS repair experiment pipeline: Original -> Corrupted -> {Full-Scene / Selective / SceneMend} Update.

Compared methods (same input images and optimization iterations: gaussian.repair_iters)
    original   3DGS before corruption (upper bound)
    corrupted  corrupted 3DGS, no update
    full       Full-Scene Gaussian Update : insert unexplained observations (B2 fusion), then re-optimize **all** Gaussians,
               finally remove Gaussians that became transparent (standard 3DGS retraining)
    selective  Selective Gaussian Update  : delete/insert by residual threshold (B3), then locally optimize only changed regions
    scenemend  SceneMend + 3DGS (B7)      : delete/refine/insert via diagnosis + evidence gating (B6), then locally optimize only
               the changed Gaussians, with a preservation loss on nearby fine Gaussians and the rest frozen

Evaluation is done on held-out revisit frames (novel views) not used for optimization.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..corruption.benchmark import SceneData, evaluate_sample, run_stream
from ..corruption.ops import corrupt
from ..datasets import build_sequence
from ..evaluation.image_metrics import image_metrics
from ..geometry.voxel import VoxelIndex
from ..models.memory.point_memory import PointMemory
from ..models.memory.update import SceneUpdater
from ..utils.config import REPO_ROOT
from ..visualization.panels import classify_changes
from .model import cap_gaussians, init_gaussians, optimize_gaussians, prune_gaussians, render_gaussians
from .photometric import PhotometricEvidence, compute_photometric_evidence

GS_METHODS = ["corrupted", "full", "selective", "scenemend"]
GS_LABELS = {"original": "Original 3DGS", "corrupted": "Corrupted 3DGS", "full": "Full-Scene Gaussian Update",
             "selective": "Selective Gaussian Update", "scenemend": "SceneMend + 3DGS"}
_STRUCT = {"full": "fusion", "selective": "threshold", "scenemend": "scenemend"}


def frames_to_torch(frames, device="cpu") -> list[dict]:
    return [f.to_torch(device) for f in frames if f.depth is not None]


def split_revisit(scene: SceneData, holdout_every: int = 4) -> tuple[SceneData, list, list]:
    """Split revisit frames into (update/optimization, evaluation novel views). Also returns a SceneData holding only the update frames."""
    test = scene.revisit[holdout_every // 2 :: holdout_every]
    train = [f for i, f in enumerate(scene.revisit) if (i - holdout_every // 2) % holdout_every]
    return dataclasses.replace(scene, revisit=train), train, test


def build_original(cfg, scene: SceneData, device, cache: bool = True, log=print) -> tuple[PointMemory, dict]:
    """Convert the clean point memory M* into 3DGS and optimize it on the mapping frames (Original 3DGS)."""
    g = cfg.gaussian
    path = REPO_ROOT / cfg.output_root / "cache" / "gaussian" / f"{scene.spec.name}_{scene.spec.key()}_v{cfg.memory.voxel_size}_i{g.init_iters}.pt"
    if cache and path.exists():
        return PointMemory.load(path, device), {"from_cache": True}
    spec = scene.spec
    seq = build_sequence(spec.dataset, spec.map_seq, cfg.data_root, image_scale=cfg.data.image_scale, max_depth=cfg.data.max_depth, **spec.seq_kwargs)
    frames = frames_to_torch([f for f in (seq[i] for i in spec.map_idx) if np.isfinite(f.T_wc).all()])
    mem = scene.clean.clone()
    cap_gaussians(mem, g.max_gaussians)
    mem.gs_quat[:] = 0
    init_gaussians(mem, cfg)
    info = optimize_gaussians(mem, frames, cfg, g.init_iters, log=log)
    mem.gt_xyz = mem.xyz.clone()
    if cache:
        mem.save(path)
    return mem, info


def corrupt_gaussians(cfg, scene: SceneData, original: PointMemory, ctype: str, severity: int, seed: int):
    """Apply controlled corruption to the Gaussian scene (same operators as point memory; Gaussian attributes are copied/deleted along)."""
    sample = corrupt(original, ctype, severity, seed, cfg, scene.views)
    init_gaussians(sample.memory, cfg)          # attributes of newly created points (e.g. noise blobs)
    sample.meta.update(scene=scene.spec.name, dataset=scene.spec.dataset)
    return sample


def local_masks(cfg, before: PointMemory, after: PointMemory, radius_voxels: float = 3.0):
    """Local optimization scope. Returns: (trainable, preserve, changed)

    changed   = Gaussians that were refined (moved) or newly inserted
    preserve  = fine Gaussians that are not changed but lie near a revision site (including deleted spots)
    trainable = changed ∪ preserve,  everything else frozen
    """
    lab, removed = classify_changes(before, after, cfg.eval.move_eps)
    changed = lab > 0
    sites = torch.cat([after.xyz[changed], before.xyz[removed]], 0)
    near = VoxelIndex(sites, radius_voxels * cfg.memory.voxel_size).contains(after.xyz, 1) if sites.shape[0] else torch.zeros_like(changed)
    preserve = near & ~changed
    return changed | preserve, preserve, changed


def photometric_gate(cfg, mem: PointMemory, train_frames: list[dict], background=(0.0, 0.0, 0.0)) -> PhotometricEvidence | None:
    """If gaussian.photo_gate is on, compute photometric evidence of the pre-update memory mem (None if off).

    Every SceneMend + 3DGS execution path (run_gs_method, scripts/16_clsplats_fair.py) uses this function and repair_masks.
    """
    return compute_photometric_evidence(mem, train_frames, cfg, background) if cfg.gaussian.photo_gate else None


def repair_masks(cfg, before: PointMemory, after: PointMemory, photo: PhotometricEvidence | None = None):
    """SceneMend local optimization scope. Returns: (trainable, preserve, changed, suspect)

    Adds 'suspect' Gaussians to the (changed, preserve) of local_masks.
        suspect = Gaussians that had inconsistency evidence (ev_violate >= gaussian.suspect_evidence) but fell short of the threshold and were kept.
                  They are not frozen; the photometric/depth losses decide their opacity, and they are removed if transparent after optimization.
    If photometric evidence photo is available (gaussian.photo_gate), narrow down to where change evidence exists.
        suspect  <- suspect ∧ strong          (all of strong if gaussian.photo_suspect)
        preserve <- preserve ∧ region
    changed already passed the gate in the structural update stage (refined or inserted).
    """
    g = cfg.gaussian
    _, preserve, changed = local_masks(cfg, before, after)
    suspect = after.ev_violate >= g.suspect_evidence
    if photo is not None:
        strong = photo.strong(after.uid)
        suspect = strong if g.photo_suspect else suspect & strong
        preserve = preserve & photo.region(after.uid)
    preserve = preserve & ~suspect
    return changed | preserve | suspect, preserve, changed, suspect


@torch.no_grad()
def touched_by_id(before: PointMemory, after: PointMemory, pos_eps: float = 1e-5, attr_tol: float = 1e-4) -> dict:
    """Gaussian change counts matched by uid (ID-based, not position matching).

    n_removed_id   Gaussians present in before but absent in after
    n_added_id     Gaussians present only in after
    n_modified_id  Gaussians in both whose position moved more than pos_eps (scene units) or whose attributes changed more than attr_tol
                   (log scale, normalized quaternion (sign ignored), opacity sigmoid, color 0~1 — max over component differences)
    n_identical_id Gaussians in both whose stored values (xyz, gs_scale, gs_quat, gs_opacity, rgb) are bit-identical
    frac_identical = n_identical_id / |before|,   frac_touched = (n_removed_id + n_modified_id) / |before|
    """
    nb = len(before)
    order = torch.argsort(before.uid)
    sb = before.uid[order]
    pos = torch.searchsorted(sb, after.uid).clamp(max=max(nb - 1, 0))
    existed = (sb[pos] == after.uid) if nb else torch.zeros(len(after), dtype=torch.bool, device=after.device)
    ia, ib = torch.nonzero(existed, as_tuple=False)[:, 0], order[pos][existed]
    same = torch.ones(ia.shape[0], dtype=torch.bool, device=after.device)
    for k in ("xyz", "gs_scale", "gs_quat", "gs_opacity", "rgb"):
        eq = after.data[k][ia] == before.data[k][ib]
        same &= eq.reshape(eq.shape[0], -1).all(-1)
    qa, qb = F.normalize(after.gs_quat[ia], dim=-1), F.normalize(before.gs_quat[ib], dim=-1)
    dq = torch.minimum((qa - qb).abs().amax(-1), (qa + qb).abs().amax(-1))
    mod = ((after.xyz[ia] - before.xyz[ib]).norm(dim=-1) > pos_eps) | ((after.gs_scale[ia] - before.gs_scale[ib]).abs().amax(-1) > attr_tol) | (dq > attr_tol) \
        | ((torch.sigmoid(after.gs_opacity[ia]) - torch.sigmoid(before.gs_opacity[ib])).abs() > attr_tol) | ((after.rgb[ia] - before.rgb[ib]).abs().amax(-1) > attr_tol)
    n_removed = nb - int(existed.sum())
    return {"n_removed_id": n_removed, "n_added_id": int((~existed).sum()), "n_modified_id": int(mod.sum()), "n_identical_id": int(same.sum()),
            "frac_identical": float(same.sum()) / max(nb, 1), "frac_touched": (n_removed + int(mod.sum())) / max(nb, 1)}


def run_gs_method(cfg, scene_train: SceneData, sample, method: str, train_frames: list[dict], device, log=None) -> tuple[PointMemory, dict]:
    """Run one 3DGS update method. Returns: (final Gaussian memory, run info)."""
    g = cfg.gaussian
    t0 = time.perf_counter()
    if method == "corrupted":
        return sample.memory.clone(), {"update_time_s": 0.0, "opt_time_s": 0.0, "peak_vram_mb": 0.0, "n_trainable": 0}
    # Photometric evidence gate (SceneMend only, gaussian.photo_gate): render the pre-update memory from training views to collect change evidence.
    photo = photometric_gate(cfg, sample.memory, train_frames) if method == "scenemend" else None
    t_photo = time.perf_counter() - t0
    final, info = run_stream(cfg, scene_train, sample, SceneUpdater(cfg, _STRUCT[method], photo=photo), device)
    n_new = init_gaussians(final, cfg)
    cap_gaussians(final, g.max_gaussians)
    if method == "full":
        opt = optimize_gaussians(final, train_frames, cfg, g.repair_iters, log=log)
        n_pruned = prune_gaussians(final, 0.05)
    else:
        if method == "scenemend":
            trainable, preserve, _, suspect = repair_masks(cfg, sample.memory, final, photo)
        else:
            trainable, preserve, _ = local_masks(cfg, sample.memory, final)
            suspect = torch.zeros_like(trainable)
        opt = optimize_gaussians(final, train_frames, cfg, g.repair_iters, trainable,
                                 preserve if method == "scenemend" else None, g.lambda_pres if method == "scenemend" else 0.0, log=log)
        n_pruned = 0
        if suspect.any():
            drop = suspect & (torch.sigmoid(final.gs_opacity) < 0.05)
            n_pruned = int(drop.sum())
            final.keep_(~drop)
    out = {"update_time_s": info["update_time_s"] + t_photo, "opt_time_s": opt["time_s"], "total_time_s": time.perf_counter() - t0,
           "peak_vram_mb": max(info["peak_vram_mb"], opt["peak_vram_mb"]), "n_trainable": opt["n_trainable"],
           "n_inserted_init": n_new, "n_pruned": n_pruned, "n_gaussians": len(final), **touched_by_id(sample.memory, final)}
    if photo is not None:
        out.update(photo_strong=photo.stats["n_strong"], photo_region=photo.stats["n_region"],
                   n_gate_blocked=info.get("n_gate_blocked", 0), n_gate_insert_blocked=info.get("n_gate_insert_blocked", 0))
    return final, out


@torch.no_grad()
def evaluate_gs(cfg, scene: SceneData, sample, mem: PointMemory, test_frames: list, device, original: PointMemory | None = None) -> dict:
    """Novel-view rendering metrics (PSNR/SSIM/LPIPS/Depth L1) + geometry/recovery metrics + Gaussian attribute preservation error."""
    acc: dict[str, list[float]] = {}
    t_render = 0.0
    for f in test_frames:
        fd = f.to_torch(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rgb, depth, alpha = render_gaussians(mem, fd["K"], fd["T_wc"], fd["rgb"].shape[:2])
        torch.cuda.synchronize()
        t_render += time.perf_counter() - t0
        for k, v in image_metrics(rgb, fd["rgb"], fd["depth"] > 0, depth, fd["depth"], alpha).items():
            acc.setdefault(k, []).append(v)
    out = {k: float(np.nanmean(v)) for k, v in acc.items()}
    out["render_ms"] = 1000 * t_render / max(len(test_frames), 1)
    if sample is not None:
        out.update(evaluate_sample(cfg, scene, sample, mem))
        # Attribute change of fine Gaussians (appearance preservation): color, opacity, scale
        cor = sample.memory
        order = torch.argsort(mem.uid)
        pos = torch.searchsorted(mem.uid[order], cor.uid).clamp(max=max(len(mem) - 1, 0))
        ok = (mem.uid[order][pos] == cor.uid) & ~cor.gt_error if len(mem) else torch.zeros(len(cor), dtype=torch.bool, device=device)
        j = order[pos][ok]
        if j.numel():
            out["PE_color"] = float((mem.rgb[j] - cor.rgb[ok]).abs().mean())
            out["PE_opacity"] = float((torch.sigmoid(mem.gs_opacity[j]) - torch.sigmoid(cor.gs_opacity[ok])).abs().mean())
            out["PE_scale"] = float((mem.gs_scale[j] - cor.gs_scale[ok]).abs().mean())
    return out
