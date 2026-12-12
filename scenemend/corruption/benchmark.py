"""Controlled Scene-Corruption Benchmark: scene setup, corruption sample generation, stream execution, evaluation.

Protocol
--------
1. Fuse the mapping frames with GT depth/pose to build the clean memory M*.
2. Apply a corruption op to get M_c = C(M*) and the GT masks (7 types × 3 severities × seeds).
3. Feed the revisit frame stream in order; each method updates the memory.
4. Compare against the reference geometry G_ref (fusion of all mapping + revisit frames) to compute geometry/recovery/preservation metrics.

Train/eval split: by scene (7-Scenes: train = chess/fire/heads/office,
test = pumpkin/redkitchen/stairs). Seeds are also kept disjoint across splits.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..datasets import DATASETS, build_sequence
from ..evaluation.metrics import ConfusionMeter, geometry_metrics, region_mask, repair_metrics
from ..models.diagnosis.diagnose import gt_states
from ..models.memory.point_memory import PointMemory, fuse_frames
from ..models.memory.update import SceneUpdater, finalize_memory
from ..models.repair.policy import gt_actions
from ..utils.config import REPO_ROOT
from ..constants import ACTION_NAMES, REPLACE
from .ops import CorruptionSample, apply_occluder, corrupt, make_views, visibility_counts


@dataclass
class SceneSpec:
    dataset: str
    map_seq: str
    rev_seq: str
    map_idx: list[int]
    rev_idx: list[int]
    name: str = ""
    seq_kwargs: dict = field(default_factory=dict)

    def key(self) -> str:
        blob = repr((self.dataset, self.map_seq, self.rev_seq, self.map_idx, self.rev_idx, sorted(self.seq_kwargs.items())))
        return hashlib.md5(blob.encode()).hexdigest()[:10]


@dataclass
class SceneData:
    spec: SceneSpec
    clean: PointMemory
    ref: PointMemory
    revisit: list
    views: list


SEVEN_SCENES_SPLIT = {
    "train": ["chess", "fire", "heads", "office"],
    "test": ["pumpkin", "redkitchen", "stairs"],
}


def seven_scenes_specs(root: str, scenes: list[str], n_map: int = 100, n_rev: int = 40) -> list[SceneSpec]:
    """7-Scenes: map with the first sequence, revisit with the second (an independent trajectory in the same world frame)."""
    all_seqs = DATASETS["7scenes"].list_sequences(root)
    specs = []
    for sc in scenes:
        seqs = [s for s in all_seqs if s.startswith(sc + "/")]
        if len(seqs) < 2:
            continue
        n0 = len(build_sequence("7scenes", seqs[0], root))
        n1 = len(build_sequence("7scenes", seqs[1], root))
        specs.append(
            SceneSpec(
                "7scenes", seqs[0], seqs[1],
                np.linspace(0, n0 - 1, n_map).astype(int).tolist(),
                np.linspace(0, n1 - 1, n_rev).astype(int).tolist(),
                name=f"7scenes_{sc}",
            )
        )
    return specs


def single_sequence_spec(dataset: str, seq: str, root: str, n_map: int = 100, n_rev: int = 40, name: str = "",
                         start: int = 0, stop: int | None = None, **kw) -> SceneSpec:
    """Single-sequence dataset: map with uniformly sampled frames, revisit with the frames in between.

    start/stop restrict the sequence to a sub-range (for long sequences with large pose drift).
    """
    n = len(build_sequence(dataset, seq, root, **kw))
    stop = n if stop is None else min(stop, n)
    m = np.linspace(start, stop - 1, n_map).astype(int)
    half = max(1, (m[1] - m[0]) // 2) if len(m) > 1 else 0
    r = np.clip(np.linspace(start, stop - 1, n_rev).astype(int) + half, start, stop - 1)
    return SceneSpec(dataset, seq, seq, m.tolist(), sorted(set(r.tolist())), name=name or f"{dataset}_{seq.replace('/', '_')}", seq_kwargs=kw)


def make_spec(cfg, dataset: str, scene: str, n_map: int = 60, n_rev: int = 30, **kw) -> SceneSpec:
    """Default scene setup per dataset. 7-Scenes pairs two sequences by scene name (chess); others split a single sequence."""
    if dataset == "7scenes" and "/" not in scene:
        specs = seven_scenes_specs(cfg.data_root, [scene], n_map, n_rev)
        if not specs:
            raise FileNotFoundError(f"7-Scenes scene {scene} needs at least 2 sequences")
        return specs[0]
    return single_sequence_spec(dataset, scene, cfg.data_root, n_map, n_rev, **kw)


def load_scene(cfg, spec: SceneSpec, device, cache: bool = True, progress: bool = False) -> SceneData:
    kw = dict(image_scale=cfg.data.image_scale, max_depth=cfg.data.max_depth, **spec.seq_kwargs)
    seq_m = build_sequence(spec.dataset, spec.map_seq, cfg.data_root, **kw)
    seq_r = seq_m if spec.rev_seq == spec.map_seq else build_sequence(spec.dataset, spec.rev_seq, cfg.data_root, **kw)
    revisit = [f for f in (seq_r[i] for i in spec.rev_idx) if np.isfinite(f.T_wc).all()]
    cdir = REPO_ROOT / cfg.output_root / "cache" / "scenes"
    tag = f"{spec.name}_{spec.key()}_v{cfg.memory.voxel_size}_s{cfg.memory.stride}_i{cfg.data.image_scale}"
    p_clean, p_ref = cdir / f"{tag}_clean.pt", cdir / f"{tag}_ref.pt"
    if cache and p_clean.exists() and p_ref.exists():
        clean, ref = PointMemory.load(p_clean, device), PointMemory.load(p_ref, device)
    else:
        mapping = [seq_m[i] for i in spec.map_idx]
        clean = fuse_frames(mapping, cfg, device, progress=progress)
        ref = fuse_frames(mapping + revisit, cfg, device, progress=progress)
        if cache:
            clean.save(p_clean)
            ref.save(p_ref)
    return SceneData(spec, clean, ref, revisit, make_views(revisit, device))


def make_sample(cfg, scene: SceneData, ctype: str, severity: int, seed: int) -> CorruptionSample:
    s = corrupt(scene.clean, ctype, severity, seed, cfg, scene.views)
    s.meta.update(scene=scene.spec.name, dataset=scene.spec.dataset)
    return s


def save_sample(sample: CorruptionSample, out_dir: Path) -> None:
    """Save benchmark artifacts: original/corrupted geometry (PLY), GT masks and expected actions (npz), metadata (json)."""
    from ..utils.io import save_json

    out_dir.mkdir(parents=True, exist_ok=True)
    sample.clean.save_ply(out_dir / "original.ply")
    sample.memory.save_ply(out_dir / "corrupted.ply")
    m = sample.memory
    np.savez_compressed(
        out_dir / "gt.npz",
        uid=m.uid.cpu().numpy(),
        gt_error_mask=m.gt_error.cpu().numpy(),
        gt_valid_mask=(~m.gt_error).cpu().numpy(),
        expected_action=m.gt_action.cpu().numpy(),
        corruption_type=m.gt_type.cpu().numpy(),
        original_xyz=m.gt_xyz.cpu().numpy(),
        missing_xyz=sample.missing_xyz.cpu().numpy(),
    )
    meta = dict(sample.meta, action_names=ACTION_NAMES)
    if sample.occluder:
        meta["occluder"] = {k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in sample.occluder.items()}
    save_json(meta, out_dir / "meta.json")


def stream_frames(scene: SceneData, sample: CorruptionSample, device):
    """Yield revisit frames as (t, tensor dict). The occluder is composited during the occlusion interval."""
    occ = sample.occluder
    for t, fr in enumerate(scene.revisit):
        fd = fr.to_torch(device)
        if occ is not None and occ["t_start"] <= t < occ["t_end"]:
            fd = apply_occluder(fd, occ)
        yield t, fd


def run_stream(cfg, scene: SceneData, sample: CorruptionSample, updater: SceneUpdater, device,
               state_meter: ConfusionMeter | None = None, action_meter: ConfusionMeter | None = None, callback=None):
    """Feed the revisit stream into the corrupted memory and update it. Returns (final memory, run info)."""
    mem = sample.memory.clone()
    occ = sample.occluder
    vs = cfg.memory.voxel_size
    need_gt = state_meter is not None or action_meter is not None or callback is not None

    def hook(mem_, obs, ev, diag, plan, t):
        s_mem, s_obs = gt_states(ev, mem_, cfg)
        if state_meter is not None:
            # Score only in-view memory points and observation points (out-of-view is UNCERTAIN by definition, so it has no discriminative value).
            iv = ev.in_view
            state_meter.update(s_mem[iv], diag.state_mem[iv])
            state_meter.update(s_obs, diag.state_obs)
        if action_meter is not None:
            a_mem, a_obs = gt_actions(ev, mem_, s_mem, s_obs)
            iv = ev.in_view
            action_meter.update(a_mem[iv], plan.action_mem[iv])
            action_meter.update(a_obs, plan.action_obs)
        if callback is not None:
            callback(t, mem_, obs, ev, diag, plan, s_mem, s_obs)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t_update = 0.0
    totals: dict[str, int] = {}
    for t, fd in stream_frames(scene, sample, device):
        t0 = time.perf_counter()
        out = updater.step(mem, fd, float(t + 1), hook=hook if need_gt else None)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_update += time.perf_counter() - t0
        for k, v in out.stats.items():
            if k.startswith("n_") and k != "n_points":
                totals[k] = totals.get(k, 0) + v
        if occ is not None and t >= occ["t_start"] and len(mem):
            # Points inserted on the occluder surface are geometry that must be removed once the occlusion ends (GT: REPLACE).
            shell = ((mem.xyz - occ["center"]).norm(dim=-1) - occ["radius"]).abs() < 2.5 * vs
            mem.gt_error |= shell
            mem.gt_action[shell] = REPLACE
    info = {
        "update_time_s": t_update,
        "time_per_frame_ms": 1000 * t_update / max(len(scene.revisit), 1),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0.0,
        "n_frames": len(scene.revisit),
        **totals,
    }
    return finalize_memory(mem), info


@torch.no_grad()
def evaluate_sample(cfg, scene: SceneData, sample: CorruptionSample, final_mem: PointMemory) -> dict:
    """Geometry (Chamfer/F-score, full scene and corrupted regions) + recovery (RSR/URR/PE) metrics."""
    ref = scene.ref.xyz
    out = geometry_metrics(final_mem.xyz, ref, cfg.eval.fscore_thresholds)
    regions = sample.meta.get("regions", [])
    if regions:
        mp = region_mask(final_mem.xyz, regions)
        mr = region_mask(ref, regions)
        loc = geometry_metrics(final_mem.xyz[torch.from_numpy(mp).to(final_mem.xyz.device)], ref[torch.from_numpy(mr).to(ref.device)], cfg.eval.fscore_thresholds)
        out.update({f"region_{k}": v for k, v in loc.items() if not k.startswith("n_")})
    cor = sample.memory
    seen, free, _ = visibility_counts(cor.xyz, scene.views)
    err_obs = (seen + free) >= 1
    if sample.missing_xyz.shape[0]:
        m_seen, _, _ = visibility_counts(sample.missing_xyz, scene.views)
        miss_obs = m_seen >= 1
    else:
        miss_obs = torch.zeros(0, dtype=torch.bool)
    out.update(repair_metrics(sample, final_mem, ref, cfg, err_obs, miss_obs))
    return out


def sample_grid(cfg, types=None, severities=None, seeds=(0,)):
    types = types or cfg.corruption.types
    severities = severities or cfg.corruption.severities
    for ct in types:
        for sv in severities:
            for sd in seeds:
                yield ct, int(sv), int(sd)


def sample_seed(scene_name: str, ctype: str, severity: int, seed: int, split: str) -> int:
    """Unique random seed per (scene, type, severity, seed, split). Train/eval samples never overlap."""
    blob = f"{split}|{scene_name}|{ctype}|{severity}|{seed}"
    return int(hashlib.md5(blob.encode()).hexdigest()[:8], 16)
