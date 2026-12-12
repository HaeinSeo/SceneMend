"""Training data collection: run the corruption benchmark stream and gather per-frame (evidence features, GT state/action).

Ground-truth label definitions
------------------------------
* State label     : ``models.diagnosis.diagnose.gt_states``  (defined by corruption mask + observability)
* Action label    : ``models.repair.policy.gt_actions``      (expected action determined by the corruption type)
* Correction label: (z_gt − z_m) / τ_r for REFINE points,  z_gt = current camera depth of the pre-corruption position (gt_xyz)

The memory trajectory is advanced by the rule-based SceneMend updater (teacher trajectory). With hundreds of thousands of
elements per frame, not everything is stored: ``max_elems`` are sampled per frame, with rare classes (STALE/NEW) kept preferentially.
Train/eval split is by scene (benchmark.SEVEN_SCENES_SPLIT), and seeds also differ per split.
"""
from __future__ import annotations

from pathlib import Path

import torch

from ..constants import NEW, REFINE, STALE
from ..corruption.benchmark import load_scene, make_sample, run_stream, sample_grid, sample_seed
from ..geometry.camera import project
from ..models.memory.update import SceneUpdater
from ..models.repair.policy import gt_actions


def _subsample(n_total: int, rare: torch.Tensor, k: int) -> torch.Tensor:
    """Indices that take rare-class elements first (up to k/2) and fill the rest at random."""
    dev = rare.device
    ridx = torch.nonzero(rare, as_tuple=False)[:, 0]
    if ridx.numel() > k // 2:
        ridx = ridx[torch.randperm(ridx.numel(), device=dev)[: k // 2]]
    rest = torch.nonzero(~rare, as_tuple=False)[:, 0]
    rest = rest[torch.randperm(rest.numel(), device=dev)[: max(k - ridx.numel(), 0)]]
    return torch.cat([ridx, rest])


@torch.no_grad()
def collect_scene(cfg, spec, device, split: str, seeds=(0,), every: int = 3, max_elems: int = 24000, types=None, severities=None) -> list[dict]:
    """Collect training frames from all corruption samples of one scene. Returns: list of frame dicts (CPU tensors)."""
    scene = load_scene(cfg, spec, device)
    frames: list[dict] = []
    for ct, sv, sd in sample_grid(cfg, types, severities, seeds):
        sample = make_sample(cfg, scene, ct, sv, sample_seed(spec.name, ct, sv, sd, split))

        def callback(t, mem, obs, ev, diag, plan, s_mem, s_obs):
            if int(t) % every:
                return
            a_mem, a_obs = gt_actions(ev, mem, s_mem, s_obs)
            idx = torch.nonzero(ev.in_view, as_tuple=False)[:, 0]
            _, _, z_gt = project(mem.gt_xyz[idx], obs["T_cw"], obs["K"])
            delta = ((z_gt - ev.z_m[idx]) / ev.tau_r[idx]).clamp(-1, 1)
            feat = torch.cat([ev.feat_mem[idx], ev.feat_obs], 0)
            xyz = torch.cat([mem.xyz[idx], ev.obs_pts["xyz"]], 0)
            state = torch.cat([s_mem[idx], s_obs], 0)
            action = torch.cat([a_mem[idx], a_obs], 0)
            dl = torch.cat([delta, torch.zeros_like(s_obs, dtype=torch.float32)], 0)
            sel = _subsample(state.shape[0], (state == STALE) | (state == NEW), max_elems)
            frames.append({
                "feat": feat[sel].half().cpu(), "xyz": xyz[sel].cpu(), "state": state[sel].to(torch.uint8).cpu(),
                "action": action[sel].to(torch.uint8).cpu(), "delta": dl[sel].half().cpu(),
                "refine": (action[sel] == REFINE).cpu(), "T_cw": obs["T_cw"].cpu(),
                "t_norm": float(t) / max(len(scene.revisit), 1), "has_error": bool((state == STALE).any()),
            })

        run_stream(cfg, scene, sample, SceneUpdater(cfg, "scenemend"), device, callback=callback)
    return frames


def build_dataset(cfg, specs, device, split: str, cache_dir: Path, seeds=(0,), **kw) -> list[dict]:
    """Build the full list of training frames, using a per-scene cache (.pt)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict] = []
    for spec in specs:
        tag = f"{split}_{spec.name}_{spec.key()}_v{cfg.memory.voxel_size}_seeds{'-'.join(map(str, seeds))}.pt"
        path = cache_dir / tag
        if path.exists():
            fr = torch.load(path, weights_only=False)
        else:
            fr = collect_scene(cfg, spec, device, split, seeds, **kw)
            torch.save(fr, path)
        print(f"  [{split}] {spec.name}: {len(fr)} frames")
        out += fr
    return out
