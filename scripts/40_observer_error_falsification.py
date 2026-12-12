from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.corruption.ops import CorruptionSample
from scenemend.evaluation.experiments import summarize
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.utils.io import save_csv

OBS = {
    "clean": None,
    "depth_off_6cm": ("depth", 0.06), "depth_off_12cm": ("depth", 0.12),
    "pose_6cm_1deg": ("pose", 0.06, 1.0), "pose_12cm_2deg": ("pose", 0.12, 2.0),
    "noise_3cm": ("noise", 0.03),
}


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def perturb_frames(frames: list, spec, rng: np.random.Generator) -> tuple[list, int]:
    """Apply observation corruption to a random half of the re-observation frames (original frames are left untouched)."""
    if spec is None:
        return frames, 0
    pick = rng.permutation(len(frames))[: len(frames) // 2]
    out = list(frames)
    for i in pick:
        f = frames[i]
        if spec[0] == "depth":
            d = np.where(f.depth > 0, f.depth + spec[1], 0).astype(np.float32)
            out[i] = dataclasses.replace(f, depth=d)
        elif spec[0] == "noise":
            d = np.where(f.depth > 0, f.depth + rng.normal(0, spec[1], f.depth.shape), 0).astype(np.float32)
            out[i] = dataclasses.replace(f, depth=np.clip(d, 0, None))
        else:
            v = rng.normal(size=3)
            ax = rng.normal(size=3)
            D = np.eye(4, dtype=np.float32)
            D[:3, :3] = _rot(ax / np.linalg.norm(ax), spec[2])
            D[:3, 3] = v / np.linalg.norm(v) * spec[1]
            out[i] = dataclasses.replace(f, T_wc=(f.T_wc.astype(np.float64) @ D).astype(np.float32))
    return out, len(pick)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", default="pumpkin,redkitchen,stairs")
    p.add_argument("--seeds", default="0")
    p.add_argument("--mem", default="none,drift,stale,incorrect_depth")
    p.add_argument("--obs", default=",".join(OBS))
    p.add_argument("--out", default="outputs/observer_falsification_20261120")
    args = p.parse_args()
    cfg = load_config(None, [])
    cfg_relaxed = load_config(None, ["update.register_max_shift=0.25", "update.register_max_rot_deg=6.0"])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    methods = {
        "fusion": lambda: SceneUpdater(cfg, "fusion"),
        "scenemend": lambda: SceneUpdater(cfg, "scenemend", register=False),
        "scenemend+register": lambda: SceneUpdater(cfg, "scenemend", register=True),
        "scenemend+register_relaxed": lambda: SceneUpdater(cfg_relaxed, "scenemend", register=True),
    }
    rows, t0 = [], time.time()
    for sc in args.scenes.split(","):
        spec = make_spec(cfg, "7scenes", sc)
        scene = load_scene(cfg, spec, dev)
        for seed in [int(s) for s in args.seeds.split(",")]:
            seed_everything(seed)
            for mc in args.mem.split(","):
                if mc == "none":
                    clean = scene.clean.clone()
                    sample = CorruptionSample(clean, scene.clean, torch.zeros(0, 3, device=dev), {"type": "none", "regions": []})
                else:
                    sample = make_sample(cfg, scene, mc, 2, sample_seed(spec.name, mc, 2, seed, "test"))
                for oc in args.obs.split(","):
                    rng = np.random.default_rng(sample_seed(spec.name, oc, 0, seed, "obs"))
                    frames, n_bad = perturb_frames(scene.revisit, OBS[oc], rng)
                    sc_obs = dataclasses.replace(scene, revisit=frames)
                    for name, make in methods.items():
                        final, info = run_stream(cfg, sc_obs, sample, make(), dev)
                        r = evaluate_sample(cfg, scene, sample, final)
                        rows.append({"scene": spec.name, "seed": seed, "memory": mc, "observation": oc, "variant": f"{name}", "label": name,
                                     "n_perturbed_frames": n_bad, **r, "time_per_frame_ms": info["time_per_frame_ms"], "peak_vram_mb": info["peak_vram_mb"]})
                    if oc != "clean":   # oracle: same corrupted memory with unperturbed observations
                        final, info = run_stream(cfg, scene, sample, methods["scenemend"](), dev)
                        r = evaluate_sample(cfg, scene, sample, final)
                        rows.append({"scene": spec.name, "seed": seed, "memory": mc, "observation": oc, "variant": "oracle_clean_obs", "label": "oracle",
                                     "n_perturbed_frames": 0, **r, "time_per_frame_ms": info["time_per_frame_ms"], "peak_vram_mb": info["peak_vram_mb"]})
                    last = {r["variant"]: r for r in rows[-5:]}
                    print(f"{sc:10s} s{seed} {mc:15s} {oc:15s} " + " | ".join(f"{k[:18]} URR {v['URR']:.3f} RSR {v['RSR']:.2f}" for k, v in last.items()
                                                                                 if k.startswith("scenemend")), flush=True)
                save_csv(rows, out / "runs.csv")   # intermediate save (results survive interruption)
    keys = ["RSR", "URR", "PE", "fscore@0.05", "chamfer"]
    save_csv(summarize(rows, ("observation", "variant"), keys), out / "summary.csv")
    save_csv(summarize(rows, ("memory", "observation", "variant"), keys), out / "summary_by_memory.csv")
    json.dump({"args": vars(args), "elapsed_s": time.time() - t0, "obs_conditions": {k: v for k, v in OBS.items()},
               "register_default": [cfg.update.register_max_shift, cfg.update.register_max_rot_deg], "register_relaxed": [0.25, 6.0]},
              open(out / "config.json", "w"), indent=2)
    print(f"[done] {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
