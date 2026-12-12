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
from scenemend.models.diagnosis.observer_factorization import factorize
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.utils.io import save_csv

# name: (kind, translation m, rotation deg, fraction of corrupted frames)
OBS = {"clean": None, "depth_off_12cm": ("depth", 0.12, 0.0, 0.5), "pose_12cm_2deg": ("pose", 0.12, 2.0, 0.5),
       "pose_all_6cm_1deg": ("pose", 0.06, 1.0, 1.0), "pose_20cm_4deg": ("pose", 0.20, 4.0, 0.5)}


def _rot(axis, deg):
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def perturb(frames, spec, rng):
    """Returns: (list of corrupted frames, corruption flag array). Original frames are left untouched."""
    bad = np.zeros(len(frames), dtype=bool)
    if spec is None:
        return list(frames), bad
    kind, tr, rot, frac = spec
    bad[rng.permutation(len(frames))[: int(round(len(frames) * frac))]] = True
    out = list(frames)
    for i in np.nonzero(bad)[0]:
        f = frames[i]
        if kind == "depth":
            out[i] = dataclasses.replace(f, depth=np.where(f.depth > 0, f.depth + tr, 0).astype(np.float32))
        else:
            v, ax = rng.normal(size=3), rng.normal(size=3)
            D = np.eye(4)
            D[:3, :3] = _rot(ax / np.linalg.norm(ax), rot)
            D[:3, 3] = v / np.linalg.norm(v) * tr
            out[i] = dataclasses.replace(f, T_wc=(f.T_wc.astype(np.float64) @ D).astype(np.float32))
    return out, bad


def pose_error(frames, truth, bad):
    """Mean pose error of corrupted frames (translation cm, rotation deg)."""
    if not bad.any():
        return float("nan"), float("nan")
    tr, ro = [], []
    for i in np.nonzero(bad)[0]:
        d = np.linalg.inv(truth[i].T_wc.astype(np.float64)) @ frames[i].T_wc.astype(np.float64)
        tr.append(np.linalg.norm(d[:3, 3]) * 100)
        ro.append(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))))
    return float(np.mean(tr)), float(np.mean(ro))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--scenes", default="pumpkin,redkitchen,stairs")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--mem", default="none,drift,stale,incorrect_depth,drift_wide")
    p.add_argument("--obs", default=",".join(OBS))
    p.add_argument("--out", default="outputs/observer_factorization_20261120")
    args = p.parse_args()
    cfg = load_config(None, [])
    cfg_wide = load_config(None, ["corruption.region_radius=[1.0,1.0,1.0]", "corruption.num_regions=[1,1,1]"])
    cfg_relaxed = load_config(None, ["update.register_max_shift=0.25", "update.register_max_rot_deg=6.0"])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()

    def run(tag, scene_like, sample, updater, base, extra=None):
        final, info = run_stream(cfg, scene_like, sample, updater, dev)
        r = evaluate_sample(cfg, base["_scene"], sample, final)
        rows.append({**{k: v for k, v in base.items() if not k.startswith("_")}, "variant": tag, "label": tag, **r,
                     "time_per_frame_ms": info["time_per_frame_ms"], "peak_vram_mb": info["peak_vram_mb"], **(extra or {})})

    for sc in args.scenes.split(","):
        spec = make_spec(cfg, args.dataset, sc)
        scene = load_scene(cfg, spec, dev)
        for seed in [int(s) for s in args.seeds.split(",")]:
            seed_everything(seed)
            for mc in args.mem.split(","):
                if mc == "none":
                    sample = CorruptionSample(scene.clean.clone(), scene.clean, torch.zeros(0, 3, device=dev), {"type": "none", "regions": []})
                elif mc == "drift_wide":
                    sample = make_sample(cfg_wide, scene, "drift", 2, sample_seed(spec.name, "drift_wide", 2, seed, "test"))
                else:
                    sample = make_sample(cfg, scene, mc, 2, sample_seed(spec.name, mc, 2, seed, "test"))
                n_err = int(sample.memory.gt_error.sum())
                for oc in args.obs.split(","):
                    rng = np.random.default_rng(sample_seed(spec.name, oc, 0, seed, "obs"))
                    frames, bad = perturb(scene.revisit, OBS[oc], rng)
                    is_pose = OBS[oc] is not None and OBS[oc][0] == "pose"
                    e0 = pose_error(frames, scene.revisit, bad) if is_pose else (float("nan"), float("nan"))
                    base = {"_scene": scene, "scene": spec.name, "dataset": args.dataset, "seed": seed, "memory": mc, "observation": oc,
                            "n_error_points": n_err, "frac_error_points": n_err / max(len(sample.memory), 1), "pose_err_in_cm": e0[0], "pose_err_in_deg": e0[1]}
                    sl = dataclasses.replace(scene, revisit=frames)
                    run("scenemend", sl, sample, SceneUpdater(cfg, "scenemend", register=False), base)
                    run("register_relaxed", sl, sample, SceneUpdater(cfg_relaxed, "scenemend", register=True), base)
                    fts = [f.to_torch(dev) for f in frames]
                    for tag, kw, use_abstain in (("iter_align", dict(outer=0), False), ("factorized", dict(outer=2), True),
                                                 ("factorized_no_exclusion", dict(outer=2, exclude_scene_error=False), True)):
                        torch.cuda.synchronize()
                        tf = time.perf_counter()
                        res = factorize(sample.memory, fts, cfg, **kw)
                        torch.cuda.synchronize()
                        t_fac = (time.perf_counter() - tf) / max(len(frames), 1) * 1000
                        Dn = res["D"].cpu().numpy().astype(np.float64)
                        corr = [dataclasses.replace(f, T_wc=(Dn[i] @ f.T_wc.astype(np.float64)).astype(np.float32)) for i, f in enumerate(frames)]
                        keep = np.ones(len(frames), dtype=bool) if not use_abstain else ~res["abstain"].cpu().numpy()
                        e1 = pose_error(corr, scene.revisit, bad) if is_pose else (float("nan"), float("nan"))
                        used = [f for f, k in zip(corr, keep) if k]
                        extra = {"pose_err_out_cm": e1[0], "pose_err_out_deg": e1[1], "abstain_frac": float(1 - keep.mean()),
                                 "abstain_bad_frac": float((~keep & bad).sum() / max(bad.sum(), 1)), "abstain_good_frac": float((~keep & ~bad).sum() / max((~bad).sum(), 1)),
                                 "scene_error_set_frac": float(res["W"].float().mean()), "factorize_ms_per_frame": t_fac,
                                 "W_precision": float((res["W"] & sample.memory.gt_error).sum() / max(int(res["W"].sum()), 1)),
                                 "W_recall": float((res["W"] & sample.memory.gt_error).sum() / max(n_err, 1)) if n_err else float("nan")}
                        if used:
                            run(tag, dataclasses.replace(scene, revisit=used), sample, SceneUpdater(cfg, "scenemend", register=False), base, extra)
                    if oc != "clean":
                        run("oracle_clean_obs", scene, sample, SceneUpdater(cfg, "scenemend", register=False), base)
                    last = {r["variant"]: r for r in rows[-6:]}
                    print(f"{sc:11s} s{seed} {mc:15s} {oc:18s} " + " | ".join(f"{k[:10]} U {v['URR']:.3f} R {v['RSR']:.2f}" for k, v in last.items()
                                                                               if k in ("scenemend", "register_relaxed", "iter_align", "factorized")), flush=True)
                save_csv(rows, out / "runs.csv")
    keys = ["RSR", "URR", "PE", "fscore@0.05", "chamfer", "pose_err_in_cm", "pose_err_out_cm", "pose_err_out_deg", "abstain_frac", "abstain_bad_frac",
            "abstain_good_frac", "W_precision", "W_recall", "factorize_ms_per_frame", "time_per_frame_ms", "frac_error_points"]
    save_csv(summarize(rows, ("observation", "variant"), keys), out / "summary.csv")
    save_csv(summarize(rows, ("memory", "observation", "variant"), keys), out / "summary_by_memory.csv")
    json.dump({"args": vars(args), "elapsed_s": time.time() - t0, "obs": OBS, "factorize": {"outer": 2, "rounds": 3, "min_anchor": 500, "min_anchor_frac": 0.25, "min_inlier": 0.5}},
              open(out / "config.json", "w"), indent=2)
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
