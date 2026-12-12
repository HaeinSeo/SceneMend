from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.corruption.ops import CorruptionSample
from scenemend.evaluation.experiments import summarize
from scenemend.evaluation.metrics import ConfusionMeter
from scenemend.models.diagnosis.observer_factorization import factorize
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.utils.io import save_csv

exp41 = import_module("41_observer_scene_factorization")
OBS = ["clean", "pose_12cm_2deg", "pose_20cm_4deg"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nrgbd")
    p.add_argument("--scenes", default="breakfast_room,green_room")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--mem", default="none,drift,stale,incorrect_depth")
    p.add_argument("--out", default="outputs/pose_uncertainty_20261121")
    args = p.parse_args()
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()

    def run(tag, scene_like, sample, base, scene, unc=None):
        up = SceneUpdater(cfg, "scenemend", register=False)
        if unc is not None:
            up.pose_uncertainty = unc
        meter = ConfusionMeter()
        final, info = run_stream(cfg, scene_like, sample, up, dev, state_meter=meter)
        r = evaluate_sample(cfg, scene, sample, final)
        m = meter.mat.astype(np.float64)
        rows.append({**base, "variant": tag, "label": tag, **r, "state_macro_f1": meter.summary()["macro_f1"],
                     "false_stale": m[0, 3] / max(m[0].sum(), 1), "uncertain_rate": m[:, 2].sum() / max(m.sum(), 1),
                     "time_per_frame_ms": info["time_per_frame_ms"]})

    for sc in args.scenes.split(","):
        spec = make_spec(cfg, args.dataset, sc)
        scene = load_scene(cfg, spec, dev)
        for seed in [int(s) for s in args.seeds.split(",")]:
            seed_everything(seed)
            for mc in args.mem.split(","):
                if mc == "none":
                    sample = CorruptionSample(scene.clean.clone(), scene.clean, torch.zeros(0, 3, device=dev), {"type": "none", "regions": []})
                else:
                    sample = make_sample(cfg, scene, mc, 2, sample_seed(spec.name, mc, 2, seed, "test"))
                for oc in OBS:
                    rng = np.random.default_rng(sample_seed(spec.name, oc, 0, seed, "obs"))
                    frames, bad = exp41.perturb(scene.revisit, exp41.OBS[oc], rng)
                    base = {"scene": spec.name, "dataset": args.dataset, "seed": seed, "memory": mc, "observation": oc}
                    res = factorize(sample.memory, [f.to_torch(dev) for f in frames], cfg, outer=2)
                    Dn = res["D"].cpu().numpy().astype(np.float64)
                    keep = ~res["abstain"].cpu().numpy()
                    corr = [dataclasses.replace(f, T_wc=(Dn[i] @ f.T_wc.astype(np.float64)).astype(np.float32)) for i, f in enumerate(frames) if keep[i]]
                    # Correction D moves observation points in world coordinates, so the covariance reference center stays the centroid (world coords) of the points used for estimation.
                    unc = [(res["pose_cov"][i], res["pose_center"][i]) for i in range(len(frames)) if keep[i]]
                    fixed = dataclasses.replace(scene, revisit=corr)
                    run("scenemend", dataclasses.replace(scene, revisit=frames), sample, base, scene)
                    run("scenemend+obs", fixed, sample, base, scene)
                    run("scenemend+obs+unc", fixed, sample, base, scene, unc)
                    run("oracle_clean_obs", scene, sample, base, scene)
                    last = {r["variant"]: r for r in rows[-4:]}
                    print(f"{sc:11s} s{seed} {mc:15s} {oc:15s} " + " | ".join(f"{k[10:] or 'base'} U {v['URR']:.3f} R {v['RSR']:.2f}" for k, v in last.items()), flush=True)
                save_csv(rows, out / "runs.csv")
    keys = ["RSR", "URR", "PE", "fscore@0.05", "chamfer", "state_macro_f1", "false_stale", "uncertain_rate", "time_per_frame_ms"]
    save_csv(summarize(rows, ("observation", "variant"), keys), out / "summary.csv")
    save_csv(summarize(rows, ("memory", "observation", "variant"), keys), out / "summary_by_memory.csv")
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
