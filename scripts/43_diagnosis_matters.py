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
BASE = ["fusion", "threshold", "diagnosis", "scenemend"]
OBS = ["clean", "pose_12cm_2deg", "pose_all_6cm_1deg"]
VALID, STALE = 0, 3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nrgbd")
    p.add_argument("--scenes", default="breakfast_room,green_room")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--mem", default="none,drift,stale,incorrect_depth,missing,spurious")
    p.add_argument("--out", default="outputs/diagnosis_matters_20261121")
    args = p.parse_args()
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()

    def run(tag, method, scene_like, sample, base, scene):
        meter = ConfusionMeter()
        diag = method in ("threshold", "diagnosis", "gated", "scenemend")
        final, info = run_stream(cfg, scene_like, sample, SceneUpdater(cfg, method, register=False), dev, state_meter=meter if diag else None)
        r = evaluate_sample(cfg, scene, sample, final)
        extra = {}
        if diag and meter.mat.sum() > 0:
            m = meter.mat.astype(np.float64)
            extra = {"state_macro_f1": meter.summary()["macro_f1"], "false_stale": m[VALID, STALE] / max(m[VALID].sum(), 1),
                     "stale_recall": m[STALE, STALE] / m[STALE].sum() if m[STALE].sum() > 0 else float("nan")}
        rows.append({**base, "variant": tag, "label": tag, **r, **extra, "time_per_frame_ms": info["time_per_frame_ms"]})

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
                    raw = dataclasses.replace(scene, revisit=frames)
                    res = factorize(sample.memory, [f.to_torch(dev) for f in frames], cfg, outer=2)
                    Dn = res["D"].cpu().numpy().astype(np.float64)
                    keep = ~res["abstain"].cpu().numpy()
                    corr = [dataclasses.replace(f, T_wc=(Dn[i] @ f.T_wc.astype(np.float64)).astype(np.float32)) for i, f in enumerate(frames) if keep[i]]
                    fixed = dataclasses.replace(scene, revisit=corr)
                    run("no_update", "no_update", raw, sample, base, scene)
                    run("full_update", "full_update", raw, sample, base, scene)
                    for m in BASE:
                        run(m, m, raw, sample, base, scene)
                        run(m + "+obs", m, fixed, sample, base, scene)
                    last = {r["variant"]: r for r in rows[-10:]}
                    print(f"{sc:11s} s{seed} {mc:15s} {oc:18s} " + " | ".join(f"{k[:13]} U {last[k]['URR']:.3f} R {last[k]['RSR']:.2f}"
                                                                               for k in ("fusion+obs", "threshold+obs", "diagnosis+obs", "scenemend", "scenemend+obs")), flush=True)
                save_csv(rows, out / "runs.csv")
    keys = ["RSR", "URR", "PE", "fscore@0.05", "region_fscore@0.05", "chamfer", "state_macro_f1", "false_stale", "stale_recall", "time_per_frame_ms"]
    save_csv(summarize(rows, ("observation", "variant"), keys), out / "summary.csv")
    save_csv(summarize(rows, ("memory", "observation", "variant"), keys), out / "summary_by_memory.csv")
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
