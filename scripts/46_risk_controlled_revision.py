from __future__ import annotations

import argparse
import dataclasses
import time

import numpy as np
import torch

from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.corruption.observation import compensate_observer, perturb_frames
from scenemend.corruption.ops import CorruptionSample
from scenemend.evaluation.experiments import summarize
from scenemend.evaluation.metrics import ConfusionMeter
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.repair.risk_gate import RiskGate
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.utils.io import save_csv

VALID, STALE = 0, 3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--scenes", default="pumpkin,redkitchen,stairs")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--mem", default="none,drift,stale,incorrect_depth,missing,spurious")
    p.add_argument("--obs", default="clean,pose_12cm_2deg,pose_20cm_4deg")
    p.add_argument("--alphas", default="0.1,0.03,0.01,0.003")
    p.add_argument("--thetas", default="0.75,1.5,3.0")
    p.add_argument("--families", default="rule,risk,oracle")
    p.add_argument("--null", default="")
    p.add_argument("--out", default="outputs/risk_controlled_20261121")
    args = p.parse_args()
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    null = REPO_ROOT / (args.null or f"outputs/checkpoints/risk_null_{args.dataset}.pt")
    out = REPO_ROOT / args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    alphas = [float(a) for a in args.alphas.split(",")]
    thetas = [float(a) for a in args.thetas.split(",")]
    fams = args.families.split(",")
    rows, t0 = [], time.time()

    def run(family, knob, scene_like, sample, base, scene, risk=None, unc=None, theta=None):
        up = SceneUpdater(cfg, "scenemend", register=False, risk=risk, evidence_threshold=theta)
        if unc is not None:
            up.pose_uncertainty = unc
        meter = ConfusionMeter()
        final, info = run_stream(cfg, scene_like, sample, up, dev, state_meter=meter)
        m = meter.mat.astype(np.float64)
        tag = f"{family}@{knob:g}"
        rows.append({**base, "family": family, "knob": knob, "variant": tag, "label": tag, **evaluate_sample(cfg, scene, sample, final),
                     "false_stale": m[VALID, STALE] / max(m[VALID].sum(), 1), "time_per_frame_ms": info["time_per_frame_ms"]})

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
                for oc in args.obs.split(","):
                    rng = np.random.default_rng(sample_seed(spec.name, oc, 0, seed, "obs"))
                    frames, _ = perturb_frames(scene.revisit, oc, rng)
                    fixed, unc = compensate_observer(sample.memory, frames, cfg, dev)
                    fx = dataclasses.replace(scene, revisit=fixed)
                    base = {"scene": spec.name, "dataset": args.dataset, "seed": seed, "memory": mc, "observation": oc}
                    n0 = len(rows)
                    if "rule" in fams:
                        for th in thetas:
                            run("rule", th, fx, sample, base, scene, theta=th)
                    for a in alphas:
                        if "risk" in fams:
                            run("risk", a, fx, sample, base, scene, risk=RiskGate.load(null, "plain", alpha=a))
                        if "risk+unc" in fams:
                            run("risk+unc", a, fx, sample, base, scene, risk=RiskGate.load(null, "unc", alpha=a), unc=unc)
                    if "oracle" in fams:
                        run("oracle", 1.5, scene, sample, base, scene, theta=1.5)
                    print(f"{sc:11s} s{seed} {mc:15s} {oc:15s} " + " | ".join(f"{r['variant']} U {r['URR']:.3f} R {r['RSR']:.2f}" for r in rows[n0:]), flush=True)
                save_csv(rows, out / "runs.csv")
    keys = ["RSR", "URR", "PE", "fscore@0.05", "chamfer", "false_stale", "time_per_frame_ms"]
    save_csv(summarize(rows, ("observation", "variant"), keys), out / "summary.csv")
    save_csv(summarize(rows, ("memory", "observation", "variant"), keys), out / "summary_by_memory.csv")
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
