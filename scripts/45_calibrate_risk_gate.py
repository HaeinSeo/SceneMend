from __future__ import annotations

import argparse
import dataclasses
import time

import numpy as np
import torch

from scenemend.corruption.benchmark import load_scene, make_spec, run_stream, sample_seed
from scenemend.corruption.observation import compensate_observer, perturb_frames
from scenemend.corruption.ops import CorruptionSample
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.repair.risk_gate import RiskGate
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--scenes", default="chess,fire,heads,office")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--obs", default="clean,pose_12cm_2deg,pose_all_6cm_1deg")
    p.add_argument("--max-scores", type=int, default=200000)
    p.add_argument("--out", default="")
    args = p.parse_args()
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    out = REPO_ROOT / (args.out or f"outputs/checkpoints/risk_null_{args.dataset}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    gates = {"plain": RiskGate(), "unc": RiskGate()}
    t0 = time.time()
    for sc in args.scenes.split(","):
        spec = make_spec(cfg, args.dataset, sc)
        scene = load_scene(cfg, spec, dev)
        for seed in [int(s) for s in args.seeds.split(",")]:
            seed_everything(seed)
            for oc in args.obs.split(","):
                rng = np.random.default_rng(sample_seed(spec.name, oc, 0, seed, "calib"))
                frames, _ = perturb_frames(scene.revisit, oc, rng)
                fixed, unc = compensate_observer(scene.clean, frames, cfg, dev)
                scene_fixed = dataclasses.replace(scene, revisit=fixed)
                for key, u in (("plain", None), ("unc", unc)):
                    sample = CorruptionSample(scene.clean.clone(), scene.clean, torch.zeros(0, 3, device=dev), {"type": "none", "regions": []})
                    up = SceneUpdater(cfg, "scenemend", register=False, risk=gates[key])
                    if u is not None:
                        up.pose_uncertainty = u
                    run_stream(cfg, scene_fixed, sample, up, dev)
                print(f"{sc:12s} s{seed} {oc:18s} n_plain {sum(r.numel() for r in gates['plain'].records)}", flush=True)
    blob = {}
    g = torch.Generator().manual_seed(0)
    for key, gate in gates.items():
        s = gate.null_scores()
        if s.numel() > args.max_scores:
            s = s[torch.randperm(s.numel(), generator=g)[: args.max_scores]]
        blob[key] = torch.sort(s).values
        q = torch.quantile(blob[key], torch.tensor([0.5, 0.9, 0.99, 0.999]))
        print(f"[{key}] n={s.numel()}  q50/q90/q99/q99.9 = " + " / ".join(f"{v:.2f}" for v in q.tolist()))
    torch.save(blob, out)
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
