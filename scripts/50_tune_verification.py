from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from scenemend.corruption.benchmark import evaluate_sample, load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.corruption.observation import compensate_observer, perturb_frames
from scenemend.corruption.ops import CorruptionSample
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.repair.verification import apply_revision, score_revision
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.utils.io import save_csv, save_json

DEV = {"7scenes": ["chess", "fire", "heads", "office"], "nrgbd": ["kitchen", "whiteroom", "staircase"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ks", default="1,2,3,4,6")
    p.add_argument("--mem", default="none,drift,stale,spurious,incorrect_depth")
    p.add_argument("--obs", default="clean,pose_12cm_2deg")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/verified_revision_20261126/tune")
    args = p.parse_args()
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ks = [float(k) for k in args.ks.split(",")]
    rows, t0 = [], time.time()

    for ds, scenes in DEV.items():
        for sc in scenes:
            spec = make_spec(cfg, ds, sc)
            scene = load_scene(cfg, spec, dev)
            seed_everything(args.seed)
            for mc in args.mem.split(","):
                if mc == "none":
                    sample = CorruptionSample(scene.clean.clone(), scene.clean, torch.zeros(0, 3, device=dev), {"type": "none", "regions": []})
                else:
                    sample = make_sample(cfg, scene, mc, 2, sample_seed(spec.name, mc, 2, args.seed, "dev"))
                for oc in args.obs.split(","):
                    rng = np.random.default_rng(sample_seed(spec.name, oc, 0, args.seed, "dev-obs"))
                    frames, _ = perturb_frames(scene.revisit, oc, rng)
                    fixed, _ = compensate_observer(sample.memory, frames, cfg, dev)
                    base = {"scene": spec.name, "dataset": ds, "memory": mc, "observation": oc}

                    def run(method, fr):
                        return run_stream(cfg, dataclasses.replace(scene, revisit=fr), sample, SceneUpdater(cfg, method, register=False), dev)[0]

                    sm = run("scenemend", fixed)
                    cand = run("diagnosis", fixed[0::2])
                    score = score_revision(sample.memory, cand, [f.to_torch(dev) for f in fixed[1::2]], cfg)
                    n0 = len(rows)
                    rows.append({**base, "variant": "scenemend", "k": -1, **evaluate_sample(cfg, scene, sample, sm)})
                    for k in [None] + ks:
                        for tag, fb in (("cevr", None), ("combined", sm)):
                            final, _ = apply_revision(sample.memory, cand, score, adaptive_k=k, fallback=fb)
                            rows.append({**base, "variant": tag, "k": 0 if k is None else k, **evaluate_sample(cfg, scene, sample, final)})
                    line = " | ".join(f"{r['variant'][:4]} k{r['k']:g} U {r['URR']:.3f} R {r['RSR']:.2f}" for r in rows[n0:] if r["variant"] != "cevr")
                    print(f"{ds} {sc:10s} {mc:15s} {oc:15s} {line}", flush=True)
            save_csv(rows, out / "runs.csv")

    def mean(variant, k, key, corrupted_only):
        v = [r[key] for r in rows if r["variant"] == variant and r["k"] == k
             and (not corrupted_only or r["memory"] != "none") and np.isfinite(r[key])]
        return float(np.mean(v))

    base_urr = mean("scenemend", -1, "URR", False)
    table = {k: {"URR": mean("combined", k, "URR", False), "RSR": mean("combined", k, "RSR", True),
                 "cevr_URR": mean("cevr", k, "URR", False), "cevr_RSR": mean("cevr", k, "RSR", True)} for k in [0.0] + ks}
    ok = [k for k, v in table.items() if v["URR"] <= base_urr + 0.005]
    best = max(ok, key=lambda k: table[k]["RSR"]) if ok else min(table, key=lambda k: table[k]["URR"])
    result = {"selected_k": best, "scenemend_URR": base_urr, "scenemend_RSR": mean("scenemend", -1, "RSR", True),
              "combined": {str(k): v for k, v in table.items()}, "feasible": ok}
    save_json(result, out / "selected.json")
    print(json.dumps(result, indent=1))
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
