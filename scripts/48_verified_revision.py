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
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.repair.verification import ACCEPT, DEFER, REJECT, apply_revision, score_revision, verify_revision
from scenemend.utils.config import REPO_ROOT, load_config
from scenemend.utils.gpu import seed_everything
from scenemend.utils.io import save_csv


def split_frames(frames, mode: str):
    idx = np.arange(len(frames))
    prop = idx % 2 == 0 if mode == "interleave" else idx < len(frames) // 2
    return [f for f, p in zip(frames, prop) if p], [f for f, p in zip(frames, prop) if not p]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nrgbd")
    p.add_argument("--scenes", default="breakfast_room,green_room")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--mem", default="none,drift,stale,incorrect_depth,missing,spurious")
    p.add_argument("--obs", default="clean,pose_12cm_2deg,pose_20cm_4deg")
    p.add_argument("--stop", type=int, default=0, help="use only the first N frames of a single sequence (0 = all)")
    p.add_argument("--split", default="interleave", choices=["interleave", "halves"])
    p.add_argument("--cell", type=float, default=0.25)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--adaptive-k", type=float, default=None, help="coefficient of the scene-adaptive threshold (selected in scripts/50). If given, the *_a variants are also recorded")
    p.add_argument("--out", default="outputs/verified_revision_20261126")
    args = p.parse_args()
    cfg = load_config(None, [])
    dev = torch.device("cuda")
    out = REPO_ROOT / args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    rows, blocks, t0 = [], [], time.time()

    def stream(method, scene_like, sample):
        return run_stream(cfg, scene_like, sample, SceneUpdater(cfg, method, register=False), dev)[0]

    def record(tag, final, ver, sample, base, scene):
        r = {**base, "variant": tag, "label": tag, **evaluate_sample(cfg, scene, sample, final)}
        if ver is not None:
            ch = ver.changed
            r.update(n_changed=int(ch.sum()), n_accept=int((ch & (ver.decision == ACCEPT)).sum()),
                     n_reject=int((ch & (ver.decision == REJECT)).sum()), n_defer=int((ch & (ver.decision == DEFER)).sum()))
            blocks.append({**base, "variant": tag, "gain_accept": float(ver.gain[ch & (ver.decision == ACCEPT)].mean()) if r["n_accept"] else float("nan"),
                           "gain_reject": float(ver.gain[ch & (ver.decision == REJECT)].mean()) if r["n_reject"] else float("nan")})
        rows.append(r)

    for sc in args.scenes.split(","):
        spec = make_spec(cfg, args.dataset, sc, **({"stop": args.stop} if args.stop else {}))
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
                    fixed, _ = compensate_observer(sample.memory, frames, cfg, dev)
                    prop, veri = split_frames(fixed, args.split)
                    base = {"scene": spec.name, "dataset": args.dataset, "seed": seed, "memory": mc, "observation": oc}
                    full = dataclasses.replace(scene, revisit=fixed)
                    n0 = len(rows)
                    sm = stream("scenemend", full, sample)
                    record("scenemend", sm, None, sample, base, scene)
                    record("diagnosis", stream("diagnosis", full, sample), None, sample, base, scene)
                    cand = stream("diagnosis", dataclasses.replace(scene, revisit=prop), sample)
                    record("propose_only", cand, None, sample, base, scene)
                    fp = [f.to_torch(dev) for f in prop]
                    fv = [f.to_torch(dev) for f in veri]
                    mem0 = sample.memory
                    same = score_revision(mem0, cand, fp, cfg, args.cell)
                    indep = score_revision(mem0, cand, fv, cfg, args.cell)
                    record("cevr_same", *apply_revision(mem0, cand, same, args.margin), sample, base, scene)
                    record("cevr", *apply_revision(mem0, cand, indep, args.margin), sample, base, scene)
                    record("scenemend+cevr", *apply_revision(mem0, cand, indep, args.margin, fallback=sm), sample, base, scene)
                    record("cevr_sm", *verify_revision(mem0, sm, fv, cfg, cell=args.cell, margin=args.margin), sample, base, scene)
                    if args.adaptive_k is not None:
                        ak = dict(margin=args.margin, adaptive_k=args.adaptive_k)
                        record("cevr_same_a", *apply_revision(mem0, cand, same, **ak), sample, base, scene)
                        record("cevr_a", *apply_revision(mem0, cand, indep, **ak), sample, base, scene)
                        record("scenemend+cevr_a", *apply_revision(mem0, cand, indep, fallback=sm, **ak), sample, base, scene)
                    print(f"{sc:11s} s{seed} {mc:15s} {oc:15s} " + " | ".join(f"{r['variant']} U {r['URR']:.3f} R {r['RSR']:.2f}" for r in rows[n0:]), flush=True)
                save_csv(rows, out / "runs.csv")
                save_csv(blocks, out / "blocks.csv")
    keys = ["RSR", "URR", "PE", "fscore@0.05", "chamfer", "n_changed", "n_accept", "n_reject", "n_defer"]
    save_csv(summarize(rows, ("observation", "variant"), keys), out / "summary.csv")
    save_csv(summarize(rows, ("memory", "observation", "variant"), keys), out / "summary_by_memory.csv")
    print(f"[done] {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
