from __future__ import annotations

import time

from scenemend.evaluation.experiments import SUITES, scene_specs, summarize, run_suite
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.io import save_csv, save_json


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--suite", default="baselines", choices=list(SUITES))
    p.add_argument("--datasets", default="", help="comma-separated (default: 7scenes or nrgbd,tum,scannetpp,ycb_multitrack depending on suite)")
    p.add_argument("--types", default="", help="corruption types (comma-separated, default: all 7)")
    p.add_argument("--severities", default="", help="severities (default: 1,2,3)")
    p.add_argument("--seeds", default="0")
    p.add_argument("--n-map", type=int, default=60)
    p.add_argument("--n-rev", type=int, default=30)
    p.add_argument("--max-scenes", type=int, default=0)
    args = p.parse_args()
    cfg, dev, _ = setup(args, f"benchmark_{args.suite}")
    datasets = [d for d in args.datasets.split(",") if d] or (["nrgbd", "tum", "scannetpp", "ycb_multitrack"] if args.suite == "multi_dataset" else ["7scenes"])
    specs = scene_specs(cfg, datasets, args.n_map, args.n_rev)
    if args.max_scenes:
        specs = specs[: args.max_scenes]
    types = [t for t in args.types.split(",") if t] or None
    sev = [int(s) for s in args.severities.split(",") if s] or None
    seeds = tuple(int(s) for s in args.seeds.split(","))
    variants = SUITES[args.suite]()
    print(f"[{args.suite}] {len(specs)} scenes × {len(variants)} variants: {[v.name for v in variants]}")

    t0 = time.time()
    rows, states = run_suite(cfg, specs, variants, dev, types, sev, seeds)
    out = out_dir(cfg, "metrics", "benchmark")
    tag = args.suite + (f"_{args.tag}" if args.tag else "")
    save_csv(rows, out / f"{tag}.csv")
    summary = summarize(rows, ("variant",))
    save_csv(summary, out / f"{tag}_summary.csv")
    save_csv(summarize(rows, ("variant", "type")), out / f"{tag}_by_type.csv")
    save_csv(summarize(rows, ("variant", "dataset")), out / f"{tag}_by_dataset.csv")
    save_csv(summarize(rows, ("variant", "severity")), out / f"{tag}_by_severity.csv")
    save_json({"states": states, "elapsed_s": time.time() - t0, "num_runs": len(rows), "scenes": [s.name for s in specs],
               "voxel_size": cfg.memory.voxel_size, "eval": cfg.eval}, out / f"{tag}_states.json")
    print(f"\n[summary] {args.suite} — {len(rows)} runs, {time.time() - t0:.0f}s")
    print(f"{'variant':28s} {'CD(cm)':>7s} {'F@5':>6s} {'regF@5':>6s} {'RSR':>6s} {'URR':>6s} {'PE(mm)':>7s} {'F1':>6s} {'ms/f':>6s}")
    for s in summary:
        print(f"{s['variant']:28s} {s['chamfer'] * 100:7.2f} {s['fscore@0.05']:6.3f} {s['region_fscore@0.05']:6.3f} {s['RSR']:6.3f} {s['URR']:6.3f} "
              f"{s['PE'] * 1000:7.2f} {s['state_macro_f1']:6.3f} {s['time_per_frame_ms']:6.0f}")


if __name__ == "__main__":
    main()
