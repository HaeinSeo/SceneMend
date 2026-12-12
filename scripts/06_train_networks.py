from __future__ import annotations

from scenemend.corruption.benchmark import SEVEN_SCENES_SPLIT, seven_scenes_specs, single_sequence_spec
from scenemend.models.diagnosis.evidence import FEATURE_GROUPS
from scenemend.training.checkpoint import _path, save_network
from scenemend.training.data import build_dataset
from scenemend.training.train import evaluate_diagnosis, evaluate_policy, set_seed, train_diagnosis, train_policy
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.utils.config import REPO_ROOT
from scenemend.utils.io import save_json
from scenemend.visualization.figures import confusion_figure


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--groups", default=",".join(FEATURE_GROUPS), help="evidence groups to use (comma-separated)")
    p.add_argument("--suffix", default="", help="checkpoint file name suffix")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seeds", default="0,1", help="corruption seeds for training")
    p.add_argument("--n-map", type=int, default=60)
    p.add_argument("--n-rev", type=int, default=30)
    p.add_argument("--extra", default="nrgbd:kitchen,nrgbd:whiteroom,nrgbd:morning_apartment", help="extra training scenes as dataset:scene (excluding evaluation scenes)")
    p.add_argument("--no-policy", action="store_true")
    args = p.parse_args()
    cfg, dev, _ = setup(args, f"train{args.suffix}")
    set_seed(cfg.seed)
    groups = tuple(g for g in args.groups.split(",") if g)
    seeds = tuple(int(s) for s in args.seeds.split(","))

    scenes = SEVEN_SCENES_SPLIT["train"]
    specs = seven_scenes_specs(cfg.data_root, scenes, args.n_map, args.n_rev)
    val_specs = specs[-1:]
    train_specs = specs[:-1]
    for item in [x for x in args.extra.split(",") if x]:      # add scenes from other datasets that are not used for evaluation
        ds, sc = item.split(":")
        train_specs.append(single_sequence_spec(ds, sc, cfg.data_root, args.n_map, args.n_rev))
    cache = REPO_ROOT / cfg.output_root / "cache" / "train"
    print("[data collection]")
    train = build_dataset(cfg, train_specs, dev, "train", cache, seeds)
    val = build_dataset(cfg, val_specs, dev, "val", cache, (100,))
    print(f"  train frames {len(train)}, validation frames {len(val)}")

    print("[training diagnosis network]", groups)
    diag, info_d = train_diagnosis(cfg, train, val, dev, groups, epochs=args.epochs)
    save_network(diag, info_d, _path(cfg, cfg.diagnosis.checkpoint, args.suffix))
    sd = evaluate_diagnosis(diag, val, cfg, dev, groups)
    fig = out_dir(cfg, "figures", "training")
    confusion_figure(sd["confusion"], path=fig / f"diagnosis_val_confusion{args.suffix}", title="Learned diagnosis (validation scene)")
    report = {"groups": list(groups), "train_scenes": [s.name for s in train_specs], "val_scenes": [s.name for s in val_specs],
              "diagnosis": info_d, "diagnosis_val": sd}

    if not args.no_policy:
        print("[training repair policy network]")
        pol, info_p = train_policy(cfg, diag, train, val, dev, groups, epochs=args.epochs)
        save_network(pol, info_p, _path(cfg, cfg.repair.checkpoint, args.suffix))
        sp = evaluate_policy(pol, diag, val, cfg, dev, groups)
        confusion_figure(sp["confusion"], ["KEEP", "REFINE", "REPLACE", "INSERT"], fig / f"policy_val_confusion{args.suffix}", "Learned repair policy (validation scene)")
        report.update(policy=info_p, policy_val=sp)
    save_json(report, out_dir(cfg, "metrics", "training") / f"train_report{args.suffix}.json")
    print(f"[done] diagnosis val Macro-F1 {sd['macro_f1']:.4f}" + ("" if args.no_policy else f", policy val Macro-F1 {report['policy_val']['macro_f1']:.4f}"))


if __name__ == "__main__":
    main()
