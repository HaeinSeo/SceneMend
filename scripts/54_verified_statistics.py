from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenemend.utils.config import REPO_ROOT
from scenemend.utils.io import save_csv
from scenemend.visualization.style import use_project_font

use_project_font()
NAMES = {"nrgbd": "NRGBD", "7scenes": "7-Scenes", "scannetpp": "ScanNet++", "ycb_multitrack": "YCBMultiTrack", "tum": "TUM", "bonn": "Bonn"}


def load(path):
    cond = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rsr = float(r["RSR"]) if r["RSR"] not in ("", "nan") else np.nan
            cond[(r["scene"], r["seed"], r["memory"], r["observation"])][(r["variant"], float(r["k"]))] = (rsr, float(r["URR"]))
    return cond


def bootstrap_ci(by_scene: dict[str, np.ndarray], n: int = 5000, seed: int = 0):
    """Resample scenes with replacement to get the 95 % interval of the overall mean."""
    rng = np.random.default_rng(seed)
    scenes = list(by_scene)
    means = [np.concatenate([by_scene[s] for s in rng.choice(scenes, len(scenes))]).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(cond, a, b, metric: int):
    """Paired per-condition differences b - a (corrupted memory only). metric 0 = RSR, 1 = URR."""
    by_scene = defaultdict(list)
    for key, v in cond.items():
        if key[2] != "none" and a in v and b in v and np.isfinite(v[a][metric]) and np.isfinite(v[b][metric]):
            by_scene[key[0]].append(v[b][metric] - v[a][metric])
    by_scene = {s: np.array(d) for s, d in by_scene.items()}
    d = np.concatenate(list(by_scene.values()))
    p = float(stats.wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    lo, hi = bootstrap_ci(by_scene)
    return {"mean": 100 * float(d.mean()), "lo": 100 * lo, "hi": 100 * hi, "p": p, "n": len(d), "pos": int((d > 0.005).sum()), "neg": int((d < -0.005).sum())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", default="outputs/verified_revision_v2_20261209/sweep")
    p.add_argument("--fig", default="outputs/verified_revision_v2_20261209/figures")
    p.add_argument("--k", type=float, default=6.0)
    p.add_argument("--readme", action="store_true", help="replace the sweep section of the README with the results")
    args = p.parse_args()
    root = REPO_ROOT / args.sweep
    base, ours, same = ("scenemend", -1.0), ("combined", args.k), ("combined_same", args.k)
    data = {k: load(root / k / "runs.csv") for k in NAMES if (root / k / "runs.csv").exists()}
    pooled = {key: v for cond in data.values() for key, v in cond.items()}
    real = {key: v for name, cond in data.items() if name != "nrgbd" for key, v in cond.items()}

    rows = []
    for name, cond in [*((NAMES[k], c) for k, c in data.items()), ("All except NRGBD", real), ("All", pooled)]:
        for label, a, b in (("ours vs SceneMend", base, ours), ("independent vs same view", same, ours)):
            for metric, tag in ((0, "RSR"), (1, "URR")):
                rows.append({"dataset": name, "comparison": label, "metric": tag, "scenes": len({k[0] for k in cond}), **compare(cond, a, b, metric)})
    save_csv(rows, root / "statistics.csv")
    print("| dataset | comparison | metric | mean diff (%p) | 95 % CI (scene bootstrap) | Wilcoxon p | + / − / n |")
    print("|---|---|---|---:|---|---:|---|")
    for r in rows:
        print(f"| {r['dataset']} | {r['comparison']} | {r['metric']} | {r['mean']:+.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['p']:.1e} | {r['pos']} / {r['neg']} / {r['n']} |")

    # data inconsistency rate vs. baseline URR
    inc = {}
    for k in data:
        with open(root / k / "consistency.csv", encoding="utf-8") as fh:
            inc.update({r["scene"]: (k, float(r["inconsistency"])) for r in csv.DictReader(fh)})
    urr = defaultdict(list)
    for key, v in pooled.items():
        if key[2] == "none" and key[3] == "clean":
            urr[key[0]].append(v[base][1])
    table = [{"scene": s, "dataset": NAMES[inc[s][0]], "inconsistency": 100 * inc[s][1], "baseline_URR": 100 * float(np.mean(u))} for s, u in urr.items() if s in inc]
    save_csv(table, root / "consistency_vs_urr.csv")
    x, y = np.array([t["inconsistency"] for t in table]), np.array([t["baseline_URR"] for t in table])
    rho = stats.spearmanr(x, y)
    print(f"\nscenes {len(table)}  Spearman rho {rho.statistic:.2f}  p {rho.pvalue:.1e}")
    for name in dict.fromkeys(t["dataset"] for t in table):
        sel = [t for t in table if t["dataset"] == name]
        print(f"  {name:14s} inconsistency {np.mean([t['inconsistency'] for t in sel]):5.1f} %   baseline URR (clean memory, clean observation) {np.mean([t['baseline_URR'] for t in sel]):5.1f} %")

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    cm = matplotlib.colormaps["tab10"]
    for i, name in enumerate(dict.fromkeys(t["dataset"] for t in table)):
        sel = [t for t in table if t["dataset"] == name]
        ax.scatter([t["inconsistency"] for t in sel], [t["baseline_URR"] for t in sel], s=38, color=cm(i), edgecolor="k", lw=0.4, label=name)
    ax.set_xlabel("Data inconsistency: clean memory violated by revisit (%)")
    ax.set_ylabel("SceneMend URR on clean memory (%)")
    ax.set_title(f"Spearman ρ = {rho.statistic:.2f} over {len(table)} scenes", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(REPO_ROOT / args.fig / f"consistency_vs_urr.{ext}", dpi=300, bbox_inches="tight")
    if args.readme:
        write_readme(args, data, rows, table, rho)


def write_readme(args, data, rows, table, rho) -> None:
    """Replace the README section between <!-- sweep:start --> and <!-- sweep:end --> with the current results. Only numbers are copied; no interpretation is written."""
    import shutil

    assets = REPO_ROOT / "docs" / "assets"
    for src, dst in (("margin_sweep.png", "cevr_margin_sweep.png"), ("consistency_vs_urr.png", "cevr_consistency.png")):
        if (REPO_ROOT / args.fig / src).exists():
            shutil.copy(REPO_ROOT / args.fig / src, assets / dst)
    seeds = sorted({k[1] for cond in data.values() for k in cond})
    ks = sorted({k for cond in data.values() for v in cond.values() for var, k in v if var == "combined"})
    md = [f"**Sensitivity to the acceptance coefficient k, and statistical tests** ({len(seeds)} seeds on every dataset; tables filled automatically by `scripts/53` and `scripts/54`)", "",
          '<p align="center"><img src="docs/assets/cevr_margin_sweep.png" width="100%"></p>',
          "<p align=\"center\"><sub>x-axis: unnecessary revision rate, y-axis: recovery rate. Points along each curve are k = 2, 6, 12. ★ is the fixed threshold (k = 0), the red circle is k = 6 chosen on development scenes, ■ is SceneMend.</sub></p>", "",
          "| Dataset | SceneMend | " + " | ".join("Fixed threshold" if k == 0 else f"k = {k:g}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    for name, cond in data.items():
        def cell(key):
            v = [c[key] for kk, c in cond.items() if kk[2] != "none" and key in c]
            return f"{np.nanmean([a for a, _ in v]):.3f} / {100 * np.mean([b for _, b in v]):.1f} %"
        md.append(f"| {NAMES[name]} | {cell(('scenemend', -1.0))} | " + " | ".join(cell(("combined", k)) for k in ks) + " |")
    md += ["", "<sub>Each cell is recovery rate / unnecessary revision rate (mean over corrupted memories).</sub>", "",
           f"Paired comparison at k = {args.k:g} (mean per-condition difference, scene-level bootstrap 95 % interval, Wilcoxon signed-rank test):", "",
           "| Dataset | Comparison | Metric | Mean diff | 95 % interval | p | Improved / worsened / total |", "|---|---|---|---:|---|---:|---|"]
    kr = {"ours vs SceneMend": "Verified revision − SceneMend", "independent vs same view": "Independent − same views"}
    md += [f"| {r['dataset']} | {kr[r['comparison']]} | {'Recovery' if r['metric'] == 'RSR' else 'Unnecessary revision'} | {r['mean']:+.2f} pp | [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['p']:.1e} | {r['pos']} / {r['neg']} / {r['n']} |"
           for r in rows]
    md += ["", f"**Baseline unnecessary revision vs. data inconsistency.** The rank correlation between the fraction of an uncorrupted memory that the revisit itself violates "
               f"(inconsistency inherent in the data) and SceneMend's URR on clean memory is ρ = {rho.statistic:.2f} (p = {rho.pvalue:.1e}) over {len(table)} scenes.", "",
           '<p align="center"><img src="docs/assets/cevr_consistency.png" width="60%"></p>', "",
           "| Dataset | Data inconsistency | SceneMend URR (clean memory · clean observation) |", "|---|---:|---:|"]
    for name in dict.fromkeys(t["dataset"] for t in table):
        sel = [t for t in table if t["dataset"] == name]
        md.append(f"| {name} | {np.mean([t['inconsistency'] for t in sel]):.1f} % | {np.mean([t['baseline_URR'] for t in sel]):.1f} % |")
    path = REPO_ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    a, b = "<!-- sweep:start -->", "<!-- sweep:end -->"
    if a in text and b in text:
        text = text[: text.index(a) + len(a)] + "\n" + "\n".join(md) + "\n" + text[text.index(b):]
        path.write_text(text, encoding="utf-8", newline="\n")
        print("[README updated]")


if __name__ == "__main__":
    main()
