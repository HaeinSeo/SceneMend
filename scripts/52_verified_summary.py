from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenemend.utils.config import REPO_ROOT
from scenemend.utils.io import save_csv
from scenemend.visualization.figures import label_image

NAMES = {"nrgbd": "NRGBD", "7scenes": "7-Scenes", "scannetpp": "ScanNet++", "ycb_multitrack": "YCB-MT", "tum": "TUM", "bonn": "Bonn"}
BASE, OURS, FIXED, RAW = "scenemend", "scenemend+cevr_a", "scenemend+cevr", "propose_only"


def paired(path):
    """Group each method's RSR/URR per (scene, seed, corruption, observation) condition. Clean memory has URR only."""
    cond = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rsr = float(r["RSR"]) if r["RSR"] not in ("", "nan") else np.nan
            cond[(r["scene"], r["seed"], r["memory"], r["observation"])][r["variant"]] = (rsr, float(r["URR"]))
    return cond


def summarize(name, cond):
    corrupt = {k: v for k, v in cond.items() if k[2] != "none"}
    col = lambda var, i: np.array([v[var][i] for v in corrupt.values()])
    row = {"dataset": NAMES.get(name, name), "scenes": len({k[0] for k in cond}), "conditions": len(corrupt)}
    for var, tag in ((BASE, "scenemend"), (OURS, "ours"), (FIXED, "fixed"), (RAW, "unverified")):
        row[f"RSR_{tag}"] = float(np.nanmean(col(var, 0)))
        row[f"URR_{tag}"] = 100 * float(col(var, 1).mean())
    d = col(OURS, 0) - col(BASE, 0)
    row.update(dRSR=100 * float(np.nanmean(d)), dURR=row["URR_ours"] - row["URR_scenemend"], dURR_fixed=row["URR_fixed"] - row["URR_scenemend"],
               wins=int((d > 0.005).sum()), losses=int((d < -0.005).sum()))
    return row


def bars(rows, out):
    x = np.arange(len(rows))
    names = [r["dataset"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
    ax[0].bar(x - 0.2, [r["RSR_scenemend"] for r in rows], 0.4, color="#1f77b4", label="SceneMend")
    ax[0].bar(x + 0.2, [r["RSR_ours"] for r in rows], 0.4, color="#111111", label="+ verified revision (ours)")
    for i, r in enumerate(rows):
        ax[0].text(i + 0.2, r["RSR_ours"] + 0.005, f"+{r['dRSR']:.1f}", ha="center", fontsize=8)
    ax[0].set_ylim(0.6, 1.0)
    ax[0].set_ylabel("Repair success rate  ↑")
    ax[1].bar(x - 0.2, [r["dURR_fixed"] for r in rows], 0.4, color="#8c564b", label="fixed margin")
    ax[1].bar(x + 0.2, [r["dURR"] for r in rows], 0.4, color="#111111", label="scene-adaptive margin (ours)")
    ax[1].axhline(0.5, color="gray", ls="--", lw=0.8)
    ax[1].set_ylabel("Added unnecessary revision (%p)  ↓")
    for key, c, lab, dx in (("URR_unverified", "#ff7f0e", "unverified proposal", -0.27), ("URR_fixed", "#8c564b", "verified, fixed margin", -0.09),
                            ("URR_ours", "#111111", "verified, scene-adaptive (ours)", 0.09), ("URR_scenemend", "#1f77b4", "SceneMend", 0.27)):
        ax[2].bar(x + dx, [r[key] for r in rows], 0.18, color=c, label=lab)
    ax[2].set_ylabel("Unnecessary revision rate (%)  ↓")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(names, fontsize=7.5)
        a.grid(alpha=0.3, axis="y")
        a.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"summary_datasets.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gallery(fig_dir):
    """Stack the first panel of each dataset vertically and combine the three orbit videos into one GIF."""
    panels, videos = [], []
    for key, name in NAMES.items():
        hits = sorted(fig_dir.glob(f"{key}_*_panels.png"))
        if not hits:
            continue
        img = imageio.imread(hits[0])[..., :3]
        panels.append(label_image(img[::2, ::2], f"{name}: {hits[0].name.split('_pose_')[0][len(key) + 1:]}", height=30))
        videos.append((name, hits[0].with_name(hits[0].name.replace("_panels.png", "_orbit.mp4"))))
    if panels:
        w = min(p.shape[1] for p in panels)
        imageio.imwrite(fig_dir / "results_gallery.png", np.concatenate([p[:, :w] for p in panels], 0))
    rows = []
    for name, path in videos:
        if path.exists() and name in ("NRGBD", "7-Scenes", "ScanNet++"):
            rows.append([label_image(f[::2, ::2], name) for f in imageio.mimread(path, memtest=False)[::2]])
    if rows:
        n = min(len(r) for r in rows)
        w = min(r[0].shape[1] for r in rows)
        imageio.mimsave(fig_dir / "results_orbit.gif", [np.concatenate([r[t][:, :w] for r in rows], 0) for t in range(n)], duration=0.13, loop=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="outputs/verified_revision_v2_20261209")
    args = p.parse_args()
    root = REPO_ROOT / args.runs
    rows = [summarize(k, paired(root / k / "runs.csv")) for k in NAMES if (root / k / "runs.csv").exists()]
    save_csv(rows, root / "summary_datasets.csv")
    (root / "figures").mkdir(exist_ok=True)
    bars(rows, root / "figures")
    gallery(root / "figures")
    print("| dataset | scenes | conditions | SceneMend RSR / URR | ours RSR / URR | dRSR | dURR | dURR fixed | wins / losses |")
    print("|---|---:|---:|---|---|---:|---:|---:|---|")
    for r in rows:
        print(f"| {r['dataset']} | {r['scenes']} | {r['conditions']} | {r['RSR_scenemend']:.3f} / {r['URR_scenemend']:.1f} % | {r['RSR_ours']:.3f} / {r['URR_ours']:.1f} % "
              f"| {r['dRSR']:+.1f} | {r['dURR']:+.2f} | {r['dURR_fixed']:+.2f} | {r['wins']} / {r['losses']} |")
    print(f"total wins {sum(r['wins'] for r in rows)} losses {sum(r['losses'] for r in rows)} of {sum(r['conditions'] for r in rows)}")


if __name__ == "__main__":
    main()
