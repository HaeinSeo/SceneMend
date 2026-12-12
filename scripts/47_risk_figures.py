from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scenemend.utils.config import REPO_ROOT

FAMILY = {"rule": ("#7f7f7f", "s", "Evidence threshold (rule)"), "risk": ("#1f77b4", "o", "RiskGate"),
          "risk+unc": ("#d62728", "D", "RiskGate + observer uncertainty")}
METHODS = ["fusion+obs", "threshold+obs", "diagnosis+obs", "scenemend", "scenemend+obs"]
COLORS = ("#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf")


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(rows, key):
    v = []
    for r in rows:
        try:
            x = float(r.get(key, ""))
        except ValueError:
            continue
        if np.isfinite(x):
            v.append(x)
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"), float("nan"), 0)


def group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def uniq(rows, key):
    return list(dict.fromkeys(r[key] for r in rows))


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def risk_recovery(rows, name, out):
    obs = uniq(rows, "observation")
    fig, axes = plt.subplots(1, len(obs), figsize=(4.2 * len(obs), 3.6), sharey=True, squeeze=False)
    g = group([r for r in rows if r["memory"] != "none"], ("observation", "family", "knob"))
    for ax, oc in zip(axes[0], obs):
        for fam, (c, mk, lab) in FAMILY.items():
            pts = sorted((mean(v, "URR")[0], mean(v, "RSR")[0]) for k, v in g.items() if k[0] == oc and k[1] == fam)
            if pts:
                ax.plot([100 * p[0] for p in pts], [p[1] for p in pts], color=c, marker=mk, label=lab)
        for k, v in g.items():
            if k[0] == oc and k[1] == "oracle":
                ax.scatter(100 * mean(v, "URR")[0], mean(v, "RSR")[0], color="k", marker="*", s=90, label="Oracle (clean observation)", zorder=3)
        ax.set_xscale("log")
        ax.set_title(oc)
        ax.set_xlabel("Unnecessary revision rate (%)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Repair success rate")
    axes[0][0].legend(fontsize=7, loc="lower right")
    save(fig, out / f"risk_recovery_{name}")


def risk_calibration(rows, name, out):
    obs = uniq(rows, "observation")
    g = group(rows, ("family", "observation", "knob"))
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    for fam, ls in (("risk", "--"), ("risk+unc", "-")):
        for oc, c in zip(obs, COLORS):
            pts = sorted((float(k[2]), mean(v, "URR")[0]) for k, v in g.items() if k[0] == fam and k[1] == oc)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c, marker="o", label=f"{fam} / {oc}")
    ax.plot([1e-3, 0.3], [1e-3, 0.3], color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Nominal risk level α")
    ax.set_ylabel("Realized unnecessary revision rate")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)
    save(fig, out / f"risk_calibration_{name}")


def diagnosis_matters(rows, name, out):
    obs = uniq(rows, "observation")
    g = group([r for r in rows if r["memory"] != "none"], ("observation", "variant"))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    w = 0.8 / len(obs)
    for ax, key in zip(axes, ("RSR", "URR")):
        for j, oc in enumerate(obs):
            v = [mean(g.get((oc, m), []), key)[0] * (100 if key == "URR" else 1) for m in METHODS]
            ax.bar([i + j * w for i in range(len(METHODS))], v, w, label=oc, color=COLORS[j])
        ax.set_xticks([i + 0.4 - w / 2 for i in range(len(METHODS))])
        ax.set_xticklabels(METHODS, rotation=20, fontsize=8)
        ax.set_ylabel("Repair success rate" if key == "RSR" else "Unnecessary revision rate (%)")
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=7)
    save(fig, out / f"diagnosis_matters_{name}")


def table(rows, title, keys):
    lines = [f"## {title} (n={len(rows)})", "", "| observation | variant | n | " + " | ".join(keys) + " |", "|---|---|---:|" + "---:|" * len(keys)]
    for (oc, var), v in sorted(group(rows, ("observation", "variant")).items()):
        cells = []
        for k in keys:
            m, s, _ = mean(v, k)
            cells.append(f"{m:.4f} ± {s:.4f}")
        lines.append(f"| {oc} | {var} | {len(v)} | " + " | ".join(cells) + " |")
    return lines + [""]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--risk", default="outputs/risk_controlled_20261121")
    p.add_argument("--diag", default="outputs/diagnosis_matters_20261121")
    args = p.parse_args()
    out = REPO_ROOT / args.risk / "figures"
    out.mkdir(parents=True, exist_ok=True)
    md = []
    for f in sorted((REPO_ROOT / args.risk).glob("*/runs.csv")):
        rows, name = load(f), f.parent.name
        risk_recovery(rows, name, out)
        risk_calibration(rows, name, out)
        md += table(rows, f"risk_controlled / {name}", ["RSR", "URR", "PE", "fscore@0.05"])
    for f in sorted((REPO_ROOT / args.diag).glob("*/runs.csv")):
        rows, name = load(f), f.parent.name
        diagnosis_matters(rows, name, out)
        md += table(rows, f"diagnosis_matters / {name}", ["RSR", "URR", "PE", "fscore@0.05", "state_macro_f1", "false_stale"])
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
