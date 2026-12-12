from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scenemend.corruption.benchmark import load_scene, make_sample, sample_seed, seven_scenes_specs, stream_frames
from scenemend.models.diagnosis.evidence import compute_evidence
from scenemend.models.memory.point_memory import prepare_observation
from scenemend.utils.config import load_config


@torch.no_grad()
def collect(cfg, spec, device, types, severities, seed, nmap, nrev):
    scene = load_scene(cfg, spec, device, cache=False)
    records = []
    for kind in types:
        for severity in severities:
            sample = make_sample(cfg, scene, kind, severity, sample_seed(spec.name, kind, severity, seed, "counterfactual"))
            mem = sample.memory
            n = len(mem)
            feats, candidates, masks = [], [], []
            for t, frame in stream_frames(scene, sample, device):
                obs = prepare_observation(frame, cfg.diagnosis, float(t + 1))
                ev = compute_evidence(mem, obs, cfg, float(t + 1))
                valid = ev.in_view & obs["valid"].reshape(-1)[ev.pix] & (ev.z_m > .05)
                camera = obs["T_wc"][:3, 3]
                target = camera + (mem.xyz - camera) * (ev.z_target / ev.z_m.clamp(min=.05))[:, None]
                feats.append(ev.feat_mem[:, [0, 2, 3, 4, 6, 7, 9, 10, 11, 12, 22]])
                candidates.append(target)
                masks.append(valid)
            mask = torch.stack(masks)
            f = torch.stack(feats)
            count = mask.sum(0)
            denom = count.clamp(min=1).float()
            weights = mask.float()[..., None]
            mean = (f * weights).sum(0) / denom[:, None]
            variance = (((f - mean[None]) ** 2) * weights).sum(0) / denom[:, None]
            candidate = (torch.stack(candidates) * weights).sum(0) / denom[:, None]
            ok = count > 0
            displacement = (candidate - mem.xyz).norm(dim=1)
            x = torch.cat([mean, variance.sqrt(), (count.float() / len(masks))[:, None], displacement[:, None]], dim=1)
            # Counterfactual benefit in metres; identity correspondence is valid
            # for these three corruption types only. This is not Chamfer distance.
            before = (mem.xyz - mem.gt_xyz).norm(dim=1)
            after = (candidate - mem.gt_xyz).norm(dim=1)
            gain = before - after
            records.append(dict(x=x[ok].cpu().numpy(), gain=gain[ok].cpu().numpy(),
                                error=mem.gt_error[ok].cpu().numpy(), before=before[ok].cpu().numpy(),
                                after=after[ok].cpu().numpy(), xyz=mem.xyz[ok].cpu().numpy(),
                                candidate=candidate[ok].cpu().numpy(), gt=mem.gt_xyz[ok].cpu().numpy(),
                                scene=spec.name, kind=kind, severity=severity))
            print(f"  {spec.name} {kind} s{severity}: points={int(ok.sum())} errors={int(mem.gt_error[ok].sum())}", flush=True)
    return records


class RiskNet(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, 64), torch.nn.ReLU(), torch.nn.Linear(64, 32),
                                       torch.nn.ReLU(), torch.nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def concat(records, key):
    return np.concatenate([r[key] for r in records], axis=0)


def curve(score, gain, fractions):
    order = np.argsort(-score, kind="stable")
    cumulative = np.cumsum(gain[order], dtype=np.float64)
    harmful = np.cumsum(gain[order] < 0, dtype=np.float64)
    idx = np.maximum(1, np.ceil(fractions * len(gain)).astype(int)) - 1
    return cumulative[idx] / (idx + 1), harmful[idx] / (idx + 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="new output directory; must not already exist")
    p.add_argument("--n-map", type=int, default=12)
    p.add_argument("--n-rev", type=int, default=6)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--severities", default="1,2,3")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = load_config("debug")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    types = ["drift", "incorrect_depth", "occlusion"]
    severities = [int(x) for x in args.severities.split(",")]
    splits = {"train": ["chess", "fire", "heads"], "val": ["office"], "test": ["pumpkin", "redkitchen", "stairs"]}
    data = {}
    for split, scenes in splits.items():
        specs = seven_scenes_specs(cfg.data_root, scenes, args.n_map, args.n_rev)
        if len(specs) != len(scenes):
            raise RuntimeError(f"Missing scenes in {split}: expected {scenes}, got {[s.name for s in specs]}")
        data[split] = []
        for spec in specs:
            data[split].extend(collect(cfg, spec, device, types, severities, args.seed, args.n_map, args.n_rev))
    train_x, train_y = concat(data["train"], "x"), concat(data["train"], "gain")
    val_x, val_y = concat(data["val"], "x"), concat(data["val"], "gain")
    mean, std = train_x.mean(0), train_x.std(0).clip(min=1e-3)
    model = RiskNet(train_x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Oversample non-negligible positive gains; evaluation retains natural prevalence.
    pos = np.flatnonzero(train_y > .005)
    neg = np.flatnonzero(train_y <= .005)
    if not len(pos) or not len(neg):
        raise RuntimeError("No positive or negative training targets; adjust corruption settings")
    rng = np.random.default_rng(args.seed)
    best, best_loss = None, float("inf")
    vx = torch.from_numpy((val_x - mean) / std).float().to(device)
    vy = torch.from_numpy(val_y).float().to(device)
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for _ in range(40):
            ix = np.concatenate([rng.choice(pos, 1024), rng.choice(neg, 3072)])
            xx = torch.from_numpy((train_x[ix] - mean) / std).float().to(device)
            yy = torch.from_numpy(train_y[ix]).float().to(device)
            pred = model(xx)
            loss = torch.nn.functional.smooth_l1_loss(pred, yy, beta=.02)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            vl = float(torch.nn.functional.smooth_l1_loss(model(vx), vy, beta=.02))
        history.append([epoch + 1, float(np.mean(losses)), vl])
        if vl < best_loss:
            best_loss = vl
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch + 1}: train={np.mean(losses):.5f} val={vl:.5f}", flush=True)
    model.load_state_dict(best); model.eval()
    torch.save(dict(state_dict=best, mean=mean, std=std, args=vars(args), splits=splits), out / "risk_model.pt")
    test = data["test"]
    x, gain = concat(test, "x"), concat(test, "gain")
    with torch.no_grad():
        score = model(torch.from_numpy((x - mean) / std).float().to(device)).cpu().numpy()
    # Baseline: same proposal, sort by mean absolute normalized depth residual.
    scores = {"Learned gain": score, "Residual (clipped)": x[:, 0], "Proposal displacement": x[:, -1], "Oracle": gain}
    fractions = np.linspace(.01, 1., 100)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, s in scores.items():
        g, h = curve(s, gain, fractions)
        axes[0].plot(fractions, g * 1000, label=name)
        axes[1].plot(fractions, h, label=name)
    axes[0].axhline(0, color="grey", lw=.8)
    axes[0].set(xlabel="Revision coverage", ylabel="Mean candidate gain (mm)")
    axes[1].set(xlabel="Revision coverage", ylabel="Fraction harmful among revised")
    axes[0].legend(); axes[1].legend(); fig.tight_layout(); fig.savefig(out / "risk_coverage.png", dpi=220); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    h = np.asarray(history); ax.plot(h[:, 0], h[:, 1], label="train (oversampled)"); ax.plot(h[:, 0], h[:, 2], label="validation (natural)")
    ax.set(xlabel="Epoch", ylabel="Smooth L1 (m)"); ax.legend(); fig.tight_layout(); fig.savefig(out / "learning_curve.png", dpi=220); plt.close(fig)
    rows = []
    for record in test:
        nr = len(record["gain"])
        xx = record["x"]
        with torch.no_grad():
            ss = model(torch.from_numpy((xx - mean) / std).float().to(device)).cpu().numpy()
        for method, ranking in (("learned", ss), ("residual", xx[:, 0]), ("displacement", xx[:, -1])):
            for fraction in (.05, .1, .25):
                g, harmful = curve(ranking, record["gain"], np.array([fraction]))
                rows.append(dict(scene=record["scene"], kind=record["kind"], severity=record["severity"], method=method,
                                 coverage=fraction, gain_mm=float(g[0] * 1000), harmful_fraction=float(harmful[0]), n=nr))
    import csv
    with (out / "per_scene.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # Scenario-level scatter and worst/best points, no invented numbers.
    fig, ax = plt.subplots(figsize=(7, 5))
    for method in ("learned", "residual"):
        rr = [r for r in rows if r["method"] == method and r["coverage"] == .1]
        ax.scatter([r["harmful_fraction"] for r in rr], [r["gain_mm"] for r in rr], label=method, alpha=.7)
    ax.axhline(0, color="grey", lw=.8); ax.set(xlabel="Harmful revision fraction", ylabel="Mean gain (mm)", title="Each scene × corruption × severity; 10% coverage")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "scenario_tradeoff.png", dpi=220); plt.close(fig)
    # Reference point-cloud comparison at fixed 10% coverage, test only.
    r = next((v for v in test if v["kind"] == "drift" and v["severity"] == 3), test[0])
    xx = r["x"]
    with torch.no_grad():
        ss = model(torch.from_numpy((xx - mean) / std).float().to(device)).cpu().numpy()
    k = max(1, int(.1 * len(ss)))
    updated = r["xyz"].copy(); inds = np.argsort(-ss)[:k]; updated[inds] = r["candidate"][inds]
    pick = np.random.default_rng(args.seed).choice(len(ss), min(5000, len(ss)), replace=False)
    fig = plt.figure(figsize=(12, 4))
    for j, (title, points) in enumerate((("Corrupted", r["xyz"]), ("Learned gate", updated), ("Original point positions", r["gt"]))):
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        ax.scatter(*points[pick].T, c=r["error"][pick], cmap="coolwarm", s=.6, vmin=0, vmax=1)
        ax.set_title(title); ax.view_init(25, -65); ax.set_box_aspect((1, 1, 1))
    fig.suptitle(f"{r['scene']}, {r['kind']} severity {r['severity']}; red = corruption label")
    fig.tight_layout(); fig.savefig(out / "qualitative_3d.png", dpi=220); plt.close(fig)
    result = {"device": str(device), "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else 0,
              "elapsed_s": round(time.time() - start, 1), "splits": splits, "args": vars(args),
              "train_points": len(train_y), "test_points": len(gain), "best_val_loss": best_loss,
              "note": "Point-correspondence pilot; fixed proposal; no insertion/deletion, no end-to-end Chamfer, no calibrated probability."}
    for name, s in scores.items():
        g, h = curve(s, gain, np.array([.1]))
        result[name] = {"gain_mm_at_10pct": float(g[0] * 1000), "harmful_fraction_at_10pct": float(h[0])}
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
