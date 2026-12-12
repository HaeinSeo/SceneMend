from __future__ import annotations

import numpy as np
import torch

from scenemend.constants import STATE_COLORS, STATE_NAMES
from scenemend.corruption.benchmark import load_scene, make_sample, make_spec, run_stream, sample_seed
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.cli import base_parser, out_dir, setup
from scenemend.visualization.colors import highlight, state_colors
from scenemend.visualization.panels import CHANGE_COLORS, classify_changes, error_colors


def _css(rgb: np.ndarray) -> list[str]:
    c = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return [f"rgb({r},{g},{b})" for r, g, b in c]


def _sub(n: int, k: int, rng) -> np.ndarray:
    return np.sort(rng.choice(n, min(n, k), replace=False))


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--dataset", default="7scenes")
    p.add_argument("--scene", default="redkitchen")
    p.add_argument("--type", default="stale")
    p.add_argument("--severity", type=int, default=2)
    p.add_argument("--max-points", type=int, default=30000)
    p.add_argument("--steps", type=int, default=8, help="number of time steps in the slider")
    p.add_argument("--rerun", action="store_true", help="also save a Rerun recording (.rrd)")
    args = p.parse_args()
    import plotly.graph_objects as go

    cfg, dev, _ = setup(args, "interactive")
    spec = make_spec(cfg, args.dataset, args.scene)
    scene = load_scene(cfg, spec, dev)
    sample = make_sample(cfg, scene, args.type, args.severity, sample_seed(spec.name, args.type, args.severity, 0, "test"))
    name = f"{spec.name}_{args.type}_s{args.severity}"
    rng = np.random.default_rng(0)
    T = len(scene.revisit)
    keep_t = set(np.linspace(1, T, min(args.steps, T)).astype(int).tolist())
    snaps = []

    def callback(t, mem, obs, ev, diag, plan, s_mem, s_obs):
        if int(t) in keep_t:
            snaps.append((int(t), mem.xyz.cpu().numpy(), mem.state.cpu().numpy()))

    final, _ = run_stream(cfg, scene, sample, SceneUpdater(cfg, "scenemend"), dev, callback=callback)
    cor, clean = sample.memory, sample.clean
    lab, _ = classify_changes(cor, final, cfg.eval.move_eps)
    poses = np.stack([f.T_wc for f in scene.revisit])
    up = -poses[:, :3, 1].mean(0)

    def trace(xyz, colors, label, visible=False, size=1.6):
        xyz = xyz.detach().cpu().numpy() if isinstance(xyz, torch.Tensor) else xyz
        colors = colors.detach().cpu().numpy() if isinstance(colors, torch.Tensor) else colors
        i = _sub(len(xyz), args.max_points, rng)
        return go.Scatter3d(x=xyz[i, 0], y=xyz[i, 1], z=xyz[i, 2], mode="markers", name=label, visible=visible,
                            marker=dict(size=size, color=_css(colors[i])), hoverinfo="skip")

    static = [
        ("Original", trace(clean.xyz, clean.rgb, "Original", True)),
        ("Corrupted (errors red)", trace(cor.xyz, highlight(cor.rgb, cor.gt_error), "Corrupted")),
        ("Repaired", trace(final.xyz, final.rgb, "Repaired")),
        ("Preserved / refined / inserted", trace(final.xyz, CHANGE_COLORS[lab.cpu().numpy()], "Change")),
        ("Error: corrupted", trace(cor.xyz, error_colors(cor.xyz, scene.ref.xyz), "Error (corrupted)")),
        ("Error: repaired", trace(final.xyz, error_colors(final.xyz, scene.ref.xyz), "Error (repaired)")),
    ]
    traces = [t for _, t in static]
    n_static = len(traces)
    for t, xyz, state in snaps:
        traces.append(trace(xyz, state_colors(state), f"state t={t}"))
    c = poses[:, :3, 3]
    cam = go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="lines+markers", name="camera trajectory", visible=True,
                       line=dict(color="black", width=3), marker=dict(size=2.5, color=np.arange(len(c)), colorscale="Plasma"))
    traces.append(cam)
    n_all = len(traces)

    def vis(k: int) -> list[bool]:
        v = [False] * n_all
        v[k] = True
        v[-1] = True
        return v

    buttons = [dict(label=lbl, method="update", args=[{"visible": vis(i)}]) for i, (lbl, _) in enumerate(static)]
    steps = [dict(label=f"t={t}", method="update", args=[{"visible": vis(n_static + i)}]) for i, (t, _, _) in enumerate(snaps)]
    legend = "  ".join(f"<span style='color:rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})'>■</span> {n}" for n, (r, g, b) in zip(STATE_NAMES, STATE_COLORS))
    fig = go.Figure(traces)
    fig.update_layout(
        title=f"SceneMend interactive viewer — {name}<br><sup>Buttons: memory views · Slider: scene-state over time ({legend})</sup>",
        scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                   camera=dict(up=dict(x=float(up[0]), y=float(up[1]), z=float(up[2])))),
        updatemenus=[dict(type="buttons", direction="down", x=0.0, y=1.0, xanchor="left", buttons=buttons)],
        sliders=[dict(active=0, y=0.02, currentvalue=dict(prefix="Scene-state at "), steps=steps)],
        margin=dict(l=0, r=0, t=60, b=0), showlegend=False,
    )
    path = out_dir(cfg, "figures", "interactive") / f"{name}.html"
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    print(f"[done] interactive viewer: {path}  ({path.stat().st_size / 1e6:.1f} MB)")

    if args.rerun:
        try:
            import rerun as rr

            rr.init(f"scenemend_{name}")
            rrd = path.with_suffix(".rrd")
            rr.save(str(rrd))
            rr.log("world/original", rr.Points3D(clean.xyz.cpu().numpy(), colors=(clean.rgb.cpu().numpy() * 255).astype(np.uint8), radii=0.008), static=True)
            for t, xyz, state in snaps:
                rr.set_time("frame", sequence=t)
                rr.log("world/memory_state", rr.Points3D(xyz, colors=(state_colors(state) * 255).astype(np.uint8), radii=0.008))
            rr.log("world/repaired", rr.Points3D(final.xyz.cpu().numpy(), colors=(final.rgb.cpu().numpy() * 255).astype(np.uint8), radii=0.008))
            print(f"[done] Rerun recording: {rrd}  (view with: rerun {rrd.name})")
        except Exception as exc:
            print(f"[skipped] Rerun export failed: {exc}")


if __name__ == "__main__":
    main()
