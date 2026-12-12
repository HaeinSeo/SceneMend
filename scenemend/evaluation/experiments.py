"""Experiment definitions (baseline comparison, ablations, multi-dataset) and runner.

All methods receive the same scene, the same corruption sample, and the same revisit stream (identical input conditions).
One row = the result of a single run of (scene, corruption type, severity, seed, method variant).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..corruption.benchmark import (SEVEN_SCENES_SPLIT, evaluate_sample, load_scene, make_sample, run_stream, sample_grid, sample_seed,
                                    seven_scenes_specs, single_sequence_spec)
from ..models.diagnosis.evidence import FEATURE_GROUPS
from ..models.memory.update import METHOD_LABELS, METHODS, SceneUpdater
from .metrics import ConfusionMeter

ALL = tuple(FEATURE_GROUPS)


@dataclass
class Variant:
    name: str
    method: str = "scenemend"
    label: str = ""
    groups: tuple = ALL
    theta: float | None = None          # evidence threshold (None = config value)
    lambda_pres: float | None = None    # preservation weight (None = method default)
    learned: str = ""                   # "" | "diag" | "diag+policy"
    suffix: str = ""                    # checkpoint suffix
    coherence: bool | None = None       # spatial coherence evidence (None = config value)
    register: bool | None = None        # observation registration correction (None = config value)
    rigid_refine: bool | None = None    # region-wise rigid REFINE (None = config value)
    extra: dict = field(default_factory=dict)


def baseline_variants(learned: bool = False) -> list[Variant]:
    v = [Variant(m, m, METHOD_LABELS[m]) for m in METHODS]
    if learned:
        v.append(Variant("scenemend_learned_diag", "scenemend", "B6-L SceneMend (learned diagnosis)", learned="diag"))
        v.append(Variant("scenemend_learned", "scenemend", "B6-L2 SceneMend (learned diagnosis + policy)", learned="diag+policy"))
    return v


def evidence_variants() -> list[Variant]:
    """Ablation A — Multi-Evidence (restrict evidence groups in rule-based diagnosis)."""
    return [
        Variant("ev_geometry", label="Geometry only", groups=("geometry",)),
        Variant("ev_geo_vis", label="Geometry + Visibility", groups=("geometry", "visibility")),
        Variant("ev_geo_obs", label="Geometry + Obs. confidence", groups=("geometry", "observation")),
        Variant("ev_all", label="All evidence", groups=ALL),
    ]


def preservation_variants() -> list[Variant]:
    """Ablation D — Preservation (λ_pres; 1 = standard fusion, 0 = overwrite with the latest observation)."""
    return [Variant(f"pres_{lam:g}", label=f"λ_pres={lam:g}", lambda_pres=lam) for lam in (0.0, 1.0, 4.0, 8.0, 32.0)]


def threshold_variants() -> list[Variant]:
    """Ablation E — Evidence Threshold θ_E."""
    return [Variant(f"theta_{th:g}", label=f"θ_E={th:g}", theta=th) for th in (0.0, 0.5, 1.0, 1.5, 2.5, 4.0)]


def coherence_variants() -> list[Variant]:
    """Ablation G — With/without Coherent Evidence (spatial coherence evidence). Checked on both B5 (no preservation) and B6."""
    return [
        Variant("gated_nocoh", "gated", "B5 w/o coherent evidence", coherence=False),
        Variant("gated_coh", "gated", "B5 w/ coherent evidence", coherence=True),
        Variant("scenemend_nocoh", "scenemend", "B6 w/o coherent evidence", coherence=False),
        Variant("scenemend_coh", "scenemend", "B6 w/ coherent evidence", coherence=True),
    ]


def extension_variants() -> list[Variant]:
    """Ablation H — Extensions tried but not enabled by default: observation registration correction (Observer-Error Compensation), region-rigid REFINE."""
    return [
        Variant("ext_base", label="SceneMend (default)", register=False, rigid_refine=False),
        Variant("ext_register", label="+ observer registration", register=True, rigid_refine=False),
        Variant("ext_rigid", label="+ region-rigid REFINE", register=False, rigid_refine=True),
        Variant("ext_both", label="+ both", register=True, rigid_refine=True),
    ]


SUITES = {
    "baselines": lambda: baseline_variants(False),
    "baselines_learned": lambda: baseline_variants(True)[len(METHODS):],
    "ablation_evidence": evidence_variants,
    "ablation_preservation": preservation_variants,
    "ablation_threshold": threshold_variants,
    "ablation_coherence": coherence_variants,
    "ablation_extensions": extension_variants,
    "multi_dataset": lambda: [Variant(m, m, METHOD_LABELS[m]) for m in ("no_update", "full_update", "fusion", "threshold", "scenemend")],
}

# Evaluation scenes. For 7-Scenes, only the test scenes not used for training.
EXTRA_SCENES = {
    "nrgbd": [("breakfast_room", {}), ("green_room", {}), ("staircase", {})],
    "tum": [("rgbd_dataset_freiburg3_sitting_xyz", {}), ("rgbd_dataset_freiburg2_desk_with_person", {"stop": 1200})],
    "scannetpp": [("e01b287af5", {"stop": 900}), ("5dd2b849be", {"stop": 900})],
    "ycb_multitrack": [("YCBMultiTrack-Sim/env0_019_pitcher_base", {})],
}


def scene_specs(cfg, datasets: list[str], n_map: int = 60, n_rev: int = 30, split: str = "test") -> list:
    specs = []
    for ds in datasets:
        if ds == "7scenes":
            specs += seven_scenes_specs(cfg.data_root, SEVEN_SCENES_SPLIT[split], n_map, n_rev)
        else:
            for seq, kw in EXTRA_SCENES[ds]:
                try:
                    specs.append(single_sequence_spec(ds, seq, cfg.data_root, n_map, n_rev, **kw))
                except Exception as exc:  # skip and report if the data is missing
                    print(f"[skipped] {ds}/{seq}: {exc}")
    return specs


def make_updater(cfg, v: Variant, nets: dict, device) -> SceneUpdater:
    diag_net = pol_net = None
    if v.learned:
        from ..training.checkpoint import load_diagnosis, load_policy

        key = ("diag", v.suffix)
        if key not in nets:
            nets[key] = load_diagnosis(cfg, device, v.suffix)
        diag_net = nets[key]
        if "policy" in v.learned:
            key = ("policy", v.suffix)
            if key not in nets:
                nets[key] = load_policy(cfg, device, v.suffix)
            pol_net = nets[key]
    return SceneUpdater(cfg, v.method, diag_net, pol_net, v.groups, v.theta, v.lambda_pres, coherence=v.coherence, register=v.register, rigid_refine=v.rigid_refine)


def run_suite(cfg, specs, variants: list[Variant], device, types=None, severities=None, seeds=(0,), split: str = "test", log=print):
    """Returns: (rows, dict of per-variant state confusion matrices)."""
    rows, meters, nets = [], {v.name: ConfusionMeter() for v in variants}, {}
    for spec in specs:
        scene = load_scene(cfg, spec, device)
        log(f"[scene] {spec.name}: memory {len(scene.clean):,} points, revisit {len(scene.revisit)} frames")
        for ct, sv, sd in sample_grid(cfg, types, severities, seeds):
            sample = make_sample(cfg, scene, ct, sv, sample_seed(spec.name, ct, sv, sd, split))
            for v in variants:
                meter = ConfusionMeter()
                use_meter = v.method in ("threshold", "diagnosis", "gated", "scenemend")
                final, info = run_stream(cfg, scene, sample, make_updater(cfg, v, nets, device), device, state_meter=meter if use_meter else None)
                r = evaluate_sample(cfg, scene, sample, final)
                row = {"scene": spec.name, "dataset": spec.dataset, "type": ct, "severity": sv, "seed": sd, "variant": v.name,
                       "label": v.label or v.name, **{k: val for k, val in r.items()}, **info, "n_points": len(final)}
                if use_meter:
                    s = meter.summary()
                    row["state_macro_f1"] = s["macro_f1"]
                    meters[v.name].mat += meter.mat
                rows.append(row)
            last = {r["variant"]: r for r in rows[-len(variants):]}
            log(f"  {ct:16s} s{sv} " + " | ".join(f"{k[:10]}: RSR {r['RSR']:.2f} URR {r['URR']:.2f}" for k, r in list(last.items())[-3:]))
    return rows, {k: m.summary() for k, m in meters.items() if m.mat.sum() > 0}


SUMMARY_KEYS = ["chamfer", "fscore@0.02", "fscore@0.05", "region_fscore@0.05", "RSR", "URR", "URR_deleted", "PE", "state_macro_f1",
                "time_per_frame_ms", "peak_vram_mb", "n_points"]


def summarize(rows: list[dict], by: tuple = ("variant",), keys=SUMMARY_KEYS) -> list[dict]:
    """Per-group mean (excluding NaN) and sample count."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[b] for b in by), []).append(r)
    out = []
    for g, rs in groups.items():
        row = dict(zip(by, g))
        row["label"] = rs[0].get("label", "")
        row["n"] = len(rs)
        for k in keys:
            vals = np.array([r[k] for r in rs if k in r and r[k] is not None], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            row[k] = float(vals.mean()) if len(vals) else float("nan")
        out.append(row)
    return out
