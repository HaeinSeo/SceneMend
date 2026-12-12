<h1 align="center">SceneMend</h1>
<p align="center"><b>Evidence-Gated Revision of Persistent 3D Scene Memory</b><br>
A 3D scene memory that fixes only what is wrong and leaves what is right untouched</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.8">
  <img src="https://img.shields.io/badge/3DGS-gsplat%201.5-8A2BE2" alt="gsplat">
  <img src="https://img.shields.io/badge/VRAM-12GB-blue" alt="12GB VRAM">
  <img src="https://img.shields.io/badge/tests-64%20passed-brightgreen" alt="tests">
  <img src="https://img.shields.io/badge/datasets-8-orange" alt="8 datasets">
</p>

<p align="center">
  <img src="docs/assets/repair_timeline.gif" width="100%" alt="Diagnosing scene state and updating memory as each new observation arrives">
</p>
<p align="center"><sub>7-Scenes redkitchen. From left: new observation, per-pixel scene-state diagnosis, accumulated 3D memory with camera trajectory.</sub></p>

---

A long-lived 3D scene memory inevitably becomes partially wrong because of occlusion, accumulated drift, and environmental change.
Rebuilding everything on every revisit disturbs structure that was already correct; naive fusion leaves the wrong structure in place.

SceneMend treats each new observation as **evidence**, diagnoses every memory element (`VALID / NEW / UNCERTAIN / STALE`),
and revises only where enough evidence has accumulated (`KEEP / REFINE / REPLACE / INSERT`).

> **Not being seen is not evidence of being wrong.** If an element is occluded or out of view, judgement is deferred.

![teaser](outputs/figures/paper/teaser.png)

## 🏆 Key Results

<table>
<tr>
<td align="center"><h3>333 wins / 34 losses</h3>across 765 conditions on 6 datasets<br><sub>conditions where verified revision recovers more / less than SceneMend</sub></td>
<td align="center"><h3>+7.3 pp</h3>recovery rate gain (NRGBD)<br><sub>0.84 → 0.92; drift corruption 0.65 → 0.84</sub></td>
<td align="center"><h3>+7.1 → +0.4 pp</h3>unnecessary revision added by verification (7-Scenes)<br><sub>fixed threshold → scene-adaptive threshold</sub></td>
<td align="center"><h3>20× ↓</h3>wrong revisions under pose error (NRGBD)<br><sub>no verification 13.2 % → independent verification 0.7 %</sub></td>
</tr>
</table>

<p align="center"><img src="docs/assets/cevr_summary_datasets.png" width="100%"></p>
<p align="center"><sub>6 datasets, 21 scenes, 918 conditions × 10 methods. Left: recovery rate (numbers above bars are pp relative to SceneMend). Middle: unnecessary revision added when verified revision is combined with SceneMend (dashed line at 0.5 pp). Right: unnecessary revision rate per method.</sub></p>

Verified revision **raises the recovery rate on every dataset** while adding less than 1 pp of unnecessary revision. The single acceptance coefficient (k = 6) was chosen by a pre-registered rule on 7 development scenes that are not used for evaluation, and the same value is used on all datasets.

| Dataset | Scenes | SceneMend recovery / unnecessary revision | **+ Verified revision** | Recovery | Unnecessary revision | Wins / losses |
|---|---:|---|---|---:|---:|---|
| NRGBD | 6 | 0.844 / 2.3 % | **0.917** / 2.6 % | **+7.3 pp** | +0.30 pp | 168 / 17 |
| 7-Scenes | 3 | 0.877 / 6.5 % | **0.894** / 6.9 % | +1.7 pp | +0.41 pp | 48 / 3 |
| ScanNet++ | 6 | 0.745 / 17.0 % | **0.760** / 17.9 % | +1.4 pp | +0.83 pp | 62 / 6 |
| YCBMultiTrack | 2 | 0.867 / 19.2 % | **0.881** / 19.2 % | +1.3 pp | +0.03 pp | 11 / 3 |
| TUM (dynamic) | 2 | 0.862 / 19.1 % | **0.866** / 19.2 % | +0.4 pp | +0.10 pp | 10 / 3 |
| Bonn (dynamic) | 2 | 0.865 / 24.7 % | **0.880** / 25.0 % | +1.5 pp | +0.28 pp | 34 / 2 |

<sub>Mean over 5 memory corruptions × 3 observation conditions × seeds (3 for NRGBD and 7-Scenes, 2 otherwise). In TUM and Bonn, people and objects actually move between revisits, so revisions that reflect those real changes are also counted as unnecessary.</sub>

<p align="center"><img src="docs/assets/cevr_results_orbit.gif" width="100%" alt="Unverified revision, per-block decisions, and verified revision on NRGBD, 7-Scenes, and ScanNet++"></p>
<p align="center"><img src="docs/assets/cevr_results_gallery.png" width="100%" alt="Corrupted memory, unverified revision, block decisions, verified revision, and reference geometry on 6 datasets"></p>
<p align="center"><sub>One scene per dataset. From left: corrupted memory, revision applied without verification, per-block decision (green accepted · red rejected · orange deferred), verified revision, reference geometry. Colour is distance to the reference geometry (redder is farther).</sub></p>

<p align="center"><img src="docs/assets/cevr_frontier_nrgbd.png" width="95%"></p>
<p align="center"><sub>Recovery–preservation frontier (NRGBD, 6 scenes, 3 seeds). Upper-left is better. The black ★ is the proposed method.</sub></p>

**The views that propose a revision must differ from the views that verify it.** Under the same fixed threshold, verifying from independent views yields fewer unnecessary revisions on all 6 datasets.

| Unnecessary revision rate | NRGBD | 7-Scenes | ScanNet++ | YCBMultiTrack | TUM | Bonn |
|---|---:|---:|---:|---:|---:|---:|
| No verification | 12.6 % | 26.1 % | 37.1 % | 31.1 % | 53.0 % | 53.5 % |
| Verified from the same views | 3.4 % | 17.5 % | 25.8 % | 13.0 % | 43.7 % | 39.8 % |
| **Verified from independent views** | **0.8 %** | **10.2 %** | **14.7 %** | **11.6 %** | **38.1 %** | **31.3 %** |

**The acceptance threshold must be scene-specific.** On real sensor data, depth and pose bias give the whole scene a similar "gain", so a fixed threshold also passes revisions of healthy blocks. Accepting only blocks whose gain is clearly above the scene's gain distribution (median + k·MAD) removes this problem.

| Unnecessary revision added when verified revision is combined with SceneMend | NRGBD | 7-Scenes | ScanNet++ | YCBMultiTrack | TUM | Bonn |
|---|---:|---:|---:|---:|---:|---:|
| Fixed threshold | +0.51 pp | +7.11 pp | +7.07 pp | +2.73 pp | +25.08 pp | +17.64 pp |
| **Scene-adaptive threshold** | **+0.30 pp** | **+0.41 pp** | **+0.83 pp** | **+0.03 pp** | **+0.10 pp** | **+0.28 pp** |

<!-- sweep:start -->
**Sensitivity to the acceptance coefficient k, and statistical tests** (3 seeds on every dataset; tables filled automatically by `scripts/53` and `scripts/54`)

<p align="center"><img src="docs/assets/cevr_margin_sweep.png" width="100%"></p>
<p align="center"><sub>x-axis: unnecessary revision rate, y-axis: recovery rate. Points along each curve are k = 2, 6, 12. ★ is the fixed threshold (k = 0), the red circle is k = 6 chosen on development scenes, ■ is SceneMend.</sub></p>

| Dataset | SceneMend | Fixed threshold | k = 2 | k = 6 | k = 12 |
|---|---|---|---|---|---|
| NRGBD | 0.844 / 2.3 % | 0.921 / 2.8 % | 0.921 / 2.8 % | 0.917 / 2.6 % | 0.910 / 2.5 % |
| 7-Scenes | 0.877 / 6.5 % | 0.929 / 13.6 % | 0.917 / 7.8 % | 0.894 / 6.9 % | 0.883 / 6.6 % |
| ScanNet++ | 0.752 / 17.2 % | 0.800 / 24.2 % | 0.778 / 19.4 % | 0.765 / 18.0 % | 0.758 / 17.4 % |
| YCBMultiTrack | 0.880 / 19.8 % | 0.917 / 22.2 % | 0.905 / 20.0 % | 0.890 / 19.8 % | 0.883 / 19.8 % |
| TUM | 0.870 / 18.2 % | 0.913 / 43.6 % | 0.888 / 21.2 % | 0.874 / 18.3 % | 0.870 / 18.2 % |
| Bonn | 0.819 / 24.7 % | 0.890 / 42.3 % | 0.853 / 26.8 % | 0.832 / 25.0 % | 0.819 / 24.7 % |

<sub>Each cell is recovery rate / unnecessary revision rate (mean over corrupted memories).</sub>

Paired comparison at k = 6 (mean per-condition difference, scene-level bootstrap 95 % interval, Wilcoxon signed-rank test):

| Dataset | Comparison | Metric | Mean diff | 95 % interval | p | Improved / worsened / total |
|---|---|---|---:|---|---:|---|
| NRGBD | Verified revision − SceneMend | Recovery | +7.34 pp | [+4.65, +10.03] | 1.0e-31 | 168 / 17 / 270 |
| NRGBD | Verified revision − SceneMend | Unnecessary revision | +0.30 pp | [+0.12, +0.50] | 1.5e-44 | 46 / 0 / 270 |
| NRGBD | Independent − same views | Recovery | +0.42 pp | [-0.25, +1.01] | 1.3e-02 | 64 / 38 / 270 |
| NRGBD | Independent − same views | Unnecessary revision | -0.45 pp | [-0.69, -0.22] | 1.5e-24 | 4 / 81 / 270 |
| 7-Scenes | Verified revision − SceneMend | Recovery | +1.73 pp | [+0.24, +3.45] | 7.2e-13 | 48 / 3 / 135 |
| 7-Scenes | Verified revision − SceneMend | Unnecessary revision | +0.41 pp | [+0.01, +1.15] | 1.8e-17 | 45 / 0 / 135 |
| 7-Scenes | Independent − same views | Recovery | +0.76 pp | [+0.24, +1.52] | 7.6e-07 | 32 / 5 / 135 |
| 7-Scenes | Independent − same views | Unnecessary revision | -0.02 pp | [-0.15, +0.07] | 5.2e-03 | 5 / 10 / 135 |
| ScanNet++ | Verified revision − SceneMend | Recovery | +1.27 pp | [+0.53, +2.01] | 3.7e-18 | 87 / 10 / 267 |
| ScanNet++ | Verified revision − SceneMend | Unnecessary revision | +0.81 pp | [+0.20, +1.56] | 3.4e-33 | 118 / 0 / 270 |
| ScanNet++ | Independent − same views | Recovery | +0.39 pp | [-0.16, +1.19] | 1.0e-07 | 62 / 17 / 267 |
| ScanNet++ | Independent − same views | Unnecessary revision | +0.03 pp | [-0.25, +0.31] | 4.3e-06 | 60 / 28 / 270 |
| YCBMultiTrack | Verified revision − SceneMend | Recovery | +0.97 pp | [+0.57, +1.38] | 7.2e-04 | 14 / 3 / 90 |
| YCBMultiTrack | Verified revision − SceneMend | Unnecessary revision | +0.04 pp | [+0.01, +0.07] | 1.3e-04 | 3 / 0 / 90 |
| YCBMultiTrack | Independent − same views | Recovery | +0.29 pp | [+0.28, +0.30] | 1.9e-01 | 8 / 3 / 90 |
| YCBMultiTrack | Independent − same views | Unnecessary revision | +0.01 pp | [+0.00, +0.01] | 1.9e-02 | 0 / 0 / 90 |
| TUM | Verified revision − SceneMend | Recovery | +0.35 pp | [+0.04, +0.66] | 5.1e-04 | 16 / 3 / 90 |
| TUM | Verified revision − SceneMend | Unnecessary revision | +0.12 pp | [+0.00, +0.24] | 1.1e-09 | 7 / 0 / 90 |
| TUM | Independent − same views | Recovery | +0.35 pp | [+0.04, +0.65] | 6.9e-04 | 16 / 3 / 90 |
| TUM | Independent − same views | Unnecessary revision | +0.12 pp | [+0.00, +0.24] | 1.2e-09 | 7 / 0 / 90 |
| Bonn | Verified revision − SceneMend | Recovery | +1.24 pp | [+1.03, +1.45] | 6.7e-10 | 44 / 4 / 90 |
| Bonn | Verified revision − SceneMend | Unnecessary revision | +0.27 pp | [+0.13, +0.41] | 1.7e-16 | 10 / 0 / 90 |
| Bonn | Independent − same views | Recovery | +0.94 pp | [+0.45, +1.42] | 1.4e-06 | 35 / 6 / 90 |
| Bonn | Independent − same views | Unnecessary revision | +0.24 pp | [+0.09, +0.40] | 1.7e-16 | 10 / 0 / 90 |
| All except NRGBD | Verified revision − SceneMend | Recovery | +1.20 pp | [+0.74, +1.69] | 8.5e-43 | 209 / 23 / 672 |
| All except NRGBD | Verified revision − SceneMend | Unnecessary revision | +0.46 pp | [+0.17, +0.84] | 2.0e-74 | 183 / 0 / 675 |
| All except NRGBD | Independent − same views | Recovery | +0.52 pp | [+0.20, +0.90] | 6.7e-21 | 153 / 34 / 672 |
| All except NRGBD | Independent − same views | Unnecessary revision | +0.06 pp | [-0.07, +0.18] | 2.4e-24 | 82 / 38 / 675 |
| All | Verified revision − SceneMend | Recovery | +2.96 pp | [+1.64, +4.52] | 7.4e-73 | 377 / 40 / 942 |
| All | Verified revision − SceneMend | Unnecessary revision | +0.41 pp | [+0.20, +0.69] | 4.7e-117 | 229 / 0 / 945 |
| All | Independent − same views | Recovery | +0.49 pp | [+0.19, +0.81] | 4.5e-19 | 217 / 72 / 942 |
| All | Independent − same views | Unnecessary revision | -0.09 pp | [-0.24, +0.06] | 4.5e-02 | 86 / 119 / 945 |

**Baseline unnecessary revision vs. data inconsistency.** The rank correlation between the fraction of an uncorrupted memory that the revisit itself violates (inconsistency inherent in the data) and SceneMend's URR on clean memory is ρ = 0.70 (p = 4.0e-04) over 21 scenes.

<p align="center"><img src="docs/assets/cevr_consistency.png" width="60%"></p>

| Dataset | Data inconsistency | SceneMend URR (clean memory · clean observation) |
|---|---:|---:|
| NRGBD | 0.3 % | 0.5 % |
| 7-Scenes | 16.4 % | 3.8 % |
| ScanNet++ | 19.3 % | 16.2 % |
| YCBMultiTrack | 3.1 % | 17.0 % |
| TUM | 22.2 % | 14.5 % |
| Bonn | 27.8 % | 24.8 % |
<!-- sweep:end -->

<details>
<summary>Frontier plots and detailed numbers</summary>

<p align="center"><img src="docs/assets/cevr_frontier_7scenes.png" width="95%"></p>
<p align="center"><img src="docs/assets/cevr_frontier_scannetpp.png" width="95%"></p>

- The recovery gain is largest on the synthetic NRGBD (+7.3 pp) and +0.4 to +1.7 pp on real sensor data.
- The adaptive threshold is conservative: it gives up part of the fixed threshold's recovery gain (+4.2 to +7.7 pp) to prevent unnecessary revision.
- Using adaptive verification alone (not combined with the SceneMend result) drops the recovery rate substantially (0.40 on 7-Scenes), which is why the combined form is used.
- Under the adaptive threshold, the gap between same-view and independent-view verification is small. The effect of independent views is pronounced under the fixed threshold.
- On ScanNet++ the added unnecessary revision is +0.83 pp, exceeding the pre-registered budget of 0.5 pp.

</details>

## ✨ Novelty

| | Contribution | Evidence |
|---|---|---|
| 🎯 | **Measure revision risk directly.** Two update methods with similar reconstruction quality (F-score) can differ sharply in "how much healthy structure they damage". We propose evaluating recovery rate and unnecessary revision rate together. | Two methods with F@5cm 0.988 vs 0.982 have unnecessary revision rates of 29.0 % vs 3.7 % |
| 🔍 | **Revise only where evidence has accumulated.** A signed free-space residual separates "seen through" from "occluded"; multi-frame evidence accumulation and a preservation term are combined into one explicit state–action scheme of diagnose → decide → update. | Fixes 91 % of errors while revising only 3.7 % of healthy points |
| 🧭 | **Treat wrong observations separately.** We show experimentally that the more a method accumulates evidence, the more confidently it mistakes consistently wrong observations for real errors, and resolve this with an observer-correction stage. | Under pose error, unnecessary revision 15.2 % → 1.3 %, F@5cm 0.921 → 0.994 |
| ✅ | **Verify revisions from independent views.** Candidate revisions built from some views are checked from other, non-overlapping views, and only blocks that explain the observations better are accepted. Verifying from the same views lets a wrong observation confirm itself. | Independent-view verification yields fewer wrong revisions than same-view verification on all 6 datasets (NRGBD 3.4 % → 0.8 %, ScanNet++ 25.8 % → 14.7 %) |
| 📐 | **Fit the acceptance threshold to the scene's gain distribution.** The gain shared by the whole scene due to sensor bias is treated as the null distribution, and only blocks clearly above it are accepted. One coefficient is set on development scenes and reused unchanged on every dataset. | 333 wins / 34 losses in recovery over 765 conditions on 6 datasets; added unnecessary revision drops from +0.5 to +25.1 pp (fixed) to +0.03 to +0.83 pp (adaptive) |
| 🧪 | **Memory corruption × observation corruption benchmark.** Wrong memory and wrong observation are treated as independent axes, and methods are compared under identical conditions. | 6 datasets, 21 scenes, spanning synthetic, Kinect, iPhone LiDAR, tabletop objects, and dynamic scenes |
| 🧩 | **Representation-agnostic.** The same diagnosis and repair policy runs unchanged on point memory and on 3D Gaussian Splatting memory. | 3DGS held-out PSNR 29.7 → 34.5 dB |

## ⚙️ How It Works

```
New observation (RGB-D + pose)        Scene memory M(t-1)
        │                                      │
        └──────────────┬───────────────────────┘
                       ▼
        Observer correction   If the whole frame is misaligned together, treat it as pose error and remove it first
                       ▼
        Evidence extraction   Signed free-space residual: seen through, or occluded?
                       ▼
        State diagnosis       VALID · NEW · UNCERTAIN · STALE
                       ▼
        Evidence gating       Only elements with evidence accumulated over several frames become revision targets
                       ▼
        Preserving update     A preservation term keeps healthy structure from moving
                       ▼
                  Scene memory M(t)
```

<p align="center">
  <img src="docs/assets/repair_stages.gif" width="62%" alt="Corrupted memory, diagnosed states, repair actions, repaired memory">
</p>
<p align="center"><sub>Corrupted memory → diagnosis → action decision → repair result.</sub></p>

## 📊 Results

All numbers were produced by actually running the scripts in this repository (reference geometry: fused sensor depth).

### Corruption benchmark (3 evaluation scenes from 7-Scenes, 7 corruption types × 3 severities)

| Method | F@5cm ↑ | Recovery RSR ↑ | Unnecessary revision URR ↓ | Preservation error PE ↓ |
|---|---:|---:|---:|---:|
| No Update | 0.897 | 0.057 | 0.000 | 0.0 mm |
| Full Update | 0.860 | 0.959 | 0.840 | 84.0 mm |
| Geometric Fusion | 0.984 | 0.268 | 0.083 | 5.6 mm |
| Residual Threshold | 0.893 | 0.973 | 0.543 | 53.4 mm |
| Diagnosis, immediate | 0.988 | 0.980 | 0.290 | 23.7 mm |
| **SceneMend** | 0.982 | 0.905 | **0.037** | **4.5 mm** |

91 % of errors are fixed while only 3.7 % of healthy points are touched. The immediate-execution variant has a higher recovery rate, but at the cost of altering 29 % of healthy structure.

<p align="center"><img src="outputs/figures/paper/pareto_rsr_urr.png" width="70%"></p>

### When the observation is wrong (camera pose error 12 cm · 2°)

Methods that accumulate evidence and revise cautiously have a weakness: they become confident that **consistently wrong observations** are real errors.
Adding an observer-correction stage removes most of this weakness.

| | Data | Without correction | With correction |
|---|---|---:|---:|
| F@5cm ↑ | NRGBD | 0.921 | **0.994** |
| F@5cm ↑ | 7-Scenes | 0.947 | **0.976** |
| Unnecessary revision ↓ | NRGBD | 15.2 % | **1.3 %** |
| Unnecessary revision ↓ | 7-Scenes | 19.1 % | **5.3 %** |
| Diagnosis Macro-F1 ↑ | NRGBD | 0.786 | **0.830** |

Even after giving the same correction to every compared method, SceneMend has the lowest unnecessary revision rate
(NRGBD: SceneMend 1.3 %, diagnosis-immediate 19.1 %, residual threshold 54.6 %). 900 runs on NRGBD, 1,350 on 7-Scenes.

### 3D Gaussian Splatting memory

The same diagnosis and repair policy is applied to a 3DGS memory. Only the corrupted Gaussians are locally optimised; the rest are frozen.

<p align="center">
  <img src="docs/assets/gs_wipe.gif" width="49%" alt="Corrupted vs repaired 3DGS comparison">
  <img src="docs/assets/gs_orbit.gif" width="49%" alt="Orbit render of the repaired 3DGS">
</p>
<p align="center"><sub>NRGBD breakfast_room. Left: wipe comparison between the corrupted 3DGS and the repair result (right half is the GT image). Right: orbit render.</sub></p>

Held-out view PSNR: original 35.8 dB → corrupted 29.7 dB → **SceneMend 34.5 dB** (full re-optimisation 34.4 dB).

### 🗂️ Datasets

Six datasets with different sensors and scene types, from synthetic indoor scenes through Kinect, iPhone LiDAR, and tabletop objects to scenes with moving people, are run under the same settings.

<p align="center"><img src="docs/assets/dataset_orbit.gif" width="100%" alt="Orbit renders of the fused reference geometry for 6 datasets"></p>

<p align="center"><img src="docs/assets/dataset_gallery.png" width="100%" alt="Input RGB, sensor depth, fused reference geometry, and corrupted memory per dataset"></p>

From left: input RGB, sensor depth, fused reference geometry, corrupted memory (redder is farther from the reference).

| Dataset | Sensor / character | Use |
|---|---|---|
| NRGBD | Synthetic indoor, noise-free poses | 6 evaluation scenes, 3 development scenes |
| 7-Scenes | Kinect; mapping and revisit from two different sequences | 3 evaluation scenes, 4 development scenes |
| ScanNet++ | iPhone LiDAR, ARKit poses | 6 evaluation scenes |
| YCBMultiTrack | Tabletop objects (simulation) | 2 evaluation scenes |
| TUM RGB-D | People sitting and moving | 2 dynamic scenes |
| Bonn RGB-D | Boxes being moved | 2 dynamic scenes |

![datasets](outputs/figures/paper/datasets_grid.png)

<details>
<summary>More figures</summary>

| | |
|---|---|
| ![](outputs/figures/paper/evidence_maps_3d.png) Evidence maps | ![](outputs/figures/paper/occlusion_strip.png) Occlusion → reappearance → repair |
| ![](outputs/figures/paper/gaussian_gallery.png) 3DGS gallery | ![](outputs/figures/paper/failure_case.png) Failure case |

</details>

## 🛠️ Installation

Tested on WSL2 Ubuntu 24.04, CUDA 12.8, miniconda. RTX 50-series GPUs require PyTorch 2.7 or later (cu128).

```bash
bash scripts/setup_env.sh
export SCENEMEND_DATA_ROOT=/path/to/data
bash scripts/run.sh python scripts/00_check_env.py
bash scripts/run.sh python -m pytest tests -q
```

All experiments run within 12 GB of VRAM (VGGT with 16 frames uses about 7.2 GB; every other stage uses under 1 GB).
See [docs/dataset_report.md](docs/dataset_report.md) for the data folder layout.

## 🚀 Quick Start

```bash
R="bash scripts/run.sh python"

# Corrupt → diagnose → selective repair (figures, videos, PLY)
$R scripts/05_demo_repair.py --dataset 7scenes --scene redkitchen --type stale

# 3DGS memory repair
$R scripts/09_gaussian_repair.py --scenes nrgbd:breakfast_room --types stale

# Interactive 3D viewer in the browser
$R scripts/12_export_interactive.py --dataset 7scenes --scene redkitchen --type stale
```

## 🔁 Reproducing Experiments

| Experiment | Command |
|---|---|
| Corruption benchmark, all compared methods | `$R scripts/07_run_benchmark.py` |
| Vulnerability to observation error | `$R scripts/40_observer_error_falsification.py` |
| Observer correction | `$R scripts/41_observer_scene_factorization.py --dataset nrgbd --scenes breakfast_room,green_room` |
| Isolating the contribution of diagnosis | `$R scripts/43_diagnosis_matters.py --dataset nrgbd --scenes breakfast_room,green_room` |
| Selecting the verification coefficient (development scenes) | `$R scripts/50_tune_verification.py` |
| Independent-view verification, all 6 datasets | `bash scripts/run.sh bash scripts/run_verified_revision.sh` |
| Independent-view verification, one dataset | `$R scripts/48_verified_revision.py --dataset nrgbd --scenes breakfast_room,green_room --adaptive-k 6` |
| Per-dataset figures and videos | `bash scripts/run.sh bash scripts/run_verified_figures.sh` |
| Acceptance-coefficient sweep, all datasets | `bash scripts/run.sh bash scripts/run_margin_sweep.sh` |
| Statistical tests and README sweep tables | `$R scripts/54_verified_statistics.py --readme` |
| Dataset gallery, overall summary | `$R scripts/51_dataset_gallery.py`, `$R scripts/52_verified_summary.py` |
| Paper figures | `$R scripts/13_paper_figures.py` |

## 📁 Code Layout

```
scenemend/
├── datasets/        Loaders for 7-Scenes, TUM, Bonn, NRGBD, ScanNet++, DL3DV, KITTI, YCBMultiTrack
├── geometry/        Cameras, voxel hashing, point-to-plane registration
├── models/
│   ├── diagnosis/   Evidence extraction, state diagnosis, observer correction
│   ├── repair/      Evidence accumulation, repair policy, independent-view verification
│   └── memory/      Point memory, preserving update
├── gaussian/        3DGS memory and local optimisation
├── corruption/      Memory corruption, observation corruption, benchmark
├── evaluation/      Chamfer, F-score, RSR, URR, PE
└── visualization/   3D rendering, figures, videos
scripts/             Experiment scripts, run in numbered order
tests/               Unit tests
docs/, reports/      Protocols, results, prior-work analysis
```

## 🔭 Future Work

- Extend evaluation to pose errors that arise on real devices (e.g. ScanNet++ iPhone) and to independent GT meshes.
- Connect the independent-view verification module (`scenemend/models/repair/verification.py`) to the 3DGS memory.
- Combine learned diagnosis and policy with the rule-based ones.

## 📜 License and Attribution

- The VGGT weights `facebook/VGGT-1B` are CC-BY-NC-4.0 (non-commercial). gsplat is Apache-2.0.
- Each dataset is subject to its distributor's terms of use. Scenes in the figures and videos come from 7-Scenes, NRGBD, ScanNet++, YCBMultiTrack, TUM RGB-D, and Bonn RGB-D.
- The figure font is A2Z (에이투지체), distributed under the SIL Open Font License 1.1 (`assets/fonts`). If the font files are missing, matplotlib's default font is used.
- The license for the code in this repository has not been decided yet.
