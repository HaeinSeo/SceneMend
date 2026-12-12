# Experiment Protocol and Metric Definitions

Common conventions: world coordinate frame, distance unit **m**, cameras follow the OpenCV convention (x right, y down, z forward), poses are camera-to-world `T_wc`,
and depth is the distance along the camera z axis (0 = invalid). Default values of all thresholds are in `configs/default.yaml`.

## 1. Controlled Scene-Corruption Benchmark

1. **Mapping**: mapping frames (60 by default) are fused with GT depth and poses via confidence-weighted voxel fusion → clean memory `M*` (2 cm voxels).
2. **Corruption**: `M_c = C(M*)`. Applied only to regions actually visible in the re-observation. 7 types × 3 severity levels, deterministic by seed.
3. **Re-observation stream**: re-observation frames (30 by default) are fed in order and each method updates the memory. All methods receive the same input.
4. **Evaluation**: compared against the reference geometry `G` (fusion of all mapping + re-observation frames). For methods with gating, only stable points at the end of the stream are evaluated.

| Type | Corruption operation | Expected repair behavior |
|---|---|---|
| Geometric Drift | Rigid translation of a region (4/8/14 cm) + rotation (1/2.5/5°) | Displacement ≤ τ_refine: REFINE, otherwise: REPLACE(+INSERT) |
| Incorrect Depth | Depth scale error along the initial observation ray (3/6/10 %) | REFINE / REPLACE |
| Missing Geometry | Region deleted | INSERT |
| Stale Geometry | A copy of the region left in observed free space (ghost) | REPLACE |
| Spurious Geometry | Noise blob in free space (1500/4000/9000 points) | REPLACE |
| Object Movement | Region moved into free space (ghost + missing) | REPLACE + INSERT |
| Temporary Occlusion | Memory untouched; a spherical occluder is synthesized in the 20–60 % segment of the stream | KEEP the occluded region, remove the occluder after occlusion ends |

Region radius 0.25/0.4/0.6 m, number of regions 1/2/3. For each sample we store the Original/Corrupted PLY, GT Error Mask, GT Valid Region, Expected Repair Action,
and Severity (`scripts/04_build_benchmark.py`). GT error status is defined as "does the post-corruption position deviate from the clean geometry by more than 1.5 voxels"
(points that merely slide along the surface are not geometrically wrong).

**Train/eval split**: per scene. 7-Scenes train = chess, fire, heads / validation = office / evaluation = pumpkin, redkitchen, stairs.
Random seeds are derived as `md5(split|scene|type|severity|seed)` so they never overlap across splits.
For 7-Scenes, mapping and re-observation use different sequences of the same scene; single-sequence datasets are split into uniformly sampled frames and the frames in between.

**Real reconstruction vs. artificial corruption**: Sections 1–5 (`docs/results.md`) apply *artificial corruption* to memories built from real RGB-D,
while Section 6 uses *real scene changes* without corruption. The synthetic scenes in the unit tests (`tests/conftest.py`) are for debugging only and do not enter any result table.

## 2. State Labels (GT)

Elements = memory points in the field of view + observation points (subsampled pixels). `observable = in FOV ∧ valid depth exists in the neighborhood window ∧ not occluded (r ≥ −τ_r)`.

| Element | Label | Condition |
|---|---|---|
| Memory point | STALE | corrupted point ∧ observable |
| | VALID | uncorrupted point ∧ observable |
| | UNCERTAIN | otherwise (points outside the FOV are excluded from scoring) |
| Observation point | VALID | an uncorrupted memory point exists within 1–2 voxels |
| | NEW | no such point ∧ observation confidence ≥ `insert_min_conf` |
| | UNCERTAIN | no such point ∧ low-confidence observation |

Action labels: STALE memory points get REFINE/REPLACE as determined by the corruption type, NEW observation points get INSERT, everything else KEEP.

## 3. Metrics

### Geometry reconstruction
- `Accuracy = mean_{p∈M} d(p,G)`, `Completeness = mean_{g∈G} d(g,M)`, `Chamfer = (Acc + Comp)/2` (distances truncated at 0.5 m)
- `F-score@δ = 2PR/(P+R)`, `P = |{p: d(p,G)<δ}|/|M|`, `R = |{g: d(g,M)<δ}|/|G|`, δ ∈ {2 cm, 5 cm}
- Corrupted-region F-score: computed only on points within (radius + 10 cm) of the corruption/ghost region centers
- Depth Error: AbsRel·RMSE·δ<1.25 for VGGT, rendered depth L1 for 3DGS (pixels with valid GT depth ∧ α>0.5)

### Selective repair — the slides give no formulas, so we fixed them as follows
- Error elements `E` = corrupted memory points ∪ deleted (missing) GT points. Corrupted points that are already within δ_r of `G` right after corruption are excluded.
- Observable `E_obs`: a corrupted point is in the FOV, has valid depth, and is not occluded in at least one re-observation view; a missing point is observed as a surface in at least one view.
- `repaired(e)`: a corrupted point is **removed or its final position is within δ_r of G**; a missing point **has a point within δ_r in the final memory**.
- **RSR** `= |{e∈E_obs : repaired(e)}| / |E_obs|` ↑ (δ_r = 5 cm)
- Valid points `V` = uncorrupted original memory points (tracked by unique ID).
- **URR** `= |{p∈V : removed ∨ ‖x_t(p) − x_{t-1}(p)‖ > ε_move}| / |V|` ↓ (ε_move = 2 cm)
- **PE** `= mean_{p∈V} min(‖x_t(p) − x_{t-1}(p)‖, d_cap)`, removed points count as d_cap ↓ (d_cap = 10 cm)

Note: `E_obs` is defined broadly as "observed at least once". Since evidence gating requires several consistent observations, errors seen only once or twice
enter the RSR denominator but are not repaired. Hence the RSR upper bound of gated methods is below 1, in exchange for a lower URR (Ablation E shows this trade-off).

### Scene state diagnosis
Element-level 4-class confusion matrix (rows GT, columns prediction) → per-class Precision/Recall/F1, Macro-F1 (averaged over classes with support).

### 3DGS rendering
PSNR, SSIM (11×11 Gaussian window), LPIPS (VGG). Computed on re-observation frames not used for optimization (1 of every 4 held out).
Appearance preservation error: mean absolute change in color, opacity, and log-scale of valid Gaussians.

### System efficiency
Peak GPU memory (`torch.cuda.max_memory_allocated`), VGGT inference time, per-frame update time, 3DGS optimization and rendering time.

## 4. Baselines

| ID | Name | Structural update | Category |
|---|---|---|---|
| B0 | No Update | none | own implementation |
| B1 | Naive Full Update | clear memory in the FOV and replace with the current observation | own implementation |
| B2 | Geometric Fusion | projective-correspondence fusion + insertion of unexplained observations, no deletion | own implementation |
| B3 | Threshold-Based Selective | delete if \|residual\| > τ (no sign/occlusion distinction) | own implementation |
| B4 | Diagnosis-Based | 4-state diagnosis followed by immediate execution | own implementation |
| B5 | Evidence-Gated Repair | B4 + evidence accumulation, gating, tentative insertion | own implementation |
| B6 | SceneMend + Preservation | B5 + λ_pres preservation update + duplicate prevention | own implementation |
| B7 | SceneMend + 3DGS | B6 decisions applied to Gaussians + local optimization | own implementation (gsplat rasterizer) |

The 3DGS comparison (Original / Corrupted / Full-Scene / Selective / SceneMend) uses the same re-observation images and the same number of optimization iterations.
Full-Scene Update is the standard retraining scheme: insert unexplained observations, re-optimize all Gaussians, and remove those that became transparent.

## 5. Ablations

| Experiment | Comparison | Implementation |
|---|---|---|
| A Multi-Evidence | Geometry / +Visibility / +Observation / All | restrict evidence groups in the rule-based diagnosis (`--suite ablation_evidence`) |
| B Diagnosis | Without / With | B3 vs B4 (both execute immediately; the only difference is the diagnosis) |
| C Repair Policy | Full / Selective | B1 vs B6 |
| D Preservation | λ_pres ∈ {0, 1, 4, 8, 32} | 1 = standard fusion without the preservation term (`--suite ablation_preservation`) |
| E Evidence Threshold | θ_E ∈ {0, 0.5, 1, 1.5, 2.5, 4} | (`--suite ablation_threshold`) |
| G Coherent Evidence | with/without spatial coherence evidence (B5, B6) | per-block (0.12 m) `c = violation ratio × sign consistency` (`--suite ablation_coherence`) |
| F Scene Representation | Point Cloud / 3DGS | same structural update, with/without appearance optimization (`scripts/09`) |

Ablations A, D, E, and G run on the 7 types at severity 2 × 3 evaluation scenes (the Baseline table covers severities 1–3).

## 6. Real Scene Changes (Bonn / TUM)

The memory is built from the first 15 % of the sequence and the last 15 % is fed as re-observation. The evaluation sets are defined by the sensor depth of the post-change views (k = 3).

- `S` (genuinely stale geometry): initial memory points that are seen-through in at least k post-change views and never observed as a surface → **Stale Removal**
- `N` (new geometry): points of the post-change reference geometry farther than 5 cm from the initial memory → **New Coverage**
- `V` (still valid): initial memory points observed as a surface in at least k views and never seen-through → **Unnecessary Revision, PE**

In Bonn, people move and there are motion-capture pose/depth registration errors, so `V` itself is noisy. Read it as a comparison between methods rather than absolute values.

## 7. VGGT Observation Experiment (RGB-only re-observation)

The memory is built from sensor RGB-D, and re-observation uses RGB only. 4 mapping frames with known depth (anchors) are fed to VGGT together with the re-observation frames,
and the scale is set by `s = median(D_gt/D_pred)` (anchors only). GT depth of the re-observation frames is used only for evaluation.
To match VGGT depth noise, `τ_valid_min` and `τ_refine` are doubled. Results with sensor-depth observation on the same samples are reported alongside.

## 8. Reproduction

```bash
bash scripts/run_all_experiments.sh            # everything (3–4 hours)
bash scripts/run_all_experiments.sh baselines report
```
Every run records the final config, command, and timestamp in `outputs/runs/<name>/config.yaml`. Seed is `seed: 0`.
