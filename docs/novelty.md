# Novelty Summary and Position Relative to Prior Work

This document organizes "what is new" as claim → evidence (run results from this repository) → difference from the closest prior work.
All numbers are local measurements from [results.md](results.md). Claims with weak evidence are listed separately in Section 6.

## What Can and Cannot Be Claimed (as of the 4th revision)

**Contributions with sufficient evidence**
1. *Problem setting and metrics* — a benchmark that measures memory updates jointly by recovery rate (RSR) and unnecessary revision rate (URR) / preservation error (PE). Under existing metrics (Chamfer, F-score) B4 and B6 look similar, but their URR is 30 % vs 4 %.
2. *Signed free-space evidence* — visibility evidence alone brings URR 31 % → 7.6 % and state Macro-F1 0.45 → 0.72 (Ablation A).
3. *Spatial coherence evidence* — RSR 0.873 → 0.920, corrupted-region F@5cm 0.897 → 0.934, URR +0.4 pp (Ablation G). The coherence score distributions of real error points and noise are clearly separated.
4. *Evidence gating + preservation update* — θ_E and λ_pres trace the RSR–URR trade-off curve, and B6 sits at its knee. RSR 0.909 ± 0.002 over 3 seeds.
5. *Representation-agnostic memory* — the same policy on 3DGS yields the same image quality as Full-Scene re-optimization (34.5 vs 34.4 dB) with a higher recovery rate (0.86 vs 0.80) and half the displacement (NRGBD).
6. *Against an external baseline* — lower unnecessary revision and higher F@5cm than Open3D TSDF fusion on all 4 real-change sequences.

**Not yet claimable**
- "Better than state-of-the-art 3DGS update methods" — on CL-Splats' own data (Level-1, 4 samples) overall PSNR is ahead (29.95 vs 28.01 dB) but preservation of unchanged regions is behind (34.6 vs 35.6 dB); the sample is small and the prior models differ.
- "Updates locally in 3DGS too" — on object-centric 360° scenes, 70–85 % of the Gaussians were touched, making it effectively a full update. Since preservation is the central claim, this is the most painful counterexample.
- "Learning-based diagnosis is effective" — worse than rule-based on the evaluation scenes (Macro-F1 0.66 vs 0.79).
- "Works with RGB-only" — RSR 0.60 with VGGT depth observations.
- "Robust to pose error" — URR on TUM and ScanNet++ is 19–31 %.

## One-Sentence Summary

> Recast the update of a persistent 3D memory not as "how to fuse new observations" but as **"is there enough evidence to repair this memory"**,
> and repair only the errors while barely touching valid structure, using signed free-space evidence that separates *absence of observation* from *contradiction with observation*,
> accumulation of spatially coherent evidence, and risk-asymmetric gating. And measure that "not touching" from the start with metrics (URR, PE).

## 1. Problem Setting: Evidence-Gated Scene Revision

- **Claim**: existing online reconstruction, SLAM, and 3DGS update methods measure only recovery quality (Chamfer, PSNR), not *how much they damaged parts that did not need repair*.
  SceneMend decomposes the update into (diagnosis → decision → preservation update) and reports the repair success rate (RSR) **together with** the unnecessary revision rate (URR) and preservation error (PE).
- **Evidence**: in the Baseline table, B4 (diagnosis with immediate execution) and B6 look similar on Chamfer/F-score alone, but their URR differs by an order of magnitude.
  In other words, existing metrics cannot see a "silently degrading memory".
- **Difference from prior work**: CL-Splats and 3DGS-CD detect changed regions and update locally, but their evaluation is centered on rendering quality. PERSIST uses a persistent 3D state but has no error diagnosis.

## 2. Signed Free-Space Evidence: "Not Seen ≠ Wrong"

- **Claim**: giving a **sign** to the residual between a memory point and the current observation (seen-through `r>0` / occluded `r<0`) separates three cases within a single frame —
  agreement (VALID), contradiction (STALE), undecidable (UNCERTAIN). An unsigned residual threshold deletes occluded valid structure.
- **Evidence**: Ablation A — change in URR and state Macro-F1 when visibility evidence is added on top of Geometry only. Occlusion experiment (`figures/paper/occlusion_strip`).
- **Difference**: free-space carving in TSDF-style methods carves immediately on contradicting evidence. SceneMend uses the same signal only as *evidence* and leaves execution to the gating.

## 3. Spatial Coherence Evidence (Coherent Evidence) — the key addition of this revision

- **Claim**: real geometric errors (drift, incorrect depth, ghosts) shift **an entire surface patch in the same direction**, whereas sensor noise, boundary pixels, and pose errors
  are scattered or have mixed signs. The per-block score `c = (violation ratio) × (sign consistency |Σr|/Σ|r|)` separates the two.
  Isolated small inconsistencies with low `c` are excluded from STALE, and high `c` raises the evidence weight of a single frame.
- **Evidence**:
  - Distribution: `figures/paper/coherence_hist` — violations of truly corrupted points concentrate at `c≈1`, while violations of valid points spread evenly over 0–1.
  - Effect: Ablation G — on B6, RSR 0.871 → 0.918, corrupted-region F@5cm 0.899 → 0.936, URR 3.7 % → 4.1 %. Same direction on B5 (RSR 0.870 → 0.915).
    Recovery degrades gracefully as the threshold increases (θ_E=4: 1st revision 0.32 → 0.70).
- **Why it is new**: temporal evidence accumulation alone (observing the same point multiple times) cannot repair regions that are rarely re-observed. Spatial coherence uses **multiple points within one frame**
  as independent witnesses so that the threshold is reached with few re-observations — the point is putting temporal and spatial evidence into a single gate.
- **Difference**: change detection work groups 2D feature differences into masks (object level). Here the *sign consistency* of 3D residuals is used as an evidence weight (no learned or segmentation model required).

## 4. Risk-Asymmetric Gating and the 4 Actions

- **Claim**: deletion (REPLACE) is irreversible, insertion (INSERT) is reversible. Hence deletion and correction require high accumulated evidence (θ_E) and evidence ratio,
  while insertions are first added as *tentative points* and promoted with a lower threshold. With insufficient evidence, KEEP is the default.
- **Evidence**: Ablation E (θ_E sweep) traces the RSR–URR curve (`figures/paper/pareto_rsr_urr`). Separating the insertion threshold raised missing-region RSR 0.66 → 0.92.
- **Difference**: iterative refinement in the style of Solv3R re-solves all regions. Here the action itself is the output of the diagnosis.

## 5. Representation-Agnostic Memory: a Single Policy for Points and 3D Gaussians

- **Claim**: with a unique ID and an evidence accumulator on each memory element, the same diagnosis and decisions apply unchanged to point memory and 3DGS. For 3DGS we add
  (a) local optimization that solves only the changed Gaussians, (b) a soft preservation loss on neighboring valid Gaussians + hard freezing of the rest, and (c) an arbitration where
  **"suspect Gaussians" whose evidence falls short of the threshold are not deleted; the photometric loss decides their opacity**.
- **Evidence**: 3DGS table — at the same image quality as Full-Scene Update, the displacement of valid Gaussians is smaller. Ablation F.
- **Difference**: CL-Splats locally optimizes the Gaussians in changed regions (closest work). SceneMend first makes structural decisions (delete/correct/insert) from geometric evidence,
  and leaves only elements with ambiguous evidence to photometry. No direct comparison experiment yet (Section 7).

## 6. Controlled Scene-Corruption Benchmark and Real-Change Protocol

- 7 corruption types × 3 severity levels, element-level GT (error mask, expected action), and unique-ID tracking compute RSR/URR/PE exactly.
- To compensate for the limits of artificial corruption, we also provide a protocol that defines evaluation sets from sensor depth **before and after real changes** (Bonn, TUM) without corruption.

## 7. Likely Weaknesses Under Review (honest assessment)

1. **Comparison with external methods is not yet fair.** Open3D TSDF (4 real-change sequences) and the public CL-Splats code (8 NRGBD samples) were run and put in the tables.
   Against TSDF we are consistently ahead on preservation and F-score but lose stale-geometry removal on 1 of 3 sequences. The CL-Splats comparison is outside that method's assumptions (memory corruption, our 3DGS injected, asymmetric depth usage,
   no tuning), so it does not support a claim of "winning". Passing review requires a **bidirectional comparison on CL-Splats' own data** and a comparison with online 3DGS SLAM (SplaTAM/MonoGS).
2. **The learning-based module does not beat the rule-based one** (evaluation-scene state Macro-F1 0.66 vs 0.79, even after increasing the training scenes to 6). The Transformer architecture from the slides is implemented and trained, but the current best performance is rule-based.
   The paper should either (a) present the rule-based method as the main method with the learned module as an appendix, or (b) greatly increase training data and re-validate.
3. **Using VGGT depth as observation drops the recovery rate substantially** (RSR 0.91–0.93 → 0.60). The claim "also works with RGB-only" cannot be made yet.
4. **The benchmark corruptions are spherical-region based**, which differs from the real error distribution. The real-change experiment compensates, but with only 4 scenes.
5. **The 3DGS experiment scale** is small (3 scenes, no densification or SH). On TUM, even the Original image quality is low.
6. Statistics: only the Baselines use 3 seeds (RSR 0.909 ± 0.002). The remaining experiments use 1 seed and few scenes.
7. Five extensions intended to raise performance further (observation registration, rigid REFINE, self-calibrating thresholds, wider registration range, evidence pooling) failed to push the RSR–URR trade-off curve outward — this appears to be a limit of the rule-based design; URR on data with large pose error and tangential drift remain unresolved.

## 8. Recommended Structure for the Paper

| Section | Content | Evidence in this repository |
|---|---|---|
| Method | signed evidence → coherence evidence → gating → preservation update → 3DGS arbitration | `models/diagnosis`, `models/repair`, `models/memory`, `gaussian` |
| Benchmark | 7 corruption types, RSR/URR/PE definitions | `corruption`, `experiment_protocol.md` |
| Main result | B0–B6 + Pareto curve | results Section 1, `paper/pareto_rsr_urr` |
| Ablation | A (evidence) · E (threshold) · D (preservation) · G (coherence) | results Section 3 |
| 3DGS | B7, Ablation F | results Section 4 |
| Real change | Bonn / TUM | results Section 6 |
| Limitation | items 1–6 of Section 7 | `implementation_status.md` |
