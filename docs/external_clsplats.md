# External Comparison: CL-Splats Official Code (ICCV 2025)

Written 2026-11-13. All numbers in this document were measured on this PC (source logs and CSVs are listed alongside).

## 1. Summary

* The official repository <https://github.com/jan-ackermann/cl-splats> (commit `587fffc207f9c7cbb348f35e6d1d223d007eab69`, 2026-06-12) was
  installed and run on an RTX 5070 Ti Laptop (12 GB, sm_120) **without any source modifications**. The repository's Level-1 `add` demo also ran to completion.
* On our scenes (NRGBD `breakfast_room`, `green_room` × `stale / object_move / missing / drift`, severity 2),
  we ran the CL-Splats t1 update with the corrupted 3DGS as the t0 scene and the 24 revisit training frames as t1 observations, and evaluated on 8 held-out views.
* **Result: in this setting, CL-Splats did not recover the corruption.** At the repository default (100 iters) the output is nearly identical to the input (mean PSNR 29.68 → 30.07),
  and increasing the iteration count makes it worse (400 iters 26.67, 3000 iters 20.77). On the same input, Full-Scene Update reaches 34.41 and SceneMend+3DGS 34.48.
* Causes (confirmed directly in Section 4): (a) the active Gaussians selected by change detection + lifting barely overlap with the actually corrupted Gaussians (recall 0–2%),
  (b) constraint pruning on the active set deletes healthy Gaussians as iterations proceed. Disabling pruning removes the degradation.
* **Caution: read Section 6 before citing this as an "official code comparison".** It was run via a driver that calls the repository classes rather than the official CLI,
  the repository itself states it is a "public reimplementation that may differ from the paper implementation", and our input differs from the setting this method assumes.

## 2. What the official code requires (verified by reading the code)

| Item | Details |
|---|---|
| Input format | (1) COLMAP working folder `images/` + `sparse/0/{cameras,images,points3D}.bin|txt` (PINHOLE/SIMPLE_PINHOLE only). Timesteps are distinguished by the `day_<t>_` prefix in image names. (2) Blender/NeRF-Synthetic `transforms_train.json` (+ change folders such as `add/`) |
| Existing 3DGS checkpoint | **Cannot be given via the CLI.** `cl-splats-train` always trains the t0 scene directly from a point cloud. The PLY loader (`clsplats.history.load_raw_ply`, standard Inria attribute names `x,y,z,f_dc_*,f_rest_*,opacity,scale_*,rot_*`) is only used by `cl-splats-eval`/`cl-splats-history` |
| Change detection | DINOv2 ViT-B/14 (`torch.hub facebookresearch/dinov2 dinov2_vitb14`, auto-downloaded, about 330 MB). Patch-feature cosine similarity between the current model rendering and the new image < `change.threshold` (0.8) |
| 2D→3D lifting | Depth-Anything-V2-Small (`depth-anything/Depth-Anything-V2-Small-hf`, HuggingFace). Monocular depth is aligned to the rendered depth, then changed pixels are back-projected to activate nearby Gaussians. **Sensor depth is not used** (the depth input path was removed in the latest commit) |
| Camera | Represented by FoV only → principal point fixed at the image center `((W-1)/2, (H-1)/2)`. NRGBD matches exactly with cx=319.5, cy=239.5 (asserted in the driver) |
| Rasterizer | `gsplat` (pip, 1.5.3). CUDA kernels are JIT-compiled with `nvcc` on first run. Builds without issues on torch 2.11.0+cu128 / CUDA 12.8. Inria `diff-gaussian-rasterization` is not needed |
| Run command | `cl-splats-train --data-path <dir> [--change-type add] [--eval] [train.iters_per_timestep=N ...]` |
| Output | With `history.log_history=true`: `outputs/gaussians_time_<t>.ply` (standard 3DGS PLY, gsplat exporter) + `outputs/history/`; with `--eval`: PSNR/SSIM and rendered images |

## 3. Environment

| | |
|---|---|
| OS | Windows 11 + WSL2 Ubuntu 24.04.4 (kernel 6.18.33.2-microsoft-standard-WSL2) |
| GPU / driver | NVIDIA GeForce RTX 5070 Ti Laptop 12 GB / 610.47, CUDA toolkit 12.8 (nvcc 12.8.93) |
| conda env | `clsplats` (Python 3.11.18) — separate from the `scenemend` environment. Caches (DINOv2, Depth-Anything, gsplat build) are kept only inside `~/miniconda3/envs/clsplats/_cache` |
| Main packages | torch 2.11.0+cu128, torchvision 0.26.0+cu128, gsplat 1.5.3, transformers 5.22.2, torchmetrics 1.9.0, numpy 1.26.4, hydra-core 1.3.8, omegaconf 2.3.1, scipy 1.17.1, pillow 13.0.0, plyfile 1.1.3, wandb 0.31.0 |
| Repository location | `../third_party/cl-splats` (`pip install -e '.[train,gsplat]'`). No tracked-file changes per `git status`; the only addition is the `_agent/` folder |

Installation was done in a previous session (Python 3.11 instead of the README's 3.10; the README states 3.13 was also verified).
This session reused that environment as-is, and all runs below were re-executed in this session.

## 4. What was run and the results

### 4.1 Repository demo (Level-1 `add`, only 234 MB of HuggingFace `ackermannj/cl-splats-dataset` downloaded)

```bash
bash ../third_party/cl-splats/_agent/run_timed.sh run4_verify_3000 \
  cl-splats-train --data-path data/Blender-Levels/Level-1 --change-type add --eval --white-background \
  train.iters_per_timestep=3000 train.log_interval=500 history.log_history=true
```

| Run | t1 PSNR / SSIM (25 views) | Total time | nvidia-smi peak | Source |
|---|---|---|---|---|
| 3000 iters (this session) | 29.58 dB / 0.9809 | 223 s | 3679 MiB | `_agent/run4_verify_3000.log` |
| 3000 iters (previous session) | 29.83 dB / 0.9814 | 196 s | 3639 MiB | `_agent/run2_3000.log` |
| Default 100 iters (previous session) | 14.91 dB / 0.8825 | 209 s | 3581 MiB | `_agent/run1_default.log` |

The default `iters_per_timestep=100` trains the t0 scene for only 100 iterations as well, so it is a smoke-test value (14.91 dB above). The repository does not fix the random seed, so values vary slightly between runs.
The full dataset (Levels 1–3, real scenes) was not downloaded and the paper's table numbers were not reproduced.

### 4.2 Runs on our scenes

```bash
# 1) Export (env scenemend)  → outputs/clsplats/<scene>_<type>/{corrupted.ply, images/, cameras.json, gt_error.npy}
bash scripts/run.sh python scripts/14_clsplats_export.py --types stale,object_move,missing,drift

# 2) CL-Splats t1 update (env clsplats). Iterations 100 / 400 / 3000, 8 samples
bash ../third_party/cl-splats/_agent/run_bench_all.sh "100 400 3000" \
  nrgbd_breakfast_room_stale nrgbd_breakfast_room_object_move nrgbd_breakfast_room_missing nrgbd_breakfast_room_drift \
  nrgbd_green_room_stale nrgbd_green_room_object_move nrgbd_green_room_missing nrgbd_green_room_drift
#    (internally: source _agent/env.sh; python -P _agent/run_benchmark.py outputs/clsplats <iters> <samples...>)
#    → clsplats_i<iters>.ply / .json in each sample folder,  log _agent/bench_i<iters>.log

# 3) Evaluation (env scenemend)  → outputs/metrics/external/clsplats.csv, clsplats_summary.csv, log outputs/logs/15_clsplats_eval.log
bash scripts/run.sh python scripts/15_clsplats_eval.py
```

Setup: `make_spec(cfg, "nrgbd", <scene>, 60, 32)`, `cfg.memory.voxel_size = cfg.gaussian.voxel_size`, severity 2,
seed = `sample_seed(spec.name, ctype, 2, 0, "test")`, `split_revisit` gives 24 training / 8 held-out views (640×480).
All variants are evaluated with the same code: `evaluate_gs` (our `render_gaussians`) + `geometry_metrics` (Gaussian centers vs `scene.ref.xyz`).

**Mean over 8 samples** (`outputs/metrics/external/clsplats_summary.csv`)

| variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth L1 (cm) ↓ | Chamfer (cm) ↓ | F@5cm ↑ | error_removed ↑ | missing_filled ↑ | valid_disturbed ↓ | Time (s) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original (upper bound) | 35.76 | 0.975 | 0.127 | 0.80 | 0.87 | 0.998 | – | – | – | – | – |
| corrupted (common input) | 29.68 | 0.956 | 0.148 | 2.05 | 1.13 | 0.984 | 0.000 | 0.191 | 0.0003 | – | – |
| CL-Splats 100 iters (repository default) | 30.07 | 0.958 | 0.144 | 2.05 | 1.13 | 0.984 | 0.000 | 0.223 | 0.0003 | 9.2 | 3384 |
| CL-Splats 400 iters (same budget as ours) | 26.67 | 0.938 | 0.182 | 2.13 | 1.15 | 0.984 | 0.002 | 0.260 | 0.0070 | 14.8 | 3373 |
| CL-Splats 3000 iters | 20.77 | 0.857 | 0.286 | 3.64 | 1.19 | 0.982 | 0.015 | 0.247 | 0.0287 | 71.3 | 3390 |
| Full-Scene Update (400 iters) | 34.41 | 0.969 | 0.143 | 0.80 | 1.23 | 0.983 | 0.589 | 1.000 | 0.0022 | 7.0 | 549 |
| SceneMend + 3DGS (400 iters) | 34.48 | 0.969 | 0.137 | 0.84 | 0.90 | 0.996 | 0.678 | 0.943 | 0.0017 | 7.7 | 585 |

error_removed is averaged over 6 samples (stale, object_move, drift), missing_filled over 4 samples (object_move, missing). See the `scripts/15_clsplats_eval.py` docstring for column definitions.

**Requested default setup: `breakfast_room`** (full per-sample rows in `outputs/metrics/external/clsplats.csv`)

| type | variant | PSNR | SSIM | LPIPS | Depth L1 (cm) | Chamfer (cm) | F@5cm | Time (s) | VRAM (MB) | Gaussian count |
|---|---|---|---|---|---|---|---|---|---|---|
| stale | corrupted | 30.88 | 0.964 | 0.139 | 4.03 | 1.16 | 0.986 | – | – | 211,674 |
| stale | CL-Splats 100 | 30.99 | 0.964 | 0.137 | 3.93 | 1.17 | 0.986 | 10.2 | 3024 | 211,674 |
| stale | CL-Splats 400 | 25.94 | 0.935 | 0.191 | 4.13 | 1.19 | 0.986 | 15.8 | 3024 | 206,128 |
| stale | CL-Splats 3000 | 21.84 | 0.880 | 0.260 | 7.15 | 1.24 | 0.983 | 72.8 | 3024 | 199,892 |
| stale | full | 34.18 | 0.968 | 0.136 | 0.75 | 1.18 | 0.990 | 9.9 | 423 | 215,260 |
| stale | scenemend | 34.23 | 0.969 | 0.129 | 0.78 | 0.97 | 0.996 | 8.0 | 449 | 208,721 |
| object_move | corrupted | 29.30 | 0.942 | 0.154 | 1.85 | 1.72 | 0.968 | – | – | 207,350 |
| object_move | CL-Splats 100 | 29.28 | 0.943 | 0.149 | 1.89 | 1.71 | 0.968 | 8.4 | 2974 | 207,350 |
| object_move | CL-Splats 400 | 23.88 | 0.917 | 0.202 | 2.04 | 1.74 | 0.968 | 14.6 | 2976 | 202,285 |
| object_move | CL-Splats 3000 | 19.04 | 0.847 | 0.287 | 2.91 | 1.78 | 0.965 | 64.4 | 2974 | 195,832 |
| object_move | full | 34.03 | 0.967 | 0.139 | 0.74 | 1.18 | 0.990 | 6.7 | 504 | 211,493 |
| object_move | scenemend | 34.13 | 0.968 | 0.131 | 0.78 | 0.97 | 0.997 | 7.8 | 531 | 204,939 |

Definition of time and VRAM
* CL-Splats: detection + lifting (about 7–8 s) + optimization. DINOv2 and Depth-Anything loading time is excluded; VRAM is `torch.cuda.max_memory_allocated`.
  For the whole process, wall-clock time for running the 8 samples was 118 s / 159 s / 613 s (100 / 400 / 3000 iters), nvidia-smi peak about 6.26 GB
  (including about 0.57 GB used by other processes). It runs comfortably within 12 GB.
* Our methods: `total_time_s`, `peak_vram_mb` from `run_gs_method`.

### 4.3 Why it gets worse — diagnosis (`_agent/diagnose.py`, log `_agent/diagnose.log`)

Results from inspecting 4 samples with CL-Splats' own detector, lifter, and renderer.

| Sample | Change-mask pixel ratio (view mean) | Active Gaussians | Actually corrupted Gaussians | Overlap | Recall | Own-renderer held-out PSNR: input / 100 / 400 / 3000 | 400 iters, constraint pruning off (diagnostic) |
|---|---|---|---|---|---|---|---|
| breakfast_room stale | 0.318 | 14,629 | 4,324 | 93 | 0.022 | 30.88 / 30.98 / 25.94 / 21.84 | 31.05 |
| breakfast_room object_move | 0.317 | 13,818 | 6,692 | 3 | 0.000 | 29.29 / 29.28 / 23.88 / 19.04 | 29.42 |
| green_room stale | 0.302 | 25,999 | 4,625 | 15 | 0.003 | 35.49 / 35.54 / 32.30 / 22.05 | 35.71 |
| green_room object_move | 0.352 | 23,287 | 4,116 | 0 | 0.000 | 26.44 / 26.85 / 27.54 / 21.14 | 30.18 |

Confirmed facts
1. **The evaluation adapter does not affect the results.** PSNR measured with CL-Splats' own renderer matches our `render_gaussians` to two decimal places
   (e.g., 30.88 / 30.98 / 25.94 / 21.84 vs 30.88 / 30.99 / 25.94 / 21.84). The degradation is not due to PLY conversion or renderer differences.
2. **It fails to locate the changes.** The DINOv2 mask marks roughly 30–35% of the frame as changed, and the Gaussians activated by lifting (7–10% of all)
   barely overlap the actually corrupted Gaussians (recall 0–2%). As a result, ghost (stale) structures remain untouched (error_removed ≈ 0).
3. **The degradation comes from the constraint pruning step.** In the same 400-iter update, disabling only `_constraint_prune_step` removes the degradation (last column of the table above).
   In the code, the sphere/OBB fitted to the active set is built from the 5–95% quantiles + 2 cm margin, and active Gaussians that stay outside it for 3 consecutive checks are deleted, after which the fit is redone on what remains.
   When the active set is scattered across the whole room, this process repeats and keeps deleting healthy Gaussians (active 14,629 → 2,847 after 3000 iters; valid_disturbed 0.03).
4. With default settings, densification starts at iteration 500, so no new Gaussians are created in the 100- and 400-iter runs (missing regions cannot be filled).

Conjectures (not verified)
* The wide mask may be because the appearance difference between our 3DGS rendering (SH order 0, 1.5 cm voxel initialization, 1500 training iters) and the real images is treated as change at threshold 0.8.
* Ghost Gaussians may fail to activate because the lifter back-projects using the **depth of the new observation** and applies a depth-agreement condition (±5 cm + 5%).
  Ghosts floating in empty space do not match the surface depth of the new observation.
* Tuning `change.threshold`, `lifter.*`, `constraints.*` could help, but **nothing was tuned** (the goal was a default-setting comparison).

## 5. Deviations from the default setup (complete list)

| # | Deviation | Reason |
|---|---|---|
| 1 | Driver `_agent/run_benchmark.py` used instead of the official CLI. Our corrupted 3DGS is injected via `load_raw_ply` → `CLGaussians(spatial_lr_scale=scene_extent)` and only `prepare_timestep(1)` → `train()` → `export_ply()` are called. Repository source is unmodified | The CLI always trains the t0 scene directly, so there is no way to supply an existing 3DGS as "before" |
| 2 | t0 training skipped. No t0 images given either | "Before" must be fixed to our corrupted 3DGS for a same-input comparison |
| 3 | `CameraInfo` constructed directly from `cameras.json` (K, T_wc) instead of COLMAP/Blender files (R = R_cw^T, T = t_cw, FoV = 2·atan(size / 2f), timestep=1) | Poses and intrinsics already exist, so running COLMAP is unnecessary. Same object the reader would produce |
| 4 | `train.iters_per_timestep`: 400 and 3000 run in addition to 100 (default) | 400 = our `gaussian.repair_iters`, 3000 = the value at which the demo converged properly. All three are reported |
| 5 | `train.num_times=2`, `train.log_interval` changed, `wandb_mode=disabled` | Needed to make t1 recognized as a CL step, plus logging settings. No effect on results |
| 6 | `random` / `numpy` / `torch` seeds fixed to 0 | The repository does not fix seeds. For reproducibility |
| 7 | Input 3DGS is produced by our pipeline (RGB-D initialization, SH order 0, about 200–270k Gaussians, synthetic corruption), not trained by CL-Splats | The comparison setting itself |
| 8 | t1 observations are 24 revisit images sweeping the room, not a few images around the change. The 8 held-out views are not given to CL-Splats | Our benchmark's revisit protocol |
| 9 | Evaluation done with our `render_gaussians`. Color is `0.5 + C0·f_dc` clipped to [0,1] | All methods evaluated with the same code. Confirmed to match the own renderer in 4.3 item 1 |
| 10 | Python 3.11 (README recommends 3.10) | Reusing the environment built in a previous session |

All other hyperparameters (`change.*`, `lifter.*`, `constraints.*`, learning rates, densification) are the `configs/cl-splats.yaml` defaults.

## 6. What to know before citing

1. **The repository itself states it is a reimplementation.** README Disclaimer: "Parts of this public reimplementation were developed and verified with the help of Claude ...
   discrepancies with the original paper implementation may exist." There is no guarantee it is the code that produced the paper numbers.
   The README strikes through the "local-optimization CUDA kernels" item, and the public code implements local optimization via gradient masking.
2. **The execution path is not the official CLI.** The repository classes were called without modification, but the path "inject an existing 3DGS and run only t1" is not a usage provided by the authors.
   In a paper, it is accurate to write something like "modules of the official public code (commit 587fffc) were used, with our 3DGS injected as the initial scene".
3. **The setting is unfavorable to this method.** CL-Splats assumes a 3DGS it trained itself and real scene changes (changes visible in new images).
   Our benchmark **synthetically corrupts the memory side**, not the scene, and the rendering quality and distribution of the input 3DGS differ as well. The detection threshold was not adapted to our data.
4. **Difference in depth usage.** Our methods (full, scenemend) use sensor depth for the structural update and the loss. CL-Splats uses only RGB and monocular depth. Depth L1 and geometry metrics should be read with this in mind.
5. **Scale.** 2 scenes × 4 corruption types × 1 seed = 8 samples; CL-Splats was run once per setting (seed 0). Variance was not measured.
6. The 3000-iter result being worse than 100 iters is contrary to the usual expectation that "more iterations help", so it is fair to report all three settings in the table, or at least the default (100 iters) together with 400 iters.

## 7. What failed / what was not done

* No build or installation failures (including the gsplat JIT build).
* One mistake during the work: initially cloned fresh into `../external/cl-splats`, then deleted it after confirming the previous session's installation existed (nothing left behind).
* Feeding our corrupted 3DGS through the official CLI alone was impossible (Section 2).
* Not done: reproducing paper benchmark numbers, downloading the full dataset, tuning CL-Splats hyperparameters, running the `spurious` / `incorrect_depth` types, multiple seeds.

## 8. Files

| Path | Contents |
|---|---|
| `scripts/14_clsplats_export.py` | Sample export (corrupted.ply, images/, cameras.json, gt_error.npy) |
| `scripts/15_clsplats_eval.py` | Evaluation of CL-Splats output + our methods → `outputs/metrics/external/clsplats.csv` |
| `outputs/metrics/external/clsplats.csv`, `clsplats_summary.csv` | 56 per-sample rows / per-variant means |
| `outputs/logs/15_clsplats_eval.log` | Evaluation log |
| `outputs/clsplats/<scene>_<type>/clsplats_i{100,400,3000}.{ply,json}` | CL-Splats output with time and VRAM |
| `../third_party/cl-splats/_agent/run_benchmark.py`, `run_bench_all.sh`, `env.sh` | t1 update driver and run wrapper |
| `../third_party/cl-splats/_agent/diagnose.py`, `run_diag.sh`, `diagnose.log` | Diagnosis of 4.3 |
| `../third_party/cl-splats/_agent/bench_i*.log`, `run4_verify_3000.log` | Run logs |

`outputs/clsplats/` also contains `clsplats_out.ply`, `clsplats_stats.json` and the `spurious`, `incorrect_depth` folders left by a previous session. They are not used for any numbers in this document.

## Fair comparison: CL-Splats' own data

Written 2026-11-14. Sections 1–8 above ran CL-Splats on **our** benchmark; this section does the reverse and runs our method on **CL-Splats' data and setting**
(3DGS trained at t0 + post-change RGB images and poses, no sensor depth). All numbers were measured on this PC
(`outputs/metrics/external/clsplats_fair.csv`, log `outputs/logs/16_clsplats_fair.log`).

### A. One-line summary

* **Level-1 (4 valid samples: add / delete / move / multi)**: SceneMend is higher in overall PSNR and changed-region PSNR (3000 iters 29.95 vs 28.01 dB, 400 iters 30.00 vs 27.91 dB),
  **but CL-Splats is better at preserving unchanged regions and in the number of modified Gaussians** (unchanged-region PSNR 3000 iters 35.58 vs 34.63, 400 iters 36.44 vs 34.83;
  about 14k touched t0 Gaussians vs about 86k). On this data SceneMend selected 70–80% of the t0 Gaussians for optimization and **effectively behaved close to a full update** (Section D).
  The claim that "SceneMend repairs locally" is not supported by this experiment.
* **Level-2 (4 samples) cannot be used for comparison**: the cameras in the released change folders do not match the reference scene, so rendering the t0 scene at the t1 test views gives 13 dB (Level-1 gives 23–30 dB), and about 59% of test pixels are flagged as "changed region". The numbers are recorded separately (C.3).
* Peak VRAM is about 2× larger on our side (7.3 GB, VGGT inference). Time is shorter on our side (excluding model loading).

### B. Protocol

1. **t0 scene**: for each sample, the `gaussians_time_0000.ply` trained at the t0 step by the CL-Splats official CLI (default settings, `train.iters_per_timestep=3000`, SH order 0, about 104k (Level-1) / 154k (Level-2) Gaussians).
   Both methods start from this PLY. The repository does not state a recommended iteration count (the default 100 is a smoke-test value; the README example uses 500). 3000 is the value at which the demo converged in 4.1 above.
   The CLI retrains t0 on every run and does not fix the seed, so **the four samples of the same Level use different t0 PLYs** (within a sample, all methods use the same PLY).
2. **t1 input**: the `transforms_train.json` images (around 50, 960×540) and poses of the change folder. Evaluation uses `transforms_test.json` (25–26 views).
3. **Methods**
   * `no_update`: the t0 PLY as-is.
   * `clsplats` 3000: `gaussians_time_0001.ply` from the official CLI. `clsplats` 400: only t1 for 400 iters from the same t0 PLY via the driver (`_agent/fair_from_ply.py`, calling repository classes, default settings, seed 0).
     Since the CLI uses the same iteration count for t0 and t1, "t0 3000 + t1 400" cannot be produced with the CLI alone.
   * `scenemend` (pre-defined adaptation), `scenemend_nb` (post-hoc variant, Section D), `full` (Full-Scene Update reference): `scripts/16_clsplats_fair.py`.
4. **RGB-only adaptation of SceneMend** (all handled inside `scripts/16_clsplats_fair.py`; existing modules and `configs/default.yaml` are unmodified)
   * t0 PLY → `PointMemory`: Gaussian centers = memory points; scale, rotation, opacity, and color (f_dc) are kept; conf = 1, weight = `update.max_weight`.
   * Depth: VGGT depth from the t1 training images only × a per-frame scale factor. Scale = median(t0 rendered depth / VGGT depth), using pixels with t0 alpha > 0.5 ∧ not pure white ∧ excluding the bottom 20% of VGGT confidence,
     then re-estimated once after removing pixels deviating more than 10% from the first scale. Poses and intrinsics are the dataset values. GT depth is not used anywhere.
     On Level-1, AbsRel after alignment (vs t0 rendered depth) is 0.6–0.7%, with 99.3–99.5% of pixels in agreement.
   * **Units**: since thresholds are in meters, the whole scene is multiplied by a scale s so that the median t0 rendered depth becomes 2 m, and this is undone at the end. Level-1 s = 0.94–0.97 (nearly unchanged), Level-2 s = 0.30–0.37.
     `memory.voxel_size = gaussian.voxel_size` (1.5 cm); `tau_valid_min`, `tau_refine` are doubled for VGGT depth (6 cm, 30 cm; same as the `08_vggt_observation.py` defaults). Everything else is default.
   * White background: rendering and optimization composite on a white background. Pixels whose entire 5×5 window is pure white are fed as "far depth + low confidence" observations so that only free-space violation evidence accumulates (no insertion occurs).
   * Structural update `SceneUpdater("scenemend")` → positions and colors of KEEP Gaussians restored to t0 values → `init_gaussians` → the same local optimization as `run_gs_method` (changed ones + nearby preservation targets + 'suspect' Gaussians; the rest frozen).
   * **Photometric loss only** (L1 + 0.2·(1−SSIM), `gaussian.lambda_depth = 0`). VGGT depth is used only for structural decisions. No densification (our pipeline has none).
5. **Evaluation**: PLYs of all methods are rendered through one code path (`evaluate()` → our `render_gaussians`, gsplat, white background) for PSNR / SSIM / LPIPS (VGG).
   The CL-Splats PLYs are SH order 0 (asserted that `f_rest` is absent), so neither side discards SH. **Renderer agreement**: the PSNR difference from CL-Splats' own renderer is at most 0.022 dB across all 16 runs
   (at most 0.0011 dB for t0@t0-train, t0@t1-test; the CLI log prints only two decimal places).
   * `psnr_changed` / `psnr_unchanged`: the dataset has no masks, so the changed region is "pixels where the 9×9 mean of the difference between the t0 rendering and t1 GT (channel max) > 0.08, dilated by 21×21" (7–9% of pixels on Level-1).
   * `n_added` / `n_removed`: counted by position only, without IDs (tolerance 1e-5 in scene units). n_removed = t0 Gaussians with no Gaussian at the same position in the result (deleted **or moved**), n_added = the reverse. Any Gaussian that moved even slightly during optimization is counted on both sides.
   * Time and VRAM definitions are in Section E item 6.

### C. Results

#### C.1 Level-1 mean (4 samples; `clsplats_fair_summary_by_scene.csv`)

| variant | Iters | PSNR ↑ | SSIM ↑ | LPIPS ↓ | PSNR changed region ↑ | PSNR elsewhere ↑ | Gaussian count | n_added | n_removed | Time (s) | Peak VRAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no_update | – | 26.89 | 0.9784 | 0.0290 | 15.90 | 39.30 | 103,716 | 0 | 0 | – | – |
| CL-Splats (official CLI) | 3000 | 28.01 | 0.9795 | 0.0234 | 18.19 | **35.58** | 146,293 | 56,891 | **14,315** | 95.5 | 3722 (nvidia-smi) |
| SceneMend | 3000 | **29.95** | **0.9821** | **0.0207** | **21.31** | 34.63 | 85,648 | 67,624 | 85,692 | 56.7 | 7298 |
| SceneMend-NB (post-hoc variant) | 3000 | 30.17 | 0.9829 | 0.0191 | 21.49 | 34.93 | 92,084 | 72,077 | 83,710 | 56.4 | 7298 |
| Full-Scene Update | 3000 | 29.44 | 0.9800 | 0.0213 | 21.08 | 33.55 | 89,573 | 83,845 | 97,988 | 52.9 | 7298 |
| CL-Splats (driver) | 400 | 27.91 | 0.9786 | 0.0277 | 17.66 | **36.44** | 102,953 | 13,591 | **14,355** | 24.6 | 1832 |
| SceneMend | 400 | **30.00** | **0.9816** | **0.0237** | **21.17** | 34.83 | 89,271 | 70,885 | 85,330 | 17.1 | 7298 |
| SceneMend-NB (post-hoc variant) | 400 | 30.56 | 0.9837 | 0.0204 | 21.50 | 36.01 | 95,513 | 75,107 | 83,311 | 16.7 | 7298 |
| Full-Scene Update | 400 | 29.86 | 0.9813 | 0.0230 | 20.84 | 34.87 | 94,557 | 88,266 | 97,425 | 15.9 | 7298 |

Bold marks the comparison between CL-Splats and the pre-defined SceneMend only (the post-hoc variant is excluded).

#### C.2 Per-sample PSNR (dB) — parentheses: changed region / elsewhere

| Sample | no_update | CL-Splats 3000 | SceneMend 3000 | SM-NB 3000 | Full 3000 | CL-Splats 400 | SceneMend 400 | SM-NB 400 | Full 400 |
|---|---|---|---|---|---|---|---|---|---|
| Level-1 add | 29.98 (18.87/38.85) | 29.47 (20.56/34.16) | 30.19 (21.19/34.99) | 30.50 (21.42/35.47) | 29.64 (20.78/33.89) | 30.40 (20.63/35.88) | 30.46 (21.37/35.06) | 30.86 (21.64/35.94) | 30.07 (21.12/34.37) |
| Level-1 delete | 28.57 (17.16/39.21) | 28.42 (18.71/33.26) | 30.34 (21.20/34.64) | 30.64 (21.46/35.04) | 30.54 (21.35/34.84) | 28.47 (18.22/34.17) | 29.27 (20.28/32.90) | 29.96 (20.60/34.33) | 30.26 (20.39/35.51) |
| Level-1 move | 25.86 (14.92/39.22) | 28.91 (18.58/37.14) | 29.78 (21.10/34.15) | 29.81 (21.15/34.06) | 28.66 (20.71/31.79) | 27.72 (17.13/37.28) | 30.23 (21.02/35.68) | 30.79 (21.37/36.91) | 29.59 (20.52/34.54) |
| Level-1 multi | 23.17 (12.64/39.92) | 25.23 (14.91/37.78) | 29.48 (21.75/34.73) | 29.74 (21.93/35.15) | 28.92 (21.48/33.69) | 25.06 (14.67/38.44) | 30.05 (21.99/35.68) | 30.61 (22.41/36.85) | 29.54 (21.33/35.06) |
| Level-2 add ⚠ | 13.19 | 13.17 | 16.30 | 16.39 | 16.44 | 13.94 | 15.83 | 15.97 | 15.90 |
| Level-2 delete ⚠ | 13.38 | 13.26 | 21.50 | 20.98 | 21.28 | 14.14 | 18.86 | 18.84 | 18.90 |
| Level-2 move ⚠ | 13.23 | 13.00 | 20.91 | 21.30 | 20.90 | 14.84 | 19.35 | 19.23 | 19.93 |
| Level-2 multi ⚠ | 14.07 | 13.84 | 22.83 | 22.53 | 20.28 | 15.37 | 21.54 | 21.27 | 19.43 |

Points to keep in mind when reading
* Every method makes the unchanged region **worse** than no_update (39.3 dB) (CL-Splats −2.9 to −3.7 dB, SceneMend −4.5 to −4.7 dB). On add and delete, CL-Splats 3000 iters is below no_update in overall PSNR.
* No method exceeds 22.5 dB in changed-region PSNR. Our side represents new objects with only a few hundred Gaussians at 1.5 cm voxel spacing (100–500 insertions) and has no densification.
* CL-Splats does not start densification at 400 iters (`densify_from_iter=500`). At 3000 iters, the Gaussian count grows by about 40–50k.
* On our side, 400 iters is as good as or better than 3000 (more iterations do not help). `clsplats_fair_summary.csv` is an 8-sample mean that includes Level-2, so it must not be cited as-is.

#### C.3 Why Level-2 was excluded from the comparison

* The t0 scene itself is fine (PSNR 31.1–31.4 dB at the t0 training views). However, rendering at the test poses of the change folder gives 13.2–14.1 dB, and 15–16 dB even at the training poses.
  Viewing the rendering and GT side by side shows the same room from a different viewpoint (`_agent/fair/Level-2_add_i3000/eval_ref/t0_on_t1/`).
* Focal-length scaling (0.8–1.5), camera-position scaling, and swapped image-pose ordering were tried, but none matched (`outputs/clsplats_fair_dev/diag_level2*.py`). The cause was not found.
  The official CLI reads the same JSON and also produces 13.0–13.8 dB (`train.log`). That is, in this combination of public code + released data, the Level-2 change folders are not registered to the reference scene.
* In this state, our methods rising to 16–23 dB is the result of rebuilding most of the scene from the new images, not a "change update". **Do not write that SceneMend won based on Level-2 numbers.**

### D. Why SceneMend was not local on this data, and the post-hoc variant

* Structural update result on Level-1 add: of 103,066 t0 Gaussians, 4,363 deleted, 16,557 corrected (REFINE), 434 inserted, **73,720 'suspect' (unfrozen)** → 87,981 optimization targets (85%).
* Cause (`outputs/clsplats_fair_dev/diag_evidence.py`): of the 73,472 suspect Gaussians, 56,421 were due to a small negative residual (minor) meaning "6–30 cm **behind** the observed surface".
  In a scene orbiting an object 360°, Gaussians on the opposite surface and the undersides of shelves lie just behind the observed surface when viewed from one side. Our diagnosis treats any mismatch within τ_r (30 cm) as a "minor geometry error" regardless of sign,
  and unfreezes once accumulated evidence reaches 0.3. This is a limitation that did not surface in the RGB-D benchmarks, where walls are viewed from inside a room.
* Attempt 1 (no effect, excluded from the default run: `--variants scenemend_sc`): Gaussians inconsistent with the t0 scene's own rendered depth were excluded from diagnosis. On Level-1 add 400 iters, PSNR 30.45 → 30.49, suspects 73.7k → 75.1k. The cause was not floating Gaussians.
* Attempt 2 (`scenemend_nb`, included in the table): `diagnosis.tau_refine` set to 0 (τ_r = 2·τ_v = 12 cm), removing the REFINE band. Corrections drop from 16.6k → 1.4k and PSNR rises 0.2–0.6 dB, but suspect Gaussians remain at 60–80k.
* **`scenemend_nb` is a post-hoc variant created after seeing the Level-1 add results (including test metrics).** It was tried once without searching over values, but since CL-Splats is at defaults, using this row as the main result would be a one-sided tuned comparison. The main result is the `scenemend` row.

### E. Remaining asymmetries and caveats (report together with the results)

1. **The priors differ.** CL-Splats: DINOv2 ViT-B/14 (change detection) + Depth-Anything-V2-Small (lifting). SceneMend: VGGT-1B (multi-view depth, a much larger model). Neither side uses GT depth.
2. **The degree of tuning differs.** CL-Splats is at repository defaults (only the iteration count specified) with no tuning to the Level-1 data. On the SceneMend side, adaptation rules for this data (B.4: 2 m unit scaling, white-background handling, doubled thresholds, KEEP restoration, photometric loss only) were newly defined for this experiment.
   The rules were fixed before the first run, but after the CL-Splats results had been seen, and the same person handled both sides. `scenemend_nb` is an explicit post-hoc adjustment.
3. **The public code is self-described as a reimplementation** (Section 6 item 1). The CL-Splats numbers in this section are not paper numbers. The changed-region PSNR being around 18 dB is also a product of this reimplementation and the 3000-iter setting (the paper's t0 is a 30000-iter checkpoint).
4. **t0 quality is low** (3000 iters, random initialization, 39 dB in the unchanged region at the t1 test views). The ranking could change with a better-trained t0. Not verified.
5. **CL-Splats 400 iters is a driver run, not the official CLI** (same classes, defaults, seed 0). 3000 iters is the official CLI. Whether a 3000-iter driver run matches the CLI was not verified.
6. **Time and VRAM are measured differently.** CL-Splats 3000: the t1 segment (detection + lifting + optimization) measured from `train.log` timestamps, VRAM is the nvidia-smi peak over that segment (whole process). CL-Splats 400: time measured by the driver, torch peak allocation.
   Our side: VGGT inference (about 7 s) + alignment + structural update + optimization, torch peak allocation. Model loading time is excluded everywhere. Our peak of 7.3 GB comes from VGGT inference.
   For CL-Splats 400 iters on Level-1 multi / Level-2 multi, the result of a re-run on an idle GPU (24.6 s / 17.5 s; PSNR 25.063 → 25.063, 15.50 → 15.37 dB) was used instead of the first run that shared the GPU with other work (53.2 s / 26.6 s).
7. **The changed-region mask was derived from the t0 rendering.** Pixels with large t0 rendering error also enter the mask, and the thresholds (0.08, 9×9, 21×21) were chosen arbitrarily.
8. **n_added / n_removed count a 'move' as delete + add.** Actual uid-based counts (deleted, corrected, inserted, optimization targets) are in `check.*_info` of `outputs/clsplats_fair/<sample>/rows_i<N>.json`.
9. **Scale**: 4 valid samples (4 change types of 1 scene), one run each. t0 was trained separately per sample. Variance was not measured; on our side, PSNR also varied by about ±0.03 dB between runs.
10. Our method does not use t0 images. The CL-Splats t1 step does not use t0 images either (it only trained t0 in the same process).

### F. Run commands

```bash
# 1) CL-Splats official CLI, 3000 iters (env clsplats) → third_party/cl-splats/_agent/fair/<Level>_<type>_i3000/{outputs/, train.log, gpu_poll.txt}
bash ../third_party/cl-splats/_agent/fair_cli.sh 3000 Level-1 add Level-1 delete Level-1 move Level-1 multi \
     Level-2 add Level-2 delete Level-2 move Level-2 multi
#    internally: cl-splats-train --data-path data/Blender-Levels/<Level> --change-type <type> --eval --white-background \
#          train.iters_per_timestep=3000 train.log_interval=100 history.log_history=true

# 2) Own-renderer cross-check (ref_eval.json) + t1 400 iters from the same t0 PLY (env clsplats)
bash ../third_party/cl-splats/_agent/fair_from_ply.sh 400

# 3) SceneMend-side run + common evaluation + figure (env scenemend). Skips if a saved rows_i<N>.json exists (re-run with --force)
bash scripts/run.sh python scripts/16_clsplats_fair.py
```

### G. What failed / what was not done

* Level-2: see C.3 above. Cause unresolved.
* Level-3 (about 740 MB) and the Real-World scenes (COLMAP format, 0.5–2.9 GB per scene) were not downloaded. Level-1 alone covered three or more conditions, and after seeing the Level-2 problem we decided not to spend more time. Our script reads only the Blender format.
* The `scenemend_sc` variant had no effect (Section D).
* Not done: multiple seeds, longer t0 training (30000 iters) or the authors' checkpoint (`chkpnt30000.pth`), tuning CL-Splats hyperparameters, adding densification on our side.
* The draft `scripts/16_clsplats_fair_compare.py` left by a previous session was replaced by `16_clsplats_fair.py` and deleted.

### H. Files

| Path | Contents |
|---|---|
| `scripts/16_clsplats_fair.py` | SceneMend-side run + common evaluation + figure |
| `outputs/metrics/external/clsplats_fair.csv` | Per-sample rows (8 samples × (no_update + 4 variants × 2 iteration counts) = 72 rows) |
| `outputs/metrics/external/clsplats_fair_summary.csv`, `clsplats_fair_summary_by_scene.csv` | Means per variant+iteration count (all 8 / per Level) |
| `outputs/figures/paper/clsplats_fair.png` | Per-sample GT, no update, CL-Splats 3000, SceneMend 3000, SceneMend-NB 3000 with error maps |
| `outputs/clsplats_fair/<Level>_<type>/` | `{scenemend,scenemend_nb,full}_i<N>.ply`, `rows_i<N>.json` (diagnosis and renderer-check values), `panel_i<N>.npz` |
| `outputs/logs/16_clsplats_fair.log` | Run log |
| `outputs/clsplats_fair_dev/` | Diagnosis scripts (`diag_evidence.py`, `diag_level2.py`, `diag_level2_perm.py`), `run_all.sh` |
| `../third_party/cl-splats/_agent/fair_cli.sh`, `fair_from_ply.{py,sh}`, `fair_status.sh`, `fair/` | CL-Splats-side driver and run results |
