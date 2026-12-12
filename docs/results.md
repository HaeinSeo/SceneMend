# SceneMend Quantitative Evaluation Results

This document was generated automatically by `scripts/11_make_report.py` from the run results in `outputs/metrics/` (generated 2026-11-14 11:49).
All numbers were obtained by running the code in this repository directly on a local GPU (RTX 5070 Ti Laptop 12GB); no published paper numbers are included.
See [experiment_protocol.md](experiment_protocol.md) for metric definitions and the experiment protocol.

## 1. Baseline Comparison — Controlled Scene-Corruption Benchmark (7-Scenes test scenes)

Scenes: 7scenes_pumpkin, 7scenes_redkitchen, 7scenes_stairs · 7 corruption types × 3 severity levels · 441 runs · voxel 0.02 m · δ_r=0.05 m, ε_move=0.02 m, PE cap 0.1 m

| Method | Runs | Chamfer↓ (cm) | F@2cm↑ | F@5cm↑ | Corrupted-region F@5cm↑ | RSR↑ | URR↓ | PE↓ (mm) | State Macro-F1↑ | ms/frame | VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 No Update | 63 | 2.63 | 0.831 | 0.897 | 0.694 | 0.057 | 0.000 | 0.00 | – | 0 | 164 |
| B1 Naive Full Update | 63 | 2.88 | 0.654 | 0.860 | 0.834 | 0.959 | 0.840 | 84.00 | – | 38 | 236 |
| B2 Geometric Fusion | 63 | 0.96 | 0.908 | 0.984 | 0.808 | 0.268 | 0.083 | 5.63 | – | 35 | 250 |
| B3 Threshold Selective | 63 | 2.28 | 0.712 | 0.893 | 0.863 | 0.973 | 0.543 | 53.39 | 0.619 | 46 | 245 |
| B4 Diagnosis-Based | 63 | 0.89 | 0.876 | 0.988 | 0.936 | 0.980 | 0.290 | 23.65 | 0.787 | 47 | 243 |
| B5 Evidence-Gated Repair | 63 | 0.93 | 0.886 | 0.982 | 0.912 | 0.904 | 0.116 | 8.84 | 0.815 | 48 | 254 |
| B6 SceneMend (+Preservation) | 63 | 0.75 | 0.904 | 0.982 | 0.912 | 0.905 | 0.037 | 4.54 | 0.811 | 52 | 253 |
| B6-L SceneMend (learned diagnosis) | 63 | 0.89 | 0.855 | 0.974 | 0.890 | 0.918 | 0.224 | 22.18 | 0.688 | 66 | 407 |
| B6-L2 SceneMend (learned diagnosis + policy) | 63 | 0.86 | 0.872 | 0.978 | 0.894 | 0.905 | 0.156 | 16.03 | 0.658 | 76 | 441 |

![baselines](../outputs/figures/report/baselines.png)

**RSR↑ by corruption type**

| Method | drift | incorrect_depth | missing | object_move | occlusion | spurious | stale |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 No Update | 0.000 | 0.000 | 0.210 | 0.115 | – | 0.000 | 0.000 |
| B1 Naive Full Update | 1.000 | 1.000 | 0.842 | 0.929 | – | 1.000 | 1.000 |
| B2 Geometric Fusion | 0.051 | 0.014 | 0.983 | 0.488 | – | 0.000 | 0.000 |
| B3 Threshold Selective | 1.000 | 0.998 | 0.895 | 0.954 | – | 0.999 | 0.999 |
| B4 Diagnosis-Based | 0.973 | 0.988 | 0.961 | 0.971 | – | 0.991 | 0.995 |
| B5 Evidence-Gated Repair | 0.790 | 0.888 | 0.930 | 0.903 | – | 0.916 | 0.958 |
| B6 SceneMend (+Preservation) | 0.783 | 0.885 | 0.939 | 0.906 | – | 0.916 | 0.958 |

**URR↓ by corruption type**

| Method | drift | incorrect_depth | missing | object_move | occlusion | spurious | stale |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 No Update | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| B1 Naive Full Update | 0.840 | 0.835 | 0.834 | 0.836 | 0.845 | 0.845 | 0.845 |
| B2 Geometric Fusion | 0.086 | 0.082 | 0.080 | 0.080 | 0.084 | 0.085 | 0.085 |
| B3 Threshold Selective | 0.547 | 0.534 | 0.536 | 0.532 | 0.565 | 0.542 | 0.542 |
| B4 Diagnosis-Based | 0.296 | 0.288 | 0.286 | 0.282 | 0.290 | 0.292 | 0.292 |
| B5 Evidence-Gated Repair | 0.122 | 0.116 | 0.113 | 0.112 | 0.116 | 0.118 | 0.118 |
| B6 SceneMend (+Preservation) | 0.040 | 0.038 | 0.037 | 0.035 | 0.036 | 0.037 | 0.037 |

**By corruption severity (main methods)**

| Method | Severity | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ |
|---|---:|---:|---:|---:|---:|
| B2 Geometric Fusion | 1 | 0.298 | 0.085 | 5.74 | 0.996 |
| B3 Threshold Selective | 1 | 0.994 | 0.543 | 53.40 | 0.894 |
| B4 Diagnosis-Based | 1 | 0.989 | 0.292 | 23.84 | 0.991 |
| B6 SceneMend (+Preservation) | 1 | 0.927 | 0.037 | 4.56 | 0.987 |
| B2 Geometric Fusion | 2 | 0.264 | 0.084 | 5.67 | 0.989 |
| B3 Threshold Selective | 2 | 0.966 | 0.544 | 53.50 | 0.894 |
| B4 Diagnosis-Based | 2 | 0.988 | 0.291 | 23.80 | 0.991 |
| B6 SceneMend (+Preservation) | 2 | 0.917 | 0.037 | 4.58 | 0.985 |
| B2 Geometric Fusion | 3 | 0.248 | 0.081 | 5.49 | 0.966 |
| B3 Threshold Selective | 3 | 0.962 | 0.541 | 53.28 | 0.891 |
| B4 Diagnosis-Based | 3 | 0.966 | 0.285 | 23.31 | 0.984 |
| B6 SceneMend (+Preservation) | 3 | 0.875 | 0.037 | 4.48 | 0.973 |

## 2. Scene-State Diagnosis

Four-class classification per element (in-view memory points + observation points). Rows = GT, columns = prediction.

![confusion](../outputs/figures/report/confusion_scenemend.png)
![confusion](../outputs/figures/report/confusion_scenemend_learned_diag.png)

| Diagnosis method | Macro-F1↑ | Accuracy | P(VALID) | R(VALID) | P(NEW) | R(NEW) | P(UNCERTAIN) | R(UNCERTAIN) | P(STALE) | R(STALE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-based (B6) | 0.791 | 0.972 | 0.992 | 0.974 | 1.000 | 0.879 | 0.963 | 0.999 | 0.183 | 0.483 |
| Learned (B6-L) | 0.654 | 0.856 | 0.994 | 0.831 | 0.489 | 0.904 | 0.989 | 0.988 | 0.046 | 0.863 |

Training: training scenes ['7scenes_chess', '7scenes_fire', '7scenes_heads', 'nrgbd_kitchen', 'nrgbd_whiteroom', 'nrgbd_morning_apartment'], validation scenes ['7scenes_office'] (no overlap with evaluation scenes). DiagnosisNet 0.50M parameters, 8 epochs, 401s, peak VRAM 116MB, validation Macro-F1 0.880. RepairPolicyNet 0.55M, validation action Macro-F1 0.663 (KEEP 1.00 / REFINE 0.17 / REPLACE 0.53 / INSERT 0.95), Δz L1 0.376 τ_r.

## 3. Ablation Study

### A. Multi-Evidence (rule-based diagnosis, restricted evidence groups)

| Setting | Runs | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ | Corrupted-region F@5cm↑ | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry only | 21 | 0.978 | 0.314 | 31.61 | 0.934 | 0.932 | 0.447 |
| Geometry + Visibility | 21 | 0.976 | 0.072 | 7.93 | 0.990 | 0.974 | 0.724 |
| Geometry + Obs. confidence | 21 | 0.924 | 0.223 | 22.67 | 0.944 | 0.892 | 0.587 |
| All evidence | 21 | 0.917 | 0.037 | 4.58 | 0.985 | 0.936 | 0.810 |

### B. Diagnosis (Without = B3 residual threshold, With = B4 state diagnosis; both apply immediately)

| Setting | Runs | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ | Corrupted-region F@5cm↑ | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Without Diagnosis (B3) | 63 | 0.973 | 0.543 | 53.39 | 0.893 | 0.863 | 0.619 |
| With Diagnosis (B4) | 63 | 0.980 | 0.290 | 23.65 | 0.988 | 0.936 | 0.787 |

### C. Repair Policy (Full Update = B1, Selective = B6)

| Setting | Runs | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ | Corrupted-region F@5cm↑ | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Update (B1) | 63 | 0.959 | 0.840 | 84.00 | 0.860 | 0.834 | – |
| Selective Update (B6) | 63 | 0.905 | 0.037 | 4.54 | 0.982 | 0.912 | 0.811 |

### D. Preservation (λ_pres; 1 = standard fusion without the preservation term, 0 = overwrite with the latest observation)

| Setting | Runs | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ | Corrupted-region F@5cm↑ | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| λ_pres=0 | 21 | 0.920 | 0.436 | 24.69 | 0.985 | 0.933 | 0.813 |
| λ_pres=1 | 21 | 0.916 | 0.117 | 8.90 | 0.985 | 0.934 | 0.814 |
| λ_pres=4 | 21 | 0.917 | 0.044 | 5.42 | 0.985 | 0.936 | 0.811 |
| λ_pres=8 | 21 | 0.917 | 0.037 | 4.58 | 0.985 | 0.936 | 0.810 |
| λ_pres=32 | 21 | 0.917 | 0.038 | 3.87 | 0.985 | 0.936 | 0.809 |

![pres](../outputs/figures/report/ablation_preservation.png) ![pres_pe](../outputs/figures/report/ablation_preservation_pe.png)

### E. Evidence Threshold θ_E

| Setting | Runs | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ | Corrupted-region F@5cm↑ | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| θ_E=0 | 21 | 0.956 | 0.056 | 6.36 | 0.997 | 0.976 | 0.798 |
| θ_E=0.5 | 21 | 0.955 | 0.056 | 6.35 | 0.997 | 0.975 | 0.798 |
| θ_E=1 | 21 | 0.930 | 0.051 | 5.91 | 0.986 | 0.951 | 0.803 |
| θ_E=1.5 | 21 | 0.917 | 0.037 | 4.58 | 0.985 | 0.936 | 0.810 |
| θ_E=2.5 | 21 | 0.852 | 0.015 | 2.50 | 0.985 | 0.903 | 0.824 |
| θ_E=4 | 21 | 0.694 | 0.004 | 1.44 | 0.984 | 0.866 | 0.839 |

![theta](../outputs/figures/report/ablation_threshold.png)

### G. Coherent Evidence (with/without spatial-coherence evidence)

| Setting | Runs | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ | Corrupted-region F@5cm↑ | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| B5 w/o coherent evidence | 21 | 0.870 | 0.112 | 8.20 | 0.984 | 0.897 | 0.814 |
| B5 w/ coherent evidence | 21 | 0.915 | 0.117 | 8.90 | 0.985 | 0.935 | 0.815 |
| B6 w/o coherent evidence | 21 | 0.869 | 0.033 | 3.96 | 0.984 | 0.899 | 0.807 |
| B6 w/ coherent evidence | 21 | 0.917 | 0.037 | 4.58 | 0.985 | 0.936 | 0.810 |

### H. Extensions tried but not enabled by default (observer registration correction, region-rigid REFINE)

Observer registration correction first corrects the pose error of the revisit frame by point-to-plane registration, and region-rigid REFINE corrects with a block-wise rigid transform instead of along the depth direction. URR decreases only on TUM and there is no difference elsewhere, so both are off by default.

| Setting | Dataset | Runs | RSR↑ | URR↓ | PE↓ (mm) | Corrupted-region F@5cm↑ |
|---|---:|---:|---:|---:|---:|---:|
| SceneMend (default) | 7scenes | 21 | 0.918 | 0.041 | 4.93 | 0.936 |
| + observer registration | 7scenes | 21 | 0.920 | 0.042 | 5.10 | 0.934 |
| + region-rigid REFINE | 7scenes | 21 | 0.918 | 0.041 | 4.98 | 0.936 |
| + both | 7scenes | 21 | 0.920 | 0.042 | 5.12 | 0.934 |
| SceneMend (default) | nrgbd | 21 | 0.826 | 0.013 | 1.34 | 0.916 |
| + observer registration | nrgbd | 21 | 0.828 | 0.013 | 1.37 | 0.917 |
| + region-rigid REFINE | nrgbd | 21 | 0.827 | 0.013 | 1.34 | 0.916 |
| + both | nrgbd | 21 | 0.827 | 0.012 | 1.36 | 0.916 |
| SceneMend (default) | tum | 14 | 0.945 | 0.193 | 19.30 | 0.967 |
| + observer registration | tum | 14 | 0.939 | 0.158 | 16.21 | 0.967 |
| + region-rigid REFINE | tum | 14 | 0.945 | 0.195 | 19.65 | 0.967 |
| + both | tum | 14 | 0.936 | 0.158 | 16.30 | 0.966 |
| SceneMend (default) | scannetpp | 14 | 0.948 | 0.314 | 29.94 | 0.866 |
| + observer registration | scannetpp | 14 | 0.947 | 0.310 | 29.54 | 0.864 |
| + region-rigid REFINE | scannetpp | 14 | 0.948 | 0.314 | 30.14 | 0.867 |
| + both | scannetpp | 14 | 0.949 | 0.311 | 29.72 | 0.866 |

### Seed variance (corruption seeds [0, 1, 2], mean ± std of per-seed means; 7-Scenes evaluation scenes)

| Method | RSR↑ | URR↓ | PE↓ (mm) | F@5cm↑ | Corrupted-region F@5cm↑ | Chamfer↓ (cm) |
|---|---:|---:|---:|---:|---:|---:|
| B0 No Update | 0.058 ± 0.001 | 0.000 ± 0.000 | 0.00 ± 0.00 | 0.898 ± 0.001 | 0.694 ± 0.000 | 2.61 ± 0.03 |
| B1 Naive Full Update | 0.965 ± 0.005 | 0.840 ± 0.000 | 84.01 ± 0.01 | 0.860 ± 0.000 | 0.840 ± 0.007 | 2.87 ± 0.00 |
| B2 Geometric Fusion | 0.271 ± 0.003 | 0.083 ± 0.000 | 5.65 ± 0.02 | 0.984 ± 0.000 | 0.810 ± 0.001 | 0.95 ± 0.01 |
| B3 Threshold Selective | 0.974 ± 0.002 | 0.543 ± 0.001 | 53.41 ± 0.05 | 0.893 ± 0.000 | 0.868 ± 0.007 | 2.28 ± 0.00 |
| B4 Diagnosis-Based | 0.983 ± 0.003 | 0.290 ± 0.001 | 23.70 ± 0.04 | 0.989 ± 0.000 | 0.933 ± 0.008 | 0.89 ± 0.00 |
| B5 Evidence-Gated Repair | 0.909 ± 0.003 | 0.117 ± 0.000 | 8.86 ± 0.02 | 0.982 ± 0.000 | 0.912 ± 0.005 | 0.93 ± 0.00 |
| B6 SceneMend (+Preservation) | 0.908 ± 0.002 | 0.037 ± 0.000 | 4.55 ± 0.01 | 0.982 ± 0.000 | 0.912 ± 0.004 | 0.75 ± 0.00 |

## 4. 3D Gaussian Splatting Scene Memory (B7)

Scenes: `nrgbd:breakfast_room,nrgbd:green_room,tum:rgbd_dataset_freiburg3_sitting_xyz` · corruptions: `drift,missing,stale,incorrect_depth,spurious,object_move` · voxel 0.015 m · 1500 initial optimization iterations, 400 repair optimization iterations (same for all methods) · evaluation on revisit frames not used for optimization (novel view).

| Method | Runs | PSNR↑ | SSIM↑ | LPIPS↓ | Depth L1↓ (cm) | RSR↑ | URR↓ | PE↓ (mm) | Color change↓ | Optimization (s) | VRAM (MB) | Render (ms) | Gaussian count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 3DGS | 18 | 29.29 | 0.843 | 0.247 | 2.86 | – | – | – | – | – | – | 15.3 | 248537 |
| Corrupted 3DGS | 18 | 24.89 | 0.817 | 0.283 | 8.58 | 0.048 | 0.000 | 0.00 | 0.0000 | 0.0 | 0 | 2.6 | 249179 |
| Full-Scene Gaussian Update | 18 | 28.31 | 0.831 | 0.258 | 3.11 | 0.832 | 0.143 | 15.80 | 0.0267 | 4.6 | 590 | 2.4 | 233154 |
| Selective Gaussian Update | 18 | 22.05 | 0.790 | 0.319 | 4.48 | 0.980 | 0.535 | 54.42 | 0.0239 | 4.0 | 576 | 2.3 | 151257 |
| SceneMend + 3DGS | 18 | 28.43 | 0.832 | 0.254 | 3.13 | 0.890 | 0.128 | 14.15 | 0.0250 | 5.0 | 640 | 2.5 | 223589 |

![gs](../outputs/figures/gaussian/gaussian_summary.png)

### F. Scene Representation (Point Cloud vs 3DGS, same SceneMend structural update)

| Method | Runs | PSNR↑ | SSIM↑ | LPIPS↓ | Depth L1↓ (cm) | RSR↑ | URR↓ | PE↓ (mm) | Color change↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original — Point Cloud splats (no appearance optimization) | 18 | 18.07 | 0.664 | 0.393 | 8.93 | – | – | – | – |
| Original — 3DGS | 18 | 29.29 | 0.843 | 0.247 | 2.86 | – | – | – | – |
| SceneMend — Point Cloud | 18 | 17.91 | 0.674 | 0.392 | 5.96 | 0.894 | 0.056 | 5.83 | 0.0105 |
| SceneMend — 3DGS | 18 | 28.43 | 0.832 | 0.254 | 3.13 | 0.890 | 0.128 | 14.15 | 0.0250 |

**By dataset**

| Method | Dataset | PSNR↑ | SSIM↑ | LPIPS↓ | Depth L1↓ (cm) | RSR↑ | URR↓ | PE↓ (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 3DGS | nrgbd | 35.76 | 0.975 | 0.127 | 0.80 | – | – | – |
| Corrupted 3DGS | nrgbd | 29.69 | 0.955 | 0.156 | 3.09 | 0.047 | 0.000 | 0.00 |
| Full-Scene Gaussian Update | nrgbd | 34.41 | 0.969 | 0.144 | 0.80 | 0.797 | 0.010 | 4.85 |
| Selective Gaussian Update | nrgbd | 25.13 | 0.914 | 0.223 | 2.68 | 0.983 | 0.369 | 38.81 |
| SceneMend + 3DGS | nrgbd | 34.58 | 0.970 | 0.136 | 0.83 | 0.855 | 0.005 | 2.01 |
| Original 3DGS | tum | 16.35 | 0.578 | 0.487 | 6.98 | – | – | – |
| Corrupted 3DGS | tum | 15.29 | 0.540 | 0.538 | 19.55 | 0.051 | 0.000 | 0.00 |
| Full-Scene Gaussian Update | tum | 16.11 | 0.556 | 0.485 | 7.72 | 0.903 | 0.408 | 37.70 |
| Selective Gaussian Update | tum | 15.91 | 0.543 | 0.511 | 8.07 | 0.974 | 0.866 | 85.63 |
| SceneMend + 3DGS | tum | 16.13 | 0.556 | 0.490 | 7.71 | 0.960 | 0.374 | 38.45 |

**By corruption type (SceneMend+3DGS / Full-Scene Update)**

| Method | Type | PSNR↑ | SSIM↑ | LPIPS↓ | Depth L1↓ (cm) | RSR↑ | URR↓ | PE↓ (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-Scene Gaussian Update | drift | 28.35 | 0.831 | 0.257 | 3.01 | 0.583 | 0.145 | 15.83 |
| SceneMend + 3DGS | drift | 28.53 | 0.832 | 0.254 | 3.06 | 0.616 | 0.125 | 14.00 |
| Full-Scene Gaussian Update | missing | 28.29 | 0.831 | 0.257 | 2.99 | 0.997 | 0.138 | 15.35 |
| SceneMend + 3DGS | missing | 28.42 | 0.832 | 0.255 | 3.06 | 0.981 | 0.122 | 13.75 |
| Full-Scene Gaussian Update | stale | 28.35 | 0.831 | 0.258 | 3.12 | 0.923 | 0.142 | 15.73 |
| SceneMend + 3DGS | stale | 28.51 | 0.832 | 0.253 | 3.04 | 0.985 | 0.126 | 14.01 |
| Full-Scene Gaussian Update | incorrect_depth | 28.31 | 0.831 | 0.258 | 3.14 | 0.664 | 0.143 | 15.81 |
| SceneMend + 3DGS | incorrect_depth | 28.51 | 0.832 | 0.254 | 3.13 | 0.944 | 0.130 | 14.31 |
| Full-Scene Gaussian Update | spurious | 28.34 | 0.831 | 0.257 | 3.06 | 0.857 | 0.149 | 16.42 |
| SceneMend + 3DGS | spurious | 28.46 | 0.832 | 0.253 | 3.08 | 0.882 | 0.125 | 14.01 |
| Full-Scene Gaussian Update | object_move | 28.25 | 0.831 | 0.258 | 3.32 | 0.970 | 0.141 | 15.67 |
| SceneMend + 3DGS | object_move | 28.18 | 0.830 | 0.256 | 3.38 | 0.929 | 0.140 | 14.86 |

### External method: CL-Splats public code (same corrupted 3DGS, same revisit images, same held-out views; 2 NRGBD scenes × 4 corruption types)

**How to read**: CL-Splats assumes a 3DGS it trained itself and real scene changes visible in the new images. Here we injected the corrupted 3DGS from our pipeline as the initial scene and did not tune any hyperparameters. This table is therefore "the public code run as-is under this benchmark setting", not the general performance of CL-Splats. See [external_clsplats.md](external_clsplats.md) for how it was run, deviations from the default setup, and the cause analysis.

| Method | Runs | PSNR↑ | SSIM↑ | LPIPS↓ | Depth L1↓ (cm) | Chamfer↓ (cm) | F@5cm↑ | Time (s) | VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 3DGS (upper bound) | 8 | 35.76 | 0.975 | 0.127 | 0.80 | 0.87 | 0.998 | 0.0 | 0 |
| Corrupted 3DGS (common input) | 8 | 29.68 | 0.956 | 0.148 | 2.05 | 1.13 | 0.984 | 0.0 | 0 |
| CL-Splats public code, 100 iters (repository default) | 8 | 30.07 | 0.958 | 0.144 | 2.05 | 1.13 | 0.984 | 9.2 | 3384 |
| CL-Splats public code, 400 iters (same budget) | 8 | 26.67 | 0.938 | 0.182 | 2.13 | 1.15 | 0.984 | 14.8 | 3373 |
| CL-Splats public code, 3000 iters | 8 | 20.77 | 0.857 | 0.286 | 3.64 | 1.19 | 0.982 | 71.3 | 3390 |
| Full-Scene Gaussian Update (400) | 8 | 34.41 | 0.969 | 0.143 | 0.80 | 1.23 | 0.983 | 7.0 | 549 |
| SceneMend + 3DGS (400) | 8 | 34.48 | 0.969 | 0.137 | 0.84 | 0.90 | 0.996 | 7.7 | 585 |

### Fair comparison: CL-Splats' own data (Blender Level-1, 4 change types: add / delete / move / multi)

This is the setting CL-Splats assumes: both methods start from the same t0 3DGS trained by CL-Splats itself, and only post-change RGB images and cameras are used (no sensor depth). SceneMend uses VGGT depth as observation evidence. Evaluation is on the dataset's held-out views with a single evaluation code path. The "changed region" is a mask built from |render(t0) − GT(t1)|.

**Remaining asymmetries**: the prior models differ (CL-Splats: DINOv2 + Depth-Anything-Small, SceneMend: VGGT-1B). CL-Splats is used with repository defaults, while SceneMend's adaptation rules were written after looking at this data. SceneMend-NB is a variant added after seeing results, so it is not a main result. The sample is 4 samples from one scene, one run each. Level-2 was excluded because the t0 scene reaches only 13 dB at the released evaluation views (cause unresolved). Details in [external_clsplats.md](external_clsplats.md).

| Method | Iters | PSNR↑ | SSIM↑ | LPIPS↓ | Changed-region PSNR↑ | Unchanged-region PSNR↑ | Added | Removed | Time (s) | VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No update (t0 scene) | 0 | 26.89 | 0.9784 | 0.0290 | 15.90 | 39.30 | 0 | 0 | 0.0 | 0 |
| CL-Splats public code | 3000 | 28.01 | 0.9795 | 0.0234 | 18.19 | 35.58 | 56891 | 14314 | 95.5 | 3722 |
| SceneMend (VGGT depth observation) | 3000 | 29.95 | 0.9821 | 0.0207 | 21.31 | 34.63 | 67624 | 85692 | 56.7 | 7298 |
| SceneMend-NB (post-hoc variant, for reference) | 3000 | 30.17 | 0.9829 | 0.0191 | 21.49 | 34.93 | 72077 | 83710 | 56.4 | 7298 |
| Full-Scene Update | 3000 | 29.44 | 0.9800 | 0.0213 | 21.08 | 33.55 | 83844 | 97988 | 52.9 | 7298 |
| CL-Splats public code | 400 | 27.91 | 0.9786 | 0.0277 | 17.66 | 36.44 | 13591 | 14354 | 24.6 | 1832 |
| SceneMend (VGGT depth observation) | 400 | 30.00 | 0.9816 | 0.0237 | 21.17 | 34.83 | 70885 | 85330 | 17.1 | 7298 |
| SceneMend-NB (post-hoc variant, for reference) | 400 | 30.56 | 0.9837 | 0.0204 | 21.50 | 36.01 | 75107 | 83310 | 16.7 | 7298 |
| Full-Scene Update | 400 | 29.86 | 0.9813 | 0.0230 | 20.84 | 34.87 | 88266 | 97425 | 15.9 | 7298 |

![fair](../outputs/figures/paper/clsplats_fair.png)

## 5. Multi-Dataset Evaluation (Controlled Corruption)

| Method | Dataset | Runs | Chamfer↓ (cm) | F@2cm↑ | F@5cm↑ | Corrupted-region F@5cm↑ | RSR↑ | URR↓ | PE↓ (mm) | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 No Update | nrgbd | 21 | 0.31 | 0.986 | 0.989 | 0.655 | 0.045 | 0.000 | 0.00 | – |
| B1 Naive Full Update | nrgbd | 21 | 3.18 | 0.835 | 0.879 | 0.833 | 0.945 | 0.966 | 96.61 | – |
| B2 Geometric Fusion | nrgbd | 21 | 0.87 | 0.963 | 0.970 | 0.763 | 0.305 | 0.004 | 0.72 | – |
| B3 Threshold Selective | nrgbd | 21 | 2.86 | 0.830 | 0.882 | 0.836 | 0.929 | 0.489 | 49.07 | 0.520 |
| B6 SceneMend (+Preservation) | nrgbd | 21 | 0.16 | 0.993 | 0.997 | 0.918 | 0.829 | 0.004 | 0.48 | 0.864 |
| B0 No Update | tum | 14 | 0.61 | 0.948 | 0.977 | 0.802 | 0.051 | 0.000 | 0.00 | – |
| B1 Naive Full Update | tum | 14 | 4.13 | 0.395 | 0.746 | 0.788 | 0.903 | 0.996 | 99.55 | – |
| B2 Geometric Fusion | tum | 14 | 0.99 | 0.907 | 0.986 | 0.886 | 0.257 | 0.164 | 10.38 | – |
| B3 Threshold Selective | tum | 14 | 3.52 | 0.478 | 0.832 | 0.829 | 0.921 | 0.906 | 89.24 | 0.651 |
| B6 SceneMend (+Preservation) | tum | 14 | 0.70 | 0.919 | 0.987 | 0.967 | 0.945 | 0.191 | 19.10 | 0.781 |
| B0 No Update | scannetpp | 14 | 0.54 | 0.948 | 0.980 | 0.725 | 0.052 | 0.000 | 0.00 | – |
| B1 Naive Full Update | scannetpp | 14 | 5.14 | 0.531 | 0.715 | 0.681 | 0.948 | 0.994 | 99.38 | – |
| B2 Geometric Fusion | scannetpp | 14 | 0.94 | 0.901 | 0.979 | 0.792 | 0.312 | 0.235 | 15.88 | – |
| B3 Threshold Selective | scannetpp | 14 | 4.55 | 0.577 | 0.749 | 0.731 | 0.961 | 0.725 | 71.78 | 0.512 |
| B6 SceneMend (+Preservation) | scannetpp | 14 | 1.28 | 0.849 | 0.931 | 0.866 | 0.948 | 0.313 | 29.94 | 0.773 |
| B0 No Update | ycb_multitrack | 7 | 1.78 | 0.876 | 0.901 | 0.623 | 0.042 | 0.000 | 0.00 | – |
| B1 Naive Full Update | ycb_multitrack | 7 | 9.92 | 0.689 | 0.720 | 0.849 | 0.935 | 1.000 | 100.00 | – |
| B2 Geometric Fusion | ycb_multitrack | 7 | 8.83 | 0.716 | 0.737 | 0.734 | 0.250 | 0.001 | 0.56 | – |
| B3 Threshold Selective | ycb_multitrack | 7 | 10.29 | 0.671 | 0.695 | 0.824 | 0.893 | 0.252 | 25.44 | 0.493 |
| B6 SceneMend (+Preservation) | ycb_multitrack | 7 | 0.73 | 0.901 | 0.950 | 0.872 | 0.862 | 0.179 | 17.66 | 0.783 |

## 6. Real Scene Changes (no synthetic corruption)

The memory is built from the first part of the sequence and the latter part (after the change) is fed in as the revisit. The evaluation sets S/N/V are defined from the post-change sensor depth (see the protocol document). E1 is an **external reference** (TSDF fusion from the Open3D library). Since TSDF has no per-point IDs, it is judged by nearest neighbor; for a fair comparison, B2 and B6 values measured with the same judgment (NN-judged) are listed alongside.

| Sequence | Method | Stale Removal↑ | New Coverage↑ | Unnecessary Revision↓ | PE↓ (mm) | F@5cm↑ (post-change reference) | S size | V size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rgbd_bonn_moving_obstructing_box | B0 No Update | 0.000 | 0.000 | 0.000 | 0.0 | 0.355 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B1 Naive Full Update | 1.000 | 0.848 | 1.000 | 100.0 | 0.818 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B2 Geometric Fusion | 0.000 | 0.974 | 0.454 | 25.2 | 0.795 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B3 Threshold Selective | 1.000 | 0.951 | 0.809 | 76.0 | 0.858 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B4 Diagnosis-Based | 0.641 | 0.958 | 0.677 | 47.9 | 0.845 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B5 Evidence-Gated Repair | 0.706 | 0.959 | 0.554 | 38.3 | 0.828 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B6 SceneMend (+Preservation) | 0.706 | 0.993 | 0.264 | 27.6 | 0.833 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | E1 Open3D TSDF fusion (official library, NN-judged) | 0.791 | 0.865 | 0.550 | 30.7 | 0.805 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B2 Geometric Fusion (NN-judged) | 0.000 | 0.974 | 0.201 | 13.0 | 0.795 | 2526 | 16409 |
| rgbd_bonn_moving_obstructing_box | B6 SceneMend (NN-judged) | 0.561 | 0.993 | 0.180 | 12.2 | 0.833 | 2526 | 16409 |
| rgbd_bonn_placing_obstructing_box | B0 No Update | – | 0.000 | 0.000 | 0.0 | 0.178 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B1 Naive Full Update | – | 0.745 | 1.000 | 100.0 | 0.798 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B2 Geometric Fusion | – | 0.963 | 0.769 | 51.5 | 0.616 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B3 Threshold Selective | – | 0.886 | 0.960 | 86.2 | 0.885 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B4 Diagnosis-Based | – | 0.921 | 0.895 | 72.0 | 0.726 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B5 Evidence-Gated Repair | – | 0.921 | 0.871 | 65.4 | 0.681 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B6 SceneMend (+Preservation) | – | 0.969 | 0.416 | 41.9 | 0.671 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | E1 Open3D TSDF fusion (official library, NN-judged) | – | 0.711 | 0.805 | 52.0 | 0.642 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B2 Geometric Fusion (NN-judged) | – | 0.963 | 0.375 | 18.1 | 0.616 | 0 | 15806 |
| rgbd_bonn_placing_obstructing_box | B6 SceneMend (NN-judged) | – | 0.969 | 0.338 | 20.4 | 0.671 | 0 | 15806 |
| rgbd_bonn_removing_obstructing_box | B0 No Update | 0.000 | 0.000 | 0.000 | 0.0 | 0.414 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B1 Naive Full Update | 1.000 | 0.634 | 1.000 | 100.0 | 0.694 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B2 Geometric Fusion | 0.000 | 0.996 | 0.412 | 20.9 | 0.868 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B3 Threshold Selective | 1.000 | 0.821 | 0.874 | 83.4 | 0.765 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B4 Diagnosis-Based | 0.746 | 0.870 | 0.675 | 44.6 | 0.852 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B5 Evidence-Gated Repair | 0.758 | 0.931 | 0.513 | 32.1 | 0.868 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B6 SceneMend (+Preservation) | 0.758 | 0.940 | 0.214 | 20.4 | 0.864 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | E1 Open3D TSDF fusion (official library, NN-judged) | 0.548 | 0.827 | 0.636 | 33.9 | 0.804 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B2 Geometric Fusion (NN-judged) | 0.000 | 0.996 | 0.160 | 11.7 | 0.868 | 8204 | 38778 |
| rgbd_bonn_removing_obstructing_box | B6 SceneMend (NN-judged) | 0.651 | 0.940 | 0.123 | 8.7 | 0.864 | 8204 | 38778 |
| rgbd_dataset_freiburg3_walking_static | B0 No Update | 0.000 | 0.000 | 0.000 | 0.0 | 0.647 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B1 Naive Full Update | 1.000 | 0.294 | 1.000 | 100.0 | 0.578 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B2 Geometric Fusion | 0.000 | 1.000 | 0.377 | 18.7 | 0.735 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B3 Threshold Selective | 1.000 | 0.448 | 0.657 | 55.2 | 0.673 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B4 Diagnosis-Based | 0.947 | 0.678 | 0.436 | 24.9 | 0.760 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B5 Evidence-Gated Repair | 0.931 | 0.678 | 0.391 | 19.9 | 0.765 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B6 SceneMend (+Preservation) | 0.931 | 0.672 | 0.031 | 6.0 | 0.758 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | E1 Open3D TSDF fusion (official library, NN-judged) | 0.872 | 0.643 | 0.469 | 23.0 | 0.675 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B2 Geometric Fusion (NN-judged) | 0.000 | 1.000 | 0.260 | 14.1 | 0.735 | 28576 | 36702 |
| rgbd_dataset_freiburg3_walking_static | B6 SceneMend (NN-judged) | 0.880 | 0.672 | 0.020 | 4.8 | 0.758 | 28576 | 36702 |

## 7. VGGT Geometry Estimation (Module A)

RGB input only. Depth is compared with GT after median scale alignment; poses are compared after anchoring the first frame and Umeyama Sim(3) alignment.

| Sequence | Frames | Resolution (model) | AbsRel↓ | δ<1.25↑ | RMSE↓ (m) | ATE↓ (cm, Umeyama) | Rotation error (°) | Point cloud F@5cm↑ | s/frame | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7scenes/chess/seq-01 | 16 | 392×518 | 0.076 | 0.902 | 0.297 | 3.53 | 2.96 | 0.392 | 0.245 | 7211 |
| dl3dv/02267acf6fb98de36173bf4e7db9 | 12 | 294×518 | – | – | – | – | – | – | 0.269 | 6486 |
| kitti/00 | 12 | 154×518 | – | – | – | – | – | – | 0.172 | 5689 |
| nrgbd/breakfast_room | 16 | 392×518 | 0.020 | 0.988 | 0.131 | 3.33 | 0.62 | 0.764 | 1.518 | 7211 |
| tum/rgbd_dataset_freiburg3_sitti | 16 | 392×518 | 0.047 | 0.949 | 0.397 | 1.32 | 0.36 | 0.586 | 0.657 | 7211 |

### Recovery using VGGT depth as observation evidence (RGB-only revisit)

**7scenes_pumpkin_pose-gt** — VGGT 34 frames, AbsRel 0.056, threshold multiplier 2.0

| Observation / Method | Chamfer↓ (cm) | F@5cm↑ | RSR↑ | URR↓ | PE↓ (mm) | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|
| sensor_depth/no_update | 0.91 | 0.965 | 0.072 | 0.000 | 0.00 | – |
| sensor_depth/full_update | 1.84 | 0.933 | 0.986 | 0.880 | 87.99 | 0.019 |
| sensor_depth/fusion | 0.90 | 0.990 | 0.328 | 0.110 | 7.02 | 0.672 |
| sensor_depth/threshold | 1.38 | 0.957 | 0.990 | 0.387 | 36.48 | 0.686 |
| sensor_depth/scenemend | 0.55 | 0.992 | 0.929 | 0.025 | 3.78 | 0.850 |
| vggt_depth+gt_pose/no_update | 0.91 | 0.965 | 0.072 | 0.000 | 0.00 | – |
| vggt_depth+gt_pose/full_update | 6.83 | 0.562 | 0.834 | 0.880 | 87.99 | 0.032 |
| vggt_depth+gt_pose/fusion | 4.09 | 0.811 | 0.308 | 0.083 | 5.51 | 0.574 |
| vggt_depth+gt_pose/threshold | 5.86 | 0.629 | 0.773 | 0.736 | 73.25 | 0.428 |
| vggt_depth+gt_pose/scenemend | 1.32 | 0.920 | 0.608 | 0.163 | 16.16 | 0.766 |

**nrgbd_breakfast_room_pose-gt** — VGGT 34 frames, AbsRel 0.020, threshold multiplier 2.0

| Observation / Method | Chamfer↓ (cm) | F@5cm↑ | RSR↑ | URR↓ | PE↓ (mm) | State Macro-F1↑ |
|---|---:|---:|---:|---:|---:|---:|
| sensor_depth/no_update | 0.36 | 0.986 | 0.063 | 0.000 | 0.00 | – |
| sensor_depth/full_update | 2.39 | 0.898 | 0.953 | 0.963 | 96.31 | 0.031 |
| sensor_depth/fusion | 0.55 | 0.981 | 0.300 | 0.001 | 0.45 | 0.669 |
| sensor_depth/threshold | 2.08 | 0.899 | 0.951 | 0.487 | 48.86 | 0.517 |
| sensor_depth/scenemend | 0.16 | 0.997 | 0.914 | 0.006 | 0.67 | 0.896 |
| vggt_depth+gt_pose/no_update | 0.36 | 0.986 | 0.063 | 0.000 | 0.00 | – |
| vggt_depth+gt_pose/full_update | 9.31 | 0.372 | 0.743 | 0.963 | 96.31 | 0.056 |
| vggt_depth+gt_pose/fusion | 3.11 | 0.738 | 0.208 | 0.007 | 2.27 | 0.713 |
| vggt_depth+gt_pose/threshold | 7.55 | 0.443 | 0.733 | 0.773 | 77.69 | 0.616 |
| vggt_depth+gt_pose/scenemend | 1.45 | 0.880 | 0.601 | 0.053 | 5.54 | 0.803 |

## 8. System Efficiency (RTX 5070 Ti Laptop 12GB)

Some timings were measured while other experiments were running concurrently on the same GPU and CPU (especially the VGGT nrgbd and tum rows), so they should be read as upper bounds. The render time of Original 3DGS includes first-call warm-up. VRAM is measured by `torch.cuda.max_memory_allocated`.

| Stage | Time | Peak VRAM (MB) |
|---|---:|---:|
| VGGT inference (7scenes, 16 frames, bf16) | 245 ms/frame | 7211 |
| VGGT inference (dl3dv, 12 frames, bf16) | 269 ms/frame | 6486 |
| VGGT inference (kitti, 12 frames, bf16) | 172 ms/frame | 5689 |
| VGGT inference (nrgbd, 16 frames, bf16) | 1518 ms/frame | 7211 |
| VGGT inference (tum, 16 frames, bf16) | 657 ms/frame | 7211 |
| Memory update: B2 Geometric Fusion | 35 ms/frame | 250 |
| Memory update: B6 SceneMend (+Preservation) | 52 ms/frame | 253 |
| Memory update: B6-L SceneMend (learned diagnosis) | 66 ms/frame | 407 |
| Memory update: B6-L2 SceneMend (learned diagnosis + policy) | 76 ms/frame | 441 |
| DiagnosisNet training | 401 s (total) | 116 |
| RepairPolicyNet training | 721 s (total) | 146 |
| 3DGS rendering (640×480, 248537 Gaussians) | 15.3 ms/frame | – |
| 3DGS repair optimization: Full-Scene Gaussian Update | 4.6 s / sample | 590 |
| 3DGS repair optimization: SceneMend + 3DGS | 5.0 s / sample | 640 |
