# Prior Work Survey and Reproduction Status

Surveyed on 2026-11-12. Papers, repositories, and licenses were checked by opening the respective pages directly; items that could not be verified are marked *(unverified)*.
The external code actually executed in this repository is VGGT, Open3D TSDF fusion, and the public CL-Splats code. The rest were surveyed only, and we do not claim to have reproduced them.

## Reproduction Status

| Category | Target | Basis |
|---|---|---|
| **Official reproduction (executed)** | VGGT inference (`facebook/VGGT-1B`) | Inference with the official `vggt` package and official weights. Results in `docs/results.md` Section 7 (local measurements) |
| **External code executed (with setting differences)** | Public CL-Splats code (commit 587fffc), Open3D TSDF fusion | CL-Splats was run via a driver that injects our 3DGS — the repository states it is a "re-implementation", and the setting is outside its assumptions. `docs/external_clsplats.md`, results Sections 4 and 6 |
| **Official library used** | gsplat 1.5.3 rasterizer | Used for 3DGS rendering and differentiation. Training loop and density control are our own implementation |
| **Own implementation** | all of B0–B7, corruption benchmark, diagnosis/policy networks, metrics | Code in this repository |
| **Idea reference (not executed)** | PERSIST, Amodal3R, Solv3R, CL-Splats, etc. | See the table below. No numbers are cited or included in comparison tables |

## Essential Prior Work

### VGGT — Visual Geometry Grounded Transformer
- Paper: Wang, Chen, Karaev, Vedaldi, Rupprecht, Novotny (Oxford VGG / Meta AI), CVPR 2025, arXiv 2503.11651
- Code: https://github.com/facebookresearch/vggt · Weights: `facebook/VGGT-1B`, `facebook/VGGT-1B-Commercial` (approval required)
- License: code under VGGT License v1 (commercial use allowed, with an acceptable use policy). **`VGGT-1B` weights are CC-BY-NC-4.0 (non-commercial)**; commercial use is only allowed with the `-Commercial` checkpoint
- Output keys: `pose_enc`, `depth`, `depth_conf`, `world_points`, `world_points_conf` (+ `track`, `vis`, `conf` when query points are given)
- Requirements: the official `requirements.txt` pins torch 2.3.1. This repository ran on torch 2.11 + CUDA 12.8 (RTX 50 series requires 2.7 or later)
- Memory: the former README table (H100, aggregator only) lists 5.58 GB for 20 frames and 11.41 GB for 50 frames. **See `docs/results.md` for local measurements** (about 7.2 GB for 16 frames at 518×392 in bf16)
- Usage: all of Module A. `depth_conf` is used as the observation confidence (c_ext)
- Difference from SceneMend: VGGT covers only a single multi-view geometry estimation. Maintaining an existing scene state, diagnosing errors, and selective correction are out of scope
- Follow-up: VGGT-Ω (arXiv 2605.15195, `facebookresearch/vggt-omega`, weights require approval, non-commercial license) — not used

### PERSIST — Beyond Pixel Histories: World Models with Persistent 3D State
- Paper: Garcin et al., ICML 2026 (as stated in the repository), arXiv 2603.03482
- Code: https://github.com/francelico/PERSIST (MIT) · Weights: HF `PERSIST-team/*`
- Requirements: Ubuntu 22.04, CUDA 12.6, nvdiffrast. No VRAM figures in the README
- Applicability: **conceptual motivation only.** A voxel latent diffusion world model trained on Craftium (voxel game) data; it *generates* rather than *reconstructs* real scenes. The weights are out of domain, so it was not executed or compared
- Difference: uses a persistent 3D state as a conditioning signal for generation, but does not explicitly diagnose where stored geometry is wrong or whether it needs correction

### Amodal3R — Amodal 3D Reconstruction from Occluded 2D Images
- Paper: Wu, Zheng, Guan, Vedaldi, Cham, ICCV 2025 (as stated in the repository), arXiv 2503.13439
- Code: https://github.com/Sm0kyWu/Amodal3R (S-Lab License 1.0, non-commercial) · Weights: `Sm0kyWu/Amodal3R`
- Requirements: torch 2.4 + CUDA 11.8, depends on TRELLIS (spconv, kaolin, nvdiffrast, etc.). The base model TRELLIS states "at least 16GB"
- Running on 12GB: **risky** (below the 16GB recommendation, extensions need to be rebuilt for CUDA 12.8) — not executed
- Applicability: a shape generator for occluded *objects*. Its output is not metric and is object-centric, so separate alignment to the scene coordinate frame is needed
- Difference: generates a whole object from a single occluded image. It does not compare a scene memory accumulated over time with new observations to decide whether to revise it

### Solv3R — 3D Looped Transformer as a Multi-view Solver
- Paper: Kwak, Tagliasacchi, Kagami, Ono, Yi, arXiv 2611.02857 (2026-11-02, preprint)
- Code: https://github.com/ubc-vision/solv3r (Apache-2.0) · Weights: `jgkwak/solv3r` (NVIDIA non-commercial license)
- Paper figures: 117M parameters, streaming 95 ms/frame, up to 5.0 GB — inference on 12GB looks feasible, but **it was released only 10 days ago and has not been executed or verified**
- Applicability: it caches solved views and re-solves only new/changed views, making it a candidate to replace or complement VGGT as the geometry estimator in the re-observation update stage
- Difference: iterative refinement of geometry estimation. It does not address diagnosing error causes, deciding the correction scope per region, or quantitatively evaluating unnecessary revision of valid regions

## Additional Related Work

| Work | Official code | License | 12GB | Relation to SceneMend |
|---|---|---|---|---|
| 3D Gaussian Splatting (Inria) | `graphdeco-inria/gaussian-splatting` | Inria non-commercial | feasible with reduced settings (README: 24GB for paper-quality training) | reference format for the memory representation |
| gsplat | `nerfstudio-project/gsplat` | Apache-2.0 | feasible | **in use** (rasterizer) |
| SplaTAM (arXiv 2312.02126) | `spla-tam/SplaTAM` | BSD-3 | feasible *(estimated)* | online RGB-D Gaussian map expansion |
| MonoGS — Gaussian Splatting SLAM (CVPR 2024) | `muskie82/MonoGS` | Imperial non-commercial | feasible *(estimated)* | online 3DGS SLAM |
| CUT3R (arXiv 2501.12387) | `CUT3R/CUT3R` | CC BY-NC-SA 4.0 | feasible *(estimated)* | online reconstruction with persistent state |
| Spann3R (arXiv 2408.16061) | `HengyiWang/spann3r` | CC BY-NC-SA 4.0 | feasible *(estimated)* | spatial memory |
| StreamVGGT (arXiv 2507.11539) | `wzzheng/StreamVGGT` | CC BY-NC-SA 4.0 | needs a cache cap | streaming VGGT |
| MASt3R-SLAM (arXiv 2412.12392) | `rmurai0610/MASt3R-SLAM` | CC BY-NC-SA 4.0 | feasible *(estimated)* | dense SLAM |
| VGGT-SLAM (arXiv 2505.12549) | `MIT-SPARK/VGGT-SLAM` | BSD-2 | feasible | VGGT submap alignment — same idea as the chunked inference in our implementation |
| **CL-Splats** (ICCV 2025, arXiv 2506.21117) | `jan-ackermann/cl-splats` | MIT + Inria | feasible *(estimated)* | **closest prior work**: detects changed regions, then locally optimizes only the affected Gaussians |
| 3DGS-CD (arXiv 2411.03706) | `520xyxyzq/3DGS-CD` | Apache-2.0 | feasible *(estimated)* | object-level change detection |
| GaussianUpdate (ICCV 2025, arXiv 2508.08867) | **no official code** (no link on the project page) | – | – | continual scene update |

"feasible *(estimated)*" means the README gives no VRAM figure and the surveyor estimated it; it is not a measurement.

## Position of SceneMend

- Geometry foundation models (VGGT, Solv3R) provide *the geometry of the current observation*. SceneMend uses that geometry as **evidence** to judge the state of *the memory it already has*.
- Online reconstruction and SLAM (SplaTAM, MonoGS, CUT3R) keep fusing new observations. SceneMend asks **"does this need repair"** before fusing,
  and does not repair when evidence is insufficient (absence of observation ≠ error).
- Change-detection-based updates (CL-Splats, 3DGS-CD) detect changed regions and update locally. SceneMend adds **4-state diagnosis, 4 actions,
  evidence accumulation over time, and quantitative evaluation of valid-structure preservation (URR, PE)** on top.
- The public CL-Splats code was executed, but in a setting outside its assumptions. A bidirectional comparison on that method's data is the next step.
