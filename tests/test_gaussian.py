"""3DGS backend and renderer verification (gsplat requires CUDA, so skipped without a GPU)."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the gsplat rasterizer requires CUDA")


def test_init_render_optimize_freeze(cfg, clean, frames, tmp_path):
    from scenemend.evaluation.image_metrics import psnr
    from scenemend.gaussian.model import init_gaussians, optimize_gaussians, prune_gaussians, render_gaussians, save_gaussian_ply, uninitialized

    mem = clean.clone()
    assert uninitialized(mem).all()
    assert init_gaussians(mem, cfg) == len(mem) and not uninitialized(mem).any()
    fd = frames[4].to_torch(mem.device)
    hw = fd["rgb"].shape[:2]
    rgb, depth, alpha = render_gaussians(mem, fd["K"], fd["T_wc"], hw)
    assert rgb.shape == fd["rgb"].shape and float(alpha.mean()) > 0.8
    m = (fd["depth"] > 0) & (alpha > 0.5)
    assert float((depth - fd["depth"]).abs()[m].median()) < 0.05
    before = psnr(rgb, fd["rgb"])

    frozen = mem.xyz[:, 0] < 0                      # left half is frozen
    snap = {k: mem.data[k].clone() for k in ("xyz", "rgb", "gs_scale", "gs_opacity")}
    info = optimize_gaussians(mem, [f.to_torch("cpu") for f in frames], cfg, 60, trainable=~frozen)
    assert info["n_trainable"] == int((~frozen).sum()) and info["peak_vram_mb"] < 4000
    for k, v in snap.items():
        assert torch.equal(mem.data[k][frozen], v[frozen]), f"{k} of frozen Gaussians changed"
    assert not torch.equal(mem.rgb[~frozen], snap["rgb"][~frozen])
    assert psnr(render_gaussians(mem, fd["K"], fd["T_wc"], hw)[0], fd["rgb"]) > before
    save_gaussian_ply(mem, tmp_path / "g.ply")
    assert (tmp_path / "g.ply").stat().st_size > len(mem) * 17 * 4
    mem.gs_opacity[:10] = -10
    assert prune_gaussians(mem) == 10


def test_photometric_evidence_gate(cfg, clean, frames):
    """Photometric evidence: in a new image where the sphere has vanished, only the sphere's Gaussians become strong, and Gaussians outside the gate are preserved bit-for-bit."""
    from conftest import synth_frame
    from scenemend.gaussian.model import init_gaussians, optimize_gaussians, render_gaussians
    from scenemend.gaussian.photometric import compute_photometric_evidence, contribution_sums
    from scenemend.gaussian.pipeline import touched_by_id

    mem = clean.clone()
    init_gaussians(mem, cfg)
    optimize_gaussians(mem, [f.to_torch("cpu") for f in frames], cfg, 150)
    # the sum of compositing weights equals alpha: sum_i sum_p w_i(p) = sum_p alpha(p)
    fd = frames[4].to_torch(mem.device)
    hw = fd["rgb"].shape[:2]
    alpha = render_gaussians(mem, fd["K"], fd["T_wc"], hw)[2]
    c = contribution_sums(mem, fd["K"], fd["T_wc"], hw, torch.ones(*hw, 1, device=mem.device))[:, 0]
    assert abs(float(c.sum()) - float(alpha.sum())) < 1e-2 * float(alpha.sum())

    same = compute_photometric_evidence(mem, [f.to_torch("cpu") for f in frames], cfg)       # no change -> no evidence
    assert same.stats["n_strong"] < 0.02 * len(mem)
    new = [synth_frame(tx, 0.0, 200 + i, with_sphere=False).to_torch("cpu") for i, tx in enumerate(np.linspace(-0.5, 0.5, 9))]
    ev = compute_photometric_evidence(mem, new, cfg)                                         # scene with the sphere removed
    strong = ev.strong(mem.uid)
    on_sphere = (mem.xyz - torch.tensor([0.0, 0.3, 2.0], device=mem.device)).norm(dim=-1) < 0.45
    seen = (ev.n_viol + ev.n_agree) > 0
    assert float(strong[on_sphere & seen].float().mean()) > 0.8
    assert float(strong[~on_sphere].float().mean()) < 0.1
    assert ev.pixel_mask(new[4]) is not None and 0.02 < float(ev.pixel_mask(new[4]).float().mean()) < 0.5
    assert ev.strong(torch.tensor([mem.next_uid + 5], device=mem.device)).all()             # uids inserted later are not subject to the gate

    after = mem.clone()
    optimize_gaussians(after, new, cfg, 30, trainable=strong)                                # only strong are trainable, the rest frozen
    t = touched_by_id(mem, after)
    assert t["n_removed_id"] == 0 and t["n_added_id"] == 0 and 0 < t["n_modified_id"] <= int(strong.sum())
    assert t["n_identical_id"] >= int((~strong).sum()) and abs(t["frac_identical"] + t["frac_touched"] - 1) < 0.05


def test_point_renderer_and_cameras(clean, frames):
    from scenemend.visualization.render import orbit_cameras, render_scene

    poses = np.stack([f.T_wc for f in frames])
    cams = orbit_cameras(clean.xyz, poses, 4)
    img = render_scene(clean.xyz, clean.rgb, cams[0], hw=(120, 160), cameras=poses, cam_K=frames[0].K, cam_hw=frames[0].hw)
    assert img.shape == (120, 160, 3) and img.dtype == np.uint8 and (img < 250).any()


def test_image_metrics_identity():
    from scenemend.evaluation.image_metrics import psnr, ssim

    a = torch.rand(64, 64, 3, device="cuda")
    assert float(ssim(a, a)) > 0.999 and psnr(a, a) > 60
    assert float(ssim(a, torch.rand_like(a))) < 0.3
