"""Observer-scene factorization verification (analytic synthetic scene). Checks the estimator's basic behavior, not actual performance claims."""
import numpy as np
import torch

from scenemend.models.diagnosis.observer_factorization import factorize


def _frames(revisit, device, shift=None):
    out = []
    for i, f in enumerate(revisit):
        d = f.to_torch(device)
        if shift is not None and i % 2 == 0:          # inject an observer error (camera shift) into half of the frames
            T = d["T_wc"].clone()
            T[:3, 3] += torch.tensor(shift, device=device)
            d["T_wc"] = T
        out.append(d)
    return out


def test_clean_frames_need_no_correction(cfg, clean, revisit, device):
    res = factorize(clean, _frames(revisit, device), cfg, outer=1)
    assert max(res["shift_m"]) < 0.01 and max(res["rot_deg"]) < 0.3
    assert not res["abstain"].any()
    assert float(res["W"].float().mean()) < 0.02


def test_recovers_injected_observer_shift(cfg, clean, revisit, device):
    shift = [0.0, 0.0, 0.06]                            # 6 cm along the optical axis (constrained jointly by wall, floor, sphere)
    res = factorize(clean, _frames(revisit, device, shift), cfg, outer=1)
    D = res["D"].cpu().numpy()
    bad = np.arange(len(revisit)) % 2 == 0
    # the correction must undo the injected shift: D*T' ~= T  ->  translation of D ~= -shift
    err_bad = np.linalg.norm(D[bad][:, :3, 3] + np.array(shift), axis=1)
    assert float(np.median(err_bad)) < 0.02
    assert float(np.abs(D[~bad][:, :3, 3]).max()) < 0.015        # healthy frames are left untouched


def test_scene_error_is_not_absorbed_into_pose(cfg, clean, revisit, device):
    mem = clean.clone()
    on_sphere = (mem.xyz - torch.tensor([0.0, 0.3, 2.0], device=device)).norm(dim=-1) < 0.45
    mem.xyz[on_sphere] += torch.tensor([0.0, 0.0, 0.08], device=device)   # memory error: only the sphere shifted by 8 cm
    res = factorize(mem, _frames(revisit, device), cfg, outer=2)
    assert max(res["shift_m"]) < 0.02, "a local scene error must not be absorbed into the frame pose"
    W = res["W"]
    assert float(W[on_sphere].float().mean()) > float(W[~on_sphere].float().mean()) + 0.2, "the shifted region must be captured more in the scene error set"
