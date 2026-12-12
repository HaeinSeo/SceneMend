"""Rendering quality metrics: PSNR, SSIM, LPIPS, Depth L1.

* Input images are (H,W,3) float 0~1 tensors. If mask (H,W) is given, PSNR is computed over masked pixels only.
* SSIM: 11x11 Gaussian window (σ=1.5), standard constants (K1=0.01, K2=0.03). Differentiable → also used as the 3DGS loss.
* LPIPS: official lpips package (VGG). Returns NaN in environments where the weights cannot be downloaded.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_WINDOW: dict = {}
_LPIPS: dict = {}


def _window(device, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    key = (str(device), size)
    if key not in _WINDOW:
        x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
        g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        _WINDOW[key] = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    return _WINDOW[key]


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean SSIM (scalar tensor)."""
    return ssim_map(a, b).mean()


def ssim_map(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-pixel SSIM (3,H,W). Its mean equals ssim()."""
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    w = _window(a.device)
    p = w.shape[-1] // 2
    mu_x, mu_y = F.conv2d(x, w, padding=p, groups=3), F.conv2d(y, w, padding=p, groups=3)
    sxx = F.conv2d(x * x, w, padding=p, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=p, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=p, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m[0]


def psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    err = ((a - b) ** 2).mean(-1)
    mse = err[mask].mean() if mask is not None and mask.any() else err.mean()
    return float(-10 * torch.log10(mse.clamp(min=1e-10)))


@torch.no_grad()
def lpips_distance(a: torch.Tensor, b: torch.Tensor, net: str = "vgg") -> float:
    if net not in _LPIPS:
        try:
            import lpips

            _LPIPS[net] = lpips.LPIPS(net=net, verbose=False).to(a.device).eval()
        except Exception as exc:  # e.g. weight download failure
            print(f"[warning] LPIPS unavailable: {exc}")
            _LPIPS[net] = None
    model = _LPIPS[net]
    if model is None:
        return float("nan")
    x, y = a.permute(2, 0, 1)[None] * 2 - 1, b.permute(2, 0, 1)[None] * 2 - 1
    return float(model(x.clamp(-1, 1), y.clamp(-1, 1)))


@torch.no_grad()
def image_metrics(render: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None, depth=None, depth_gt=None, alpha=None) -> dict:
    """Metric dict for one view. If the depth arguments are given, Depth L1 (m) is also computed."""
    render = render.clamp(0, 1)
    out = {"psnr": psnr(render, gt), "ssim": float(ssim(render, gt)), "lpips": lpips_distance(render, gt)}
    if mask is not None:
        out["psnr_masked"] = psnr(render, gt, mask)
    if depth is not None and depth_gt is not None:
        m = depth_gt > 0
        if alpha is not None:
            m = m & (alpha > 0.5)
        out["depth_l1"] = float((depth - depth_gt).abs()[m].mean()) if m.any() else float("nan")
        out["depth_coverage"] = float(m.float().sum() / (depth_gt > 0).float().sum().clamp(min=1))
    return out
