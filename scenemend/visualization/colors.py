"""Color conversion: depth/error colormaps, state/action coloring."""
from __future__ import annotations

import matplotlib
import numpy as np
import torch

from ..constants import ACTION_COLORS, STATE_COLORS

GRAY = np.array([0.82, 0.82, 0.82], dtype=np.float32)


def _np(x) -> np.ndarray:
    return x.detach().float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def colorize(value, vmin: float | None = None, vmax: float | None = None, cmap: str = "turbo", invalid=None) -> np.ndarray:
    """Scalar image (H,W) → RGB uint8. Pixels with invalid=True are black."""
    v = _np(value).astype(np.float32)
    ok = np.isfinite(v) if invalid is None else ~_np(invalid).astype(bool)
    if vmin is None:
        vmin = float(np.percentile(v[ok], 1)) if ok.any() else 0.0
    if vmax is None:
        vmax = float(np.percentile(v[ok], 99)) if ok.any() else 1.0
    x = np.clip((v - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    rgb = matplotlib.colormaps[cmap](x)[..., :3]
    rgb[~ok] = 0
    return (rgb * 255).astype(np.uint8)


def depth_vis(depth, vmin=None, vmax=None) -> np.ndarray:
    d = _np(depth)
    return colorize(d, vmin, vmax, "turbo", invalid=~(d > 0))


def label_vis(labels, palette: np.ndarray, mask=None) -> np.ndarray:
    """Integer label image → RGB uint8. Pixels with mask=False are white."""
    lab = _np(labels).astype(np.int64)
    rgb = palette[np.clip(lab, 0, len(palette) - 1)]
    if mask is not None:
        rgb = np.where(_np(mask).astype(bool)[..., None], rgb, 1.0)
    return (rgb * 255).astype(np.uint8)


def state_colors(state) -> np.ndarray:
    return STATE_COLORS[np.clip(_np(state).astype(np.int64), 0, 3)]


def action_colors(action) -> np.ndarray:
    return ACTION_COLORS[np.clip(_np(action).astype(np.int64), 0, 3)]


def scalar_colors(value, vmin=0.0, vmax=1.0, cmap="viridis") -> np.ndarray:
    """Per-point scalar → RGB float (N,3)."""
    x = np.clip((_np(value) - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    return matplotlib.colormaps[cmap](x)[..., :3].astype(np.float32)


def highlight(base_rgb, mask, color=(0.95, 0.2, 0.25), dim: float = 0.55) -> np.ndarray:
    """Masked points get the highlight color; the rest are dimmed to grayscale."""
    rgb = _np(base_rgb).astype(np.float32)
    gray = rgb.mean(-1, keepdims=True)
    out = dim * gray + (1 - dim) * 0.85
    out = np.repeat(out, 3, -1)
    m = _np(mask).astype(bool)
    out[m] = np.asarray(color, dtype=np.float32)
    return out


def scatter_to_image(pix: torch.Tensor, values: torch.Tensor, hw: tuple[int, int], fill: float = -1.0, dilate: int = 0) -> torch.Tensor:
    """Scatter values at subsampled pixel indices (pix) back into an (H,W) image. dilate>0 fills holes."""
    H, W = hw
    img = torch.full((H * W,), fill, device=values.device, dtype=torch.float32)
    img[pix] = values.float()
    img = img.reshape(H, W)
    if dilate > 0:
        k = 2 * dilate + 1
        img = torch.nn.functional.max_pool2d(img[None, None], k, 1, dilate)[0, 0]
    return img
