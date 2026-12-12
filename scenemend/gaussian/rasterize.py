"""Thin wrapper around the gsplat rasterizer (single camera). All 3D rendering in the project goes through this function.

* Input camera: T_cw (world-to-camera, OpenCV), K (pixel units)
* Background compositing is done manually (gsplat 1.5 packed mode does not accept the backgrounds argument).
* With depth=True, the expected depth (ED: alpha-normalized depth) is returned as well.
"""
from __future__ import annotations

import torch
from gsplat import rasterization


def rasterize(means, quats, scales, opacities, colors, T_cw, K, hw, background=None, depth: bool = False,
              near: float = 0.05, antialiased: bool = False):
    """Returns: (rgb (H,W,3), depth (H,W) | None, alpha (H,W)). All differentiable."""
    H, W = hw
    out, alpha, _ = rasterization(
        means, quats, scales, opacities, colors, T_cw[None], K[None], W, H,
        near_plane=near, render_mode="RGB+ED" if depth else "RGB",
        rasterize_mode="antialiased" if antialiased else "classic",
    )
    out, alpha = out[0], alpha[0, ..., 0]
    rgb = out[..., :3]
    if background is not None:
        rgb = rgb + (1 - alpha[..., None]) * background
    return rgb, (out[..., 3] if depth else None), alpha
