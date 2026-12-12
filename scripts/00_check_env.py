"""Phase 1 — environment check: GPU/CUDA, PyTorch, gsplat rendering, VGGT import.

Run:     bash scripts/run.sh python scripts/00_check_env.py
Output:  outputs/metrics/env_check.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(
            gpu=p.name,
            vram_total_mb=round(p.total_memory / 1024 ** 2),
            cuda_runtime=torch.version.cuda,
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
        x = torch.randn(2048, 2048, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = x @ x
        info["matmul_ok"] = bool(torch.isfinite(y.float()).all())

    # gsplat: the first call JIT-compiles CUDA kernels (may take several minutes)
    try:
        import gsplat
        from gsplat import rasterization

        d = "cuda"
        N = 2000
        t0 = time.time()
        means = torch.randn(N, 3, device=d) * 0.3 + torch.tensor([0, 0, 3.0], device=d)
        out, alpha, _ = rasterization(
            means,
            torch.randn(N, 4, device=d),
            torch.full((N, 3), 0.02, device=d),
            torch.full((N,), 0.8, device=d),
            torch.rand(N, 3, device=d),
            torch.eye(4, device=d)[None],
            torch.tensor([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]], device=d)[None],
            320,
            240,
            render_mode="RGB+ED",
        )
        info["gsplat"] = {"version": gsplat.__version__, "render_shape": list(out.shape), "first_call_s": round(time.time() - t0, 1)}
    except Exception as exc:  # record the actual error as-is
        info["gsplat"] = {"error": repr(exc)}

    try:
        import vggt  # noqa: F401
        from vggt.models.vggt import VGGT  # noqa: F401

        info["vggt"] = {"import_ok": True}
    except Exception as exc:
        info["vggt"] = {"error": repr(exc)}

    out_path = REPO / "outputs" / "metrics" / "env_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
