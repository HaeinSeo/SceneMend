"""GPU memory monitoring, seed fixing, OOM safeguards."""
from __future__ import annotations

import gc
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "cuda") -> torch.device:
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def free_gpu() -> None:
    """Call between pipeline stages (VGGT → diagnosis → 3DGS) to free VRAM."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def vram_mb() -> dict:
    if not torch.cuda.is_available():
        return {"allocated": 0.0, "reserved": 0.0, "peak": 0.0}
    mb = 1024 ** 2
    return {
        "allocated": torch.cuda.memory_allocated() / mb,
        "reserved": torch.cuda.memory_reserved() / mb,
        "peak": torch.cuda.max_memory_allocated() / mb,
    }


class StageTimer:
    """Records per-stage execution time and peak GPU memory.

    Usage::

        prof = StageTimer()
        with prof.stage("vggt_inference"):
            ...
        prof.save("outputs/metrics/efficiency.json")
    """

    def __init__(self) -> None:
        self.records: dict[str, dict] = {}

    @contextmanager
    def stage(self, name: str):
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            rec = self.records.setdefault(name, {"time_s": 0.0, "calls": 0, "peak_vram_mb": 0.0})
            rec["time_s"] += dt
            rec["calls"] += 1
            rec["peak_vram_mb"] = max(rec["peak_vram_mb"], vram_mb()["peak"])

    def summary(self) -> dict:
        out = {}
        for k, v in self.records.items():
            out[k] = dict(v, time_per_call_s=v["time_s"] / max(v["calls"], 1))
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, indent=2, ensure_ascii=False)


@contextmanager
def oom_guard(stage: str, log_path: str | Path | None = None, hint: str = ""):
    """Catch CUDA OOM, record the cause and how to reduce memory, then re-raise."""
    try:
        yield
    except torch.cuda.OutOfMemoryError as exc:
        info = {
            "stage": stage,
            "error": str(exc).split("\n")[0],
            "vram_mb": vram_mb(),
            "hint": hint
            or "use configs/profiles/low_vram.yaml or debug.yaml, "
            "reduce vggt.num_frames / data.image_scale / gaussian.max_gaussians",
        }
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(info, ensure_ascii=False) + "\n")
        print(f"[OOM] {json.dumps(info, ensure_ascii=False)}")
        free_gpu()
        raise
