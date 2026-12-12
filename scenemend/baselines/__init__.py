"""Baseline registry.

All baselines share the same interface (``SceneUpdater.step``) and receive identical inputs (memory, observation frame).

Point memory (models/memory/update.py)
    B0 no_update    no update
    B1 full_update  erase in-view memory and replace it with the current observation
    B2 fusion       projective-correspondence fusion + insert unexplained observations (no deletion)
    B3 threshold    delete/insert by an unsigned residual threshold
    B4 diagnosis    state diagnosis, then execute immediately
    B5 gated        diagnosis + evidence gating
    B6 scenemend    B5 + preservation-aware update + duplicate prevention
3DGS memory (gaussian/pipeline.py)
    corrupted / full / selective / scenemend(B7)

External prior work (VGGT etc.) follows the 'reproduction category' table in docs/related_work.md. The only official
code run directly in this repository is VGGT; B0~B7 are all our own implementations.
"""
from ..gaussian.pipeline import GS_LABELS, GS_METHODS
from ..models.memory.update import METHOD_LABELS, METHODS, SceneUpdater


def build_updater(cfg, method: str, **kwargs) -> SceneUpdater:
    """Build a point-memory updater by name."""
    return SceneUpdater(cfg, method, **kwargs)


__all__ = ["METHODS", "METHOD_LABELS", "GS_METHODS", "GS_LABELS", "SceneUpdater", "build_updater"]
