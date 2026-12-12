"""Dataset registry. Build a loader with ``build_sequence("7scenes", "chess/seq-01", root)``."""
from __future__ import annotations

from .base import Frame, RGBDSequence
from .extra import DL3DV, KITTIOdometry, ScanNetPPiPhone, YCBMultiTrack
from .indoor import NRGBD, BonnRGBD, SevenScenes, TUMRGBD

DATASETS: dict[str, type[RGBDSequence]] = {
    "7scenes": SevenScenes,
    "tum": TUMRGBD,
    "bonn": BonnRGBD,
    "nrgbd": NRGBD,
    "scannetpp": ScanNetPPiPhone,
    "kitti": KITTIOdometry,
    "dl3dv": DL3DV,
    "ycb_multitrack": YCBMultiTrack,
}


def build_sequence(dataset: str, sequence: str, root: str, **kwargs) -> RGBDSequence:
    if dataset not in DATASETS:
        raise KeyError(f"Unknown dataset: {dataset} (available: {sorted(DATASETS)})")
    return DATASETS[dataset](root, sequence, **kwargs)


__all__ = ["Frame", "RGBDSequence", "DATASETS", "build_sequence"]
