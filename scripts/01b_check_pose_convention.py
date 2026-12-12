from __future__ import annotations

import argparse
import itertools

import numpy as np

from scenemend.datasets import build_sequence
from scenemend.utils.config import load_config

import importlib

inspect_mod = importlib.import_module("01_inspect_datasets") if False else None


def axis_rotations() -> list[np.ndarray]:
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s
            if np.linalg.det(R) > 0:
                mats.append(R)
    return mats


def main() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from importlib import import_module

    mv = import_module("01_inspect_datasets").multiview_consistency

    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("sequence")
    ap.add_argument("--frames", type=int, nargs="*", default=[10, 60, 110, 160])
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--kw", nargs="*", default=[], help="extra loader arguments as key=value")
    args = ap.parse_args()
    cfg = load_config()
    kw = dict(a.split("=", 1) for a in args.kw)
    seq = build_sequence(args.dataset, args.sequence, cfg.data_root, **kw)
    pairs = [(seq[i], seq[min(i + args.step, len(seq) - 1)]) for i in args.frames if i < len(seq)]
    results = []
    for R in axis_rotations():
        B = np.eye(4, dtype=np.float32)
        B[:3, :3] = R
        scores = []
        for fa, fb in pairs:
            Ta, Tb = fa.T_wc.copy(), fb.T_wc.copy()
            fa.T_wc, fb.T_wc = Ta @ B, Tb @ B
            c = mv(fa, fb)
            fa.T_wc, fb.T_wc = Ta, Tb
            if c["inlier_ratio"] is not None:
                scores.append(c["inlier_ratio"])
        results.append((float(np.mean(scores)) if scores else 0.0, R))
    results.sort(key=lambda x: -x[0])
    print("Top-5 candidates vs. the current loader convention (B = I):")
    for s, R in results[:5]:
        print(f"  inlier={s:.3f}  B_rot={R.astype(int).tolist()}")
    ident = [s for s, R in results if np.allclose(R, np.eye(3))][0]
    print(f"inlier for B = I: {ident:.3f}")


if __name__ == "__main__":
    main()
