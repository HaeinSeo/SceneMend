"""Project-wide constants: scene states, repair actions, corruption types, color palette (same colors as the presentation figures)."""
from __future__ import annotations

import numpy as np

VALID, NEW, UNCERTAIN, STALE = 0, 1, 2, 3
STATE_NAMES = ["VALID", "NEW", "UNCERTAIN", "STALE"]
STATE_COLORS = np.array(
    [
        [0.36, 0.72, 0.36],  # VALID      green
        [0.62, 0.36, 0.90],  # NEW        purple
        [0.98, 0.76, 0.10],  # UNCERTAIN  yellow
        [0.96, 0.42, 0.52],  # STALE      pink
    ],
    dtype=np.float32,
)

KEEP, REFINE, REPLACE, INSERT = 0, 1, 2, 3
ACTION_NAMES = ["KEEP", "REFINE", "REPLACE", "INSERT"]
ACTION_COLORS = np.array(
    [
        [0.36, 0.72, 0.36],  # KEEP    green
        [0.98, 0.76, 0.10],  # REFINE  yellow
        [0.96, 0.42, 0.52],  # REPLACE pink
        [0.62, 0.36, 0.90],  # INSERT  purple
    ],
    dtype=np.float32,
)

CORRUPTION_TYPES = ["none", "drift", "missing", "stale", "incorrect_depth", "spurious", "object_move", "occlusion"]
CORRUPTION_ID = {name: i for i, name in enumerate(CORRUPTION_TYPES)}
CORRUPTION_LABELS = {
    "drift": "Geometric Drift",
    "missing": "Missing Geometry",
    "stale": "Stale Geometry",
    "incorrect_depth": "Incorrect Depth",
    "spurious": "Spurious Geometry",
    "object_move": "Object Movement",
    "occlusion": "Temporary Occlusion",
}
