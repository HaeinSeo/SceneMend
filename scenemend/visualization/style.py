"""Figure fonts. Uses the A2Z typeface (SIL OFL 1.1) if present in assets/fonts; otherwise keeps the matplotlib default font."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
BODY, STRONG = "A2z-4Regular.ttf", "A2z-5Medium.ttf"


def use_project_font() -> bool:
    files = sorted(FONT_DIR.glob("A2z-*.ttf"))
    if not (FONT_DIR / BODY).exists():
        return False
    for f in files:
        font_manager.fontManager.addfont(str(f))
    family = font_manager.FontProperties(fname=str(FONT_DIR / BODY)).get_name()
    # Glyphs missing from this font (arrows, Greek letters, etc.) fall back to DejaVu Sans
    matplotlib.rcParams["font.family"] = [family, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return True


@lru_cache(maxsize=None)
def pil_font(size: int, strong: bool = True):
    """For titles drawn directly onto images. None if the font file is missing."""
    from PIL import ImageFont

    path = FONT_DIR / (STRONG if strong else BODY)
    return ImageFont.truetype(str(path), size) if path.exists() else None
