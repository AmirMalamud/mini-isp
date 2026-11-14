"""
Crop regions for the zoomed comparison figures.

Positions are stored as FRACTIONS of the image height and width, so they
work at any resolution (e.g. with run_pipeline.py --max-size). Each image
has its own list, chosen to show interesting effects; unknown images get a
center crop.

Stage 1 converts the fractions to pixel positions for its actual image size
and writes them to <output folder>/crops.json. Stages 2-4 and
make_figures.py read that file, so all figures for one run show the same
places.
"""

import json
from pathlib import Path

CROP_SIZE = 48  # pixels; small enough that each pixel is clearly visible

# Image file stem -> list of (label, fraction of height, fraction of width)
# for the crop's top-left corner.
CROPS = {
    # data/input.jpg (lake). At full size (5712x3212) these give exactly
    # rows/cols (1836, 3000) and (3000, 4400), the positions used so far.
    "input": [
        ("Horizon / shoreline", 0.5716, 0.5252),
        ("Grass", 0.9340, 0.7703),
    ],
    # data/waterfall.jpg. At --max-size 2000 (1500x2000) these give
    # (1060, 1200), (800, 780) and (200, 700).
    "waterfall": [
        ("Basalt columns", 0.53, 0.80),   # strong edges: zipper / false color
        ("Waterfall edge", 0.40, 0.52),   # bright water against dark rock
        ("Flat cloud", 0.10, 0.4667),     # no detail, so only noise is left
    ],
}
DEFAULT_CROPS = [("Center", 0.5, 0.5)]


def crops_for(name, h, w, size=CROP_SIZE):
    """Return [(label, y0, x0, size), ...] in pixels for an (h, w) image.

    y0 and x0 are rounded to even numbers so every crop starts on an R pixel
    of the RGGB pattern, and clamped so the crop fits inside the image.
    """
    result = []
    for label, fy, fx in CROPS.get(name, DEFAULT_CROPS):
        # round(v / 2) * 2 rounds to the nearest even integer.
        y0 = min(max(round(fy * h / 2) * 2, 0), (h - size) // 2 * 2)
        x0 = min(max(round(fx * w / 2) * 2, 0), (w - size) // 2 * 2)
        result.append((label, y0, x0, size))
    return result


def save_crops(path, crops):
    """Write a crop list to a small JSON file."""
    Path(path).write_text(json.dumps(crops, indent=2))


def load_crops(folder, h, w):
    """Read <folder>/crops.json (written by stage 1), or fall back to a center crop."""
    path = Path(folder) / "crops.json"
    if path.exists():
        # JSON has no tuples, so each crop comes back as a list; convert back.
        return [tuple(c) for c in json.loads(path.read_text())]
    return crops_for(None, h, w)
