"""The shoulder line in a front view with the arms up, from the silhouette alone (works on drawn
references and on renders alike): between the neck and the raised arm, the top edge of the
trapezius; its slope from the neck's base out to where it meets the arm, in degrees (positive:
rising toward the arm, as a real shoulder does with the arm overhead; negative: falling, a shelf
that droops), and how high the arm's end of that line sits over the neck's end, as a share of the
gap's width.

    python tools/shoulder_slope.py IMAGE [IMAGE ...]   (dark background, figure lighter)
"""

import sys

import numpy as np
from PIL import Image


def top_edge(mask):
    """Per column, the first figure row from the top (or -1)."""
    has = mask.any(0)
    first = mask.argmax(0)
    return np.where(has, first, -1)


def side_slope(top, cols, centre, step):
    """Walk out from the centre: through the head and neck, down into the gap's valley, then up the
    inner edge of the arm. The trapezius is the stretch from the valley's start (the neck's base,
    where the edge stops falling steeply) to where it starts rising steeply (the arm)."""
    xs = [x for x in range(centre, centre + step * cols, step) if 0 <= x < len(top) and top[x] >= 0]
    if len(xs) < 10:
        return None
    t = np.array([top[x] for x in xs], float)
    d = np.diff(t)
    steep = np.percentile(np.abs(d), 90)
    lowest = int(np.argmax(t))  # the deepest point of the gap (largest row = lowest on screen)
    # Neck end: going inward from the lowest point, the last place the edge still falls steeply.
    i0 = lowest
    while i0 > 0 and abs(d[i0 - 1]) < 0.5 * steep:
        i0 -= 1
    # Arm end: going outward from the lowest point, the first place it climbs steeply.
    i1 = lowest
    while i1 < len(d) and abs(d[i1]) < 0.5 * steep:
        i1 += 1
    if i1 - i0 < 3:
        return None
    x0, x1 = xs[i0], xs[i1]
    y0, y1 = t[i0], t[i1]
    width = abs(x1 - x0)
    angle = float(np.degrees(np.arctan2(y0 - y1, width)))  # rows grow downward: rising is y1 < y0
    return {"degrees": round(angle, 1), "rise_over_gap": round(float((y0 - y1) / max(width, 1)), 3),
            "neck_px": [int(x0), int(y0)], "arm_px": [int(x1), int(y1)]}


def measure(path):
    img = np.asarray(Image.open(path).convert("L"), float)
    mask = img > 40
    top = top_edge(mask)
    cols = np.flatnonzero(mask.any(0))
    centre = int((cols.min() + cols.max()) / 2)
    half = int((cols.max() - cols.min()) / 2)
    return {"image_right": side_slope(top, half, centre, 1), "image_left": side_slope(top, half, centre, -1)}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, measure(p))
