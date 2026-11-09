"""Per-region numbers from measured characters (measure.py's regions: the skin a rig blends between two
of its bones at the shoulder, elbow, wrist, hip and knee), for following a climb region by region.
No case judges them.

    python evals/rig/regions.py CACHE_DIR [NAME ...]        a table per character
    python evals/rig/regions.py CACHE_DIR --summary         one line per region over every character

Each cell is the worst over the poses measured: the worst stretch of the region's edges (x), then
the per mille of its outside edges folded past 40 degrees.
"""

import json
import os
import statistics
import sys

ORDER = ("armpit", "shoulder_top", "elbow", "wrist", "seat", "groin", "knee")


def most(a, b):
    """The larger of two numbers, either of which may be missing (None)."""
    return b if a is None else a if b is None else max(a, b)


def load(cache, names=()):
    out = {}
    for folder in sorted(os.listdir(cache)):
        c = folder.rsplit("-", 1)[0]
        p = os.path.join(cache, folder, "result.json")
        if (names and c not in names) or not os.path.exists(p):
            continue
        st = json.load(open(p, encoding="utf-8")).get("stretch", {})
        cells = {}
        for pose, v in st.items():
            for reg, (worst, folds) in (v.get("regions") or {}).items() if isinstance(v, dict) else ():
                w, f = cells.get(reg, (None, None))
                cells[reg] = (most(w, worst), most(f, folds))
        if cells:
            out[c] = cells
    return out


def both_sides(cells, reg):
    """The worse side of a region: (stretch, folds)."""
    (w1, f1), (w2, f2) = (cells.get(f"{reg}.{s}", (None, None)) for s in "LR")
    return most(w1, w2), most(f1, f2)


def cell(v):
    w, f = v
    return f"{'-' if w is None else f'{w:.1f}x':>6} {'-' if f is None else f'{f:.0f}':>4}"


def main(argv):
    cache, rest = argv[0], argv[1:]
    summary = "--summary" in rest
    data = load(cache, [n for n in rest if not n.startswith("--")])
    if summary:
        print(f"regions over {len(data)} characters: median and worst of each one's worst stretch, then of its folds per mille")
        for reg in ORDER:
            vals = [both_sides(c, reg) for c in data.values()]
            w = [v[0] for v in vals if v[0] is not None]
            f = [v[1] for v in vals if v[1] is not None]
            if w:
                top = max(data, key=lambda c: both_sides(data[c], reg)[0] or 0)
                print(f"  {reg:13s} stretch {statistics.median(w):4.1f}x, worst {max(w):5.1f}x ({top});  "
                      f"folds {statistics.median(f) if f else 0:5.1f}, worst {max(f) if f else 0:6.1f}")
        return
    print(f"{'character':30s}" + "".join(f"{r:>12s}" for r in ORDER))
    for c, cells in data.items():
        print(f"{c:30s}" + "".join(f"{cell(both_sides(cells, r)):>12s}" for r in ORDER))


if __name__ == "__main__":
    main(sys.argv[1:])
