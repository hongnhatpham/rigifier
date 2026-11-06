"""Record each character's crumpling per pose (folds, collapsed surface, creases; per mille) from one
measured version of the code, as the line the next climb may not cross: make_cases.py turns it
into each pose case's `max_folds` and `max_collapsed`. The lead refreshes it after accepting a
climb, having judged the sheets; an existing OUT is merged, each character keeping the version whose
totals over all poses are lower on more measures (every number from that one version, so a real
version meets them), so the line only ratchets towards cleaner skin.

    python evals/rig/reference.py CACHE_DIR OUT.json   (CACHE_DIR = .cache/<code hash>)
"""

import json
import os
import sys


def main(cache, out):
    ref, edges = {}, {}
    for folder in sorted(os.listdir(cache)):
        p = os.path.join(cache, folder, "result.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p, encoding="utf-8"))
        poses = {k: [v["folds_permille"], v["collapsed_permille"], v["creases_permille"]]
                 for k, v in m.get("stretch", {}).items() if "creases_permille" in v}
        if poses:
            ref[folder.rsplit("-", 1)[0]] = poses
            edges[folder.rsplit("-", 1)[0]] = m.get("stretch", {}).get("outside", {}).get("fold_edges")
    if os.path.exists(out):  # ratchet: a character keeps whichever version crumpled less, whole
        old = json.load(open(out, encoding="utf-8"))["characters"]
        for c, poses in ref.items():
            o = old.get(c)
            if not o or set(o) != set(poses) or any(len(o[p]) != len(poses[p]) for p in poses):
                continue
            tot = lambda d: [sum(v[k] for v in d.values()) for k in range(len(next(iter(d.values()))))]  # noqa: E731
            to, tn = tot(o), tot(poses)
            better = sum(a < b for a, b in zip(to, tn)) - sum(a > b for a, b in zip(to, tn))
            if better > 0 or (better == 0 and sum(to) < sum(tn)):
                ref[c] = o  # every number from one real version, never mixed
    json.dump({"code": os.path.basename(os.path.normpath(cache)), "characters": ref,
               "fold_edges": {c: n for c, n in edges.items() if n}},
              open(out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(len(ref), "characters ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
