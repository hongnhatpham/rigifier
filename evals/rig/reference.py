"""Record each character's crumpling per pose (folds, collapsed surface, creases; per mille) from one
measured version of the code, as the line the next climb may not cross: make_cases.py turns it
into each pose case's `max_folds` and `max_collapsed`. The lead refreshes it after accepting a
climb, having judged the sheets; an existing OUT is merged, each pose keeping the version lower on
more of its numbers (all of them from that one version, so some real version meets them), so the
line only ratchets towards cleaner skin.

    python evals/rig/reference.py CACHE_DIR OUT.json   (CACHE_DIR = .cache/<code hash>)
"""

import json
import os
import sys


def main(cache, out):
    ref = {}
    for folder in sorted(os.listdir(cache)):
        p = os.path.join(cache, folder, "result.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p, encoding="utf-8"))
        poses = {k: [v["folds_permille"], v["collapsed_permille"], v["creases_permille"]]
                 for k, v in m.get("stretch", {}).items() if "creases_permille" in v}
        if poses:
            ref[folder.rsplit("-", 1)[0]] = poses
    if os.path.exists(out):  # ratchet: a pose keeps whichever version crumpled less
        old = json.load(open(out, encoding="utf-8"))["characters"]
        for c, poses in ref.items():
            for k, v in poses.items():
                o = old.get(c, {}).get(k)
                if o is None or len(o) != len(v):
                    continue
                better = sum(a < b for a, b in zip(o, v)) - sum(a > b for a, b in zip(o, v))
                if better > 0 or (better == 0 and sum(o) < sum(v)):
                    poses[k] = o  # every number from one real version, never mixed
    json.dump({"code": os.path.basename(os.path.normpath(cache)), "characters": ref},
              open(out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(len(ref), "characters ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
