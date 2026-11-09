"""Record each character's crumpling per pose (folds, collapsed surface, creases; per mille) and
interpenetration per pose (per mille of points inside another piece, the deepest as a share of
height) from one measured version of the code, as the lines the next climb may not cross:
make_cases.py turns them into each character's crumple and interpenetration cases. The lead
refreshes it after accepting a climb, having judged the sheets; an existing OUT is merged, each
character keeping, per check, the version whose totals over all poses are lower on more measures
(every number of a check from that one version, so a real version meets them), so the lines only
ratchet towards cleaner skin.

    python evals/rig/reference.py CACHE_DIR OUT.json [--add]   (CACHE_DIR = .cache/<code hash>)

--add keeps every entry OUT already has as it is and adds only what it lacks (a new character, a
new check): for adding characters or checks without moving anyone's lines.
"""

import json
import os
import sys


GROSS = 0.06  # worst joint error (share of height) past which a rig's skeleton is wrong
# check -> (its section in OUT, its joint record, the values of one pose, the count its floor is over)
CHECKS = {
    "crumple": ("characters", "joint_worst", "fold_edges",
                lambda v: [v["folds_permille"], v["collapsed_permille"], v["creases_permille"]]
                if "creases_permille" in v else None),
    "interpenetration": ("interpenetration", "interpenetration_joint_worst", "points",
                         lambda v: [v["interpenetration"]["permille"], v["interpenetration"]["depth"]]
                         if "interpenetration" in v else None),
}


def main(cache, out, add=False):
    found = {}  # character -> its result.json
    for folder in sorted(os.listdir(cache)):
        p = os.path.join(cache, folder, "result.json")
        if os.path.exists(p):
            found[folder.rsplit("-", 1)[0]] = json.load(open(p, encoding="utf-8"))
    prev = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    doc = {"code": os.path.basename(os.path.normpath(cache))}
    for section, worst_key, count_key, values in CHECKS.values():
        ref, counts, worst = {}, {}, {}
        for c, m in found.items():
            st = m.get("stretch", {})
            poses = {k: values(v) for k, v in st.items() if isinstance(v, dict) and k not in ("outside", "timing")
                     and "error" not in v and values(v) is not None}
            if not poses:
                continue
            ref[c] = poses
            n = st.get("outside", {}).get("fold_edges") if count_key == "fold_edges" else st.get("points")
            if n:
                counts[c] = n
            j = m.get("joints") or {}
            if j.get("errors"):
                worst[c] = max(j["errors"].values())
        old = prev.get(section, {})
        old_worst = prev.get(worst_key, {})
        old_counts = prev.get(count_key, {})
        for c in set(old) | set(ref):
            o, poses = old.get(c), ref.get(c)
            if o is None:
                continue
            if add or poses is None:  # kept as it is (a character this cache lacks keeps its lines too)
                ref[c] = o
                for now, was in ((counts, old_counts), (worst, old_worst)):
                    if c in was:
                        now[c] = was[c]
                    else:
                        now.pop(c, None)
                continue
            # An entry measured on a rig whose joints were grossly wrong (a skeleton on the wrong
            # body parts) does not hold back one whose joints are right.
            if old_worst.get(c, 0.0) > GROSS >= worst.get(c, 0.0):
                continue
            if set(o) != set(poses) or any(len(o[p]) != len(poses[p]) for p in poses):
                continue
            tot = lambda d: [sum(v[k] for v in d.values()) for k in range(len(next(iter(d.values()))))]  # noqa: E731
            to, tn = tot(o), tot(poses)
            better = sum(a < b for a, b in zip(to, tn)) - sum(a > b for a, b in zip(to, tn))
            if better > 0 or (better == 0 and sum(to) < sum(tn)):
                ref[c] = o  # every number from one real version, never mixed
                if c in old_worst:
                    worst[c] = old_worst[c]
        doc[section] = ref
        doc[count_key] = {c: n for c, n in counts.items() if n and c in ref}
        doc[worst_key] = {c: w for c, w in worst.items() if c in ref}
    if add and "code" in prev:
        doc["code"] = prev["code"] + "+" + doc["code"]
    json.dump(doc, open(out, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(len(doc["characters"]), "crumple and", len(doc["interpenetration"]), "interpenetration characters ->", out)


if __name__ == "__main__":
    main(*sys.argv[1:3], add="--add" in sys.argv)
